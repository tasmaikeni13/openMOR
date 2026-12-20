// ============================================================================
// Quantized SCReLU NNUE Implementation (AVX2 + Portable Scalar Fallback)
// ============================================================================
// Implements binary loading, multi-slot net selection, lazy incremental
// accumulator updates, and quantized SCReLU inference for openMOR's
// (768 -> 1024) x 2 -> 1 network.
//
// Binary weight file format (flat raw little-endian int16_t, no header):
//   1. feature_weights : 768 * 1024 = 786,432 int16_t (1,572,864 bytes)
//   2. feature_bias    :       1024 =   1,024 int16_t (    2,048 bytes)
//   3. output_weights  :   1024 * 2 =   2,048 int16_t (    4,096 bytes)
//   4. output_bias     :          1 =       1 int16_t (        2 bytes)
//   Total              :            = 789,505 int16_t (1,579,010 bytes)
//
// SIMD highlights (when compiled with `__AVX2__`):
//   - All accumulator arrays and weight rows are 64-byte aligned (each row of
//     1024 int16_t values is 2048 bytes, a multiple of 64), permitting aligned
//     `_mm256_load_si256` / `_mm256_store_si256` transfers.
//   - Loops unroll 4 YMM registers (64 int16_t = 128 bytes = 2 cache lines)
//     per iteration to saturate execution ports and hide load/multiply latency.
//   - Accumulator updates use saturating 16-bit add/sub (`_mm256_adds_epi16` /
//     `_mm256_subs_epi16`) to clamp at [-32768, 32767] instead of wrapping.
//   - `dot_screlu` exploits `(v * w) * v` with `_mm256_mullo_epi16` followed by
//     `_mm256_madd_epi16` to avoid signed int16 overflow on `v * v` (255^2 = 65025).
// ============================================================================

#include "nnue.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

#if defined(__AVX2__)
#include <immintrin.h> // AVX2 / SSE intrinsics (__m256i, __m128i, _mm256_*, _mm_*)
#endif

namespace openmor {

namespace {

// Exact byte size of a raw flat int16_t network file: 789,505 * 2 = 1,579,010 bytes.
constexpr size_t EXPECTED_NNUE_BYTES =
    (NNUE_INPUT_SIZE * NNUE_HIDDEN_SIZE + NNUE_HIDDEN_SIZE + NNUE_HIDDEN_SIZE * 2 + 1) * sizeof(int16_t);

// Scalar Squared Clipped ReLU: clamp(x, 0, QA)^2 with QA = 255.
// Returns int32_t because 255 * 255 = 65,025 exceeds signed int16_t max (32,767).
inline int32_t screlu_scalar(int16_t x) {
    int32_t c = std::clamp<int32_t>(x, 0, NNUE_QA);
    return c * c;
}

// Recomputes one perspective's entire 1024-element accumulator from scratch:
//   dst[i] = clamp(feature_bias[i] + sum_{k=0..count-1} feature_weights[indices[k]][i])
// `__restrict` informs the compiler that `dst` never aliases `w`'s weight buffers.
void refresh_side(int16_t* __restrict dst, const NnueWeights& w, const uint16_t* indices, int count) {
#if defined(__AVX2__)
    const int16_t* bias = w.feature_bias.data();
    // Process 64 int16_t neurons per iteration across four 256-bit registers (16 lanes each).
    for (int i = 0; i < NNUE_HIDDEN_SIZE; i += 64) {
        // Seed accumulators with the layer's bias vector.
        __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 0));
        __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 16));
        __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 32));
        __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 48));
        // Add each active piece's corresponding weight row using saturating int16 addition.
        for (int k = 0; k < count; ++k) {
            const int16_t* row = w.feature_weights.data() + size_t(indices[k]) * NNUE_HIDDEN_SIZE + i;
            r0 = _mm256_adds_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 0)));
            r1 = _mm256_adds_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 16)));
            r2 = _mm256_adds_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32)));
            r3 = _mm256_adds_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 48)));
        }
        // Write the 64 updated neurons back to the aligned destination accumulator.
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), r0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), r1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), r3);
    }
#else
    // Portable scalar fallback: copy bias, then accumulate each active feature row
    // in int32_t and saturate to [INT16_MIN, INT16_MAX] to match AVX2 `adds_epi16`.
    std::memcpy(dst, w.feature_bias.data(), NNUE_HIDDEN_SIZE * sizeof(int16_t));
    for (int k = 0; k < count; ++k) {
        const int16_t* row = w.feature_weights.data() + size_t(indices[k]) * NNUE_HIDDEN_SIZE;
        for (int i = 0; i < NNUE_HIDDEN_SIZE; ++i) {
            int32_t v = int32_t(dst[i]) + row[i];
            dst[i] = int16_t(std::clamp<int32_t>(v, INT16_MIN, INT16_MAX));
        }
    }
#endif
}

// Incrementally derives one perspective's accumulator `dst` from parent `src`
// by adding `Adds` new feature rows and subtracting `Subs` vacated feature rows.
// Templating on <Adds, Subs> (<1,1>, <1,2>, <2,2>) makes loop bounds compile-time
// constants so the compiler fully unrolls them with zero branching inside the loop.
template <int Adds, int Subs>
void update_side(int16_t* __restrict dst, const int16_t* __restrict src,
                 const int16_t* const* add_rows, const int16_t* const* sub_rows) {
#if defined(__AVX2__)
    // Process 64 neurons per iteration (4 x 256-bit registers = 2 cache lines).
    for (int i = 0; i < NNUE_HIDDEN_SIZE; i += 64) {
        __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        // Add newly placed piece features first (saturating int16 add).
        for (int a = 0; a < Adds; ++a) {
            const int16_t* row = add_rows[a] + i;
            r0 = _mm256_adds_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 0)));
            r1 = _mm256_adds_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 16)));
            r2 = _mm256_adds_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32)));
            r3 = _mm256_adds_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 48)));
        }
        // Subtract vacated/captured piece features (saturating int16 subtract).
        // (For normal well-scaled nets values stay well inside [-32768, 32767], so
        // add-before-sub behaves like exact integer arithmetic without clipping.)
        for (int s = 0; s < Subs; ++s) {
            const int16_t* row = sub_rows[s] + i;
            r0 = _mm256_subs_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 0)));
            r1 = _mm256_subs_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 16)));
            r2 = _mm256_subs_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32)));
            r3 = _mm256_subs_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 48)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), r0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), r1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), r3);
    }
#else
    // Portable scalar fallback matching saturating 16-bit updates.
    for (int i = 0; i < NNUE_HIDDEN_SIZE; ++i) {
        int32_t v = src[i];
        for (int a = 0; a < Adds; ++a) v += add_rows[a][i];
        for (int s = 0; s < Subs; ++s) v -= sub_rows[s][i];
        dst[i] = int16_t(std::clamp<int32_t>(v, INT16_MIN, INT16_MAX));
    }
#endif
}

// Computes the SCReLU dot product for one 1024-neuron perspective:
//   sum_{i=0..1023} clamp(acc[i], 0, NNUE_QA)^2 * w[i]
//
// Overflow-free AVX2 trick when `safe_i16` is true (all |w[i]| <= 127):
//   Computing `v*v` directly in signed int16 overflows because 255^2 = 65,025 > 32,767.
//   Instead, reassociate `v * v * w` as `(v * w) * v`:
//     1. `p = _mm256_mullo_epi16(v, w)` computes the low 16 bits of `v * w`.
//        Because 0 <= v <= 255 and |w| <= 127, |v * w| <= 32,385 <= 32,767, so
//        the product is EXACT in signed int16 with zero overflow.
//     2. `_mm256_madd_epi16(p, v)` multiplies each signed int16 `p[j]` by `v[j]`
//        into an EXACT signed int32 (`|p[j]*v[j]| <= 8,258,175`) and adds adjacent
//        pairs `(2k, 2k+1)` into 8 signed int32 lanes.
//     3. Across 16 loop iterations (1024 / 64 = 16), each lane of `sum0..sum3`
//        holds at most ~264M, and `total = sum0+sum1+sum2+sum3` holds at most
//        ~1.06B per lane — well inside INT32_MAX (~2.14B).
int64_t dot_screlu(const int16_t* __restrict acc, const int16_t* __restrict w, bool safe_i16) {
#if defined(__AVX2__)
    if (safe_i16) {
        // Broadcast clamp bounds [0, 255] across all 16 signed int16 lanes.
        const __m256i lo = _mm256_set1_epi16(0);
        const __m256i hi = _mm256_set1_epi16(NNUE_QA);
        // Four independent int32 accumulator vectors break loop-carried dependency chains.
        __m256i sum0 = _mm256_setzero_si256();
        __m256i sum1 = _mm256_setzero_si256();
        __m256i sum2 = _mm256_setzero_si256();
        __m256i sum3 = _mm256_setzero_si256();

        for (int i = 0; i < NNUE_HIDDEN_SIZE; i += 64) {
            // Step 1: Clamp 64 accumulator neurons to [0, NNUE_QA] -> v0..v3.
            __m256i v0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 0)), lo), hi);
            __m256i v1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16)), lo), hi);
            __m256i v2 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 32)), lo), hi);
            __m256i v3 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 48)), lo), hi);

            // Step 2: Multiply clamped activation by output weight in exact signed int16: p = v * w.
            __m256i p0 = _mm256_mullo_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 0)));
            __m256i p1 = _mm256_mullo_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16)));
            __m256i p2 = _mm256_mullo_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32)));
            __m256i p3 = _mm256_mullo_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48)));

            // Step 3: Multiply p by v again (`v^2 * w`) and horizontally sum adjacent pairs into int32 lanes.
            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(p0, v0));
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(p1, v1));
            sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(p2, v2));
            sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(p3, v3));
        }

        // Horizontal reduction of the four 8-lane int32 accumulators into one scalar:
        //   1. Combine sum0..sum3 into 8 lanes [a0..a7].
        __m256i total = _mm256_add_epi32(_mm256_add_epi32(sum0, sum1), _mm256_add_epi32(sum2, sum3));
        //   2. Fold upper 128-bit half onto lower 128-bit half -> [a0+a4, a1+a5, a2+a6, a3+a7].
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(total), _mm256_extracti128_si256(total, 1));
        //   3. Duplicate upper 64 bits [b2, b3] into lower 64 bits and add -> [b0+b2, b1+b3, ...].
        s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
        //   4. Swap adjacent 32-bit lanes via mask 0xB1 = (2,3,0,1) -> [c1, c0, ...] and add -> [c0+c1, ...].
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        //   5. Extract lane 0 (full sum) and widen to int64_t for bias/scaling math.
        return int64_t(_mm_cvtsi128_si32(s));
    }
#endif
    // Exact int64_t scalar fallback: used when AVX2 is disabled or when any output
    // weight has |w| > 127 (where `v * w` could wrap inside `_mm256_mullo_epi16`).
    int64_t sum = 0;
    for (int i = 0; i < NNUE_HIDDEN_SIZE; ++i) {
        sum += int64_t(screlu_scalar(acc[i])) * w[i];
    }
    return sum;
}

} // namespace

// Loads a raw little-endian int16_t network file into bank slot 0, 1, or 2.
bool NnueBank::load_slot(int slot, const std::string& path) {
    if (slot < 0 || slot >= 3) return false;
    // Open positioned at end (`ate`) to validate exact file length before reading.
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto size = size_t(f.tellg());
    if (size != EXPECTED_NNUE_BYTES) return false;
    f.seekg(0, std::ios::beg);

    // Read arrays sequentially matching the flat binary layout:
    //   feature_weights -> feature_bias -> output_weights -> output_bias
    NnueWeights& net = nets_[slot];
    f.read(reinterpret_cast<char*>(net.feature_weights.data()), net.feature_weights.size() * sizeof(int16_t));
    f.read(reinterpret_cast<char*>(net.feature_bias.data()), net.feature_bias.size() * sizeof(int16_t));
    f.read(reinterpret_cast<char*>(net.output_weights.data()), net.output_weights.size() * sizeof(int16_t));
    f.read(reinterpret_cast<char*>(&net.output_bias), sizeof(int16_t));
    if (!f) return false;

    // Verify whether the fast AVX2 `mullo_epi16` path is overflow-free for this net:
    // requires every output weight in [-127, 127] so |255 * w| <= 32,385 <= INT16_MAX.
    net.safe_i16_out = true;
    for (int16_t v : net.output_weights) {
        if (v > 127 || v < -127) {
            net.safe_i16_out = false;
            break;
        }
    }
    net.loaded = true;
    return true;
}

// Convenience loader populating all three bank slots from a single network file.
bool NnueBank::load_all_from(const std::string& path) {
    if (!load_slot(0, path)) return false;
    nets_[1] = nets_[0];
    nets_[2] = nets_[0];
    return true;
}

// Chooses which specialized network evaluates the current board position:
//   - Slot 2 (Sacrifice/Sharp): when `tal_mode` is enabled, slot 2 is loaded,
//     at least one queen remains, and either material is imbalanced by >= 85 cp
//     (e.g., gambits/sacrifices) OR combined non-pawn material is >= 3600 cp.
//   - Slot 1 (Endgame): when combined non-pawn material <= 2400 cp and slot 1 is loaded.
//   - Slot 0 (Middlegame): default fallback.
int NnueBank::select_slot(const Board& board, bool tal_mode) const {
    // 0 = Middlegame, 1 = Endgame, 2 = Sacrifice/Sharp
    int w_mat = board.non_pawn_material(WHITE) + popcount(board.pieces(WHITE, PAWN)) * 100;
    int b_mat = board.non_pawn_material(BLACK) + popcount(board.pieces(BLACK, PAWN)) * 100;
    int total_npm = board.non_pawn_material(WHITE) + board.non_pawn_material(BLACK);

    if (tal_mode && nets_[2].loaded) {
        bool imbalance = std::abs(w_mat - b_mat) >= 85;
        bool queens_on = board.pieces(WHITE, QUEEN) || board.pieces(BLACK, QUEEN);
        if (queens_on && (imbalance || total_npm >= 3600)) {
            return 2; // Sharp/Sacrifice net
        }
    }
    if (total_npm <= 2400 && nets_[1].loaded) return 1; // Endgame net
    return 0; // Middlegame net
}

// Rebuilds both White and Black accumulators from scratch by gathering the active
// feature indices of every occupied square on the board (max 32 pieces, buffer 64).
void NnueEvaluator::refresh_acc(Accumulator& acc, const Board& board, const NnueWeights& w) const {
    uint16_t w_idx[64]{};
    uint16_t b_idx[64]{};
    int cnt = 0;

    Bitboard occ = board.occupied();
    while (occ) {
        Square s = pop_lsb(occ);
        Piece p = board.piece_on(s);
        auto [wi, bi] = nnue_feature_indices(p, s);
        w_idx[cnt] = wi;
        b_idx[cnt] = bi;
        ++cnt;
    }

    refresh_side(acc.white.data(), w, w_idx, cnt);
    refresh_side(acc.black.data(), w, b_idx, cnt);
    acc.computed = true;
}

// Applies `dst.pending`'s compact delta onto `src` to produce `dst` in both perspectives.
void NnueEvaluator::apply_update(Accumulator& dst, const Accumulator& src, const NnueWeights& w) const {
    const NnueUpdate& u = dst.pending;
    const int16_t* wa[2]{};
    const int16_t* ba[2]{};
    const int16_t* ws[2]{};
    const int16_t* bs[2]{};

    // Resolve each feature index [0..767] to its 1024-element row inside `feature_weights`.
    for (int a = 0; a < u.adds; ++a) {
        wa[a] = w.feature_weights.data() + size_t(u.w_add[a]) * NNUE_HIDDEN_SIZE;
        ba[a] = w.feature_weights.data() + size_t(u.b_add[a]) * NNUE_HIDDEN_SIZE;
    }
    for (int s = 0; s < u.subs; ++s) {
        ws[s] = w.feature_weights.data() + size_t(u.w_sub[s]) * NNUE_HIDDEN_SIZE;
        bs[s] = w.feature_weights.data() + size_t(u.b_sub[s]) * NNUE_HIDDEN_SIZE;
    }

    // Dispatch to the exact compile-time specialized kernel for each chess move shape.
    if (u.adds == 1 && u.subs == 1) {
        // Quiet move or non-capture promotion (move old piece off `from`, new piece onto `to`).
        update_side<1, 1>(dst.white.data(), src.white.data(), wa, ws);
        update_side<1, 1>(dst.black.data(), src.black.data(), ba, bs);
    } else if (u.adds == 1 && u.subs == 2) {
        // Normal capture, capture-promotion, or en-passant capture.
        update_side<1, 2>(dst.white.data(), src.white.data(), wa, ws);
        update_side<1, 2>(dst.black.data(), src.black.data(), ba, bs);
    } else if (u.adds == 2 && u.subs == 2) {
        // Castling (simultaneously relocates king and rook).
        update_side<2, 2>(dst.white.data(), src.white.data(), wa, ws);
        update_side<2, 2>(dst.black.data(), src.black.data(), ba, bs);
    } else {
        // Fallback for 0/0 (null move): piece placement is unchanged; only STM flips at eval time.
        dst.white = src.white;
        dst.black = src.black;
    }
    dst.computed = true;
}

// Initializes the stack at root ply 0 and immediately refreshes stack_[0].
void NnueEvaluator::reset(const Board& board, const NnueBank& bank, int net_id) {
    sp_ = 0;
    stack_[0].net_id = uint8_t(net_id);
    refresh_acc(stack_[0], board, bank.get(net_id));
}

// Pushes a dirty 0-add / 0-sub delta for a null move, preserving the parent's net_id.
// No SIMD work is done here; if evaluated, `apply_update` copies the parent accumulator.
void NnueEvaluator::push_null() {
    ++sp_;
    stack_[sp_].pending.adds = 0;
    stack_[sp_].pending.subs = 0;
    stack_[sp_].pending.net_id = stack_[sp_ - 1].net_id;
    stack_[sp_].net_id = stack_[sp_ - 1].net_id;
    stack_[sp_].computed = false;
}

// Records the sparse feature delta for move `m` on a new dirty stack entry without
// executing any accumulator math yet (lazy evaluation).
// MUST be called BEFORE `board.make_move(m)` so `piece_on(from)` / `piece_on(to)`
// still hold the pre-move pieces.
void NnueEvaluator::push_move(const Board& board, Move m, int net_id) {
    ++sp_;
    Accumulator& target = stack_[sp_];
    NnueUpdate& u = target.pending;
    target.computed = false;
    target.net_id = uint8_t(net_id);
    u.net_id = uint8_t(net_id);

    Color us = board.side_to_move();
    Color them = ~us;
    Square from = move_from(m);
    Square to = move_to(m);
    Piece moved = board.piece_on(from);

    if (is_castle(m)) {
        // Castling moves 2 friendly pieces (king + rook): 2 subs and 2 adds.
        Square r_from, r_to;
        if (move_flags(m) == MF_KING_CASTLE) {
            r_from = (us == WHITE) ? SQ_H1 : SQ_H8;
            r_to   = (us == WHITE) ? SQ_F1 : SQ_F8;
        } else {
            r_from = (us == WHITE) ? SQ_A1 : SQ_A8;
            r_to   = (us == WHITE) ? SQ_D1 : SQ_D8;
        }
        Piece rook = make_piece(us, ROOK);
        auto [wf1, bf1] = nnue_feature_indices(moved, from);
        auto [wt1, bt1] = nnue_feature_indices(moved, to);
        auto [wf2, bf2] = nnue_feature_indices(rook, r_from);
        auto [wt2, bt2] = nnue_feature_indices(rook, r_to);
        u.adds = 2; u.subs = 2;
        u.w_add[0] = wt1; u.w_add[1] = wt2;
        u.b_add[0] = bt1; u.b_add[1] = bt2;
        u.w_sub[0] = wf1; u.w_sub[1] = wf2;
        u.b_sub[0] = bf1; u.b_sub[1] = bf2;
        return;
    }

    // Promotions replace the pawn leaving `from` with the promoted piece landing on `to`.
    Piece to_piece = is_promotion(m) ? make_piece(us, promo_type(m)) : moved;
    auto [wf, bf] = nnue_feature_indices(moved, from);
    auto [wt, bt] = nnue_feature_indices(to_piece, to);

    if (is_ep(m)) {
        // En passant: captured enemy pawn sits one rank behind `to` (`to - push`),
        // not on `to` itself (+8 for White moving up-board, -8 for Black moving down).
        int push = (us == WHITE) ? 8 : -8;
        Square cap_sq = Square(to - push);
        Piece cap_p = make_piece(them, PAWN);
        auto [wc, bc] = nnue_feature_indices(cap_p, cap_sq);
        u.adds = 1; u.subs = 2;
        u.w_add[0] = wt; u.b_add[0] = bt;
        u.w_sub[0] = wf; u.w_sub[1] = wc;
        u.b_sub[0] = bf; u.b_sub[1] = bc;
    } else if (board.piece_on(to) != NO_PIECE) {
        // Standard capture (or capture-promotion): remove both moving piece at `from`
        // and captured piece at `to`, add arriving/promoted piece at `to`.
        Piece cap_p = board.piece_on(to);
        auto [wc, bc] = nnue_feature_indices(cap_p, to);
        u.adds = 1; u.subs = 2;
        u.w_add[0] = wt; u.b_add[0] = bt;
        u.w_sub[0] = wf; u.w_sub[1] = wc;
        u.b_sub[0] = bf; u.b_sub[1] = bc;
    } else {
        // Quiet move or non-capture promotion: 1 sub + 1 add.
        u.adds = 1; u.subs = 1;
        u.w_add[0] = wt; u.b_add[0] = bt;
        u.w_sub[0] = wf; u.b_sub[0] = bf;
    }
}

// Rewinds the stack pointer in O(1); parent accumulators remain valid for sibling lines.
void NnueEvaluator::pop() {
    if (sp_ > 0) --sp_;
}

// Resolves a dirty accumulator at stack slot `idx` by walking backward to the
// nearest already-computed ancestor computed for the SAME `net_id`, then replaying
// each intermediate pending delta forward (caching those intermediates so sibling
// subtrees reuse them). Falls back to a full refresh if a net switch broke the chain
// or no matching computed ancestor exists.
void NnueEvaluator::materialize(int idx, const Board& board, const NnueBank& bank) {
    Accumulator& cur = stack_[idx];
    if (cur.computed && cur.net_id == cur.pending.net_id) return;

    int base = idx;
    while (base > 0 && !(stack_[base].computed && stack_[base].net_id == cur.net_id)) {
        if (stack_[base].pending.net_id != cur.net_id) break;
        --base;
    }

    if (stack_[base].computed && stack_[base].net_id == cur.net_id) {
        for (int k = base + 1; k <= idx; ++k) {
            if (stack_[k].pending.net_id != cur.net_id) {
                refresh_acc(stack_[idx], board, bank.get(cur.net_id));
                return;
            }
            apply_update(stack_[k], stack_[k - 1], bank.get(cur.net_id));
            stack_[k].net_id = cur.net_id;
        }
    } else {
        refresh_acc(stack_[idx], board, bank.get(cur.net_id));
    }
}

// Ensures the top-of-stack accumulator is fresh for `net_id`, runs the dual-perspective
// SCReLU output dot product, applies quantized bias, and rescales to centipawns.
Score NnueEvaluator::evaluate(const Board& board, const NnueBank& bank, int net_id) {
    Accumulator& acc = stack_[sp_];
    if (!acc.computed || acc.net_id != uint8_t(net_id)) {
        acc.net_id = uint8_t(net_id);
        // Replay incrementally if the pending delta matches `net_id`; otherwise refresh
        // directly from the board (e.g., at root or immediately after a bank slot switch).
        if (sp_ > 0 && acc.pending.net_id == uint8_t(net_id)) {
            materialize(sp_, board, bank);
        } else {
            refresh_acc(acc, board, bank.get(net_id));
        }
    }

    const NnueWeights& w = bank.get(net_id);
    const bool white_stm = (board.side_to_move() == WHITE);
    // First 1024 output weights always pair with the side to move (STM);
    // second 1024 output weights always pair with the opponent (NSTM).
    const int16_t* w_stm  = w.output_weights.data();
    const int16_t* w_nstm = w.output_weights.data() + NNUE_HIDDEN_SIZE;
    const int16_t* acc_stm  = white_stm ? acc.white.data() : acc.black.data();
    const int16_t* acc_nstm = white_stm ? acc.black.data() : acc.white.data();

    // Scale tracking (using int64_t to prevent overflow during multiplication):
    //   `raw`    ~= sum(QA^2 * h_i^2 * QB * W_i) = QA * QAB * sum(h_i^2 * W_i)
    //   `bias`   ~= QAB * b_out  -->  bias * QA  = QA * QAB * b_out
    //   `biased` ~= QA * QAB * (sum(h_i^2 * W_i) + b_out)
    //   score    = (biased * SCALE) / (QA * QAB)  ~= (real_output) * 400 cp
    int64_t raw = dot_screlu(acc_stm, w_stm, w.safe_i16_out) +
                  dot_screlu(acc_nstm, w_nstm, w.safe_i16_out);
    int64_t biased = raw + int64_t(w.output_bias) * NNUE_QA;
    return Score((biased * NNUE_SCALE) / (int64_t(NNUE_QA) * int64_t(NNUE_QAB)));
}

// Stateless evaluation helper: allocates a temporary heap Accumulator (keeping the
// ~4 KiB aligned struct off the call stack), refreshes from scratch, and runs the
// identical SCReLU output projection and dequantization formula without touching `stack_`.
Score NnueEvaluator::evaluate_refresh_only(const Board& board, const NnueWeights& w) const {
    auto tmp = std::make_unique<Accumulator>();
    refresh_acc(*tmp, board, w);
    const bool white_stm = (board.side_to_move() == WHITE);
    const int16_t* w_stm  = w.output_weights.data();
    const int16_t* w_nstm = w.output_weights.data() + NNUE_HIDDEN_SIZE;
    const int16_t* acc_stm  = white_stm ? tmp->white.data() : tmp->black.data();
    const int16_t* acc_nstm = white_stm ? tmp->black.data() : tmp->white.data();

    int64_t raw = dot_screlu(acc_stm, w_stm, w.safe_i16_out) +
                  dot_screlu(acc_nstm, w_nstm, w.safe_i16_out);
    int64_t biased = raw + int64_t(w.output_bias) * NNUE_QA;
    return Score((biased * NNUE_SCALE) / (int64_t(NNUE_QA) * int64_t(NNUE_QAB)));
}

} // namespace openmor
