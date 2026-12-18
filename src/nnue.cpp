#include "nnue.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace openmor {

namespace {

constexpr size_t EXPECTED_NNUE_BYTES =
    (NNUE_INPUT_SIZE * NNUE_HIDDEN_SIZE + NNUE_HIDDEN_SIZE + NNUE_HIDDEN_SIZE * 2 + 1) * sizeof(int16_t);

inline int32_t screlu_scalar(int16_t x) {
    int32_t c = std::clamp<int32_t>(x, 0, NNUE_QA);
    return c * c;
}

void refresh_side(int16_t* __restrict dst, const NnueWeights& w, const uint16_t* indices, int count) {
#if defined(__AVX2__)
    const int16_t* bias = w.feature_bias.data();
    for (int i = 0; i < NNUE_HIDDEN_SIZE; i += 64) {
        __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 0));
        __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 16));
        __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 32));
        __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 48));
        for (int k = 0; k < count; ++k) {
            const int16_t* row = w.feature_weights.data() + size_t(indices[k]) * NNUE_HIDDEN_SIZE + i;
            r0 = _mm256_adds_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 0)));
            r1 = _mm256_adds_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 16)));
            r2 = _mm256_adds_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32)));
            r3 = _mm256_adds_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 48)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 0), r0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), r1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), r3);
    }
#else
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

template <int Adds, int Subs>
void update_side(int16_t* __restrict dst, const int16_t* __restrict src,
                 const int16_t* const* add_rows, const int16_t* const* sub_rows) {
#if defined(__AVX2__)
    for (int i = 0; i < NNUE_HIDDEN_SIZE; i += 64) {
        __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 48));
        for (int a = 0; a < Adds; ++a) {
            const int16_t* row = add_rows[a] + i;
            r0 = _mm256_adds_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 0)));
            r1 = _mm256_adds_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 16)));
            r2 = _mm256_adds_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 32)));
            r3 = _mm256_adds_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(row + 48)));
        }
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
    for (int i = 0; i < NNUE_HIDDEN_SIZE; ++i) {
        int32_t v = src[i];
        for (int a = 0; a < Adds; ++a) v += add_rows[a][i];
        for (int s = 0; s < Subs; ++s) v -= sub_rows[s][i];
        dst[i] = int16_t(std::clamp<int32_t>(v, INT16_MIN, INT16_MAX));
    }
#endif
}

int64_t dot_screlu(const int16_t* __restrict acc, const int16_t* __restrict w, bool safe_i16) {
#if defined(__AVX2__)
    if (safe_i16) {
        const __m256i lo = _mm256_set1_epi16(0);
        const __m256i hi = _mm256_set1_epi16(NNUE_QA);
        __m256i sum0 = _mm256_setzero_si256();
        __m256i sum1 = _mm256_setzero_si256();
        __m256i sum2 = _mm256_setzero_si256();
        __m256i sum3 = _mm256_setzero_si256();

        for (int i = 0; i < NNUE_HIDDEN_SIZE; i += 64) {
            __m256i v0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 0)), lo), hi);
            __m256i v1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16)), lo), hi);
            __m256i v2 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 32)), lo), hi);
            __m256i v3 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 48)), lo), hi);

            __m256i p0 = _mm256_mullo_epi16(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 0)));
            __m256i p1 = _mm256_mullo_epi16(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16)));
            __m256i p2 = _mm256_mullo_epi16(v2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 32)));
            __m256i p3 = _mm256_mullo_epi16(v3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 48)));

            sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(p0, v0));
            sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(p1, v1));
            sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(p2, v2));
            sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(p3, v3));
        }

        __m256i total = _mm256_add_epi32(_mm256_add_epi32(sum0, sum1), _mm256_add_epi32(sum2, sum3));
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(total), _mm256_extracti128_si256(total, 1));
        s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        return int64_t(_mm_cvtsi128_si32(s));
    }
#endif
    int64_t sum = 0;
    for (int i = 0; i < NNUE_HIDDEN_SIZE; ++i) {
        sum += int64_t(screlu_scalar(acc[i])) * w[i];
    }
    return sum;
}

} // namespace

bool NnueBank::load_slot(int slot, const std::string& path) {
    if (slot < 0 || slot >= 3) return false;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto size = size_t(f.tellg());
    if (size != EXPECTED_NNUE_BYTES) return false;
    f.seekg(0, std::ios::beg);

    NnueWeights& net = nets_[slot];
    f.read(reinterpret_cast<char*>(net.feature_weights.data()), net.feature_weights.size() * sizeof(int16_t));
    f.read(reinterpret_cast<char*>(net.feature_bias.data()), net.feature_bias.size() * sizeof(int16_t));
    f.read(reinterpret_cast<char*>(net.output_weights.data()), net.output_weights.size() * sizeof(int16_t));
    f.read(reinterpret_cast<char*>(&net.output_bias), sizeof(int16_t));
    if (!f) return false;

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

bool NnueBank::load_all_from(const std::string& path) {
    if (!load_slot(0, path)) return false;
    nets_[1] = nets_[0];
    nets_[2] = nets_[0];
    return true;
}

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

void NnueEvaluator::apply_update(Accumulator& dst, const Accumulator& src, const NnueWeights& w) const {
    const NnueUpdate& u = dst.pending;
    const int16_t* wa[2]{};
    const int16_t* ba[2]{};
    const int16_t* ws[2]{};
    const int16_t* bs[2]{};

    for (int a = 0; a < u.adds; ++a) {
        wa[a] = w.feature_weights.data() + size_t(u.w_add[a]) * NNUE_HIDDEN_SIZE;
        ba[a] = w.feature_weights.data() + size_t(u.b_add[a]) * NNUE_HIDDEN_SIZE;
    }
    for (int s = 0; s < u.subs; ++s) {
        ws[s] = w.feature_weights.data() + size_t(u.w_sub[s]) * NNUE_HIDDEN_SIZE;
        bs[s] = w.feature_weights.data() + size_t(u.b_sub[s]) * NNUE_HIDDEN_SIZE;
    }

    if (u.adds == 1 && u.subs == 1) {
        update_side<1, 1>(dst.white.data(), src.white.data(), wa, ws);
        update_side<1, 1>(dst.black.data(), src.black.data(), ba, bs);
    } else if (u.adds == 1 && u.subs == 2) {
        update_side<1, 2>(dst.white.data(), src.white.data(), wa, ws);
        update_side<1, 2>(dst.black.data(), src.black.data(), ba, bs);
    } else if (u.adds == 2 && u.subs == 2) {
        update_side<2, 2>(dst.white.data(), src.white.data(), wa, ws);
        update_side<2, 2>(dst.black.data(), src.black.data(), ba, bs);
    } else {
        // Fallback for 0/0 (null move)
        dst.white = src.white;
        dst.black = src.black;
    }
    dst.computed = true;
}

void NnueEvaluator::reset(const Board& board, const NnueBank& bank, int net_id) {
    sp_ = 0;
    stack_[0].net_id = uint8_t(net_id);
    refresh_acc(stack_[0], board, bank.get(net_id));
}

void NnueEvaluator::push_null() {
    ++sp_;
    stack_[sp_].pending.adds = 0;
    stack_[sp_].pending.subs = 0;
    stack_[sp_].pending.net_id = stack_[sp_ - 1].net_id;
    stack_[sp_].net_id = stack_[sp_ - 1].net_id;
    stack_[sp_].computed = false;
}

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

    Piece to_piece = is_promotion(m) ? make_piece(us, promo_type(m)) : moved;
    auto [wf, bf] = nnue_feature_indices(moved, from);
    auto [wt, bt] = nnue_feature_indices(to_piece, to);

    if (is_ep(m)) {
        int push = (us == WHITE) ? 8 : -8;
        Square cap_sq = Square(to - push);
        Piece cap_p = make_piece(them, PAWN);
        auto [wc, bc] = nnue_feature_indices(cap_p, cap_sq);
        u.adds = 1; u.subs = 2;
        u.w_add[0] = wt; u.b_add[0] = bt;
        u.w_sub[0] = wf; u.w_sub[1] = wc;
        u.b_sub[0] = bf; u.b_sub[1] = bc;
    } else if (board.piece_on(to) != NO_PIECE) {
        Piece cap_p = board.piece_on(to);
        auto [wc, bc] = nnue_feature_indices(cap_p, to);
        u.adds = 1; u.subs = 2;
        u.w_add[0] = wt; u.b_add[0] = bt;
        u.w_sub[0] = wf; u.w_sub[1] = wc;
        u.b_sub[0] = bf; u.b_sub[1] = bc;
    } else {
        u.adds = 1; u.subs = 1;
        u.w_add[0] = wt; u.b_add[0] = bt;
        u.w_sub[0] = wf; u.b_sub[0] = bf;
    }
}

void NnueEvaluator::pop() {
    if (sp_ > 0) --sp_;
}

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

Score NnueEvaluator::evaluate(const Board& board, const NnueBank& bank, int net_id) {
    Accumulator& acc = stack_[sp_];
    if (!acc.computed || acc.net_id != uint8_t(net_id)) {
        acc.net_id = uint8_t(net_id);
        // Check if parent matches net_id and is close, else refresh directly
        if (sp_ > 0 && acc.pending.net_id == uint8_t(net_id)) {
            materialize(sp_, board, bank);
        } else {
            refresh_acc(acc, board, bank.get(net_id));
        }
    }

    const NnueWeights& w = bank.get(net_id);
    const bool white_stm = (board.side_to_move() == WHITE);
    const int16_t* w_stm  = w.output_weights.data();
    const int16_t* w_nstm = w.output_weights.data() + NNUE_HIDDEN_SIZE;
    const int16_t* acc_stm  = white_stm ? acc.white.data() : acc.black.data();
    const int16_t* acc_nstm = white_stm ? acc.black.data() : acc.white.data();

    int64_t raw = dot_screlu(acc_stm, w_stm, w.safe_i16_out) +
                  dot_screlu(acc_nstm, w_nstm, w.safe_i16_out);
    int64_t biased = raw + int64_t(w.output_bias) * NNUE_QA;
    return Score((biased * NNUE_SCALE) / (int64_t(NNUE_QA) * int64_t(NNUE_QAB)));
}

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
