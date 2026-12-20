#pragma once

// ============================================================================
// Quantized SCReLU NNUE Interface (openMOR)
// ============================================================================
// Implements an efficiently updatable neural network (NNUE) with architecture:
//
//     (768 -> 1024) x 2  --SCReLU-->  1 scalar output
//
// Key concepts documented across nnue.hpp / nnue.cpp:
//   1. Input features ("768" piece-square encoding):
//      2 colors * 6 piece types * 64 squares = 768 sparse binary inputs.
//      Unlike king-bucketed HalfKP nets, no king square is baked into feature
//      indices, so even king moves update incrementally (1 sub + 1 add).
//   2. Dual perspectives (White's view & Black's view):
//      Both sides share the SAME (768 x 1024) weight matrix. Black's view
//      swaps piece colors and flips squares vertically (`sq ^ 56`) so both
//      accumulators see "my pieces advancing forward". At output time, the
//      side-to-move's accumulator feeds the first 1024 output weights and the
//      opponent's feeds the second 1024, directly producing a negamax score.
//   3. Quantization & SCReLU activation:
//      Hidden activations use Squared Clipped ReLU: clamp(x, 0, QA)^2 with
//      QA = 255, output weights scaled by QB = 64, output bias scaled by
//      QAB = QA * QB = 16320, and final output scaled to centipawns by
//      SCALE = 400. All inference runs in exact integer arithmetic.
//   4. Multi-slot bank (`NnueBank`):
//      Holds up to three specialized nets sharing the same topology:
//        slot 0 = Middlegame (default / primary readiness check)
//        slot 1 = Endgame
//        slot 2 = Sacrifice / Sharp tactical positions
//   5. Lazy incremental accumulator stack (`NnueEvaluator`):
//      `push_move()` / `push_null()` only record compact feature deltas.
//      SIMD accumulator math is deferred until `evaluate()` actually needs
//      the node, avoiding wasted work on pruned/cut-off interior nodes.
// ============================================================================

#include "board.hpp"
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace openmor {

// Network topology constants.
inline constexpr int NNUE_INPUT_SIZE  = 768;  // 2 colors * 6 piece types * 64 squares
inline constexpr int NNUE_HIDDEN_SIZE = 1024; // Neurons per perspective (2048 concatenated at output)

// Fixed-point quantization factors bridging float training and int inference:
//   real accumulator h_i  ~= acc[i] / QA              (h_i clamped to [0, 1])
//   real output weight    ~= output_weights[i] / QB
//   real output bias      ~= output_bias / (QA * QB)
//   centipawn score       ~= real_output * SCALE
inline constexpr int NNUE_QA          = 255;              // Fits clipped activation in [0, 255] (also safe for int16 trick below)
inline constexpr int NNUE_QB          = 64;               // Output-weight quantization scale (6-bit fractional precision)
inline constexpr int NNUE_QAB         = NNUE_QA * NNUE_QB;// Combined output-bias scale (16320)
inline constexpr int NNUE_SCALE       = 400;              // Maps raw network logit (+1.0) to 400 centipawns

// Packed quantized parameters for a single (768 -> 1024) x 2 -> 1 network.
// `alignas(64)` aligns arrays to 64-byte cache lines (also satisfies AVX2's
// 32-byte alignment requirement for `_mm256_load_si256` / `_mm256_store_si256`).
struct alignas(64) NnueWeights {
    // Row-major matrix of shape [768][1024]: row f holds the 1024 weights added
    // to the accumulator when feature f is present on the board.
    std::array<int16_t, NNUE_INPUT_SIZE * NNUE_HIDDEN_SIZE> feature_weights{};
    // Initial accumulator values added before summing active piece features.
    std::array<int16_t, NNUE_HIDDEN_SIZE> feature_bias{};
    // Concatenated output layer weights:
    //   [0 .. 1023]    -> side-to-move (STM) perspective neurons
    //   [1024 .. 2047] -> non-side-to-move (NSTM) perspective neurons
    std::array<int16_t, NNUE_HIDDEN_SIZE * 2> output_weights{};
    // Scalar output bias stored quantized by QAB = QA * QB.
    int16_t output_bias = 0;
    // Set to true after a file of the exact expected byte size loads cleanly.
    bool loaded = false;
    // True iff every |output_weights[i]| <= 127. Guarantees that intermediate
    // int16 product (v * w) with v in [0, 255] stays inside [-32385, 32385]
    // and cannot overflow signed int16 when using AVX2 `_mm256_mullo_epi16`.
    bool safe_i16_out = true;
};

// Bank of three phase/style-specialized networks sharing identical dimensions.
class NnueBank {
public:
    // Loads one raw binary int16 network file into slot 0, 1, or 2.
    bool load_slot(int slot, const std::string& path);
    // Loads `path` into slot 0 and duplicates it into slots 1 and 2 so a single
    // checkpoint file can serve all phases.
    bool load_all_from(const std::string& path);
    // Readiness depends on slot 0 (Middlegame / default fallback net).
    bool ready() const { return nets_[0].loaded; }
    // Direct read-only access to the requested slot's weights.
    const NnueWeights& get(int slot) const { return nets_[slot]; }
    // Selects the active net slot (0/1/2) based on material, queens, and tal_mode.
    int select_slot(const Board& board, bool tal_mode) const;

private:
    std::array<NnueWeights, 3> nets_{}; // 0 = Middlegame, 1 = Endgame, 2 = Sacrifice/Sharp
};

// Maps a (piece, square) pair to its sparse feature indices [0..767] in both
// perspectives simultaneously:
//   - White perspective (`w_idx`): color directly (White=0, Black=1), raw square [0..63].
//   - Black perspective (`b_idx`): flipped color (`~c`: Black=0, White=1) and
//     VERTICALLY flipped square (`sq ^ 56`, swapping rank r <-> 7-r while
//     keeping file a..h unchanged — no horizontal mirroring).
// Layout within each 384-feature color block: piece_type * 64 + square.
inline std::pair<uint16_t, uint16_t> nnue_feature_indices(Piece p, Square sq) {
    Color c = piece_color(p);
    PieceType pt = piece_type(p);
    uint16_t w_idx = uint16_t(int(c) * 384 + int(pt) * 64 + int(sq));
    uint16_t b_idx = uint16_t(int(~c) * 384 + int(pt) * 64 + int(sq ^ 56));
    return {w_idx, b_idx};
}

// Compact lazy delta describing the exact feature rows to add and subtract to
// derive a child accumulator from its parent without scanning the whole board.
// Every legal chess move touches at most 2 added and 2 removed features:
//   - null move:           0 adds, 0 subs
//   - quiet / promo move:  1 add,  1 sub
//   - capture / ep:        1 add,  2 subs
//   - castling:            2 adds, 2 subs
struct NnueUpdate {
    uint16_t w_add[2]{}; // White-perspective feature indices added by the move
    uint16_t b_add[2]{}; // Black-perspective feature indices added by the move
    uint16_t w_sub[2]{}; // White-perspective feature indices removed by the move
    uint16_t b_sub[2]{}; // Black-perspective feature indices removed by the move
    uint8_t adds = 0;    // Number of valid entries in w_add / b_add (0..2)
    uint8_t subs = 0;    // Number of valid entries in w_sub / b_sub (0..2)
    uint8_t net_id = 0;  // Bank slot this delta belongs to (guards incremental replay across slot switches)
};

// Dual-perspective hidden-layer pre-activation state for one search ply.
// 64-byte aligned so both `white` and `black` arrays match AVX2 / cache-line alignment.
struct alignas(64) Accumulator {
    std::array<int16_t, NNUE_HIDDEN_SIZE> white{}; // Feature sum from White's perspective
    std::array<int16_t, NNUE_HIDDEN_SIZE> black{}; // Feature sum from Black's perspective
    NnueUpdate pending{};                          // Deferred delta relative to stack_[idx - 1]
    uint8_t net_id = 0;                            // Bank slot currently stored (or requested) in this entry
    bool computed = false;                         // False while dirty (only `pending` is populated)
};

// Search-stack manager providing O(1) lazy push/pop, incremental AVX2 updates,
// full refresh fallback on slot changes, and SCReLU dot-product evaluation.
class NnueEvaluator {
public:
    // Pre-allocates the accumulator stack for MAX_PLY plus safety margin (+8).
    NnueEvaluator() : stack_(MAX_PLY + 8) {}

    // Resets stack pointer to 0 and immediately refreshes stack_[0] for `board`.
    void reset(const Board& board, const NnueBank& bank, int net_id);

    // Records a pending move delta on a new stack entry without computing it.
    // MUST be called BEFORE board.make_move(m) so piece_on(from) and piece_on(to)
    // still reflect the pre-move board state.
    void push_move(const Board& board, Move m, int net_id);

    // Pushes a 0-add / 0-sub no-op entry for null-move search (only STM flips).
    void push_null();

    // Pops the top accumulator entry in O(1), leaving parent entries intact.
    void pop();

    // Returns the net slot associated with the top-of-stack accumulator entry.
    int current_net_id() const { return stack_[sp_].net_id; }

    // Lazily materializes the top accumulator if dirty (or refreshes if net_id
    // changed) and runs the quantized SCReLU output layer from STM perspective.
    Score evaluate(const Board& board, const NnueBank& bank, int net_id);

    // Stateless evaluation that computes a fresh temporary accumulator without
    // touching the incremental stack (useful for standalone scoring/checks).
    Score evaluate_refresh_only(const Board& board, const NnueWeights& w) const;

private:
    std::vector<Accumulator> stack_; // Per-ply accumulator stack aligned with search recursion
    int sp_ = 0;                     // Current stack pointer (index of active ply)

    // Rebuilds both perspectives of `acc` from scratch over all occupied squares.
    void refresh_acc(Accumulator& acc, const Board& board, const NnueWeights& w) const;
    // Computes `dst` from `src` by applying `dst.pending`'s add/sub feature rows.
    void apply_update(Accumulator& dst, const Accumulator& src, const NnueWeights& w) const;
    // Walks back to the nearest valid computed ancestor matching `net_id` and
    // replays pending deltas forward to `idx`, or falls back to full refresh.
    void materialize(int idx, const Board& board, const NnueBank& bank);
};

} // namespace openmor
