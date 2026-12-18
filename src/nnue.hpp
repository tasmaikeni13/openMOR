#pragma once

#include "board.hpp"
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace openmor {

inline constexpr int NNUE_INPUT_SIZE  = 768;
inline constexpr int NNUE_HIDDEN_SIZE = 1024;
inline constexpr int NNUE_QA          = 255;
inline constexpr int NNUE_QB          = 64;
inline constexpr int NNUE_QAB         = NNUE_QA * NNUE_QB;
inline constexpr int NNUE_SCALE       = 400;

struct alignas(64) NnueWeights {
    std::array<int16_t, NNUE_INPUT_SIZE * NNUE_HIDDEN_SIZE> feature_weights{};
    std::array<int16_t, NNUE_HIDDEN_SIZE> feature_bias{};
    std::array<int16_t, NNUE_HIDDEN_SIZE * 2> output_weights{};
    int16_t output_bias = 0;
    bool loaded = false;
    bool safe_i16_out = true; // true iff all |output_weights| <= 127 (safe for mullo_epi16 * 255)
};

class NnueBank {
public:
    bool load_slot(int slot, const std::string& path);
    bool load_all_from(const std::string& path);
    bool ready() const { return nets_[0].loaded; }
    const NnueWeights& get(int slot) const { return nets_[slot]; }
    int select_slot(const Board& board, bool tal_mode) const;

private:
    std::array<NnueWeights, 3> nets_{}; // 0 = Middlegame, 1 = Endgame, 2 = Sacrifice/Sharp
};

inline std::pair<uint16_t, uint16_t> nnue_feature_indices(Piece p, Square sq) {
    Color c = piece_color(p);
    PieceType pt = piece_type(p);
    uint16_t w_idx = uint16_t(int(c) * 384 + int(pt) * 64 + int(sq));
    uint16_t b_idx = uint16_t(int(~c) * 384 + int(pt) * 64 + int(sq ^ 56));
    return {w_idx, b_idx};
}

struct NnueUpdate {
    uint16_t w_add[2]{};
    uint16_t b_add[2]{};
    uint16_t w_sub[2]{};
    uint16_t b_sub[2]{};
    uint8_t adds = 0;
    uint8_t subs = 0;
    uint8_t net_id = 0;
};

struct alignas(64) Accumulator {
    std::array<int16_t, NNUE_HIDDEN_SIZE> white{};
    std::array<int16_t, NNUE_HIDDEN_SIZE> black{};
    NnueUpdate pending{};
    uint8_t net_id = 0;
    bool computed = false;
};

class NnueEvaluator {
public:
    NnueEvaluator() : stack_(MAX_PLY + 8) {}

    void reset(const Board& board, const NnueBank& bank, int net_id);
    // Call BEFORE board.make_move(m)
    void push_move(const Board& board, Move m, int net_id);
    void push_null();
    void pop();
    int current_net_id() const { return stack_[sp_].net_id; }

    Score evaluate(const Board& board, const NnueBank& bank, int net_id);
    Score evaluate_refresh_only(const Board& board, const NnueWeights& w) const;

private:
    std::vector<Accumulator> stack_;
    int sp_ = 0;

    void refresh_acc(Accumulator& acc, const Board& board, const NnueWeights& w) const;
    void apply_update(Accumulator& dst, const Accumulator& src, const NnueWeights& w) const;
    void materialize(int idx, const Board& board, const NnueBank& bank);
};

} // namespace openmor
