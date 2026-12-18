#pragma once

#include "types.hpp"
#include <algorithm>
#include <vector>

namespace openmor {

enum Bound : uint8_t {
    BOUND_NONE  = 0,
    BOUND_UPPER = 1,
    BOUND_LOWER = 2,
    BOUND_EXACT = 3
};

struct TTEntry {
    Key key = 0;
    int16_t score = 0;
    int16_t static_eval = 0;
    Move move = MOVE_NONE;
    uint8_t depth = 0;
    uint8_t gen_bound = 0;

    Bound bound() const { return Bound(gen_bound & 3); }
    uint8_t gen() const { return gen_bound >> 2; }
};

static_assert(sizeof(TTEntry) == 16, "TTEntry must be 16 bytes");

inline Score score_to_tt(Score s, int ply) {
    if (s >= SCORE_MATE_IN)  return s + ply;
    if (s <= -SCORE_MATE_IN) return s - ply;
    return s;
}

inline Score score_from_tt(Score s, int ply) {
    if (s >= SCORE_MATE_IN)  return s - ply;
    if (s <= -SCORE_MATE_IN) return s + ply;
    return s;
}

class TranspositionTable {
public:
    TranspositionTable(size_t mb = 64) { resize(mb); }

    void resize(size_t mb) {
        size_t bytes = std::max<size_t>(1, mb) * 1024ULL * 1024ULL;
        size_t count = 1;
        size_t target = bytes / sizeof(TTEntry);
        while ((count << 1) <= target) count <<= 1;
        entries_.assign(count, TTEntry{});
        mask_ = count - 1;
        generation_ = 0;
    }

    void clear() {
        std::fill(entries_.begin(), entries_.end(), TTEntry{});
        generation_ = 0;
    }

    void new_search() {
        generation_ = uint8_t((generation_ + 1) & 63);
    }

    void prefetch(Key key) const {
        __builtin_prefetch(&entries_[key & mask_]);
    }

    TTEntry* probe(Key key, bool& hit) {
        TTEntry* e = &entries_[key & mask_];
        hit = (e->key == key && e->bound() != BOUND_NONE);
        return e;
    }

    void store(Key key, Move move, Score score, Score static_eval, int depth, Bound b, int ply) {
        TTEntry* e = &entries_[key & mask_];
        uint8_t d = uint8_t(std::clamp(depth, 0, 255));
        bool replace = (e->key != key) ||
                       (b == BOUND_EXACT && e->bound() != BOUND_EXACT) ||
                       (e->gen() != generation_) ||
                       (d + 2 >= e->depth);
        if (!replace) return;

        if (move != MOVE_NONE || e->key != key) e->move = move;
        e->key = key;
        e->score = int16_t(score_to_tt(score, ply));
        e->static_eval = int16_t(std::clamp<int>(static_eval, -30000, 30000));
        e->depth = d;
        e->gen_bound = uint8_t((generation_ << 2) | b);
    }

    int hashfull() const {
        int used = 0;
        size_t n = std::min<size_t>(1000, entries_.size());
        for (size_t i = 0; i < n; ++i) {
            if (entries_[i].bound() != BOUND_NONE && entries_[i].gen() == generation_)
                ++used;
        }
        return used;
    }

private:
    std::vector<TTEntry> entries_;
    size_t mask_ = 0;
    uint8_t generation_ = 0;
};

} // namespace openmor
