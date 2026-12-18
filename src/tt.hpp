#pragma once

#include "types.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <memory>
#include <type_traits>

namespace openmor {

enum Bound : uint8_t {
    BOUND_NONE  = 0,
    BOUND_UPPER = 1,
    BOUND_LOWER = 2,
    BOUND_EXACT = 3
};

// Lockless 8-byte payload + 8-byte key_xor allows tear-free concurrent reads/writes
// across Lazy SMP worker threads without mutex overhead.
struct TTData {
    int16_t score = 0;
    int16_t static_eval = 0;
    Move move = MOVE_NONE;
    uint8_t depth = 0;
    uint8_t gen_bound = 0;

    Bound bound() const { return Bound(gen_bound & 3); }
    uint8_t gen() const { return gen_bound >> 2; }
};

static_assert(sizeof(TTData) == 8, "TTData must be 8 bytes");
static_assert(std::is_trivially_copyable_v<TTData>, "TTData must be trivially copyable");

struct TTEntry {
    std::atomic<uint64_t> key_xor{0};
    std::atomic<uint64_t> raw_data{0};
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
        entries_ = std::make_unique<TTEntry[]>(count);
        count_ = count;
        mask_ = count - 1;
        generation_.store(0, std::memory_order_relaxed);
    }

    void clear() {
        for (size_t i = 0; i < count_; ++i) {
            entries_[i].key_xor.store(0, std::memory_order_relaxed);
            entries_[i].raw_data.store(0, std::memory_order_relaxed);
        }
        generation_.store(0, std::memory_order_relaxed);
    }

    void new_search() {
        uint8_t g = generation_.load(std::memory_order_relaxed);
        generation_.store(uint8_t((g + 1) & 63), std::memory_order_relaxed);
    }

    void prefetch(Key key) const {
        __builtin_prefetch(&entries_[key & mask_]);
    }

    // Hyatt lockless XOR probe: a torn concurrent write leaves (k ^ d) != key,
    // causing an immediate safe miss instead of corrupting move/score fields.
    bool probe(Key key, TTData& out) const {
        const TTEntry& slot = entries_[key & mask_];
        uint64_t d = slot.raw_data.load(std::memory_order_relaxed);
        uint64_t k = slot.key_xor.load(std::memory_order_relaxed);
        if ((k ^ d) != key) return false;
        out = std::bit_cast<TTData>(d);
        return out.bound() != BOUND_NONE;
    }

    void store(Key key, Move move, Score score, Score static_eval, int depth, Bound b, int ply) {
        TTEntry& slot = entries_[key & mask_];
        uint64_t old_d = slot.raw_data.load(std::memory_order_relaxed);
        uint64_t old_k = slot.key_xor.load(std::memory_order_relaxed);
        bool same_key = ((old_k ^ old_d) == key);

        TTData existing{};
        if (same_key) existing = std::bit_cast<TTData>(old_d);

        uint8_t gen = generation_.load(std::memory_order_relaxed);
        uint8_t d = uint8_t(std::clamp(depth, 0, 255));
        bool replace = !same_key ||
                       (existing.bound() == BOUND_NONE) ||
                       (b == BOUND_EXACT && existing.bound() != BOUND_EXACT) ||
                       (existing.gen() != gen) ||
                       (d + 2 >= existing.depth);
        if (!replace) return;

        TTData nd{};
        nd.move = (move != MOVE_NONE || !same_key) ? move : existing.move;
        nd.score = int16_t(score_to_tt(score, ply));
        nd.static_eval = int16_t(std::clamp<int>(static_eval, -30000, 30000));
        nd.depth = d;
        nd.gen_bound = uint8_t((gen << 2) | b);

        uint64_t new_d = std::bit_cast<uint64_t>(nd);
        slot.raw_data.store(new_d, std::memory_order_relaxed);
        slot.key_xor.store(key ^ new_d, std::memory_order_relaxed);
    }

    int hashfull() const {
        int used = 0;
        uint8_t gen = generation_.load(std::memory_order_relaxed);
        size_t n = std::min<size_t>(1000, count_);
        for (size_t i = 0; i < n; ++i) {
            uint64_t d = entries_[i].raw_data.load(std::memory_order_relaxed);
            TTData tmp = std::bit_cast<TTData>(d);
            if (tmp.bound() != BOUND_NONE && tmp.gen() == gen) ++used;
        }
        return used;
    }

private:
    std::unique_ptr<TTEntry[]> entries_;
    size_t count_ = 0;
    size_t mask_ = 0;
    std::atomic<uint8_t> generation_{0};
};

} // namespace openmor
