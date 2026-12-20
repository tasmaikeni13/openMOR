#pragma once

// =============================================================================
// tt.hpp — Lockless Transposition Table (direct-mapped, Hyatt XOR hashing)
//
// Caches search results indexed by 64-bit Zobrist Key so identical positions
// reached via different move orders (transpositions) can be cut off, reused for
// move ordering, and shared across Lazy SMP threads without mutexes.
//
// Each 16-byte TTEntry holds two 64-bit atomics: (key ^ raw_data) and raw_data.
// If two threads race on a slot, the reader's (key_xor ^ raw_data) != key check
// catches the torn pair and returns a safe miss instead of corrupt fields.
// =============================================================================

#include "types.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <memory>
#include <type_traits>

namespace openmor {

// Type of alpha-beta bound stored in a TT entry (occupies bits 0..1 of gen_bound).
enum Bound : uint8_t {
    BOUND_NONE  = 0,  // Empty / invalid slot.
    BOUND_UPPER = 1,  // Fail-low (all-node): true score <= stored score.
    BOUND_LOWER = 2,  // Fail-high (cut-node): true score >= stored score.
    BOUND_EXACT = 3   // PV-node: true score == stored score.
};

// Packed 8-byte payload matching one uint64_t atomic word (bit-cast via std::bit_cast).
// Field sizes sum to 2 + 2 + 2 + 1 + 1 = 8 bytes with zero padding.
struct TTData {
    int16_t score = 0;        // Ply-adjusted search score (see score_to_tt / score_from_tt).
    int16_t static_eval = 0;  // Clamped static evaluation to avoid re-evaluating on TT hits.
    Move move = MOVE_NONE;    // Best or refutation move for move ordering (may be MOVE_NONE).
    uint8_t depth = 0;        // Remaining search depth at which this score was computed (0..255).
    uint8_t gen_bound = 0;    // Bits 0..1: Bound (0..3); bits 2..7: 6-bit search generation (0..63).

    Bound bound() const { return Bound(gen_bound & 3); }
    uint8_t gen() const { return gen_bound >> 2; }
};

// Guarantee exact 64-bit packing and safe std::bit_cast conversion to/from uint64_t.
static_assert(sizeof(TTData) == 8, "TTData must be 8 bytes");
static_assert(std::is_trivially_copyable_v<TTData>, "TTData must be trivially copyable");

// One 16-byte direct-mapped TT slot (4 entries fit per 64-byte CPU cache line).
struct TTEntry {
    std::atomic<uint64_t> key_xor{0};   // Stores (full_zobrist_key ^ raw_data) for tear detection.
    std::atomic<uint64_t> raw_data{0};  // Stores bit-cast 8-byte TTData payload.
};

static_assert(sizeof(TTEntry) == 16, "TTEntry must be 16 bytes");

// Mate-score ply adjustment:
// Search scores are root-relative: mate in m from the root is +(SCORE_MATE - m),
// so a mate found at ply p is (m - p) plies away from the current node. Storing it
// position-relative lets the same entry be probed later at a different ply depth:
//   score_to_tt(+SCORE_MATE - 5, ply=3) = +SCORE_MATE - 2  (mate in 2 from this node)
//   score_from_tt(+SCORE_MATE - 2, ply=1) = +SCORE_MATE - 3 (mate in 3 from root)
// Non-mate scores (|s| < SCORE_MATE_IN) are untouched.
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

    // Allocate the largest power-of-two number of 16-byte entries fitting in mb MiB
    // (minimum 1 MiB). Power-of-two sizing turns slot indexing into a single bitwise AND
    // (key & mask_) instead of an integer modulo. Note: non-power-of-two sizes round down
    // (e.g., 100 MB allocates 64 MB / 4,194,304 entries).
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

    // Zero all entries (marking every bound BOUND_NONE) and reset generation.
    // Uses relaxed atomics because clear() is called when search threads are idle.
    void clear() {
        for (size_t i = 0; i < count_; ++i) {
            entries_[i].key_xor.store(0, std::memory_order_relaxed);
            entries_[i].raw_data.store(0, std::memory_order_relaxed);
        }
        generation_.store(0, std::memory_order_relaxed);
    }

    // Advance the 6-bit search generation (wraps modulo 64) at the start of a new search.
    // Lets store() prefer replacing stale entries from earlier searches without clearing the table.
    void new_search() {
        uint8_t g = generation_.load(std::memory_order_relaxed);
        generation_.store(uint8_t((g + 1) & 63), std::memory_order_relaxed);
    }

    // Issue a non-blocking cache prefetch hint for key's slot before probe() needs it,
    // overlapping DRAM latency with make_move / move-gen work.
    void prefetch(Key key) const {
        __builtin_prefetch(&entries_[key & mask_]);
    }

    // Hyatt lockless XOR probe: a torn concurrent write leaves (k ^ d) != key,
    // causing an immediate safe miss instead of corrupting move/score fields.
    // Relaxed atomics prevent C++ data-race UB without emitting memory fences.
    bool probe(Key key, TTData& out) const {
        const TTEntry& slot = entries_[key & mask_];
        uint64_t d = slot.raw_data.load(std::memory_order_relaxed);
        uint64_t k = slot.key_xor.load(std::memory_order_relaxed);
        if ((k ^ d) != key) return false;
        out = std::bit_cast<TTData>(d);
        // Guard against an empty zeroed slot falsely matching key == 0.
        return out.bound() != BOUND_NONE;
    }

    // Conditionally insert/update a position entry using depth- and age-aware replacement.
    void store(Key key, Move move, Score score, Score static_eval, int depth, Bound b, int ply) {
        TTEntry& slot = entries_[key & mask_];
        uint64_t old_d = slot.raw_data.load(std::memory_order_relaxed);
        uint64_t old_k = slot.key_xor.load(std::memory_order_relaxed);
        bool same_key = ((old_k ^ old_d) == key);

        TTData existing{};
        if (same_key) existing = std::bit_cast<TTData>(old_d);

        uint8_t gen = generation_.load(std::memory_order_relaxed);
        uint8_t d = uint8_t(std::clamp(depth, 0, 255));
        // Replacement policy — overwrite existing slot if any condition holds:
        //   1. Different position (or torn read): !same_key
        //   2. Slot is empty: existing.bound() == BOUND_NONE
        //   3. Exact PV score upgrades a non-exact bound for the same position
        //   4. Existing entry belongs to an older search generation
        //   5. New depth is within 2 plies of existing depth (keeps much deeper entries
        //      while allowing near-equal searches to refresh bounds, scores, and moves)
        bool replace = !same_key ||
                       (existing.bound() == BOUND_NONE) ||
                       (b == BOUND_EXACT && existing.bound() != BOUND_EXACT) ||
                       (existing.gen() != gen) ||
                       (d + 2 >= existing.depth);
        if (!replace) return;

        TTData nd{};
        // Preserve the existing best move when overwriting the same position with MOVE_NONE
        // (e.g., on a fail-low node that produced no cutoff/PV move).
        nd.move = (move != MOVE_NONE || !same_key) ? move : existing.move;
        nd.score = int16_t(score_to_tt(score, ply));
        // Clamp static eval away from mate/sentinel ranges so it fits cleanly in int16_t.
        nd.static_eval = int16_t(std::clamp<int>(static_eval, -30000, 30000));
        nd.depth = d;
        // Pack 6-bit generation (bits 2..7) and 2-bit bound (bits 0..1) into one byte.
        nd.gen_bound = uint8_t((gen << 2) | b);

        // Relaxed writes rely on the XOR check in probe() to reject any mismatched pair
        // if the reader interleaves between these two stores or reordering occurs.
        uint64_t new_d = std::bit_cast<uint64_t>(nd);
        slot.raw_data.store(new_d, std::memory_order_relaxed);
        slot.key_xor.store(key ^ new_d, std::memory_order_relaxed);
    }

    // Approximate UCI "info hashfull" occupancy in permille (0..1000).
    // Samples only the first min(1000, count_) slots (O(1) time), relying on uniform Zobrist
    // hashing to represent the full table, and counts entries from the current generation.
    // Deliberately skips the key_xor check since this is a non-critical display estimate.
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
    std::unique_ptr<TTEntry[]> entries_;  // Heap-allocated power-of-two array of 16-byte slots.
    size_t count_ = 0;                    // Number of allocated TTEntry slots (power of 2).
    size_t mask_ = 0;                     // count_ - 1, used for fast (key & mask_) indexing.
    std::atomic<uint8_t> generation_{0};  // Rolling 6-bit search age counter (0..63).
};

} // namespace openmor
