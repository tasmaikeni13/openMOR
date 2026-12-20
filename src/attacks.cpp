// =============================================================================
// attacks.cpp — Startup initialization of attack, geometry, slider, and Zobrist tables
//
// Populates all extern lookup tables declared in attacks.hpp:
//   1. Leaper attacks (knight, king, pawn) and king-safety ring masks
//   2. File / forward-file / passed-pawn evaluation masks
//   3. Sliding piece tables for bishops and rooks (direct BMI2 PEXT fill or
//      deterministic trial-and-error search for plain magic multipliers)
//   4. Full-line (LINE_BB) and strictly-between (BETWEEN_BB) ray tables
//   5. Deterministic 64-bit Zobrist hashing keys via SplitMix64
// =============================================================================

#include "attacks.hpp"
#include <vector>

namespace openmor {

// Zero-initialized definitions for the global read-only tables declared in attacks.hpp.
std::array<Bitboard, 64> KNIGHT_ATTACKS{};
std::array<Bitboard, 64> KING_ATTACKS{};
std::array<std::array<Bitboard, 64>, 2> PAWN_ATTACKS{};
std::array<std::array<Bitboard, 64>, 2> KING_RING_BB{};
std::array<std::array<Bitboard, 64>, 2> PASSED_PAWN_MASK{};
std::array<std::array<Bitboard, 64>, 2> FORWARD_FILE_MASK{};
std::array<Bitboard, 8> ADJACENT_FILES_BB{};
std::array<std::array<Bitboard, 64>, 64> BETWEEN_BB{};
std::array<std::array<Bitboard, 64>, 64> LINE_BB{};

std::array<MagicEntry, 64> BISHOP_MAGICS{};
std::array<MagicEntry, 64> ROOK_MAGICS{};
std::array<Bitboard, 5248 + 102400> SLIDER_TABLE{};

std::array<std::array<Key, 64>, 12> ZOBRIST_PIECE{};
std::array<Key, 16> ZOBRIST_CASTLING{};
std::array<Key, 8> ZOBRIST_EP{};
Key ZOBRIST_SIDE = 0;

namespace {

// Deterministic 64-bit SplitMix64 PRNG for repeatable Zobrist keys and magic search.
// Advances state by the 64-bit golden-ratio Weyl increment, then runs two xorshift-multiply
// avalanche mixers and a final xorshift so every output bit has high statistical quality.
uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Reference ray-marching attack generator used only during initialization.
// Walks each of the 4 unit direction vectors (df[d], dr[d]), setting every visited square
// and stopping immediately after including the first occupied square (so captures are
// allowed, while squares behind the blocker remain unattacked).
Bitboard sliding_ray_attacks(Square s, Bitboard occ, const int df[4], const int dr[4]) {
    Bitboard att = 0;
    int f0 = file_of(s);
    int r0 = rank_of(s);
    for (int d = 0; d < 4; ++d) {
        int f = f0 + df[d];
        int r = r0 + dr[d];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            Square sq = make_square(f, r);
            att |= sq_bb(sq);
            if (occ & sq_bb(sq)) break; // Include the blocker itself, then stop this ray.
            f += df[d];
            r += dr[d];
        }
    }
    return att;
}

// Inner diagonal blocker mask for a bishop on square s, excluding outer board edges.
// Edge squares (file A/H or rank 1/8) never change whether further squares are reachable
// because no squares exist beyond them; excluding them shrinks the table up to 16x
// (worst case drops from 13 relevant bits to 9 bits for central bishops).
Bitboard bishop_mask(Square s) {
    Bitboard m = 0;
    int f0 = file_of(s), r0 = rank_of(s);
    constexpr int df[4] = {1, 1, -1, -1};
    constexpr int dr[4] = {1, -1, 1, -1};
    for (int d = 0; d < 4; ++d) {
        int f = f0 + df[d], r = r0 + dr[d];
        while (f > 0 && f < 7 && r > 0 && r < 7) {
            m |= sq_bb(make_square(f, r));
            f += df[d];
            r += dr[d];
        }
    }
    return m;
}

// Inner orthogonal blocker mask for a rook on square s, excluding each ray's terminating
// edge square. Notice that if the rook itself starts on rank 1 or 8 (or file A or H),
// the perpendicular inner squares along that same edge (e.g., b1..g1 for a rook on a1)
// are still included because they sit between the rook and the far corner.
// Excluding the 4 terminating edges caps every rook mask at 12 bits (corners: 6 + 6).
Bitboard rook_mask(Square s) {
    Bitboard m = 0;
    int f0 = file_of(s), r0 = rank_of(s);
    for (int f = f0 + 1; f < 7; ++f) m |= sq_bb(make_square(f, r0));
    for (int f = f0 - 1; f > 0; --f) m |= sq_bb(make_square(f, r0));
    for (int r = r0 + 1; r < 7; ++r) m |= sq_bb(make_square(f0, r));
    for (int r = r0 - 1; r > 0; --r) m |= sq_bb(make_square(f0, r));
    return m;
}

// Map integer idx in [0, 2^bits - 1] to the corresponding subset of mask squares:
// bit i of idx decides whether the i-th set bit of mask is occupied.
// mask is passed by value so pop_lsb consumes only the local copy.
Bitboard index_to_occ(uint32_t idx, int bits, Bitboard mask) {
    Bitboard occ = 0;
    for (int i = 0; i < bits; ++i) {
        Square sq = pop_lsb(mask);
        if (idx & (1U << i)) occ |= sq_bb(sq);
    }
    return occ;
}

// Populate PEXT or magic-bitboard lookup tables for all 64 squares of bishops or rooks.
// Squares are packed sequentially into SLIDER_TABLE starting at offset; offset is advanced
// by 2^popcount(mask) per square (total: 5,248 for bishops, 102,400 for rooks).
void init_slider_table(bool is_rook, uint32_t& offset, [[maybe_unused]] uint64_t& rng) {
    constexpr int b_df[4] = {1, 1, -1, -1};
    constexpr int b_dr[4] = {1, -1, 1, -1};
    constexpr int r_df[4] = {1, -1, 0, 0};
    constexpr int r_dr[4] = {0, 0, 1, -1};

    auto& magics = is_rook ? ROOK_MAGICS : BISHOP_MAGICS;
    const int* df = is_rook ? r_df : b_df;
    const int* dr = is_rook ? r_dr : b_dr;

    // 4096 = 2^12 is the maximum subset count across all squares (corner rooks).
    std::vector<Bitboard> occs(4096);
    std::vector<Bitboard> refs(4096);
    std::vector<Bitboard> used(4096);

    for (int sq = 0; sq < 64; ++sq) {
        Square s = Square(sq);
        Bitboard mask = is_rook ? rook_mask(s) : bishop_mask(s);
        int bits = popcount(mask);
        uint32_t count = 1U << bits;

        // Enumerate every relevant blocker subset and compute its ground-truth attacks.
        for (uint32_t i = 0; i < count; ++i) {
            occs[i] = index_to_occ(i, bits, mask);
            refs[i] = sliding_ray_attacks(s, occs[i], df, dr);
        }

        magics[sq].mask = mask;
        magics[sq].offset = offset;
        // Shift isolates the top `bits` bits of a 64-bit product: indexes [0, 2^bits - 1].
        magics[sq].shift = uint8_t(64 - bits);

#if defined(__BMI2__)
        // Hardware PEXT extracts mask bits directly with zero collisions; no magic search needed.
        magics[sq].magic = 0;
        for (uint32_t i = 0; i < count; ++i) {
            uint64_t pext_idx = _pext_u64(occs[i], mask);
            SLIDER_TABLE[offset + pext_idx] = refs[i];
        }
#else
        // Trial-and-error search for a 64-bit magic multiplier with no destructive collisions.
        // epoch[] avoids clearing used[] on each rejected candidate (O(1) reset via cur_epoch++).
        std::vector<uint32_t> epoch(count, 0);
        uint32_t cur_epoch = 0;
        Bitboard magic = 0;
        while (true) {
            // ANDing three random 64-bit values produces sparse candidates (~1/8 bits set),
            // empirically reducing unwanted carry overlaps when multiplying mask * magic.
            magic = splitmix64(rng) & splitmix64(rng) & splitmix64(rng);
            // Quick heuristic filter: require at least 6 set bits in the top byte of mask*magic.
            if (popcount((mask * magic) & 0xFF00000000000000ULL) < 6) continue;
            ++cur_epoch;
            bool ok = true;
            for (uint32_t i = 0; i < count; ++i) {
                // occs[i] already contains only bits inside mask, so occs[i] == (occs[i] & mask).
                uint32_t idx = uint32_t(((occs[i] * magic) >> magics[sq].shift));
                if (epoch[idx] != cur_epoch) {
                    epoch[idx] = cur_epoch;
                    used[idx] = refs[i];
                } else if (used[idx] != refs[i]) {
                    // Destructive collision: two occupancies with different attacks share idx.
                    // Constructive collisions (used[idx] == refs[i]) are allowed and harmless.
                    ok = false;
                    break;
                }
            }
            if (ok) break;
        }
        magics[sq].magic = magic;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t idx = uint32_t(((occs[i] * magic) >> magics[sq].shift));
            SLIDER_TABLE[offset + idx] = refs[i];
        }
#endif
        offset += count;
    }
}

} // namespace

// One-time startup initializer (guarded against repeated calls; intended to run before
// spawning worker threads since the static flag itself is unsynchronized).
void init_tables() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    // Knight, king, and pawn attacks plus king-safety rings for all 64 squares.
    constexpr int k_df[8] = {1, 2, 2, 1, -1, -2, -2, -1};
    constexpr int k_dr[8] = {2, 1, -1, -2, -2, -1, 1, 2};
    for (int sq = 0; sq < 64; ++sq) {
        int f = file_of(Square(sq));
        int r = rank_of(Square(sq));

        // Knight: up to 8 L-shaped jumps, clipped to board bounds 0..7.
        Bitboard n_att = 0;
        for (int i = 0; i < 8; ++i) {
            int nf = f + k_df[i], nr = r + k_dr[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8)
                n_att |= sq_bb(make_square(nf, nr));
        }
        KNIGHT_ATTACKS[sq] = n_att;

        // King: all 8 adjacent squares (skipping the origin offset 0,0).
        Bitboard kg_att = 0;
        for (int df = -1; df <= 1; ++df) {
            for (int dr = -1; dr <= 1; ++dr) {
                if (df == 0 && dr == 0) continue;
                int nf = f + df, nr = r + dr;
                if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8)
                    kg_att |= sq_bb(make_square(nf, nr));
            }
        }
        KING_ATTACKS[sq] = kg_att;

        // Pawn: reuse the parallel bitboard shift helper on a single-square mask.
        Bitboard b = sq_bb(Square(sq));
        PAWN_ATTACKS[WHITE][sq] = pawn_attacks_bb(WHITE, b);
        PAWN_ATTACKS[BLACK][sq] = pawn_attacks_bb(BLACK, b);

        // King ring: king + 8 neighbors + 1 extra rank forward (from defender's perspective)
        // so king-safety eval catches enemy pieces targeting the squares right in front of the king.
        Bitboard ring = b | kg_att;
        KING_RING_BB[WHITE][sq] = ring | shift<8>(ring);
        KING_RING_BB[BLACK][sq] = ring | shift<-8>(ring);
    }

    // Adjacent-file masks (1 neighboring file for edge files A/H, 2 for interior files B..G).
    for (int f = 0; f < 8; ++f) {
        Bitboard adj = 0;
        if (f > 0) adj |= FILE_BB[f - 1];
        if (f < 7) adj |= FILE_BB[f + 1];
        ADJACENT_FILES_BB[f] = adj;
    }

    // Forward-file and passed-pawn masks relative to each color's advance direction.
    for (int sq = 0; sq < 64; ++sq) {
        int f = file_of(Square(sq));
        int r = rank_of(Square(sq));
        Bitboard w_fwd = 0, b_fwd = 0;
        for (int rr = r + 1; rr < 8; ++rr) w_fwd |= RANK_BB[rr];
        for (int rr = r - 1; rr >= 0; --rr) b_fwd |= RANK_BB[rr];

        FORWARD_FILE_MASK[WHITE][sq] = FILE_BB[f] & w_fwd;
        FORWARD_FILE_MASK[BLACK][sq] = FILE_BB[f] & b_fwd;

        // Passed-pawn front span covers own file plus both adjacent files ahead of the pawn.
        Bitboard span = FILE_BB[f] | ADJACENT_FILES_BB[f];
        PASSED_PAWN_MASK[WHITE][sq] = span & w_fwd;
        PASSED_PAWN_MASK[BLACK][sq] = span & b_fwd;
    }

    // Slider magics / PEXT tables (bishops first at [0, 5248), then rooks at [5248, 107648)).
    uint32_t offset = 0;
    uint64_t magic_rng = 0x123456789ABCDEF0ULL;
    init_slider_table(false, offset, magic_rng);
    init_slider_table(true, offset, magic_rng);

    // Line & Between bitboards (must run after slider tables are initialized).
    // Non-aligned pairs and s1 == s2 remain zero.
    for (int s1 = 0; s1 < 64; ++s1) {
        for (int s2 = 0; s2 < 64; ++s2) {
            if (s1 == s2) continue;
            Square sq1 = Square(s1), sq2 = Square(s2);
            Bitboard b1 = sq_bb(sq1), b2 = sq_bb(sq2);
            if (rook_attacks(sq1, 0) & b2) {
                // Intersecting empty-board attacks keeps the shared rank/file minus sq1 and sq2;
                // ORing b1 | b2 restores both endpoints to form the full edge-to-edge line.
                LINE_BB[s1][s2] = (rook_attacks(sq1, 0) & rook_attacks(sq2, 0)) | b1 | b2;
                // Blocking each ray at the opposite endpoint clips both outer tails and endpoints,
                // leaving strictly the squares between sq1 and sq2 (0 if adjacent).
                BETWEEN_BB[s1][s2] = rook_attacks(sq1, b2) & rook_attacks(sq2, b1);
            } else if (bishop_attacks(sq1, 0) & b2) {
                // Same ray-intersection trick along a shared diagonal.
                LINE_BB[s1][s2] = (bishop_attacks(sq1, 0) & bishop_attacks(sq2, 0)) | b1 | b2;
                BETWEEN_BB[s1][s2] = bishop_attacks(sq1, b2) & bishop_attacks(sq2, b1);
            }
        }
    }

    // Zobrist keys generated from an independent deterministic SplitMix64 seed.
    uint64_t zrng = 0x9E3779B97F4A7C15ULL;
    for (int p = 0; p < 12; ++p)
        for (int sq = 0; sq < 64; ++sq)
            ZOBRIST_PIECE[p][sq] = splitmix64(zrng);
    for (int c = 0; c < 16; ++c)
        ZOBRIST_CASTLING[c] = splitmix64(zrng);
    for (int f = 0; f < 8; ++f)
        ZOBRIST_EP[f] = splitmix64(zrng);
    ZOBRIST_SIDE = splitmix64(zrng);
}

} // namespace openmor
