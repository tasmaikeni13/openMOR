#include "attacks.hpp"
#include <vector>

namespace openmor {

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
uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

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
            if (occ & sq_bb(sq)) break;
            f += df[d];
            r += dr[d];
        }
    }
    return att;
}

// Inner occupancy mask excluding board edges (outer bits cannot block sliding rays further).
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

Bitboard rook_mask(Square s) {
    Bitboard m = 0;
    int f0 = file_of(s), r0 = rank_of(s);
    for (int f = f0 + 1; f < 7; ++f) m |= sq_bb(make_square(f, r0));
    for (int f = f0 - 1; f > 0; --f) m |= sq_bb(make_square(f, r0));
    for (int r = r0 + 1; r < 7; ++r) m |= sq_bb(make_square(f0, r));
    for (int r = r0 - 1; r > 0; --r) m |= sq_bb(make_square(f0, r));
    return m;
}

Bitboard index_to_occ(uint32_t idx, int bits, Bitboard mask) {
    Bitboard occ = 0;
    for (int i = 0; i < bits; ++i) {
        Square sq = pop_lsb(mask);
        if (idx & (1U << i)) occ |= sq_bb(sq);
    }
    return occ;
}

// Populate PEXT or magic-bitboard lookup tables for all 64 squares of bishops or rooks.
void init_slider_table(bool is_rook, uint32_t& offset, [[maybe_unused]] uint64_t& rng) {
    constexpr int b_df[4] = {1, 1, -1, -1};
    constexpr int b_dr[4] = {1, -1, 1, -1};
    constexpr int r_df[4] = {1, -1, 0, 0};
    constexpr int r_dr[4] = {0, 0, 1, -1};

    auto& magics = is_rook ? ROOK_MAGICS : BISHOP_MAGICS;
    const int* df = is_rook ? r_df : b_df;
    const int* dr = is_rook ? r_dr : b_dr;

    std::vector<Bitboard> occs(4096);
    std::vector<Bitboard> refs(4096);
    std::vector<Bitboard> used(4096);

    for (int sq = 0; sq < 64; ++sq) {
        Square s = Square(sq);
        Bitboard mask = is_rook ? rook_mask(s) : bishop_mask(s);
        int bits = popcount(mask);
        uint32_t count = 1U << bits;

        for (uint32_t i = 0; i < count; ++i) {
            occs[i] = index_to_occ(i, bits, mask);
            refs[i] = sliding_ray_attacks(s, occs[i], df, dr);
        }

        magics[sq].mask = mask;
        magics[sq].offset = offset;
        magics[sq].shift = uint8_t(64 - bits);

#if defined(__BMI2__)
        magics[sq].magic = 0;
        for (uint32_t i = 0; i < count; ++i) {
            uint64_t pext_idx = _pext_u64(occs[i], mask);
            SLIDER_TABLE[offset + pext_idx] = refs[i];
        }
#else
        std::vector<uint32_t> epoch(count, 0);
        uint32_t cur_epoch = 0;
        Bitboard magic = 0;
        while (true) {
            magic = splitmix64(rng) & splitmix64(rng) & splitmix64(rng);
            if (popcount((mask * magic) & 0xFF00000000000000ULL) < 6) continue;
            ++cur_epoch;
            bool ok = true;
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t idx = uint32_t(((occs[i] * magic) >> magics[sq].shift));
                if (epoch[idx] != cur_epoch) {
                    epoch[idx] = cur_epoch;
                    used[idx] = refs[i];
                } else if (used[idx] != refs[i]) {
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

void init_tables() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    // Knight & King & Pawn attacks
    constexpr int k_df[8] = {1, 2, 2, 1, -1, -2, -2, -1};
    constexpr int k_dr[8] = {2, 1, -1, -2, -2, -1, 1, 2};
    for (int sq = 0; sq < 64; ++sq) {
        int f = file_of(Square(sq));
        int r = rank_of(Square(sq));

        Bitboard n_att = 0;
        for (int i = 0; i < 8; ++i) {
            int nf = f + k_df[i], nr = r + k_dr[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8)
                n_att |= sq_bb(make_square(nf, nr));
        }
        KNIGHT_ATTACKS[sq] = n_att;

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

        Bitboard b = sq_bb(Square(sq));
        PAWN_ATTACKS[WHITE][sq] = pawn_attacks_bb(WHITE, b);
        PAWN_ATTACKS[BLACK][sq] = pawn_attacks_bb(BLACK, b);

        // King ring: king + 8 neighbors + 1 extra rank forward (from defender's perspective)
        Bitboard ring = b | kg_att;
        KING_RING_BB[WHITE][sq] = ring | shift<8>(ring);
        KING_RING_BB[BLACK][sq] = ring | shift<-8>(ring);
    }

    // File masks
    for (int f = 0; f < 8; ++f) {
        Bitboard adj = 0;
        if (f > 0) adj |= FILE_BB[f - 1];
        if (f < 7) adj |= FILE_BB[f + 1];
        ADJACENT_FILES_BB[f] = adj;
    }

    for (int sq = 0; sq < 64; ++sq) {
        int f = file_of(Square(sq));
        int r = rank_of(Square(sq));
        Bitboard w_fwd = 0, b_fwd = 0;
        for (int rr = r + 1; rr < 8; ++rr) w_fwd |= RANK_BB[rr];
        for (int rr = r - 1; rr >= 0; --rr) b_fwd |= RANK_BB[rr];

        FORWARD_FILE_MASK[WHITE][sq] = FILE_BB[f] & w_fwd;
        FORWARD_FILE_MASK[BLACK][sq] = FILE_BB[f] & b_fwd;

        Bitboard span = FILE_BB[f] | ADJACENT_FILES_BB[f];
        PASSED_PAWN_MASK[WHITE][sq] = span & w_fwd;
        PASSED_PAWN_MASK[BLACK][sq] = span & b_fwd;
    }

    // Slider magics / PEXT
    uint32_t offset = 0;
    uint64_t magic_rng = 0x123456789ABCDEF0ULL;
    init_slider_table(false, offset, magic_rng);
    init_slider_table(true, offset, magic_rng);

    // Line & Between bitboards
    for (int s1 = 0; s1 < 64; ++s1) {
        for (int s2 = 0; s2 < 64; ++s2) {
            if (s1 == s2) continue;
            Square sq1 = Square(s1), sq2 = Square(s2);
            Bitboard b1 = sq_bb(sq1), b2 = sq_bb(sq2);
            if (rook_attacks(sq1, 0) & b2) {
                LINE_BB[s1][s2] = (rook_attacks(sq1, 0) & rook_attacks(sq2, 0)) | b1 | b2;
                BETWEEN_BB[s1][s2] = rook_attacks(sq1, b2) & rook_attacks(sq2, b1);
            } else if (bishop_attacks(sq1, 0) & b2) {
                LINE_BB[s1][s2] = (bishop_attacks(sq1, 0) & bishop_attacks(sq2, 0)) | b1 | b2;
                BETWEEN_BB[s1][s2] = bishop_attacks(sq1, b2) & bishop_attacks(sq2, b1);
            }
        }
    }

    // Zobrist keys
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
