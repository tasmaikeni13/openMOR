#pragma once

#include "bitboard.hpp"
#include <array>

#if defined(__BMI2__)
#include <immintrin.h>
#endif

namespace openmor {

// Per-square lookup descriptor for sliding piece attack tables (PEXT or magic index).
struct MagicEntry {
    Bitboard mask;
    Bitboard magic;
    uint32_t offset;
    uint8_t  shift;
};

extern std::array<Bitboard, 64> KNIGHT_ATTACKS;
extern std::array<Bitboard, 64> KING_ATTACKS;
extern std::array<std::array<Bitboard, 64>, 2> PAWN_ATTACKS;
extern std::array<std::array<Bitboard, 64>, 2> KING_RING_BB;
extern std::array<std::array<Bitboard, 64>, 2> PASSED_PAWN_MASK;
extern std::array<std::array<Bitboard, 64>, 2> FORWARD_FILE_MASK;
extern std::array<Bitboard, 8> ADJACENT_FILES_BB;
extern std::array<std::array<Bitboard, 64>, 64> BETWEEN_BB;
extern std::array<std::array<Bitboard, 64>, 64> LINE_BB;

extern std::array<MagicEntry, 64> BISHOP_MAGICS;
extern std::array<MagicEntry, 64> ROOK_MAGICS;
extern std::array<Bitboard, 5248 + 102400> SLIDER_TABLE;

// Zobrist keys
extern std::array<std::array<Key, 64>, 12> ZOBRIST_PIECE;
extern std::array<Key, 16> ZOBRIST_CASTLING;
extern std::array<Key, 8> ZOBRIST_EP;
extern Key ZOBRIST_SIDE;

void init_tables();

// Fast sliding attack lookups: uses single-cycle BMI2 _pext_u64 when compiled with -mbmi2,
// falling back to portable magic bitboard multiplication otherwise.
inline Bitboard bishop_attacks(Square s, Bitboard occ) {
    const auto& m = BISHOP_MAGICS[s];
#if defined(__BMI2__)
    return SLIDER_TABLE[m.offset + _pext_u64(occ, m.mask)];
#else
    return SLIDER_TABLE[m.offset + (((occ & m.mask) * m.magic) >> m.shift)];
#endif
}

inline Bitboard rook_attacks(Square s, Bitboard occ) {
    const auto& m = ROOK_MAGICS[s];
#if defined(__BMI2__)
    return SLIDER_TABLE[m.offset + _pext_u64(occ, m.mask)];
#else
    return SLIDER_TABLE[m.offset + (((occ & m.mask) * m.magic) >> m.shift)];
#endif
}

inline Bitboard queen_attacks(Square s, Bitboard occ) {
    return bishop_attacks(s, occ) | rook_attacks(s, occ);
}

inline Bitboard piece_attacks(PieceType pt, Square s, Bitboard occ) {
    switch (pt) {
        case KNIGHT: return KNIGHT_ATTACKS[s];
        case BISHOP: return bishop_attacks(s, occ);
        case ROOK:   return rook_attacks(s, occ);
        case QUEEN:  return queen_attacks(s, occ);
        case KING:   return KING_ATTACKS[s];
        default:     return 0;
    }
}

} // namespace openmor
