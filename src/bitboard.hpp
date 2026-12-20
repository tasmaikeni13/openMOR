#pragma once

// =============================================================================
// bitboard.hpp — 64-bit board masks, bit-manipulation intrinsics, and shifts
//
// A Bitboard encodes a set of chess squares in a single uint64_t using
// Little-Endian Rank-File (LERF) order:
//   rank 8: bits 56..63  (a8=56 .. h8=63)
//   ...
//   rank 1: bits  0..7   (a1=0  .. h1=7)
// Bitwise operators evaluate all 64 squares in parallel in single CPU ops.
// =============================================================================

#include "types.hpp"
#include <bit>

namespace openmor {

// File masks: each byte corresponds to one rank, so 0x01 selects the a-file on
// every rank simultaneously; shifting left by 1..7 selects files B..H.
constexpr Bitboard FILE_A = 0x0101010101010101ULL;
constexpr Bitboard FILE_B = FILE_A << 1;
constexpr Bitboard FILE_C = FILE_A << 2;
constexpr Bitboard FILE_D = FILE_A << 3;
constexpr Bitboard FILE_E = FILE_A << 4;
constexpr Bitboard FILE_F = FILE_A << 5;
constexpr Bitboard FILE_G = FILE_A << 6;
constexpr Bitboard FILE_H = FILE_A << 7;

// Rank masks: 0xFF selects all 8 squares of rank 1 (byte 0); shifting left by
// multiples of 8 moves cleanly to ranks 2..8.
constexpr Bitboard RANK_1 = 0x00000000000000FFULL;
constexpr Bitboard RANK_2 = RANK_1 << 8;
constexpr Bitboard RANK_3 = RANK_1 << 16;
constexpr Bitboard RANK_4 = RANK_1 << 24;
constexpr Bitboard RANK_5 = RANK_1 << 32;
constexpr Bitboard RANK_6 = RANK_1 << 40;
constexpr Bitboard RANK_7 = RANK_1 << 48;
constexpr Bitboard RANK_8 = RANK_1 << 56;

// Lookup tables allowing file_of(s) / rank_of(s) (0..7) to fetch the matching mask.
constexpr Bitboard FILE_BB[8] = {
    FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H
};

constexpr Bitboard RANK_BB[8] = {
    RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8
};

// Single-square bitboard with only bit s set (precondition: s < 64).
constexpr Bitboard sq_bb(Square s) {
    return 1ULL << s;
}

// Count set bits (Hamming weight); C++20 std::popcount lowers to POPCNT when available.
inline int popcount(Bitboard b) {
    return std::popcount(b);
}

// Return the square index (0..63) of the least-significant set bit via TZCNT/BSF.
// Precondition: b != 0 (an empty bitboard returns 64, i.e., SQ_NONE).
inline Square lsb(Bitboard b) {
    return Square(std::countr_zero(b));
}

// Clear the least-significant set bit and return its square index (0..63).
// Subtracting 1 turns the lowest 1-bit into 0 and all lower 0-bits into 1, so
// ANDing with the original b zeroes exactly that lowest set bit (Kernighan's trick).
// Precondition: b != 0.
inline Square pop_lsb(Bitboard& b) {
    Square s = lsb(b);
    b &= b - 1;
    return s;
}

// True iff at least two bits are set: after clearing the lowest set bit with
// b & (b - 1), the result is zero for both 0 and single-bit powers of 2.
inline bool more_than_one(Bitboard b) {
    return (b & (b - 1)) != 0;
}

// Compile-time directional shift across the board (if constexpr removes runtime branches).
// Purely vertical shifts (+/-8, +/-16) need no mask because bits falling off rank 1 or 8
// exit the 64-bit word. Horizontal and diagonal shifts mask out FILE_H (before moving east)
// or FILE_A (before moving west) so pieces cannot wrap across the board seam onto the
// adjacent rank's opposite file.
template<int Delta>
constexpr Bitboard shift(Bitboard b) {
    if constexpr (Delta == 8) return b << 8;                    // North (+1 rank).
    else if constexpr (Delta == -8) return b >> 8;              // South (-1 rank).
    else if constexpr (Delta == 16) return b << 16;             // North x2.
    else if constexpr (Delta == -16) return b >> 16;            // South x2.
    else if constexpr (Delta == 1) return (b & ~FILE_H) << 1;   // East (+1 file, block H->A wrap).
    else if constexpr (Delta == -1) return (b & ~FILE_A) >> 1;  // West (-1 file, block A->H wrap).
    else if constexpr (Delta == 9) return (b & ~FILE_H) << 9;   // Northeast (+8+1, block H->A wrap).
    else if constexpr (Delta == 7) return (b & ~FILE_A) << 7;   // Northwest (+8-1, block A->H wrap).
    else if constexpr (Delta == -7) return (b & ~FILE_H) >> 7;  // Southeast (-8+1, block H->A wrap).
    else if constexpr (Delta == -9) return (b & ~FILE_A) >> 9;  // Southwest (-8-1, block A->H wrap).
    else return 0;
}

// Advance an entire bitboard of pawns one rank forward (ignoring occupancy).
constexpr Bitboard pawn_push_bb(Color c, Bitboard pawns) {
    return c == WHITE ? shift<8>(pawns) : shift<-8>(pawns);
}

// Union of all diagonal capture squares attacked by a set of pawns in parallel:
// White attacks NW (+7) and NE (+9); Black attacks SE (-7) and SW (-9).
constexpr Bitboard pawn_attacks_bb(Color c, Bitboard pawns) {
    return c == WHITE
        ? (shift<7>(pawns) | shift<9>(pawns))
        : (shift<-7>(pawns) | shift<-9>(pawns));
}

} // namespace openmor
