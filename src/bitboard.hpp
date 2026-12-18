#pragma once

#include "types.hpp"
#include <bit>

namespace openmor {

constexpr Bitboard FILE_A = 0x0101010101010101ULL;
constexpr Bitboard FILE_B = FILE_A << 1;
constexpr Bitboard FILE_C = FILE_A << 2;
constexpr Bitboard FILE_D = FILE_A << 3;
constexpr Bitboard FILE_E = FILE_A << 4;
constexpr Bitboard FILE_F = FILE_A << 5;
constexpr Bitboard FILE_G = FILE_A << 6;
constexpr Bitboard FILE_H = FILE_A << 7;

constexpr Bitboard RANK_1 = 0x00000000000000FFULL;
constexpr Bitboard RANK_2 = RANK_1 << 8;
constexpr Bitboard RANK_3 = RANK_1 << 16;
constexpr Bitboard RANK_4 = RANK_1 << 24;
constexpr Bitboard RANK_5 = RANK_1 << 32;
constexpr Bitboard RANK_6 = RANK_1 << 40;
constexpr Bitboard RANK_7 = RANK_1 << 48;
constexpr Bitboard RANK_8 = RANK_1 << 56;

constexpr Bitboard FILE_BB[8] = {
    FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H
};

constexpr Bitboard RANK_BB[8] = {
    RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8
};

constexpr Bitboard sq_bb(Square s) {
    return 1ULL << s;
}

inline int popcount(Bitboard b) {
    return std::popcount(b);
}

inline Square lsb(Bitboard b) {
    return Square(std::countr_zero(b));
}

// Clear least-significant set bit and return its square index (0..63).
inline Square pop_lsb(Bitboard& b) {
    Square s = lsb(b);
    b &= b - 1;
    return s;
}

inline bool more_than_one(Bitboard b) {
    return (b & (b - 1)) != 0;
}

// Directional bitboard shift with file edge masks to prevent wrap-around across a/h files.
template<int Delta>
constexpr Bitboard shift(Bitboard b) {
    if constexpr (Delta == 8) return b << 8;
    else if constexpr (Delta == -8) return b >> 8;
    else if constexpr (Delta == 16) return b << 16;
    else if constexpr (Delta == -16) return b >> 16;
    else if constexpr (Delta == 1) return (b & ~FILE_H) << 1;
    else if constexpr (Delta == -1) return (b & ~FILE_A) >> 1;
    else if constexpr (Delta == 9) return (b & ~FILE_H) << 9;
    else if constexpr (Delta == 7) return (b & ~FILE_A) << 7;
    else if constexpr (Delta == -7) return (b & ~FILE_H) >> 7;
    else if constexpr (Delta == -9) return (b & ~FILE_A) >> 9;
    else return 0;
}

constexpr Bitboard pawn_push_bb(Color c, Bitboard pawns) {
    return c == WHITE ? shift<8>(pawns) : shift<-8>(pawns);
}

constexpr Bitboard pawn_attacks_bb(Color c, Bitboard pawns) {
    return c == WHITE
        ? (shift<7>(pawns) | shift<9>(pawns))
        : (shift<-7>(pawns) | shift<-9>(pawns));
}

} // namespace openmor
