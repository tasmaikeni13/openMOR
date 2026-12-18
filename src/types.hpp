#pragma once

#include <cstdint>
#include <algorithm>
#include <array>
#include <string>

namespace openmor {

using Bitboard = uint64_t;
using Key      = uint64_t;
using Score    = int32_t;
using Eval     = int32_t; // Packed (mg, eg) pair

constexpr int MAX_PLY   = 128;
constexpr int MAX_MOVES = 256;

// Search score bounds (mate distance encoded as SCORE_MATE - ply)
constexpr Score SCORE_INF       = 32000;
constexpr Score SCORE_MATE      = 31000;
constexpr Score SCORE_MATE_IN   = SCORE_MATE - MAX_PLY;
constexpr Score SCORE_DRAW      = 0;
constexpr Score SCORE_NONE      = 32001;

enum Color : int {
    WHITE = 0,
    BLACK = 1,
    COLOR_NB = 2
};

constexpr Color operator~(Color c) { return Color(c ^ 1); }

enum PieceType : int {
    PAWN = 0,
    KNIGHT = 1,
    BISHOP = 2,
    ROOK = 3,
    QUEEN = 4,
    KING = 5,
    PT_NONE = 6,
    PIECE_TYPE_NB = 6
};

enum Piece : int {
    W_PAWN = 0, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
    B_PAWN = 6, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
    NO_PIECE = 12,
    PIECE_NB = 12
};

constexpr Piece make_piece(Color c, PieceType pt) {
    return Piece(c * 6 + pt);
}

constexpr Color piece_color(Piece p) {
    return Color(p >= 6);
}

constexpr PieceType piece_type(Piece p) {
    return p == NO_PIECE ? PT_NONE : PieceType(p % 6);
}

enum Square : int {
    SQ_A1 = 0, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE = 64,
    SQUARE_NB = 64
};

constexpr int file_of(Square s) { return s & 7; }
constexpr int rank_of(Square s) { return s >> 3; }
constexpr Square make_square(int f, int r) { return Square((r << 3) | f); }
constexpr Square flip_rank(Square s) { return Square(s ^ 56); }
constexpr Square relative_square(Color c, Square s) { return c == WHITE ? s : flip_rank(s); }
constexpr int relative_rank(Color c, int r) { return c == WHITE ? r : (7 - r); }
constexpr int relative_rank_sq(Color c, Square s) { return relative_rank(c, rank_of(s)); }

inline std::string square_to_str(Square s) {
    if (s == SQ_NONE) return "-";
    std::string out;
    out += char('a' + file_of(s));
    out += char('1' + rank_of(s));
    return out;
}

inline Square str_to_square(const std::string& s) {
    if (s.size() < 2) return SQ_NONE;
    int f = s[0] - 'a';
    int r = s[1] - '1';
    if (f < 0 || f > 7 || r < 0 || r > 7) return SQ_NONE;
    return make_square(f, r);
}

enum CastlingRights : uint8_t {
    NO_CASTLING  = 0,
    WHITE_OO     = 1,
    WHITE_OOO    = 2,
    BLACK_OO     = 4,
    BLACK_OOO    = 8,
    WHITE_CASTLE = WHITE_OO | WHITE_OOO,
    BLACK_CASTLE = BLACK_OO | BLACK_OOO,
    ALL_CASTLING = WHITE_CASTLE | BLACK_CASTLE
};

// Packed 16-bit move:
// bits  0..5 : from square
// bits  6..11: to square
// bits 12..15: flags
//   0 = quiet, 1 = double pawn push, 2 = king castle, 3 = queen castle,
//   4 = capture, 5 = en-passant capture,
//   8..11 = promo (N, B, R, Q), 12..15 = capture + promo (N, B, R, Q)
enum MoveFlags : uint16_t {
    MF_QUIET         = 0,
    MF_DOUBLE_PAWN   = 1,
    MF_KING_CASTLE   = 2,
    MF_QUEEN_CASTLE  = 3,
    MF_CAPTURE       = 4,
    MF_EP_CAPTURE    = 5,
    MF_PROMO_FLAG    = 8,
    MF_PROMO_N       = 8,
    MF_PROMO_B       = 9,
    MF_PROMO_R       = 10,
    MF_PROMO_Q       = 11,
    MF_CAP_PROMO_N   = 12,
    MF_CAP_PROMO_B   = 13,
    MF_CAP_PROMO_R   = 14,
    MF_CAP_PROMO_Q   = 15
};

using Move = uint16_t;
constexpr Move MOVE_NONE = 0;

constexpr Move make_move(Square from, Square to, uint16_t flags = MF_QUIET) {
    return Move((uint16_t(flags) << 12) | (uint16_t(to) << 6) | uint16_t(from));
}

constexpr Square move_from(Move m) { return Square(m & 63); }
constexpr Square move_to(Move m) { return Square((m >> 6) & 63); }
constexpr uint16_t move_flags(Move m) { return uint16_t(m >> 12); }
constexpr bool is_capture(Move m) { return (move_flags(m) & MF_CAPTURE) != 0; }
constexpr bool is_promotion(Move m) { return (move_flags(m) & MF_PROMO_FLAG) != 0; }
constexpr bool is_ep(Move m) { return move_flags(m) == MF_EP_CAPTURE; }
constexpr bool is_castle(Move m) {
    uint16_t f = move_flags(m);
    return f == MF_KING_CASTLE || f == MF_QUEEN_CASTLE;
}
constexpr PieceType promo_type(Move m) {
    return PieceType(KNIGHT + (move_flags(m) & 3));
}
constexpr bool is_tactical(Move m) {
    return (move_flags(m) & (MF_CAPTURE | MF_PROMO_FLAG)) != 0;
}

inline std::string move_to_uci(Move m) {
    if (m == MOVE_NONE) return "0000";
    std::string s = square_to_str(move_from(m)) + square_to_str(move_to(m));
    if (is_promotion(m)) {
        constexpr char pchars[4] = {'n', 'b', 'r', 'q'};
        s += pchars[move_flags(m) & 3];
    }
    return s;
}

// Tapered Eval helpers: pack signed (mg, eg) 16-bit scores into one 32-bit int.
// Adding 0x8000 before shifting >> 16 compensates for negative mg values borrowing a bit.
constexpr Eval S(int mg, int eg) {
    return static_cast<Eval>((static_cast<uint32_t>(eg) << 16) + mg);
}

constexpr int mg_val(Eval e) {
    return static_cast<int16_t>(e);
}

constexpr int eg_val(Eval e) {
    return static_cast<int16_t>((e + 0x8000) >> 16);
}

constexpr int PIECE_VALUES[PIECE_TYPE_NB + 1] = {100, 320, 335, 500, 950, 20000, 0};

} // namespace openmor
