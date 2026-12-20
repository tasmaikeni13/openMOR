#pragma once

// =============================================================================
// types.hpp — Fundamental types, constants, encodings, and inline helpers
//
// Defines the compact integer representations used throughout OpenMOR:
//   - Scalar aliases (Bitboard, Key, Score, Eval)
//   - Search limits and score/mate encoding bounds
//   - Color, PieceType, Piece, and Little-Endian Rank-File Square encodings
//   - 4-bit castling rights bitmask
//   - 16-bit packed Move representation (from, to, flags)
//   - Tapered evaluation (mg, eg) packing inside a single 32-bit integer
//   - Rough centipawn piece values for move ordering and pruning heuristics
// =============================================================================

#include <cstdint>
#include <algorithm>
#include <array>
#include <string>

namespace openmor {

// 64-bit board mask: bit i represents Square i (bit 0 = a1, bit 63 = h8).
using Bitboard = uint64_t;
// 64-bit Zobrist hash key uniquely fingerprinting a chess position.
using Key      = uint64_t;
// Signed 32-bit search score in centipawns (wide enough to avoid intermediate overflow).
using Score    = int32_t;
// Packed (middlegame, endgame) 16-bit signed score pair in one 32-bit int.
using Eval     = int32_t;

// Hard upper bound on search ply depth (sizes ply-indexed tables and mate score band).
constexpr int MAX_PLY   = 128;
// Safe upper bound on legal/pseudo-legal moves in any chess position (known max is 218).
constexpr int MAX_MOVES = 256;

// Search score bounds (all fit safely inside signed 16-bit int16_t for TT storage).
// Checkmate at ply p from the root is scored +(SCORE_MATE - p) for the winner and
// -(SCORE_MATE - p) for the loser, so shorter mates always outrank longer ones.
constexpr Score SCORE_INF       = 32000;                  // Alpha-beta sentinel for +infinity (-SCORE_INF for -infinity).
constexpr Score SCORE_MATE      = 31000;                  // Base checkmate score (mate in 0 plies).
constexpr Score SCORE_MATE_IN   = SCORE_MATE - MAX_PLY;   // Threshold separating mate scores (|s| >= 30872) from centipawns.
constexpr Score SCORE_DRAW      = 0;                      // Neutral draw evaluation.
constexpr Score SCORE_NONE      = 32001;                  // Sentinel for "no valid score" (outside [-SCORE_INF, SCORE_INF]).

// Side to move / piece color; values 0 and 1 double as direct array indices.
enum Color : int {
    WHITE = 0,
    BLACK = 1,
    COLOR_NB = 2
};

// Toggle bit 0 to flip WHITE (0) <-> BLACK (1) without a branch.
constexpr Color operator~(Color c) { return Color(c ^ 1); }

// Generic piece kind independent of color; values 0..5 index piece-type tables.
enum PieceType : int {
    PAWN = 0,
    KNIGHT = 1,
    BISHOP = 2,
    ROOK = 3,
    QUEEN = 4,
    KING = 5,
    PT_NONE = 6,
    PIECE_TYPE_NB = 6   // Counts only real piece types (excludes PT_NONE).
};

// Color-specific piece IDs laid out contiguously: 0..5 White, 6..11 Black.
enum Piece : int {
    W_PAWN = 0, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
    B_PAWN = 6, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
    NO_PIECE = 12,
    PIECE_NB = 12       // Counts only real pieces (excludes NO_PIECE).
};

// Combine color (0 or 1) and piece type (0..5) into a contiguous Piece ID (0..11).
constexpr Piece make_piece(Color c, PieceType pt) {
    return Piece(c * 6 + pt);
}

// Recover color from a valid Piece (0..5 -> WHITE, 6..11 -> BLACK). Do not pass NO_PIECE.
constexpr Color piece_color(Piece p) {
    return Color(p >= 6);
}

// Strip the color offset (+6 for Black) to recover the PieceType, preserving NO_PIECE.
constexpr PieceType piece_type(Piece p) {
    return p == NO_PIECE ? PT_NONE : PieceType(p % 6);
}

// Little-Endian Rank-File (LERF) square mapping: sq = rank * 8 + file.
// Bits 0..2 encode the file (a=0..h=7) and bits 3..5 encode the rank (1=0..8=7).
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

constexpr int file_of(Square s) { return s & 7; }                       // Bits 0..2 (fast s % 8).
constexpr int rank_of(Square s) { return s >> 3; }                      // Bits 3..5 (fast s / 8).
constexpr Square make_square(int f, int r) { return Square((r << 3) | f); } // Pack rank (0..7) and file (0..7) into 0..63.
constexpr Square flip_rank(Square s) { return Square(s ^ 56); }         // XOR 0b111_000 mirrors vertically (rank -> 7 - rank).
constexpr Square relative_square(Color c, Square s) { return c == WHITE ? s : flip_rank(s); } // View square from side c's perspective (e.g., PST lookups).
constexpr int relative_rank(Color c, int r) { return c == WHITE ? r : (7 - r); }              // 0 = own back rank, 7 = promotion rank.
constexpr int relative_rank_sq(Color c, Square s) { return relative_rank(c, rank_of(s)); }

// Format a Square as algebraic coordinates ("a1".."h8"), or "-" for SQ_NONE.
inline std::string square_to_str(Square s) {
    if (s == SQ_NONE) return "-";
    std::string out;
    out += char('a' + file_of(s));
    out += char('1' + rank_of(s));
    return out;
}

// Parse algebraic square coordinates (e.g., "e4"); returns SQ_NONE on malformed/out-of-range input.
inline Square str_to_square(const std::string& s) {
    if (s.size() < 2) return SQ_NONE;
    int f = s[0] - 'a';
    int r = s[1] - '1';
    if (f < 0 || f > 7 || r < 0 || r > 7) return SQ_NONE;
    return make_square(f, r);
}

// 4-bit castling-rights bitmask; its 16 combinations (0..15) directly index ZOBRIST_CASTLING[16].
enum CastlingRights : uint8_t {
    NO_CASTLING  = 0,
    WHITE_OO     = 1,                           // Bit 0: White kingside.
    WHITE_OOO    = 2,                           // Bit 1: White queenside.
    BLACK_OO     = 4,                           // Bit 2: Black kingside.
    BLACK_OOO    = 8,                           // Bit 3: Black queenside.
    WHITE_CASTLE = WHITE_OO | WHITE_OOO,
    BLACK_CASTLE = BLACK_OO | BLACK_OOO,
    ALL_CASTLING = WHITE_CASTLE | BLACK_CASTLE
};

// Packed 16-bit Move layout:
//   bits  0..5  (6 bits): origin ("from") square, 0..63
//   bits  6..11 (6 bits): destination ("to") square, 0..63
//   bits 12..15 (4 bits): MoveFlags nibble (values 0..15):
//     Inside the 4-bit flag nibble:
//       - bit 2 (4 = MF_CAPTURE)    is set for all captures (incl. EP and cap-promos)
//       - bit 3 (8 = MF_PROMO_FLAG) is set for all promotions (quiet and capture)
//       - bits 0..1 (value & 3)     encode promo piece offset: 0=N, 1=B, 2=R, 3=Q
//     0 = quiet, 1 = double pawn push, 2 = king castle, 3 = queen castle,
//     4 = capture, 5 = en-passant capture,
//     8..11 = promo (N, B, R, Q), 12..15 = capture + promo (N, B, R, Q)
enum MoveFlags : uint16_t {
    MF_QUIET         = 0,
    MF_DOUBLE_PAWN   = 1,
    MF_KING_CASTLE   = 2,
    MF_QUEEN_CASTLE  = 3,
    MF_CAPTURE       = 4,   // Also acts as a bitmask testing bit 2 of the flag nibble (bit 14 of Move).
    MF_EP_CAPTURE    = 5,
    MF_PROMO_FLAG    = 8,   // Also acts as a bitmask testing bit 3 of the flag nibble (bit 15 of Move).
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
// Null-move sentinel (decodes to quiet a1->a1, which is never legal), so zero-init yields MOVE_NONE.
constexpr Move MOVE_NONE = 0;

// Pack from/to squares and a 4-bit MoveFlags value into a 16-bit Move.
constexpr Move make_move(Square from, Square to, uint16_t flags = MF_QUIET) {
    return Move((uint16_t(flags) << 12) | (uint16_t(to) << 6) | uint16_t(from));
}

constexpr Square move_from(Move m) { return Square(m & 63); }             // Bits 0..5.
constexpr Square move_to(Move m) { return Square((m >> 6) & 63); }        // Bits 6..11.
constexpr uint16_t move_flags(Move m) { return uint16_t(m >> 12); }       // Bits 12..15.
constexpr bool is_capture(Move m) { return (move_flags(m) & MF_CAPTURE) != 0; }      // True for regular, EP, and cap-promo.
constexpr bool is_promotion(Move m) { return (move_flags(m) & MF_PROMO_FLAG) != 0; } // True for quiet and capture promos.
constexpr bool is_ep(Move m) { return move_flags(m) == MF_EP_CAPTURE; }
constexpr bool is_castle(Move m) {
    uint16_t f = move_flags(m);
    return f == MF_KING_CASTLE || f == MF_QUEEN_CASTLE;
}
// Extract promoted PieceType (N/B/R/Q) from bits 0..1 of the flag nibble.
// Precondition: is_promotion(m) is true.
constexpr PieceType promo_type(Move m) {
    return PieceType(KNIGHT + (move_flags(m) & 3));
}
// True for material-changing moves (captures, EP, promotions) searched in quiescence.
constexpr bool is_tactical(Move m) {
    return (move_flags(m) & (MF_CAPTURE | MF_PROMO_FLAG)) != 0;
}

// Convert a Move to UCI coordinate notation (e.g., "e2e4", "e7e8q", or "0000" for MOVE_NONE).
// Castling is encoded by king origin/destination (e.g., "e1g1").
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
// Because both halves live in a single two's-complement word, ordinary +, -, and *
// accumulate both game phases simultaneously: S(a,b) + S(c,d) == S(a+c, b+d) as long
// as each half stays well within signed 16-bit range.
// Example: S(-10, 5) = (5 << 16) + (-10) = 0x0004FFF6; the low 16 bits are -10, while
// negative mg borrowed 1 from the upper half. Adding 0x8000 before >> 16 carries 1 back
// into bit 16 iff mg is negative (low 16 bits in 0x8000..0xFFFF), restoring eg = 5.
constexpr Eval S(int mg, int eg) {
    return static_cast<Eval>((static_cast<uint32_t>(eg) << 16) + mg);
}

// Truncation to int16_t directly sign-extends the low 16 bits (middlegame term).
constexpr int mg_val(Eval e) {
    return static_cast<int16_t>(e);
}

// Bias by +0x8000 to undo any borrow from a negative mg half, then extract the high 16 bits.
// Assumes packed values stay well away from INT32_MAX / INT32_MIN so e + 0x8000 cannot overflow.
constexpr int eg_val(Eval e) {
    return static_cast<int16_t>((e + 0x8000) >> 16);
}

// Rough centipawn material values indexed by PieceType (PAWN..KING, plus 0 for PT_NONE),
// used for non-tapered estimates such as move ordering, SEE, and pruning margins.
constexpr int PIECE_VALUES[PIECE_TYPE_NB + 1] = {100, 320, 335, 500, 950, 20000, 0};

} // namespace openmor
