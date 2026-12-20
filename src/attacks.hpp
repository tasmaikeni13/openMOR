#pragma once

// =============================================================================
// attacks.hpp — Precomputed attack tables, geometry masks, sliders, and Zobrist
//
// Declares the read-only lookup tables initialized once at startup by init_tables():
//   - Leaper attacks (knight, king, color-dependent pawn attacks)
//   - Evaluation masks (king ring, passed-pawn span, forward file, adjacent files)
//   - Ray geometry tables (BETWEEN_BB for check blocks, LINE_BB for pin rays)
//   - Slider lookup tables using either BMI2 PEXT (_pext_u64) or magic bitboards
//   - Zobrist random keys for incremental 64-bit position hashing
// =============================================================================

#include "bitboard.hpp"
#include <array>

#if defined(__BMI2__)
// Provides hardware _pext_u64 (Parallel Bits Extract) when compiled with -mbmi2.
#include <immintrin.h>
#endif

namespace openmor {

// Per-square lookup descriptor for sliding piece attack tables (PEXT or magic index).
struct MagicEntry {
    Bitboard mask;    // Relevant inner blocker squares along the slider's rays (outer edges excluded).
    Bitboard magic;   // 64-bit hash multiplier for non-BMI2 magic bitboards (0/unused under BMI2).
    uint32_t offset;  // Starting index of this square's subtable inside flat SLIDER_TABLE.
    uint8_t  shift;   // Right-shift count (64 - popcount(mask)) isolating top index bits after multiply.
};

// Occupancy-independent attack tables indexed by origin square (0..63).
extern std::array<Bitboard, 64> KNIGHT_ATTACKS;
extern std::array<Bitboard, 64> KING_ATTACKS;
// Pawn attacks depend on movement direction: PAWN_ATTACKS[color][square].
extern std::array<std::array<Bitboard, 64>, 2> PAWN_ATTACKS;

// Evaluation masks:
//   KING_RING_BB[color][king_sq]: king + 8 neighbors + 1 extra rank forward (defender's perspective).
//   PASSED_PAWN_MASK[color][sq]:  squares ahead on own file and adjacent files (no enemy pawn => passer).
//   FORWARD_FILE_MASK[color][sq]: squares strictly ahead on the same file (open/doubled pawn checks).
//   ADJACENT_FILES_BB[file]:      neighboring file(s) for isolated-pawn checks (1 file on A/H, 2 otherwise).
extern std::array<std::array<Bitboard, 64>, 2> KING_RING_BB;
extern std::array<std::array<Bitboard, 64>, 2> PASSED_PAWN_MASK;
extern std::array<std::array<Bitboard, 64>, 2> FORWARD_FILE_MASK;
extern std::array<Bitboard, 8> ADJACENT_FILES_BB;

// Ray/alignment tables indexed by [sq1][sq2]:
//   BETWEEN_BB: squares strictly between sq1 and sq2 if aligned on rank/file/diagonal, else 0
//               (identifies legal check-blocking squares).
//   LINE_BB:    full edge-to-edge rank/file/diagonal line through sq1 and sq2 (inclusive), else 0
//               (restricts moves of a pinned piece to its pin ray).
extern std::array<std::array<Bitboard, 64>, 64> BETWEEN_BB;
extern std::array<std::array<Bitboard, 64>, 64> LINE_BB;

// Slider lookup metadata and unified flat table storing precomputed attack sets for every
// relevant blocker subset of every square:
//   bishops: sum over 64 squares of 2^popcount(bishop_mask) = 5,248 entries (offsets [0, 5248))
//   rooks:   sum over 64 squares of 2^popcount(rook_mask)   = 102,400 entries (offsets [5248, 107648))
// Total storage: 107,648 x 8 bytes = 841 KiB.
extern std::array<MagicEntry, 64> BISHOP_MAGICS;
extern std::array<MagicEntry, 64> ROOK_MAGICS;
extern std::array<Bitboard, 5248 + 102400> SLIDER_TABLE;

// Zobrist hashing keys: XORing the active features of a position produces its 64-bit Key.
// Because XOR is self-inverse (a ^ k ^ k == a), making/unmaking a move updates the key in O(1).
extern std::array<std::array<Key, 64>, 12> ZOBRIST_PIECE; // [Piece (0..11)][Square (0..63)].
extern std::array<Key, 16> ZOBRIST_CASTLING;              // Indexed by 4-bit CastlingRights (0..15).
extern std::array<Key, 8> ZOBRIST_EP;                     // Indexed by en-passant file (0..7).
extern Key ZOBRIST_SIDE;                                  // XORed to flip the side to move (Black vs White).

// Populate all attack, geometry, slider, and Zobrist tables. Must be called once at startup
// before any attack lookup or position hashing (subsequent calls are no-ops).
void init_tables();

// Fast O(1) bishop attack lookup for origin square s and full-board occupancy occ.
//   - BMI2 build: _pext_u64 packs the occupied bits selected by m.mask into a contiguous
//     zero-based index (collision-free; hardware Parallel Bits Extract instruction).
//   - Portable magic bitboard build: (occ & m.mask) isolates inner blockers; multiplying by
//     the pre-searched magic mixes those sparse bits into the top (64 - m.shift) bits; shifting
//     right yields the subtable index. Distinct blocker sets may share an index ("constructive
//     collision") only when they produce the exact same attack bitboard.
inline Bitboard bishop_attacks(Square s, Bitboard occ) {
    const auto& m = BISHOP_MAGICS[s];
#if defined(__BMI2__)
    return SLIDER_TABLE[m.offset + _pext_u64(occ, m.mask)];
#else
    return SLIDER_TABLE[m.offset + (((occ & m.mask) * m.magic) >> m.shift)];
#endif
}

// Fast O(1) rook attack lookup (same PEXT or magic-bitboard indexing as bishop_attacks).
inline Bitboard rook_attacks(Square s, Bitboard occ) {
    const auto& m = ROOK_MAGICS[s];
#if defined(__BMI2__)
    return SLIDER_TABLE[m.offset + _pext_u64(occ, m.mask)];
#else
    return SLIDER_TABLE[m.offset + (((occ & m.mask) * m.magic) >> m.shift)];
#endif
}

// Queen attacks are simply the union of diagonal (bishop) and orthogonal (rook) rays.
inline Bitboard queen_attacks(Square s, Bitboard occ) {
    return bishop_attacks(s, occ) | rook_attacks(s, occ);
}

// Unified attack lookup for non-pawn pieces (pawns require color and push/capture distinction).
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
