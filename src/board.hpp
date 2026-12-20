#pragma once

// ============================================================================
// board.hpp — Chessboard representation, state history, and move generation API
// ============================================================================
// OpenMOR represents the board using a hybrid dual representation:
//   1. Bitboards (64-bit integers, one per colored piece plus per-color and
//      combined occupancies) for fast setwise operations: attack masks, pawn
//      pushes, pin/checker detection, and iterating over piece sets.
//   2. A 64-entry mailbox array (`Piece mailbox_[64]`) for O(1) square-to-piece
//      lookups without scanning all 12 bitboards.
//
// Both representations are kept strictly synchronized through the private
// mutators `put_piece`, `remove_piece`, and `move_piece`, which also maintain
// incremental Zobrist hash keys (`zobrist_` and `pawn_key_`).
//
// Move generation is split into:
//   - Pseudo-legal generation (`generate_pseudo_legal`, `generate_quiet_checks`):
//     respects each piece's movement rules without filtering self-check (except
//     castling, which verifies the king does not start in, pass through, or
//     land in check).
//   - Legality filtering (`is_legal`, `generate_legal`): validates king safety
//     against precomputed checkers, pinned pieces, and the en passant rank-pin
//     edge case.
// ============================================================================

#include "attacks.hpp"
#include <string>
#include <vector>

namespace openmor {

// Fixed-capacity stack-allocated container for generated moves.
// Using a raw array sized to MAX_MOVES (256, above the maximum legal moves in
// any reachable chess position) avoids heap allocation inside the search tree.
struct MoveList {
    Move moves[MAX_MOVES];
    int count = 0;

    void push(Move m) { moves[count++] = m; }
    // Pointer iterators allow range-based for loops: `for (Move m : list)`.
    Move* begin() { return moves; }
    Move* end() { return moves + count; }
    const Move* begin() const { return moves; }
    const Move* end() const { return moves + count; }
    int size() const { return count; }
};

// State snapshot pushed onto `Board::history_` on every `make_move`/`make_null_move`.
//
// Two categories of data live here with different lifetimes:
//   - Pre-move irreversible state (`captured`, `ep_sq`, `castling`, `halfmove`,
//     `zobrist`, `pawn_key`): saved BEFORE the move mutates the board so
//     `unmake_move` can restore them in O(1) without inverting lossy transitions
//     (e.g., lost castling rights or a reset halfmove clock).
//   - Post-move attack cache (`checkers`, `blockers`, `pinners`): computed
//     AFTER the move via `update_check_info` so the current position can query
//     check status, pins, and discovered-check candidates in O(1).
struct StateInfo {
    Piece captured = NO_PIECE;           // Captured piece (or enemy pawn for en passant)
    Square ep_sq = SQ_NONE;              // Previous en passant target square (before move)
    uint8_t castling = NO_CASTLING;      // Previous 4-bit castling rights mask (WHITE_OO..BLACK_OOO)
    int halfmove = 0;                    // Previous halfmove clock for the 50-move / repetition window
    Key zobrist = 0;                     // Previous full position Zobrist hash
    Key pawn_key = 0;                    // Previous pawn-only Zobrist hash (for pawn-structure caches)
    Bitboard checkers = 0;               // Enemy pieces currently giving check to `side_`'s king
    std::array<Bitboard, 2> blockers{};  // Per color c: sole pieces (either color) between king(c) and an enemy slider
    std::array<Bitboard, 2> pinners{};   // Per color c: enemy sliders pinning a friendly piece in `blockers[c]`
};

// Selects which subset of moves `generate_pseudo_legal` / `generate_legal` emits.
enum GenType {
    GEN_ALL,       // All moves (captures, promotions, castling, and quiet moves)
    GEN_CAPTURES,  // Captures, en passant, queen promotions, and knight push-promotions
    GEN_QUIETS     // Non-capturing moves, castling, and non-capture underpromotions (N/B/R)
};

class Board {
public:
    // Standard starting position in Forsyth–Edwards Notation (FEN).
    static constexpr const char* STARTPOS_FEN =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    // Initializes attack/Zobrist tables (idempotent), reserves history storage, and loads STARTPOS_FEN.
    Board();

    // Parse a FEN string (4 required fields + optional halfmove/fullmove clocks) and initialize state.
    bool set_fen(const std::string& fen);
    // Serialize the current position back to a standard 6-field FEN string.
    std::string fen() const;

    // --- Scalar position state accessors ---
    Color side_to_move() const { return side_; }
    Square ep_square() const { return ep_sq_; }
    uint8_t castling_rights() const { return castling_; }
    int halfmove_clock() const { return halfmove_; }   // Plies since last pawn move or capture
    int fullmove_number() const { return fullmove_; }  // Increments after each Black move
    int game_ply() const { return game_ply_; }         // Total plies played since `set_fen`
    Key key() const { return zobrist_; }               // Full 64-bit Zobrist hash of current position
    Key pawn_key() const { return pawn_key_; }         // 64-bit Zobrist hash of pawns only

    // --- Mailbox queries (O(1) square-to-piece lookup) ---
    Piece piece_on(Square s) const { return mailbox_[s]; }
    bool is_empty(Square s) const { return mailbox_[s] == NO_PIECE; }

    // --- Bitboard queries ---
    Bitboard pieces(Piece p) const { return pieces_[p]; }
    Bitboard pieces(Color c) const { return occ_[c]; }
    Bitboard occupied() const { return occ_[2]; }      // Union of White and Black occupancies
    Bitboard pieces(Color c, PieceType pt) const { return pieces_[make_piece(c, pt)]; }
    // Variadic fold combining bitboards for multiple piece types of color `c`
    // (e.g., `pieces(them, ROOK, QUEEN)` for orthogonal sliders).
    template<typename... Pts>
    Bitboard pieces(Color c, PieceType pt, Pts... pts) const {
        return pieces(c, pt) | pieces(c, pts...);
    }

    // --- King and cached check/pin queries ---
    // Each side always has exactly one king, so `lsb` extracts its square index directly.
    Square king_sq(Color c) const { return lsb(pieces(c, KING)); }
    Bitboard checkers() const { return history_.back().checkers; }
    bool in_check() const { return history_.back().checkers != 0; }
    // Note: `blockers_for(c)` may contain enemy pieces too; friendly blockers are pinned
    // to king(c), while enemy blockers are discovered-check candidates when `~c` moves them.
    Bitboard blockers_for(Color c) const { return history_.back().blockers[c]; }
    Bitboard pinners_for(Color c) const { return history_.back().pinners[c]; }

    // --- Attack queries (using arbitrary occupancy `occ` for X-ray / post-move checks) ---
    // Returns all attackers of both colors on square `s` given occupancy `occ`.
    Bitboard attackers_to(Square s, Bitboard occ) const;
    // Returns only attackers of color `attacker_color` on square `s` given occupancy `occ`.
    Bitboard attackers_to(Square s, Bitboard occ, Color attacker_color) const;
    // Convenience check against the live board occupancy `occ_[2]`.
    bool is_square_attacked(Square s, Color by) const {
        return attackers_to(s, occ_[2], by) != 0;
    }

    // --- Move generation and validation ---
    // Appends pseudo-legal moves (piece-legal, king safety unchecked except castling).
    void generate_pseudo_legal(MoveList& list, GenType type = GEN_ALL) const;
    // Generates pseudo-legal moves and filters each through `is_legal`.
    void generate_legal(MoveList& list, GenType type = GEN_ALL) const;
    // Generates pseudo-legal quiet non-promoting moves delivering direct or discovered check.
    void generate_quiet_checks(MoveList& list) const;
    // Validates move encoding and geometric legality against current pieces (ignores king safety).
    bool is_pseudo_legal(Move m) const;
    // Checks king safety for an already pseudo-legal move (pins, checks, castling, EP rank pin).
    bool is_legal(Move m) const;

    // --- State transitions (make/unmake must be strictly paired in LIFO order) ---
    void make_move(Move m);
    void unmake_move(Move m);
    // Null move: passes the turn without moving any piece (used for null-move pruning).
    void make_null_move();
    void unmake_null_move();

    // --- Tactical queries ---
    // Tests whether `m` checks the opponent king without modifying the board.
    bool gives_check(Move m) const;
    // Static Exchange Evaluation: returns true if the capture/recapture sequence on `m`'s
    // target square yields a net material gain >= `threshold` centipawns for the mover.
    bool see_ge(Move m, int threshold) const;

    // --- Draw and material helpers ---
    // Checks repetition within the current halfmove window: returns true on 2-fold repetition
    // strictly inside search (`d <= draw_ply_limit`) or 3-fold across prior game history.
    bool is_repetition(int draw_ply_limit = 0) const;
    // Returns true for basic insufficient-material draws (no pawns/R/Q, <=1 minor each or NN vs bare K).
    bool is_material_draw() const;
    // Used to guard null-move pruning against zugzwang in pure king-and-pawn endgames.
    bool has_non_pawn_material(Color c) const;

    // Total non-pawn material for color `c` in centipawns (N=320, B=335, R=500, Q=950).
    int non_pawn_material(Color c) const;
    // Tapered-evaluation game phase scaled to [0, 256]: 256 = full material, 0 = pure endgame.
    int phase_256() const;

    // --- Utilities ---
    // Parses a UCI coordinate string (e.g., "e2e4", "e7e8q") by matching against legal moves.
    Move parse_uci_move(const std::string& uci) const;
    // Counts total legal leaf nodes at exactly `depth` plies (for validating move generation).
    uint64_t perft(int depth);

private:
    // --- Dual board representation ---
    std::array<Bitboard, PIECE_NB> pieces_{};  // Bitboards indexed by Piece (W_PAWN..B_KING)
    std::array<Bitboard, 3> occ_{};            // [0] = WHITE, [1] = BLACK, [2] = both colors
    std::array<Piece, 64> mailbox_{};          // Square -> Piece (NO_PIECE if empty)

    // --- Dynamic position state ---
    Color side_ = WHITE;                       // Side currently to move
    Square ep_sq_ = SQ_NONE;                   // En passant target square, if last move was a double pawn push
    uint8_t castling_ = NO_CASTLING;           // 4-bit castling rights mask
    int halfmove_ = 0;                         // Halfmove clock (resets on pawn move, capture, or null move)
    int fullmove_ = 1;                         // Fullmove counter starting at 1
    int game_ply_ = 0;                         // Plies elapsed since `set_fen`
    Key zobrist_ = 0;                          // Incrementally maintained full position hash
    Key pawn_key_ = 0;                         // Incrementally maintained pawn-only hash

    // Stack of StateInfo snapshots: `history_[0]` is the root position from `set_fen`,
    // and each `make_move`/`make_null_move` pushes one entry popped by `unmake_*`.
    std::vector<StateInfo> history_;

    // --- Internal helpers maintaining dual-representation and Zobrist invariants ---
    void clear();
    void put_piece(Piece p, Square s);         // Place piece `p` onto empty square `s`
    void remove_piece(Square s);               // Remove piece currently occupying square `s`
    void move_piece(Square from, Square to);   // Relocate piece from `from` to empty square `to`
    void update_check_info(StateInfo& st) const; // Recompute checkers, blockers, and pinners
    bool has_legal_ep() const;                 // True if `ep_sq_` has at least one attacking friendly pawn
};

} // namespace openmor
