#include "board.hpp"
#include <sstream>

// ============================================================================
// board.cpp — Implementation of board state, attacks, move generation, and SEE
// ============================================================================
// Sections in this file:
//   1. File-local helpers: castling rights mask, FEN char mapping, promotions
//   2. Board lifecycle and dual-representation mutators (bitboard + mailbox +
//      incremental Zobrist hashing)
//   3. En passant hash helper and check/pin/blocker cache (`update_check_info`)
//   4. FEN parsing and serialization
//   5. Reverse-lookup attack queries (`attackers_to`)
//   6. Pseudo-legal move generation and quiet-check generation
//   7. Legality and pseudo-legality validation
//   8. Make/unmake move and null-move state transitions
//   9. Check detection (`gives_check`) and Static Exchange Evaluation (`see_ge`)
//  10. Repetition, material/phase evaluation helpers, UCI parsing, and `perft`
// ============================================================================

namespace openmor {

namespace {

// ----------------------------------------------------------------------------
// Castling rights update mask (indexed by square 0..63 = A1..H8).
// Rights bit encoding (see types.hpp):
//   bit 0 (1) = WHITE_OO,  bit 1 (2) = WHITE_OOO,
//   bit 2 (4) = BLACK_OO,  bit 3 (8) = BLACK_OOO,  all = 15 (0b1111).
//
// In `make_move`, doing `castling_ &= CASTLING_MASK[from] & CASTLING_MASK[to]`
// strips rights in O(1) without branches:
//   - Moving a king off E1/E8 clears both rights for that color (12 = 0b1100, 3 = 0b0011).
//   - Moving OR capturing a rook on A1/H1/A8/H8 clears that side's right:
//       A1 (0) -> 13 (0b1101, clears WHITE_OOO)   H1 (7)  -> 14 (0b1110, clears WHITE_OO)
//       A8 (56)->  7 (0b0111, clears BLACK_OOO)   H8 (63) -> 11 (0b1011, clears BLACK_OO)
//   - Every other square holds 15 (0b1111), leaving all castling bits intact.
// ----------------------------------------------------------------------------
constexpr uint8_t CASTLING_MASK[64] = {
    13, 15, 15, 15, 12, 15, 15, 14,  // Rank 1: A1=13, E1=12, H1=14
    15, 15, 15, 15, 15, 15, 15, 15,  // Rank 2
    15, 15, 15, 15, 15, 15, 15, 15,  // Rank 3
    15, 15, 15, 15, 15, 15, 15, 15,  // Rank 4
    15, 15, 15, 15, 15, 15, 15, 15,  // Rank 5
    15, 15, 15, 15, 15, 15, 15, 15,  // Rank 6
    15, 15, 15, 15, 15, 15, 15, 15,  // Rank 7
     7, 15, 15, 15,  3, 15, 15, 11   // Rank 8: A8=7,  E8=3,  H8=11
};

// Map a FEN piece character ('P'..'K' for White, 'p'..'k' for Black) to `Piece`.
Piece char_to_piece(char ch) {
    switch (ch) {
        case 'P': return W_PAWN;   case 'N': return W_KNIGHT;
        case 'B': return W_BISHOP; case 'R': return W_ROOK;
        case 'Q': return W_QUEEN;  case 'K': return W_KING;
        case 'p': return B_PAWN;   case 'n': return B_KNIGHT;
        case 'b': return B_BISHOP; case 'r': return B_ROOK;
        case 'q': return B_QUEEN;  case 'k': return B_KING;
        default:  return NO_PIECE;
    }
}

// Inverse mapping indexed by `Piece` (0..5 White, 6..11 Black, 12 NO_PIECE).
char piece_to_char(Piece p) {
    constexpr const char* s = "PNBRQKpnbrqk.";
    return s[p];
}

// Emit pawn promotion moves for the given (from, to) move, filtered by `GenType`.
// Queen promotions (and all capture-promotions) are treated as tactical moves in
// `GEN_CAPTURES`, while quiet underpromotions live in `GEN_QUIETS`.
void push_promotions(MoveList& list, Square from, Square to, bool cap, GenType type) {
    if (type == GEN_QUIETS) {
        // Non-capture underpromotions only; queen promotion is emitted under GEN_CAPTURES.
        if (!cap) {
            list.push(make_move(from, to, MF_PROMO_N));
            list.push(make_move(from, to, MF_PROMO_B));
            list.push(make_move(from, to, MF_PROMO_R));
        }
        return;
    }
    if (cap) {
        // Capture-promotions: emit queen first (most likely best move), then underpromotions.
        list.push(make_move(from, to, MF_CAP_PROMO_Q));
        list.push(make_move(from, to, MF_CAP_PROMO_N));
        list.push(make_move(from, to, MF_CAP_PROMO_R));
        list.push(make_move(from, to, MF_CAP_PROMO_B));
    } else {
        list.push(make_move(from, to, MF_PROMO_Q));
        if (type == GEN_ALL) {
            list.push(make_move(from, to, MF_PROMO_N));
            list.push(make_move(from, to, MF_PROMO_R));
            list.push(make_move(from, to, MF_PROMO_B));
        } else {
            // In GEN_CAPTURES, also emit quiet knight promotion to catch tactical forks/mates.
            // Note: MF_PROMO_N is therefore emitted by both GEN_CAPTURES and GEN_QUIETS.
            list.push(make_move(from, to, MF_PROMO_N));
        }
    }
}

} // namespace

// Ensure attack/Zobrist lookup tables exist, pre-allocate history to avoid
// reallocations during deep searches, and load the standard initial position.
Board::Board() {
    init_tables();
    history_.reserve(1024);
    set_fen(STARTPOS_FEN);
}

// Reset every bitboard, mailbox slot, scalar counter, hash key, and history stack.
void Board::clear() {
    pieces_.fill(0);
    occ_.fill(0);
    mailbox_.fill(NO_PIECE);
    side_ = WHITE;
    ep_sq_ = SQ_NONE;
    castling_ = NO_CASTLING;
    halfmove_ = 0;
    fullmove_ = 1;
    game_ply_ = 0;
    zobrist_ = 0;
    pawn_key_ = 0;
    history_.clear();
}

// Place piece `p` onto EMPTY square `s`.
// Updates all three bitboard layers (piece-specific, per-color, combined), the
// mailbox array, and incrementally XORs the piece-square Zobrist key. Because
// XOR is its own inverse, `put_piece` and `remove_piece` share the exact same
// hash update formula.
void Board::put_piece(Piece p, Square s) {
    Bitboard b = sq_bb(s);
    Color c = piece_color(p);
    pieces_[p] |= b;
    occ_[c] |= b;
    occ_[2] |= b;
    mailbox_[s] = p;
    zobrist_ ^= ZOBRIST_PIECE[p][s];
    if (piece_type(p) == PAWN) pawn_key_ ^= ZOBRIST_PIECE[p][s];
}

// Remove the piece currently occupying square `s` (caller ensures `s` is non-empty).
// XOR toggles the bit off in each bitboard layer and removes the same Zobrist
// key that `put_piece` XORed in, restoring both hashes incrementally.
void Board::remove_piece(Square s) {
    Piece p = mailbox_[s];
    Bitboard b = sq_bb(s);
    Color c = piece_color(p);
    pieces_[p] ^= b;
    occ_[c] ^= b;
    occ_[2] ^= b;
    mailbox_[s] = NO_PIECE;
    zobrist_ ^= ZOBRIST_PIECE[p][s];
    if (piece_type(p) == PAWN) pawn_key_ ^= ZOBRIST_PIECE[p][s];
}

// Move a piece from occupied square `from` to EMPTY square `to`.
// Combining both bits into `fb` clears `from` and sets `to` in a single XOR per
// bitboard, and XORing both piece-square keys updates `zobrist_`/`pawn_key_`
// without a separate remove + put cycle. (Callers must remove any captured
// piece on `to` first.)
void Board::move_piece(Square from, Square to) {
    Piece p = mailbox_[from];
    Bitboard fb = sq_bb(from) | sq_bb(to);
    Color c = piece_color(p);
    pieces_[p] ^= fb;
    occ_[c] ^= fb;
    occ_[2] ^= fb;
    mailbox_[from] = NO_PIECE;
    mailbox_[to] = p;
    zobrist_ ^= ZOBRIST_PIECE[p][from] ^ ZOBRIST_PIECE[p][to];
    if (piece_type(p) == PAWN) pawn_key_ ^= ZOBRIST_PIECE[p][from] ^ ZOBRIST_PIECE[p][to];
}

// Returns true when `ep_sq_` is set and at least one pawn belonging to `side_`
// attacks it (using reverse lookup: an enemy pawn standing on `ep_sq_` would
// attack those same friendly pawn squares).
// Used solely for Zobrist hashing: a double pawn push with no adjacent enemy
// pawn cannot actually be captured en passant, so omitting `ZOBRIST_EP` lets
// transposition lookups match identical positions reached without a double push.
// Note: this tests geometric pawn availability only, not whether the en passant
// capture would leave the king in check.
bool Board::has_legal_ep() const {
    if (ep_sq_ == SQ_NONE) return false;
    return (PAWN_ATTACKS[~side_][ep_sq_] & pieces(side_, PAWN)) != 0;
}

// Recompute `st.checkers`, `st.blockers[0..1]`, and `st.pinners[0..1]` for the
// current board state. Called after every `set_fen` and `make_move`.
//
// How sniper/blocker detection works:
//   1. Query sliding attacks from king `ksq` on an EMPTY board (`occ = 0`) and
//      intersect with enemy sliders of matching direction (rook/queen or
//      bishop/queen). Any hit is a "sniper" aligned orthogonally or diagonally
//      with `ksq`, regardless of intervening pieces.
//   2. For each sniper, mask `BETWEEN_BB[ksq][sniper]` (strictly between the
//      two squares) with total occupancy `occ_[2]`.
//   3. If `between` has EXACTLY one bit (`between && !more_than_one(between)`),
//      that lone piece blocks the slider from checking `ksq`:
//        - It is added to `st.blockers[c]` whether friendly or enemy.
//          * If friendly (`between & occ_[c]`): it is PINNED to `c`'s king, so
//            `sniper` is recorded in `st.pinners[c]`.
//          * If enemy (`between & occ_[them]`): moving it off the line creates
//            a DISCOVERED CHECK against `c`'s king (reused directly by
//            `generate_quiet_checks` and `gives_check`).
void Board::update_check_info(StateInfo& st) const {
    Square wksq = king_sq(WHITE);
    Square bksq = king_sq(BLACK);
    // Direct checks against the side currently to move (considering real occupancy).
    st.checkers = attackers_to(king_sq(side_), occ_[2], ~side_);

    for (int ci = 0; ci < 2; ++ci) {
        Color c = Color(ci);
        Color them = ~c;
        Square ksq = (c == WHITE) ? wksq : bksq;
        st.blockers[c] = 0;
        st.pinners[c] = 0;

        // Empty-board rays find every aligned enemy slider in O(1) per slider type.
        Bitboard snipers =
            ((rook_attacks(ksq, 0) & pieces(them, ROOK, QUEEN)) |
             (bishop_attacks(ksq, 0) & pieces(them, BISHOP, QUEEN)));

        while (snipers) {
            Square sniper = pop_lsb(snipers);
            Bitboard between = BETWEEN_BB[ksq][sniper] & occ_[2];
            // `x && !(x & (x - 1))` holds iff popcount(x) == 1 (sole blocker on the ray).
            if (between && !more_than_one(between)) {
                st.blockers[c] |= between;
                if (between & occ_[c]) {
                    st.pinners[c] |= sq_bb(sniper);
                }
            }
        }
    }
}

// Parse a FEN string into internal board state, validating placement integrity
// and both kings' presence. Returns false if the string is malformed.
// FEN fields: <piece placement> <side to move> <castling> <en passant> [halfmove] [fullmove]
bool Board::set_fen(const std::string& fen_str) {
    clear();
    std::istringstream ss(fen_str);
    std::string placement, stm, castle, ep;
    if (!(ss >> placement >> stm >> castle >> ep)) return false;

    // Field 1: piece placement starts at rank 8 (index 7), file a (index 0).
    int rank = 7, file = 0;
    for (char ch : placement) {
        if (ch == '/') {
            if (file != 8) return false;  // Each rank must total exactly 8 squares.
            --rank;
            file = 0;
        } else if (ch >= '1' && ch <= '8') {
            file += ch - '0';             // Digit skips that many empty squares.
        } else {
            Piece p = char_to_piece(ch);
            if (p == NO_PIECE || rank < 0 || file >= 8) return false;
            put_piece(p, make_square(file, rank));
            ++file;
        }
    }
    // Must end right after filling rank 1 (index 0) across all 8 files.
    if (rank != 0 || file != 8) return false;
    // Both sides must have a king so `king_sq()` is always valid.
    if (!pieces(WHITE, KING) || !pieces(BLACK, KING)) return false;

    // Field 2: side to move ("w" or "b"). ZOBRIST_SIDE encodes Black to move.
    side_ = (stm == "b") ? BLACK : WHITE;
    if (side_ == BLACK) zobrist_ ^= ZOBRIST_SIDE;

    // Field 3: castling availability flags ("KQkq" subset or "-").
    if (castle != "-") {
        for (char ch : castle) {
            if (ch == 'K') castling_ |= WHITE_OO;
            else if (ch == 'Q') castling_ |= WHITE_OOO;
            else if (ch == 'k') castling_ |= BLACK_OO;
            else if (ch == 'q') castling_ |= BLACK_OOO;
        }
    }
    zobrist_ ^= ZOBRIST_CASTLING[castling_];

    // Field 4: en passant target square (square skipped by a double pawn push, or "-").
    // Hash only its file and only when a friendly pawn can geometrically capture onto it.
    if (ep != "-") {
        ep_sq_ = str_to_square(ep);
        if (ep_sq_ != SQ_NONE && has_legal_ep()) {
            zobrist_ ^= ZOBRIST_EP[file_of(ep_sq_)];
        }
    }

    // Fields 5 & 6: optional halfmove clock and fullmove counter (default 0 and 1).
    if (!(ss >> halfmove_)) halfmove_ = 0;
    if (!(ss >> fullmove_)) fullmove_ = 1;

    // Push the initial root StateInfo snapshot and populate check/pin caches.
    StateInfo st;
    st.ep_sq = ep_sq_;
    st.castling = castling_;
    st.halfmove = halfmove_;
    st.zobrist = zobrist_;
    st.pawn_key = pawn_key_;
    update_check_info(st);
    history_.push_back(st);
    return true;
}

// Serialize the live board state back into canonical 6-field FEN format.
std::string Board::fen() const {
    std::string out;
    // Traverse ranks top-down (8 -> 1) and files left-to-right (a -> h).
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = mailbox_[make_square(f, r)];
            if (p == NO_PIECE) {
                ++empty;
            } else {
                // Flush any run of consecutive empty squares before writing the piece letter.
                if (empty > 0) {
                    out += char('0' + empty);
                    empty = 0;
                }
                out += piece_to_char(p);
            }
        }
        if (empty > 0) out += char('0' + empty);
        if (r > 0) out += '/';
    }
    out += (side_ == WHITE ? " w " : " b ");
    std::string cs;
    if (castling_ & WHITE_OO) cs += 'K';
    if (castling_ & WHITE_OOO) cs += 'Q';
    if (castling_ & BLACK_OO) cs += 'k';
    if (castling_ & BLACK_OOO) cs += 'q';
    out += (cs.empty() ? "-" : cs) + " ";
    out += (ep_sq_ == SQ_NONE ? "-" : square_to_str(ep_sq_));
    out += " " + std::to_string(halfmove_) + " " + std::to_string(fullmove_);
    return out;
}

// Reverse-lookup attack query: return a bitboard of ALL pieces (both colors)
// attacking square `s` under arbitrary occupancy `occ`.
// Symmetry trick: a piece of type T attacks `s` iff a piece of type T placed on
// `s` attacks that piece's square. Pawn attacks are directional, so we flip the
// pawn color (`PAWN_ATTACKS[BLACK][s]` locates attacking WHITE pawns, and vice versa).
Bitboard Board::attackers_to(Square s, Bitboard occ) const {
    return (PAWN_ATTACKS[BLACK][s] & pieces(WHITE, PAWN)) |
           (PAWN_ATTACKS[WHITE][s] & pieces(BLACK, PAWN)) |
           (KNIGHT_ATTACKS[s] & (pieces(WHITE, KNIGHT) | pieces(BLACK, KNIGHT))) |
           (bishop_attacks(s, occ) & (pieces(WHITE, BISHOP, QUEEN) | pieces(BLACK, BISHOP, QUEEN))) |
           (rook_attacks(s, occ) & (pieces(WHITE, ROOK, QUEEN) | pieces(BLACK, ROOK, QUEEN))) |
           (KING_ATTACKS[s] & (pieces(WHITE, KING) | pieces(BLACK, KING)));
}

// Same reverse-lookup attack query restricted to attackers of color `by`.
// Passing a custom `occ` (e.g., removing the king or an en passant pawn pair)
// allows testing X-ray attacks without mutating the board.
Bitboard Board::attackers_to(Square s, Bitboard occ, Color by) const {
    return (PAWN_ATTACKS[~by][s] & pieces(by, PAWN)) |
           (KNIGHT_ATTACKS[s] & pieces(by, KNIGHT)) |
           (bishop_attacks(s, occ) & pieces(by, BISHOP, QUEEN)) |
           (rook_attacks(s, occ) & pieces(by, ROOK, QUEEN)) |
           (KING_ATTACKS[s] & pieces(by, KING));
}

// Generate all pseudo-legal moves matching `type` (`GEN_ALL`, `GEN_CAPTURES`, `GEN_QUIETS`).
// "Pseudo-legal" means each move obeys its piece's movement rules and does not
// land on a friendly piece, but king safety is NOT verified here (except for
// castling, which checks in-check and attacked transit/destination squares).
// Callers needing strictly legal moves use `generate_legal` or filter with `is_legal`.
void Board::generate_pseudo_legal(MoveList& list, GenType type) const {
    Color us = side_;
    Color them = ~us;
    Bitboard empty = ~occ_[2];
    Bitboard enemies = occ_[them];
    // Allowed destination mask for non-pawn pieces and king.
    Bitboard target_mask = (type == GEN_CAPTURES) ? enemies
                         : (type == GEN_QUIETS)   ? empty
                                                  : ~occ_[us];

    // --- Pawns ---
    // Partition pawns into promoting (7th rank for White, 2nd for Black) and
    // non-promoting so regular pushes/captures never overlap promotion handling.
    Bitboard pawns = pieces(us, PAWN);
    Bitboard promo_rank = (us == WHITE) ? RANK_7 : RANK_2;
    Bitboard non_promo_pawns = pawns & ~promo_rank;
    Bitboard promo_pawns = pawns & promo_rank;
    int push = (us == WHITE) ? 8 : -8;  // Square index delta for one rank forward.

    // Quiet pawn pushes (single and double)
    if (type != GEN_CAPTURES) {
        Bitboard single_pushes = (us == WHITE ? shift<8>(non_promo_pawns) : shift<-8>(non_promo_pawns)) & empty;
        // Double pushes shift only pawns that reached rank 3 (White) / rank 6 (Black)
        // via an empty square, guaranteeing both start rank and intermediate square are valid.
        Bitboard rank3 = (us == WHITE) ? RANK_3 : RANK_6;
        Bitboard double_pushes = (us == WHITE ? shift<8>(single_pushes & rank3) : shift<-8>(single_pushes & rank3)) & empty;

        Bitboard sp = single_pushes;
        while (sp) {
            Square to = pop_lsb(sp);
            list.push(openmor::make_move(Square(to - push), to, MF_QUIET));
        }
        Bitboard dp = double_pushes;
        while (dp) {
            Square to = pop_lsb(dp);
            list.push(openmor::make_move(Square(to - 2 * push), to, MF_DOUBLE_PAWN));
        }
    }

    // Pawn captures (non-promoting) and en passant
    if (type != GEN_QUIETS) {
        // `shift<±7>` / `shift<±9>` mask out FILE_A / FILE_H inside bitboard.hpp to prevent wrap-around.
        Bitboard cap_left = (us == WHITE ? shift<7>(non_promo_pawns) : shift<-9>(non_promo_pawns)) & enemies;
        Bitboard cap_right = (us == WHITE ? shift<9>(non_promo_pawns) : shift<-7>(non_promo_pawns)) & enemies;
        int d_left = (us == WHITE) ? 7 : -9;
        int d_right = (us == WHITE) ? 9 : -7;

        while (cap_left) {
            Square to = pop_lsb(cap_left);
            list.push(openmor::make_move(Square(to - d_left), to, MF_CAPTURE));
        }
        while (cap_right) {
            Square to = pop_lsb(cap_right);
            list.push(openmor::make_move(Square(to - d_right), to, MF_CAPTURE));
        }

        // En passant: reverse-lookup finds friendly pawns attacking `ep_sq_`.
        // The rare horizontal rank-pin edge case (removing two pawns at once)
        // is filtered out later by `is_legal`.
        if (ep_sq_ != SQ_NONE) {
            Bitboard ep_attackers = non_promo_pawns & PAWN_ATTACKS[them][ep_sq_];
            while (ep_attackers) {
                Square from = pop_lsb(ep_attackers);
                list.push(openmor::make_move(from, ep_sq_, MF_EP_CAPTURE));
            }
        }
    }

    // Promotions (from rank 7 for White / rank 2 for Black)
    if (promo_pawns) {
        // Push-promotions are always generated here; `push_promotions` filters
        // queen vs underpromotions according to `type`.
        Bitboard p_push = (us == WHITE ? shift<8>(promo_pawns) : shift<-8>(promo_pawns)) & empty;
        while (p_push) {
            Square to = pop_lsb(p_push);
            push_promotions(list, Square(to - push), to, false, type);
        }
        if (type != GEN_QUIETS) {
            Bitboard p_left = (us == WHITE ? shift<7>(promo_pawns) : shift<-9>(promo_pawns)) & enemies;
            Bitboard p_right = (us == WHITE ? shift<9>(promo_pawns) : shift<-7>(promo_pawns)) & enemies;
            int d_left = (us == WHITE) ? 7 : -9;
            int d_right = (us == WHITE) ? 9 : -7;
            while (p_left) {
                Square to = pop_lsb(p_left);
                push_promotions(list, Square(to - d_left), to, true, type);
            }
            while (p_right) {
                Square to = pop_lsb(p_right);
                push_promotions(list, Square(to - d_right), to, true, type);
            }
        }
    }

    // --- Knights --- (leapers use precomputed 64-entry attack tables)
    Bitboard knights = pieces(us, KNIGHT);
    while (knights) {
        Square from = pop_lsb(knights);
        Bitboard att = KNIGHT_ATTACKS[from] & target_mask;
        while (att) {
            Square to = pop_lsb(att);
            list.push(openmor::make_move(from, to, (enemies & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
        }
    }

    // --- Bishops --- (diagonal sliding lookup via PEXT or magic bitboards)
    Bitboard bishops = pieces(us, BISHOP);
    while (bishops) {
        Square from = pop_lsb(bishops);
        Bitboard att = bishop_attacks(from, occ_[2]) & target_mask;
        while (att) {
            Square to = pop_lsb(att);
            list.push(openmor::make_move(from, to, (enemies & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
        }
    }

    // --- Rooks --- (orthogonal sliding lookup via PEXT or magic bitboards)
    Bitboard rooks = pieces(us, ROOK);
    while (rooks) {
        Square from = pop_lsb(rooks);
        Bitboard att = rook_attacks(from, occ_[2]) & target_mask;
        while (att) {
            Square to = pop_lsb(att);
            list.push(openmor::make_move(from, to, (enemies & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
        }
    }

    // --- Queens --- (union of bishop and rook sliding attacks)
    Bitboard queens = pieces(us, QUEEN);
    while (queens) {
        Square from = pop_lsb(queens);
        Bitboard att = queen_attacks(from, occ_[2]) & target_mask;
        while (att) {
            Square to = pop_lsb(att);
            list.push(openmor::make_move(from, to, (enemies & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
        }
    }

    // --- King --- (normal 1-square moves; self-check filtered by `is_legal`)
    Square ksq = king_sq(us);
    Bitboard katt = KING_ATTACKS[ksq] & target_mask;
    while (katt) {
        Square to = pop_lsb(katt);
        list.push(openmor::make_move(ksq, to, (enemies & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
    }

    // --- Castling --- (quiet move; disallowed while in check)
    // Checks: castling right bit still intact, all squares between king and rook
    // empty (including B1/B8 for queenside, since the rook crosses it), and neither
    // the king's transit square (F/D) nor destination square (G/C) attacked.
    if (type != GEN_CAPTURES && !in_check()) {
        if (us == WHITE) {
            if ((castling_ & WHITE_OO) && !(occ_[2] & (sq_bb(SQ_F1) | sq_bb(SQ_G1)))) {
                if (!is_square_attacked(SQ_F1, BLACK) && !is_square_attacked(SQ_G1, BLACK))
                    list.push(openmor::make_move(SQ_E1, SQ_G1, MF_KING_CASTLE));
            }
            if ((castling_ & WHITE_OOO) && !(occ_[2] & (sq_bb(SQ_D1) | sq_bb(SQ_C1) | sq_bb(SQ_B1)))) {
                if (!is_square_attacked(SQ_D1, BLACK) && !is_square_attacked(SQ_C1, BLACK))
                    list.push(openmor::make_move(SQ_E1, SQ_C1, MF_QUEEN_CASTLE));
            }
        } else {
            if ((castling_ & BLACK_OO) && !(occ_[2] & (sq_bb(SQ_F8) | sq_bb(SQ_G8)))) {
                if (!is_square_attacked(SQ_F8, WHITE) && !is_square_attacked(SQ_G8, WHITE))
                    list.push(openmor::make_move(SQ_E8, SQ_G8, MF_KING_CASTLE));
            }
            if ((castling_ & BLACK_OOO) && !(occ_[2] & (sq_bb(SQ_D8) | sq_bb(SQ_C8) | sq_bb(SQ_B8)))) {
                if (!is_square_attacked(SQ_D8, WHITE) && !is_square_attacked(SQ_C8, WHITE))
                    list.push(openmor::make_move(SQ_E8, SQ_C8, MF_QUEEN_CASTLE));
            }
        }
    }
}

// Generate only pseudo-legal quiet, non-promoting moves that deliver direct or
// discovered check, avoiding generating and filtering the full quiet move list
// (typically used in quiescence search at ply 0 to keep tactical checking lines).
// Callers must still filter results through `is_legal`. Castling and promotions
// are intentionally omitted here.
void Board::generate_quiet_checks(MoveList& list) const {
    Color us = side_;
    Color them = ~us;
    Square ksq = king_sq(them);
    Bitboard empty = ~occ_[2];

    // --- Direct pawn checks (non-promoting) ---
    // Exclude the back rank so promotions are not duplicated as quiet pawn checks.
    Bitboard promo_rank_dest = (us == WHITE) ? RANK_8 : RANK_1;
    // Empty squares from which one of our pawns would attack the enemy king.
    Bitboard p_chk_sq = PAWN_ATTACKS[them][ksq] & empty & ~promo_rank_dest;
    Bitboard our_pawns = pieces(us, PAWN);
    int push = (us == WHITE) ? 8 : -8;

    // Shift checking squares backward 1 rank to find friendly pawns that can push onto them.
    Bitboard single_from = (us == WHITE ? shift<-8>(p_chk_sq) : shift<8>(p_chk_sq)) & our_pawns;
    Bitboard sf = single_from;
    while (sf) {
        Square from = pop_lsb(sf);
        list.push(openmor::make_move(from, Square(from + push), MF_QUIET));
    }

    // Double pawn push checks: intermediate square must be empty and on rank 3 (White) / 6 (Black).
    Bitboard rank3 = (us == WHITE) ? RANK_3 : RANK_6;
    Bitboard dbl_mid = (us == WHITE ? shift<-8>(p_chk_sq) : shift<8>(p_chk_sq)) & empty & rank3;
    Bitboard dbl_from = (us == WHITE ? shift<-8>(dbl_mid) : shift<8>(dbl_mid)) & our_pawns;
    while (dbl_from) {
        Square from = pop_lsb(dbl_from);
        list.push(openmor::make_move(from, Square(from + 2 * push), MF_DOUBLE_PAWN));
    }

    // --- Direct piece checks ---
    // Precompute empty squares from which each piece type attacks `ksq` under live occupancy.
    Bitboard n_targets = KNIGHT_ATTACKS[ksq] & empty;
    Bitboard b_targets = bishop_attacks(ksq, occ_[2]) & empty;
    Bitboard r_targets = rook_attacks(ksq, occ_[2]) & empty;
    Bitboard q_targets = b_targets | r_targets;

    Bitboard knights = pieces(us, KNIGHT);
    while (knights) {
        Square from = pop_lsb(knights);
        Bitboard att = KNIGHT_ATTACKS[from] & n_targets;
        while (att) list.push(openmor::make_move(from, pop_lsb(att), MF_QUIET));
    }
    Bitboard bishops = pieces(us, BISHOP);
    while (bishops) {
        Square from = pop_lsb(bishops);
        Bitboard att = bishop_attacks(from, occ_[2]) & b_targets;
        while (att) list.push(openmor::make_move(from, pop_lsb(att), MF_QUIET));
    }
    Bitboard rooks = pieces(us, ROOK);
    while (rooks) {
        Square from = pop_lsb(rooks);
        Bitboard att = rook_attacks(from, occ_[2]) & r_targets;
        while (att) list.push(openmor::make_move(from, pop_lsb(att), MF_QUIET));
    }
    Bitboard queens = pieces(us, QUEEN);
    while (queens) {
        Square from = pop_lsb(queens);
        Bitboard att = queen_attacks(from, occ_[2]) & q_targets;
        while (att) list.push(openmor::make_move(from, pop_lsb(att), MF_QUIET));
    }

    // --- Discovered checks ---
    // `history_.back().blockers[them] & occ_[us]` contains every friendly piece
    // that is the SOLE blocker between the enemy king `ksq` and one of our sliders.
    // Stepping off `LINE_BB[ksq][from]` reveals that slider's check.
    Bitboard dc = history_.back().blockers[them] & occ_[us];
    while (dc) {
        Square from = pop_lsb(dc);
        PieceType pt = piece_type(mailbox_[from]);
        if (pt == KING) {
            // Our king can uncover check by stepping off the line (legality checked later).
            Bitboard att = KING_ATTACKS[from] & empty & ~LINE_BB[ksq][from];
            while (att) list.push(openmor::make_move(from, pop_lsb(att), MF_QUIET));
        } else if (pt == PAWN) {
            // A pawn moving straight forward only leaves the discovery line if it is
            // on a different file than `ksq` (i.e., blocking a diagonal or rank).
            if (file_of(from) != file_of(ksq)) {
                Square to1 = Square(from + push);
                // Exclude promotion rank and squares in `p_chk_sq` already emitted as direct checks.
                if ((sq_bb(to1) & empty & ~promo_rank_dest) && !(sq_bb(to1) & p_chk_sq)) {
                    list.push(openmor::make_move(from, to1, MF_QUIET));
                    int start_r = (us == WHITE) ? 1 : 6;
                    if (rank_of(from) == start_r) {
                        Square to2 = Square(from + 2 * push);
                        if ((sq_bb(to2) & empty) && !(sq_bb(to2) & p_chk_sq)) {
                            list.push(openmor::make_move(from, to2, MF_DOUBLE_PAWN));
                        }
                    }
                }
            }
        } else {
            // Subtract `direct` so moves that deliver both direct and discovered check aren't duplicated.
            Bitboard direct = (pt == KNIGHT) ? n_targets : (pt == BISHOP) ? b_targets : (pt == ROOK) ? r_targets : q_targets;
            Bitboard att = piece_attacks(pt, from, occ_[2]) & empty & ~LINE_BB[ksq][from] & ~direct;
            while (att) list.push(openmor::make_move(from, pop_lsb(att), MF_QUIET));
        }
    }
}

// Determine whether an ALREADY PSEUDO-LEGAL move leaves our own king safe.
bool Board::is_legal(Move m) const {
    Color us = side_;
    Color them = ~us;
    Square ksq = king_sq(us);
    Square from = move_from(m);
    Square to = move_to(m);

    // Case 1: En passant capture.
    // Why this needs a full post-move attack check instead of `st.blockers[us]`:
    // en passant removes TWO pawns from the same rank (our pawn on `from` and
    // the enemy pawn on `cap_sq`) and places one pawn on `to`. Neither pawn was
    // a sole blocker, so `st.blockers[us]` cannot detect the classic horizontal
    // rank-pin edge case (e.g., White king on a5, pawns on d5/e5, Black rook on h5).
    if (is_ep(m)) {
        int push = (us == WHITE) ? 8 : -8;
        Square cap_sq = Square(to - push);
        Bitboard occ = (occ_[2] ^ sq_bb(from) ^ sq_bb(cap_sq)) | sq_bb(to);
        return !(rook_attacks(ksq, occ) & pieces(them, ROOK, QUEEN)) &&
               !(bishop_attacks(ksq, occ) & pieces(them, BISHOP, QUEEN)) &&
               !(KNIGHT_ATTACKS[ksq] & pieces(them, KNIGHT)) &&
               // Exclude `cap_sq` from enemy pawns because that pawn was just captured.
               !(PAWN_ATTACKS[us][ksq] & (pieces(them, PAWN) ^ sq_bb(cap_sq)));
    }

    // Case 2: King move (including castling).
    if (from == ksq) {
        if (is_castle(m)) {
            if (in_check()) return false;
            // Transit square between E1-G1 (F1), E1-C1 (D1), E8-G8 (F8), or E8-C8 (D8).
            Square mid = Square((int(from) + int(to)) / 2);
            return !is_square_attacked(mid, them) && !is_square_attacked(to, them);
        }
        // Remove the king's old square `ksq` from occupancy so it cannot falsely
        // block an enemy slider's X-ray through `ksq` onto `to`.
        return !attackers_to(to, occ_[2] ^ sq_bb(ksq), them);
    }

    // Case 3: Non-king move while currently in check.
    const StateInfo& st = history_.back();
    if (st.checkers) {
        // Double check: no single non-king move can capture or block two attackers.
        if (more_than_one(st.checkers)) return false;
        // A pinned piece cannot abandon its pin line to answer a different checker.
        if (st.blockers[us] & sq_bb(from)) return false;
        // Legal iff `to` captures the sole checker or interposes strictly between `ksq` and `csq`.
        // (For leapers/pawns, `BETWEEN_BB[ksq][csq]` is 0, so only capture succeeds.)
        Square csq = lsb(st.checkers);
        return (sq_bb(to) & (st.checkers | BETWEEN_BB[ksq][csq])) != 0;
    }

    // Case 4: Non-king move when not in check.
    // Legal iff the piece is not pinned, OR it moves strictly along the pin ray
    // (including capturing the pinner itself).
    return !(st.blockers[us] & sq_bb(from)) || (LINE_BB[ksq][from] & sq_bb(to)) != 0;
}

// Validate that an arbitrary encoded move `m` (e.g., from the transposition table
// or killer/history slots) is geometrically valid in the current position without
// generating the entire move list. Does NOT verify king safety (call `is_legal` next).
bool Board::is_pseudo_legal(Move m) const {
    if (m == MOVE_NONE) return false;
    Color us = side_;
    Square from = move_from(m);
    Square to = move_to(m);
    Piece p = mailbox_[from];

    // Source square must hold a friendly piece; destination cannot hold a friendly piece.
    if (p == NO_PIECE || piece_color(p) != us) return false;
    if (occ_[us] & sq_bb(to)) return false;

    uint16_t flags = move_flags(m);
    PieceType pt = piece_type(p);

    // Castling: king only, not in check, exact home/target squares, right intact, path clear.
    if (flags == MF_KING_CASTLE || flags == MF_QUEEN_CASTLE) {
        if (pt != KING || in_check()) return false;
        if (us == WHITE) {
            if (flags == MF_KING_CASTLE) {
                return from == SQ_E1 && to == SQ_G1 && (castling_ & WHITE_OO) &&
                       !(occ_[2] & (sq_bb(SQ_F1) | sq_bb(SQ_G1)));
            } else {
                return from == SQ_E1 && to == SQ_C1 && (castling_ & WHITE_OOO) &&
                       !(occ_[2] & (sq_bb(SQ_D1) | sq_bb(SQ_C1) | sq_bb(SQ_B1)));
            }
        } else {
            if (flags == MF_KING_CASTLE) {
                return from == SQ_E8 && to == SQ_G8 && (castling_ & BLACK_OO) &&
                       !(occ_[2] & (sq_bb(SQ_F8) | sq_bb(SQ_G8)));
            } else {
                return from == SQ_E8 && to == SQ_C8 && (castling_ & BLACK_OOO) &&
                       !(occ_[2] & (sq_bb(SQ_D8) | sq_bb(SQ_C8) | sq_bb(SQ_B8)));
            }
        }
    }

    // En passant: pawn moving diagonally onto the active `ep_sq_` (destination itself is empty).
    if (flags == MF_EP_CAPTURE) {
        return pt == PAWN && to == ep_sq_ && ep_sq_ != SQ_NONE &&
               (PAWN_ATTACKS[us][from] & sq_bb(to)) != 0;
    }

    // Regular moves: capture flag must agree with whether `to` is occupied.
    bool cap = is_capture(m);
    bool promo = is_promotion(m);
    if (cap != (mailbox_[to] != NO_PIECE)) return false;

    if (pt == PAWN) {
        int push = (us == WHITE) ? 8 : -8;
        int r_from = rank_of(from);
        bool on_promo_rank = (us == WHITE) ? (r_from == 6) : (r_from == 1);
        // Promotion flag must be set iff the pawn is leaving rank 7 (White) / rank 2 (Black).
        if (promo != on_promo_rank) return false;
        if (flags == MF_DOUBLE_PAWN) {
            int start_r = (us == WHITE) ? 1 : 6;
            return r_from == start_r && to == Square(from + 2 * push) &&
                   is_empty(Square(from + push)) && is_empty(to);
        }
        if (cap) {
            return (PAWN_ATTACKS[us][from] & sq_bb(to)) != 0;
        }
        return to == Square(from + push) && is_empty(to);
    }

    // Non-pawns cannot promote or double-push; verify destination lies in piece attack mask.
    if (promo || flags == MF_DOUBLE_PAWN) return false;
    return (piece_attacks(pt, from, occ_[2]) & sq_bb(to)) != 0;
}

// Generate strictly legal moves by filtering `generate_pseudo_legal` through `is_legal`.
void Board::generate_legal(MoveList& list, GenType type) const {
    MoveList pseudo;
    generate_pseudo_legal(pseudo, type);
    for (Move m : pseudo) {
        if (is_legal(m)) list.push(m);
    }
}

// Apply legal move `m` to the board, incrementally updating bitboards, mailbox,
// castling rights, en passant state, clocks, Zobrist hashes, and check/pin caches.
// Must be paired with a matching `unmake_move(m)` in strict LIFO order.
void Board::make_move(Move m) {
    // Snapshot pre-move irreversible fields BEFORE mutating the board so `unmake_move`
    // can restore them directly in O(1).
    StateInfo st;
    st.ep_sq = ep_sq_;
    st.castling = castling_;
    st.halfmove = halfmove_;
    st.zobrist = zobrist_;
    st.pawn_key = pawn_key_;

    Square from = move_from(m);
    Square to = move_to(m);
    Color us = side_;
    Color them = ~us;
    uint16_t flags = move_flags(m);
    Piece moved = mailbox_[from];
    // For en passant, `to` is empty so the captured piece is explicitly the opponent's pawn.
    Piece captured = is_ep(m) ? make_piece(them, PAWN) : mailbox_[to];
    st.captured = captured;

    // Remove the outgoing en passant file key (if it was hashed) and clear `ep_sq_`.
    if (ep_sq_ != SQ_NONE && has_legal_ep()) {
        zobrist_ ^= ZOBRIST_EP[file_of(ep_sq_)];
    }
    ep_sq_ = SQ_NONE;

    // Advance move clocks; pawn moves and captures are irreversible and reset `halfmove_`.
    ++halfmove_;
    ++game_ply_;
    if (us == BLACK) ++fullmove_;

    if (piece_type(moved) == PAWN || captured != NO_PIECE) halfmove_ = 0;

    // Update piece positions on bitboards, mailbox, and piece-square Zobrist keys.
    if (flags == MF_EP_CAPTURE) {
        int push = (us == WHITE) ? 8 : -8;
        Square cap_sq = Square(to - push);  // Captured pawn sits one rank behind `to`.
        remove_piece(cap_sq);
        move_piece(from, to);
    } else if (flags == MF_KING_CASTLE) {
        move_piece(from, to);
        if (us == WHITE) move_piece(SQ_H1, SQ_F1);
        else             move_piece(SQ_H8, SQ_F8);
    } else if (flags == MF_QUEEN_CASTLE) {
        move_piece(from, to);
        if (us == WHITE) move_piece(SQ_A1, SQ_D1);
        else             move_piece(SQ_A8, SQ_D8);
    } else {
        // Remove any captured piece before moving/putting so `to` is guaranteed empty.
        if (captured != NO_PIECE) remove_piece(to);
        if (is_promotion(m)) {
            remove_piece(from);
            put_piece(make_piece(us, promo_type(m)), to);
        } else {
            move_piece(from, to);
        }
        // Double pawn push sets the skipped square as the new en passant target.
        if (flags == MF_DOUBLE_PAWN) {
            int push = (us == WHITE) ? 8 : -8;
            ep_sq_ = Square(from + push);
        }
    }

    // Update castling rights using both `from` (king/rook moved) and `to` (rook captured).
    // If rights changed, XOR out the old key and XOR in the new key.
    uint8_t new_castling = castling_ & CASTLING_MASK[from] & CASTLING_MASK[to];
    if (new_castling != castling_) {
        zobrist_ ^= ZOBRIST_CASTLING[castling_] ^ ZOBRIST_CASTLING[new_castling];
        castling_ = new_castling;
    }

    // Flip side to move and toggle the side-to-move Zobrist bit.
    side_ = them;
    zobrist_ ^= ZOBRIST_SIDE;

    // Hash the new en passant file only if the NEW side to move can geometrically capture onto it.
    if (ep_sq_ != SQ_NONE && has_legal_ep()) {
        zobrist_ ^= ZOBRIST_EP[file_of(ep_sq_)];
    }

    // Populate POST-move checkers/blockers/pinners and commit snapshot onto `history_`.
    update_check_info(st);
    history_.push_back(st);
}

// Revert the most recent `make_move(m)` call, restoring the exact parent position.
void Board::unmake_move(Move m) {
    const StateInfo st = history_.back();
    history_.pop_back();

    side_ = ~side_;
    Color us = side_;
    if (us == BLACK) --fullmove_;
    --game_ply_;

    Square from = move_from(m);
    Square to = move_to(m);
    uint16_t flags = move_flags(m);

    // Reverse piece movements (the Zobrist edits performed inside move/put/remove_piece
    // are overwritten immediately below by restoring `st.zobrist` and `st.pawn_key`).
    if (flags == MF_EP_CAPTURE) {
        move_piece(to, from);
        int push = (us == WHITE) ? 8 : -8;
        put_piece(st.captured, Square(to - push));
    } else if (flags == MF_KING_CASTLE) {
        move_piece(to, from);
        if (us == WHITE) move_piece(SQ_F1, SQ_H1);
        else             move_piece(SQ_F8, SQ_H8);
    } else if (flags == MF_QUEEN_CASTLE) {
        move_piece(to, from);
        if (us == WHITE) move_piece(SQ_D1, SQ_A1);
        else             move_piece(SQ_D8, SQ_A8);
    } else {
        if (is_promotion(m)) {
            remove_piece(to);
            put_piece(make_piece(us, PAWN), from);  // Restore the original pawn on rank 7/2.
        } else {
            move_piece(to, from);
        }
        if (st.captured != NO_PIECE) {
            put_piece(st.captured, to);
        }
    }

    // Restore pre-move irreversible fields and exact hashes in O(1).
    ep_sq_ = st.ep_sq;
    castling_ = st.castling;
    halfmove_ = st.halfmove;
    zobrist_ = st.zobrist;
    pawn_key_ = st.pawn_key;
}

// Pass the turn without moving any piece (used for null-move pruning in search).
// Precondition: caller guarantees the side to move is NOT in check.
void Board::make_null_move() {
    StateInfo st;
    st.ep_sq = ep_sq_;
    st.castling = castling_;
    st.halfmove = halfmove_;
    st.zobrist = zobrist_;
    st.pawn_key = pawn_key_;
    // Piece geometry is unchanged, so blockers and pinners can be copied verbatim.
    st.blockers = history_.back().blockers;
    st.pinners = history_.back().pinners;

    // Clear en passant (passing forfeits the opponent's right to capture EP).
    if (ep_sq_ != SQ_NONE && has_legal_ep()) {
        zobrist_ ^= ZOBRIST_EP[file_of(ep_sq_)];
    }
    ep_sq_ = SQ_NONE;
    halfmove_ = 0; // Reset so `is_repetition` never scans across a null move boundary.
    ++game_ply_;
    if (side_ == BLACK) ++fullmove_;
    side_ = ~side_;
    zobrist_ ^= ZOBRIST_SIDE;
    st.checkers = 0; // Null moves are never made while in check, so the opponent isn't checked either.
    history_.push_back(st);
}

// Undo a paired `make_null_move()` in O(1).
void Board::unmake_null_move() {
    const StateInfo st = history_.back();
    history_.pop_back();
    side_ = ~side_;
    if (side_ == BLACK) --fullmove_;
    --game_ply_;
    ep_sq_ = st.ep_sq;
    castling_ = st.castling;
    halfmove_ = st.halfmove;
    zobrist_ = st.zobrist;
    pawn_key_ = st.pawn_key;
}

// Return true if move `m` delivers check to the enemy king, without calling `make_move`.
bool Board::gives_check(Move m) const {
    Color us = side_;
    Color them = ~us;
    Square ksq = king_sq(them);
    Square from = move_from(m);
    Square to = move_to(m);
    // Use the promoted piece type when checking whether a promotion delivers direct check.
    PieceType pt = is_promotion(m) ? promo_type(m) : piece_type(mailbox_[from]);

    // 1. Direct check from the moved (or promoted) piece at destination `to`.
    if (pt == PAWN) {
        if (PAWN_ATTACKS[us][to] & sq_bb(ksq)) return true;
    } else if (pt != KING) {
        if (piece_attacks(pt, to, occ_[2] ^ sq_bb(from)) & sq_bb(ksq)) return true;
    }

    // 2. Discovered check: `from` was the sole blocker shielding enemy king `ksq`
    // from one of our sliders, and `to` stepped off `LINE_BB[ksq][from]`.
    if ((history_.back().blockers[them] & sq_bb(from)) && !(LINE_BB[ksq][from] & sq_bb(to)))
        return true;

    // 3. Castling check: the rook jumping to F1/F8 (kingside) or D1/D8 (queenside)
    // may give check once the king vacates `from`.
    if (is_castle(m)) {
        Square rook_to = (move_flags(m) == MF_KING_CASTLE)
                       ? (us == WHITE ? SQ_F1 : SQ_F8)
                       : (us == WHITE ? SQ_D1 : SQ_D8);
        Bitboard occ = occ_[2] ^ sq_bb(from);
        return (rook_attacks(rook_to, occ) & sq_bb(ksq)) != 0;
    }

    // 4. En passant discovered check: removing both `from` and `cap_sq` while
    // placing the pawn on `to` can uncover a rank, file, or diagonal slider check.
    if (is_ep(m)) {
        int push = (us == WHITE) ? 8 : -8;
        Square cap_sq = Square(to - push);
        Bitboard occ = (occ_[2] ^ sq_bb(from) ^ sq_bb(cap_sq)) | sq_bb(to);
        return (rook_attacks(ksq, occ) & pieces(us, ROOK, QUEEN)) ||
               (bishop_attacks(ksq, occ) & pieces(us, BISHOP, QUEEN));
    }

    return false;
}

// Fast Static Exchange Evaluation (iterative swap algorithm with X-ray reveal).
// Equivalent to folding a full swap list of alternating least-valuable recaptures
// on `to`, except it maintains a single negamax `balance` relative to `threshold`
// so it can exit early without allocating a swap-list array.
// Returns true iff the net material exchange for `side_` is >= `threshold` cp.
bool Board::see_ge(Move m, int threshold) const {
    if (is_castle(m)) return 0 >= threshold;

    Square from = move_from(m);
    Square to = move_to(m);
    // Piece value that will sit on `to` and face the opponent's first recapture.
    PieceType next_victim = is_promotion(m) ? promo_type(m) : piece_type(mailbox_[from]);

    // Immediate material gained by `m` itself (0 for quiet moves, pawn value for EP).
    int cap_val = is_ep(m) ? PIECE_VALUES[PAWN]
                : (mailbox_[to] != NO_PIECE ? PIECE_VALUES[piece_type(mailbox_[to])] : 0);

    // `balance` after `m` from `side_`'s perspective relative to `threshold`.
    int balance = cap_val - threshold;
    if (is_promotion(m)) balance += PIECE_VALUES[promo_type(m)] - PIECE_VALUES[PAWN];
    // Even if the opponent declines to recapture, `m` still falls short of `threshold`.
    if (balance < 0) return false;

    // Flip perspective to the opponent (`~side_`): minimum gain needed to beat `threshold`.
    balance = PIECE_VALUES[next_victim] - balance;
    // Even if the opponent takes `next_victim` for free, `side_` still nets >= `threshold`.
    if (balance <= 0) return true;

    // Construct occupancy after `m` removes the piece from `from` (and EP captured pawn).
    // For regular captures `to` toggles off; for quiet/EP moves `to` toggles on, and
    // `attackers_to(to, occ)` never includes `to` itself.
    Bitboard occ = occ_[2] ^ sq_bb(from) ^ sq_bb(to);
    if (is_ep(m)) {
        int push = (side_ == WHITE) ? 8 : -8;
        occ ^= sq_bb(Square(to - push));
    }

    // Track all sliding pieces of both colors so removing a blocker can reveal X-rays.
    Bitboard bishops = pieces(WHITE, BISHOP, QUEEN) | pieces(BLACK, BISHOP, QUEEN);
    Bitboard rooks   = pieces(WHITE, ROOK, QUEEN)   | pieces(BLACK, ROOK, QUEEN);
    Bitboard attackers = attackers_to(to, occ) & occ;

    Color stm = ~side_;
    int res = 1; // 1 = original mover (`side_`) currently holds >= `threshold`; 0 = opponent does.

    // Simulate alternating recaptures, always choosing the least valuable attacker.
    while (true) {
        // Mask out pieces already spent in earlier iterations.
        attackers &= occ;
        Bitboard stm_att = attackers & occ_[stm];
        if (!stm_att) break;

        // Pick least valuable attacker for `stm` (PAWN -> KNIGHT -> BISHOP -> ROOK -> QUEEN -> KING).
        // Pinned pieces are not filtered out here (standard fast SEE approximation).
        PieceType pt = PAWN;
        Bitboard bb = 0;
        for (; pt <= KING; pt = PieceType(pt + 1)) {
            bb = stm_att & pieces(stm, pt);
            if (bb) break;
        }

        // Apply the recapture turn flip (`res` toggles who currently leads vs `threshold`).
        stm = ~stm;
        res ^= 1;

        // A king capture is only legal if the opponent has no remaining attacker guarding `to`.
        // If guarded, undo the flip and stop immediately.
        if (pt == KING) {
            if (attackers & occ_[stm]) res ^= 1;
            break;
        }

        // Remove the attacking piece from `occ` (any piece of type `pt` has identical value)
        // and reveal any slider X-raying through it along the matching ray directions.
        occ ^= sq_bb(lsb(bb));
        if (pt == PAWN || pt == BISHOP || pt == QUEEN)
            attackers |= bishop_attacks(to, occ) & bishops;
        if (pt == ROOK || pt == QUEEN)
            attackers |= rook_attacks(to, occ) & rooks;

        // Negamax balance update: if <= 0, the side that just captured can stand pat
        // and win the exchange even if the opponent recaptures `pt` for free, so stop
        // (note: on an exact `balance == 0` tie after the opponent moves, this breaks
        // early with `res == 0`).
        balance = PIECE_VALUES[pt] - balance;
        if (balance <= 0) {
            break;
        }
    }

    return res != 0;
}

// Check whether the current position repeats an earlier position since the last
// irreversible move (`halfmove_` clock, also reset to 0 by `make_null_move`).
//
// History indexing note: `history_[k].zobrist` stores the hash BEFORE ply `k`,
// while the current position sits at virtual index `idx + 1`. Thus
// `history_[idx - d + 1].zobrist` is the position exactly `d` plies ago.
// We step by `d += 2` because only positions with the same side to move can match.
//
// Rule:
//   - Strictly inside the current search tree (`d <= search_ply`): return true
//     immediately on a 2-fold repetition (1 prior match) to cut search loops early.
//   - Spanning back into prior game history (`d > search_ply`): require 2 prior
//     occurrences (`count >= 2`, i.e., 3-fold repetition including current position).
bool Board::is_repetition(int search_ply) const {
    int idx = int(history_.size()) - 1;
    int limit = std::min(halfmove_, idx);
    int count = 0;
    for (int d = 2; d <= limit; d += 2) {
        if (history_[idx - d + 1].zobrist == zobrist_) {
            ++count;
            if (d <= search_ply || count >= 2) return true;
        }
    }
    return false;
}

// Detect basic insufficient-material draws when no pawns, rooks, or queens remain:
//   - At most one minor piece per side (K vs K, K+N vs K, K+B vs K, K+minor vs K+minor)
//   - Two knights vs bare king (cannot force checkmate)
bool Board::is_material_draw() const {
    if (pieces(WHITE, PAWN, ROOK, QUEEN) || pieces(BLACK, PAWN, ROOK, QUEEN)) return false;
    int wm = popcount(pieces(WHITE, KNIGHT)) + popcount(pieces(WHITE, BISHOP));
    int bm = popcount(pieces(BLACK, KNIGHT)) + popcount(pieces(BLACK, BISHOP));
    if (wm <= 1 && bm <= 1) return true;
    if (wm == 2 && bm == 0 && !pieces(WHITE, BISHOP)) return true;
    if (bm == 2 && wm == 0 && !pieces(BLACK, BISHOP)) return true;
    return false;
}

// True if color `c` still possesses at least one knight, bishop, rook, or queen.
// Used to disable null-move pruning in pawn endgames where zugzwang is common.
bool Board::has_non_pawn_material(Color c) const {
    return pieces(c, KNIGHT, BISHOP, ROOK, QUEEN) != 0;
}

// Sum centipawn value of all non-pawn pieces for color `c` (matches PIECE_VALUES).
int Board::non_pawn_material(Color c) const {
    return popcount(pieces(c, KNIGHT)) * 320 +
           popcount(pieces(c, BISHOP)) * 335 +
           popcount(pieces(c, ROOK))   * 500 +
           popcount(pieces(c, QUEEN))  * 950;
}

// Compute tapered-evaluation phase in [0, 256] (256 = starting material, 0 = no pieces).
// Clamped because pawn promotions can push `npm` above `MAX_NPM` (6520 cp).
int Board::phase_256() const {
    int npm = non_pawn_material(WHITE) + non_pawn_material(BLACK);
    constexpr int MAX_NPM = 2 * (2 * 320 + 2 * 335 + 2 * 500 + 950);
    int p = (npm * 256) / MAX_NPM;
    return std::clamp(p, 0, 256);
}

// Resolve a UCI coordinate move string (e.g., "e2e4", "e7e8q") against legal moves.
// Returns `MOVE_NONE` if the string does not match any legal move in this position.
Move Board::parse_uci_move(const std::string& uci) const {
    MoveList legal;
    generate_legal(legal, GEN_ALL);
    for (Move m : legal) {
        if (move_to_uci(m) == uci) return m;
    }
    return MOVE_NONE;
}

// Performance test (perft): count all legal leaf nodes at exactly `depth` plies
// from the current position to verify move generation and make/unmake correctness.
// Uses bulk counting at `depth == 1` to return `list.size()` without making and
// unmaking every leaf move.
uint64_t Board::perft(int depth) {
    if (depth == 0) return 1;
    MoveList list;
    generate_legal(list, GEN_ALL);
    if (depth == 1) return uint64_t(list.size());
    uint64_t nodes = 0;
    for (Move m : list) {
        make_move(m);
        nodes += perft(depth - 1);
        unmake_move(m);
    }
    return nodes;
}

} // namespace openmor
