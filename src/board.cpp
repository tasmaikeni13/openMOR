#include "board.hpp"
#include <sstream>

namespace openmor {

namespace {

// Bitmask indexed by square [0..63] to strip castling rights in O(1) via AND
// whenever a king or rook moves from or is captured on a corner/home square.
constexpr uint8_t CASTLING_MASK[64] = {
    13, 15, 15, 15, 12, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
     7, 15, 15, 15,  3, 15, 15, 11
};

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

char piece_to_char(Piece p) {
    constexpr const char* s = "PNBRQKpnbrqk.";
    return s[p];
}

void push_promotions(MoveList& list, Square from, Square to, bool cap, GenType type) {
    if (type == GEN_QUIETS) {
        if (!cap) {
            list.push(make_move(from, to, MF_PROMO_N));
            list.push(make_move(from, to, MF_PROMO_B));
            list.push(make_move(from, to, MF_PROMO_R));
        }
        return;
    }
    if (cap) {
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
            // GEN_CAPTURES includes underpromotions too when needed? No, Q-promo is standard,
            // include N-promo as well for tactical surprises!
            list.push(make_move(from, to, MF_PROMO_N));
        }
    }
}

} // namespace

Board::Board() {
    init_tables();
    history_.reserve(1024);
    set_fen(STARTPOS_FEN);
}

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

bool Board::has_legal_ep() const {
    if (ep_sq_ == SQ_NONE) return false;
    return (PAWN_ATTACKS[~side_][ep_sq_] & pieces(side_, PAWN)) != 0;
}

void Board::update_check_info(StateInfo& st) const {
    Square wksq = king_sq(WHITE);
    Square bksq = king_sq(BLACK);
    st.checkers = attackers_to(king_sq(side_), occ_[2], ~side_);

    for (int ci = 0; ci < 2; ++ci) {
        Color c = Color(ci);
        Color them = ~c;
        Square ksq = (c == WHITE) ? wksq : bksq;
        st.blockers[c] = 0;
        st.pinners[c] = 0;

        Bitboard snipers =
            ((rook_attacks(ksq, 0) & pieces(them, ROOK, QUEEN)) |
             (bishop_attacks(ksq, 0) & pieces(them, BISHOP, QUEEN)));

        while (snipers) {
            Square sniper = pop_lsb(snipers);
            Bitboard between = BETWEEN_BB[ksq][sniper] & occ_[2];
            if (between && !more_than_one(between)) {
                st.blockers[c] |= between;
                if (between & occ_[c]) {
                    st.pinners[c] |= sq_bb(sniper);
                }
            }
        }
    }
}

bool Board::set_fen(const std::string& fen_str) {
    clear();
    std::istringstream ss(fen_str);
    std::string placement, stm, castle, ep;
    if (!(ss >> placement >> stm >> castle >> ep)) return false;

    int rank = 7, file = 0;
    for (char ch : placement) {
        if (ch == '/') {
            if (file != 8) return false;
            --rank;
            file = 0;
        } else if (ch >= '1' && ch <= '8') {
            file += ch - '0';
        } else {
            Piece p = char_to_piece(ch);
            if (p == NO_PIECE || rank < 0 || file >= 8) return false;
            put_piece(p, make_square(file, rank));
            ++file;
        }
    }
    if (rank != 0 || file != 8) return false;
    if (!pieces(WHITE, KING) || !pieces(BLACK, KING)) return false;

    side_ = (stm == "b") ? BLACK : WHITE;
    if (side_ == BLACK) zobrist_ ^= ZOBRIST_SIDE;

    if (castle != "-") {
        for (char ch : castle) {
            if (ch == 'K') castling_ |= WHITE_OO;
            else if (ch == 'Q') castling_ |= WHITE_OOO;
            else if (ch == 'k') castling_ |= BLACK_OO;
            else if (ch == 'q') castling_ |= BLACK_OOO;
        }
    }
    zobrist_ ^= ZOBRIST_CASTLING[castling_];

    if (ep != "-") {
        ep_sq_ = str_to_square(ep);
        if (ep_sq_ != SQ_NONE && has_legal_ep()) {
            zobrist_ ^= ZOBRIST_EP[file_of(ep_sq_)];
        }
    }

    if (!(ss >> halfmove_)) halfmove_ = 0;
    if (!(ss >> fullmove_)) fullmove_ = 1;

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

std::string Board::fen() const {
    std::string out;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = mailbox_[make_square(f, r)];
            if (p == NO_PIECE) {
                ++empty;
            } else {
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

Bitboard Board::attackers_to(Square s, Bitboard occ) const {
    return (PAWN_ATTACKS[BLACK][s] & pieces(WHITE, PAWN)) |
           (PAWN_ATTACKS[WHITE][s] & pieces(BLACK, PAWN)) |
           (KNIGHT_ATTACKS[s] & (pieces(WHITE, KNIGHT) | pieces(BLACK, KNIGHT))) |
           (bishop_attacks(s, occ) & (pieces(WHITE, BISHOP, QUEEN) | pieces(BLACK, BISHOP, QUEEN))) |
           (rook_attacks(s, occ) & (pieces(WHITE, ROOK, QUEEN) | pieces(BLACK, ROOK, QUEEN))) |
           (KING_ATTACKS[s] & (pieces(WHITE, KING) | pieces(BLACK, KING)));
}

Bitboard Board::attackers_to(Square s, Bitboard occ, Color by) const {
    return (PAWN_ATTACKS[~by][s] & pieces(by, PAWN)) |
           (KNIGHT_ATTACKS[s] & pieces(by, KNIGHT)) |
           (bishop_attacks(s, occ) & pieces(by, BISHOP, QUEEN)) |
           (rook_attacks(s, occ) & pieces(by, ROOK, QUEEN)) |
           (KING_ATTACKS[s] & pieces(by, KING));
}

void Board::generate_pseudo_legal(MoveList& list, GenType type) const {
    Color us = side_;
    Color them = ~us;
    Bitboard empty = ~occ_[2];
    Bitboard enemies = occ_[them];
    Bitboard target_mask = (type == GEN_CAPTURES) ? enemies
                         : (type == GEN_QUIETS)   ? empty
                                                  : ~occ_[us];

    // Pawns
    Bitboard pawns = pieces(us, PAWN);
    Bitboard promo_rank = (us == WHITE) ? RANK_7 : RANK_2;
    Bitboard non_promo_pawns = pawns & ~promo_rank;
    Bitboard promo_pawns = pawns & promo_rank;
    int push = (us == WHITE) ? 8 : -8;

    // Quiet pawn pushes
    if (type != GEN_CAPTURES) {
        Bitboard single_pushes = (us == WHITE ? shift<8>(non_promo_pawns) : shift<-8>(non_promo_pawns)) & empty;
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

    // Pawn captures (non-promo)
    if (type != GEN_QUIETS) {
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

        if (ep_sq_ != SQ_NONE) {
            Bitboard ep_attackers = non_promo_pawns & PAWN_ATTACKS[them][ep_sq_];
            while (ep_attackers) {
                Square from = pop_lsb(ep_attackers);
                list.push(openmor::make_move(from, ep_sq_, MF_EP_CAPTURE));
            }
        }
    }

    // Promotions
    if (promo_pawns) {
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

    // Knights
    Bitboard knights = pieces(us, KNIGHT);
    while (knights) {
        Square from = pop_lsb(knights);
        Bitboard att = KNIGHT_ATTACKS[from] & target_mask;
        while (att) {
            Square to = pop_lsb(att);
            list.push(openmor::make_move(from, to, (enemies & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
        }
    }

    // Bishops
    Bitboard bishops = pieces(us, BISHOP);
    while (bishops) {
        Square from = pop_lsb(bishops);
        Bitboard att = bishop_attacks(from, occ_[2]) & target_mask;
        while (att) {
            Square to = pop_lsb(att);
            list.push(openmor::make_move(from, to, (enemies & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
        }
    }

    // Rooks
    Bitboard rooks = pieces(us, ROOK);
    while (rooks) {
        Square from = pop_lsb(rooks);
        Bitboard att = rook_attacks(from, occ_[2]) & target_mask;
        while (att) {
            Square to = pop_lsb(att);
            list.push(openmor::make_move(from, to, (enemies & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
        }
    }

    // Queens
    Bitboard queens = pieces(us, QUEEN);
    while (queens) {
        Square from = pop_lsb(queens);
        Bitboard att = queen_attacks(from, occ_[2]) & target_mask;
        while (att) {
            Square to = pop_lsb(att);
            list.push(openmor::make_move(from, to, (enemies & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
        }
    }

    // King
    Square ksq = king_sq(us);
    Bitboard katt = KING_ATTACKS[ksq] & target_mask;
    while (katt) {
        Square to = pop_lsb(katt);
        list.push(openmor::make_move(ksq, to, (enemies & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
    }

    // Castling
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

// Generate only quiet moves that deliver direct or discovered check without
// generating and filtering the full quiet move list (used in qsearch qply==0).
void Board::generate_quiet_checks(MoveList& list) const {
    Color us = side_;
    Color them = ~us;
    Square ksq = king_sq(them);
    Bitboard empty = ~occ_[2];

    // Direct pawn checks (non-promoting)
    Bitboard promo_rank_dest = (us == WHITE) ? RANK_8 : RANK_1;
    Bitboard p_chk_sq = PAWN_ATTACKS[them][ksq] & empty & ~promo_rank_dest;
    Bitboard our_pawns = pieces(us, PAWN);
    int push = (us == WHITE) ? 8 : -8;

    Bitboard single_from = (us == WHITE ? shift<-8>(p_chk_sq) : shift<8>(p_chk_sq)) & our_pawns;
    Bitboard sf = single_from;
    while (sf) {
        Square from = pop_lsb(sf);
        list.push(openmor::make_move(from, Square(from + push), MF_QUIET));
    }

    Bitboard rank3 = (us == WHITE) ? RANK_3 : RANK_6;
    Bitboard dbl_mid = (us == WHITE ? shift<-8>(p_chk_sq) : shift<8>(p_chk_sq)) & empty & rank3;
    Bitboard dbl_from = (us == WHITE ? shift<-8>(dbl_mid) : shift<8>(dbl_mid)) & our_pawns;
    while (dbl_from) {
        Square from = pop_lsb(dbl_from);
        list.push(openmor::make_move(from, Square(from + 2 * push), MF_DOUBLE_PAWN));
    }

    // Direct piece check target squares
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

    // Discovered checks (quiet moves moving off LINE_BB[ksq][from], excluding direct check squares already pushed)
    Bitboard dc = history_.back().blockers[them] & occ_[us];
    while (dc) {
        Square from = pop_lsb(dc);
        PieceType pt = piece_type(mailbox_[from]);
        if (pt == KING) {
            Bitboard att = KING_ATTACKS[from] & empty & ~LINE_BB[ksq][from];
            while (att) list.push(openmor::make_move(from, pop_lsb(att), MF_QUIET));
        } else if (pt == PAWN) {
            if (file_of(from) != file_of(ksq)) {
                Square to1 = Square(from + push);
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
            Bitboard direct = (pt == KNIGHT) ? n_targets : (pt == BISHOP) ? b_targets : (pt == ROOK) ? r_targets : q_targets;
            Bitboard att = piece_attacks(pt, from, occ_[2]) & empty & ~LINE_BB[ksq][from] & ~direct;
            while (att) list.push(openmor::make_move(from, pop_lsb(att), MF_QUIET));
        }
    }
}

bool Board::is_legal(Move m) const {
    Color us = side_;
    Color them = ~us;
    Square ksq = king_sq(us);
    Square from = move_from(m);
    Square to = move_to(m);

    if (is_ep(m)) {
        int push = (us == WHITE) ? 8 : -8;
        Square cap_sq = Square(to - push);
        Bitboard occ = (occ_[2] ^ sq_bb(from) ^ sq_bb(cap_sq)) | sq_bb(to);
        return !(rook_attacks(ksq, occ) & pieces(them, ROOK, QUEEN)) &&
               !(bishop_attacks(ksq, occ) & pieces(them, BISHOP, QUEEN)) &&
               !(KNIGHT_ATTACKS[ksq] & pieces(them, KNIGHT)) &&
               !(PAWN_ATTACKS[us][ksq] & (pieces(them, PAWN) ^ sq_bb(cap_sq)));
    }

    if (from == ksq) {
        if (is_castle(m)) {
            if (in_check()) return false;
            Square mid = Square((int(from) + int(to)) / 2);
            return !is_square_attacked(mid, them) && !is_square_attacked(to, them);
        }
        return !attackers_to(to, occ_[2] ^ sq_bb(ksq), them);
    }

    const StateInfo& st = history_.back();
    if (st.checkers) {
        if (more_than_one(st.checkers)) return false;
        if (st.blockers[us] & sq_bb(from)) return false;
        Square csq = lsb(st.checkers);
        return (sq_bb(to) & (st.checkers | BETWEEN_BB[ksq][csq])) != 0;
    }

    return !(st.blockers[us] & sq_bb(from)) || (LINE_BB[ksq][from] & sq_bb(to)) != 0;
}

bool Board::is_pseudo_legal(Move m) const {
    if (m == MOVE_NONE) return false;
    Color us = side_;
    Square from = move_from(m);
    Square to = move_to(m);
    Piece p = mailbox_[from];

    if (p == NO_PIECE || piece_color(p) != us) return false;
    if (occ_[us] & sq_bb(to)) return false;

    uint16_t flags = move_flags(m);
    PieceType pt = piece_type(p);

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

    if (flags == MF_EP_CAPTURE) {
        return pt == PAWN && to == ep_sq_ && ep_sq_ != SQ_NONE &&
               (PAWN_ATTACKS[us][from] & sq_bb(to)) != 0;
    }

    bool cap = is_capture(m);
    bool promo = is_promotion(m);
    if (cap != (mailbox_[to] != NO_PIECE)) return false;

    if (pt == PAWN) {
        int push = (us == WHITE) ? 8 : -8;
        int r_from = rank_of(from);
        bool on_promo_rank = (us == WHITE) ? (r_from == 6) : (r_from == 1);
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

    if (promo || flags == MF_DOUBLE_PAWN) return false;
    return (piece_attacks(pt, from, occ_[2]) & sq_bb(to)) != 0;
}

void Board::generate_legal(MoveList& list, GenType type) const {
    MoveList pseudo;
    generate_pseudo_legal(pseudo, type);
    for (Move m : pseudo) {
        if (is_legal(m)) list.push(m);
    }
}

void Board::make_move(Move m) {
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
    Piece captured = is_ep(m) ? make_piece(them, PAWN) : mailbox_[to];
    st.captured = captured;

    if (ep_sq_ != SQ_NONE && has_legal_ep()) {
        zobrist_ ^= ZOBRIST_EP[file_of(ep_sq_)];
    }
    ep_sq_ = SQ_NONE;

    ++halfmove_;
    ++game_ply_;
    if (us == BLACK) ++fullmove_;

    if (piece_type(moved) == PAWN || captured != NO_PIECE) halfmove_ = 0;

    if (flags == MF_EP_CAPTURE) {
        int push = (us == WHITE) ? 8 : -8;
        Square cap_sq = Square(to - push);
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
        if (captured != NO_PIECE) remove_piece(to);
        if (is_promotion(m)) {
            remove_piece(from);
            put_piece(make_piece(us, promo_type(m)), to);
        } else {
            move_piece(from, to);
        }
        if (flags == MF_DOUBLE_PAWN) {
            int push = (us == WHITE) ? 8 : -8;
            ep_sq_ = Square(from + push);
        }
    }

    // Update castling rights
    uint8_t new_castling = castling_ & CASTLING_MASK[from] & CASTLING_MASK[to];
    if (new_castling != castling_) {
        zobrist_ ^= ZOBRIST_CASTLING[castling_] ^ ZOBRIST_CASTLING[new_castling];
        castling_ = new_castling;
    }

    side_ = them;
    zobrist_ ^= ZOBRIST_SIDE;

    if (ep_sq_ != SQ_NONE && has_legal_ep()) {
        zobrist_ ^= ZOBRIST_EP[file_of(ep_sq_)];
    }

    update_check_info(st);
    history_.push_back(st);
}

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
            put_piece(make_piece(us, PAWN), from);
        } else {
            move_piece(to, from);
        }
        if (st.captured != NO_PIECE) {
            put_piece(st.captured, to);
        }
    }

    ep_sq_ = st.ep_sq;
    castling_ = st.castling;
    halfmove_ = st.halfmove;
    zobrist_ = st.zobrist;
    pawn_key_ = st.pawn_key;
}

void Board::make_null_move() {
    StateInfo st;
    st.ep_sq = ep_sq_;
    st.castling = castling_;
    st.halfmove = halfmove_;
    st.zobrist = zobrist_;
    st.pawn_key = pawn_key_;
    st.blockers = history_.back().blockers;
    st.pinners = history_.back().pinners;

    if (ep_sq_ != SQ_NONE && has_legal_ep()) {
        zobrist_ ^= ZOBRIST_EP[file_of(ep_sq_)];
    }
    ep_sq_ = SQ_NONE;
    halfmove_ = 0; // Do not detect repetitions across null moves
    ++game_ply_;
    if (side_ == BLACK) ++fullmove_;
    side_ = ~side_;
    zobrist_ ^= ZOBRIST_SIDE;
    st.checkers = 0; // Null move never made while in check
    history_.push_back(st);
}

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

bool Board::gives_check(Move m) const {
    Color us = side_;
    Color them = ~us;
    Square ksq = king_sq(them);
    Square from = move_from(m);
    Square to = move_to(m);
    PieceType pt = is_promotion(m) ? promo_type(m) : piece_type(mailbox_[from]);

    if (pt == PAWN) {
        if (PAWN_ATTACKS[us][to] & sq_bb(ksq)) return true;
    } else if (pt != KING) {
        if (piece_attacks(pt, to, occ_[2] ^ sq_bb(from)) & sq_bb(ksq)) return true;
    }

    // Discovered check
    if ((history_.back().blockers[them] & sq_bb(from)) && !(LINE_BB[ksq][from] & sq_bb(to)))
        return true;

    if (is_castle(m)) {
        Square rook_to = (move_flags(m) == MF_KING_CASTLE)
                       ? (us == WHITE ? SQ_F1 : SQ_F8)
                       : (us == WHITE ? SQ_D1 : SQ_D8);
        Bitboard occ = occ_[2] ^ sq_bb(from);
        return (rook_attacks(rook_to, occ) & sq_bb(ksq)) != 0;
    }

    if (is_ep(m)) {
        int push = (us == WHITE) ? 8 : -8;
        Square cap_sq = Square(to - push);
        Bitboard occ = (occ_[2] ^ sq_bb(from) ^ sq_bb(cap_sq)) | sq_bb(to);
        return (rook_attacks(ksq, occ) & pieces(us, ROOK, QUEEN)) ||
               (bishop_attacks(ksq, occ) & pieces(us, BISHOP, QUEEN));
    }

    return false;
}

// Fast Static Exchange Evaluation (swap algorithm with X-ray slider reveal)
// returning true iff the exchange on destination square nets >= threshold cp.
bool Board::see_ge(Move m, int threshold) const {
    if (is_castle(m)) return 0 >= threshold;

    Square from = move_from(m);
    Square to = move_to(m);
    PieceType next_victim = is_promotion(m) ? promo_type(m) : piece_type(mailbox_[from]);

    int cap_val = is_ep(m) ? PIECE_VALUES[PAWN]
                : (mailbox_[to] != NO_PIECE ? PIECE_VALUES[piece_type(mailbox_[to])] : 0);

    int balance = cap_val - threshold;
    if (is_promotion(m)) balance += PIECE_VALUES[promo_type(m)] - PIECE_VALUES[PAWN];
    if (balance < 0) return false;

    balance = PIECE_VALUES[next_victim] - balance;
    if (balance <= 0) return true;

    Bitboard occ = occ_[2] ^ sq_bb(from) ^ sq_bb(to);
    if (is_ep(m)) {
        int push = (side_ == WHITE) ? 8 : -8;
        occ ^= sq_bb(Square(to - push));
    }

    Bitboard bishops = pieces(WHITE, BISHOP, QUEEN) | pieces(BLACK, BISHOP, QUEEN);
    Bitboard rooks   = pieces(WHITE, ROOK, QUEEN)   | pieces(BLACK, ROOK, QUEEN);
    Bitboard attackers = attackers_to(to, occ) & occ;

    Color stm = ~side_;
    int res = 1; // 1 = side_ currently winning >= threshold

    while (true) {
        attackers &= occ;
        Bitboard stm_att = attackers & occ_[stm];
        if (!stm_att) break;

        // If pinned piece and pinner is still present on occ, skip? Standard SEE ignores pins or skips cheap;
        // find least valuable attacker
        PieceType pt = PAWN;
        Bitboard bb = 0;
        for (; pt <= KING; pt = PieceType(pt + 1)) {
            bb = stm_att & pieces(stm, pt);
            if (bb) break;
        }

        stm = ~stm;
        res ^= 1;

        if (pt == KING) {
            if (attackers & occ_[stm]) res ^= 1;
            break;
        }

        occ ^= sq_bb(lsb(bb));
        if (pt == PAWN || pt == BISHOP || pt == QUEEN)
            attackers |= bishop_attacks(to, occ) & bishops;
        if (pt == ROOK || pt == QUEEN)
            attackers |= rook_attacks(to, occ) & rooks;

        balance = PIECE_VALUES[pt] - balance;
        if (balance <= 0) {
            // Note: side that just moved gets the piece; if balance <= 0 they hold >= threshold
            break;
        }
    }

    return res != 0;
}

// Check repetition since the last irreversible move (halfmove_clock):
// returns true immediately on a 2-fold repetition strictly inside search (d <= search_ply),
// or requires 2 prior occurrences (3-fold draw) when spanning back into game history.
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

bool Board::is_material_draw() const {
    if (pieces(WHITE, PAWN, ROOK, QUEEN) || pieces(BLACK, PAWN, ROOK, QUEEN)) return false;
    int wm = popcount(pieces(WHITE, KNIGHT)) + popcount(pieces(WHITE, BISHOP));
    int bm = popcount(pieces(BLACK, KNIGHT)) + popcount(pieces(BLACK, BISHOP));
    if (wm <= 1 && bm <= 1) return true;
    if (wm == 2 && bm == 0 && !pieces(WHITE, BISHOP)) return true;
    if (bm == 2 && wm == 0 && !pieces(BLACK, BISHOP)) return true;
    return false;
}

bool Board::has_non_pawn_material(Color c) const {
    return pieces(c, KNIGHT, BISHOP, ROOK, QUEEN) != 0;
}

int Board::non_pawn_material(Color c) const {
    return popcount(pieces(c, KNIGHT)) * 320 +
           popcount(pieces(c, BISHOP)) * 335 +
           popcount(pieces(c, ROOK))   * 500 +
           popcount(pieces(c, QUEEN))  * 950;
}

int Board::phase_256() const {
    int npm = non_pawn_material(WHITE) + non_pawn_material(BLACK);
    constexpr int MAX_NPM = 2 * (2 * 320 + 2 * 335 + 2 * 500 + 950);
    int p = (npm * 256) / MAX_NPM;
    return std::clamp(p, 0, 256);
}

Move Board::parse_uci_move(const std::string& uci) const {
    MoveList legal;
    generate_legal(legal, GEN_ALL);
    for (Move m : legal) {
        if (move_to_uci(m) == uci) return m;
    }
    return MOVE_NONE;
}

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
