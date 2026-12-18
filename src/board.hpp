#pragma once

#include "attacks.hpp"
#include <string>
#include <vector>

namespace openmor {

struct MoveList {
    Move moves[MAX_MOVES];
    int count = 0;

    void push(Move m) { moves[count++] = m; }
    Move* begin() { return moves; }
    Move* end() { return moves + count; }
    const Move* begin() const { return moves; }
    const Move* end() const { return moves + count; }
    int size() const { return count; }
};

// Irreversible state snapshot pushed onto Board::history_ on every make_move/null_move
// so unmake_move restores keys, pins, checkers, and castling rights in O(1).
struct StateInfo {
    Piece captured = NO_PIECE;
    Square ep_sq = SQ_NONE;
    uint8_t castling = NO_CASTLING;
    int halfmove = 0;
    Key zobrist = 0;
    Key pawn_key = 0;
    Bitboard checkers = 0;
    std::array<Bitboard, 2> blockers{};
    std::array<Bitboard, 2> pinners{};
};

enum GenType {
    GEN_ALL,
    GEN_CAPTURES,
    GEN_QUIETS
};

class Board {
public:
    static constexpr const char* STARTPOS_FEN =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    Board();

    bool set_fen(const std::string& fen);
    std::string fen() const;

    Color side_to_move() const { return side_; }
    Square ep_square() const { return ep_sq_; }
    uint8_t castling_rights() const { return castling_; }
    int halfmove_clock() const { return halfmove_; }
    int fullmove_number() const { return fullmove_; }
    int game_ply() const { return game_ply_; }
    Key key() const { return zobrist_; }
    Key pawn_key() const { return pawn_key_; }

    Piece piece_on(Square s) const { return mailbox_[s]; }
    bool is_empty(Square s) const { return mailbox_[s] == NO_PIECE; }

    Bitboard pieces(Piece p) const { return pieces_[p]; }
    Bitboard pieces(Color c) const { return occ_[c]; }
    Bitboard occupied() const { return occ_[2]; }
    Bitboard pieces(Color c, PieceType pt) const { return pieces_[make_piece(c, pt)]; }
    template<typename... Pts>
    Bitboard pieces(Color c, PieceType pt, Pts... pts) const {
        return pieces(c, pt) | pieces(c, pts...);
    }

    Square king_sq(Color c) const { return lsb(pieces(c, KING)); }
    Bitboard checkers() const { return history_.back().checkers; }
    bool in_check() const { return history_.back().checkers != 0; }
    Bitboard blockers_for(Color c) const { return history_.back().blockers[c]; }
    Bitboard pinners_for(Color c) const { return history_.back().pinners[c]; }

    Bitboard attackers_to(Square s, Bitboard occ) const;
    Bitboard attackers_to(Square s, Bitboard occ, Color attacker_color) const;
    bool is_square_attacked(Square s, Color by) const {
        return attackers_to(s, occ_[2], by) != 0;
    }

    void generate_pseudo_legal(MoveList& list, GenType type = GEN_ALL) const;
    void generate_legal(MoveList& list, GenType type = GEN_ALL) const;
    void generate_quiet_checks(MoveList& list) const;
    bool is_pseudo_legal(Move m) const;
    bool is_legal(Move m) const;

    void make_move(Move m);
    void unmake_move(Move m);
    void make_null_move();
    void unmake_null_move();

    bool gives_check(Move m) const;
    // Static Exchange Evaluation: returns true if capture/check sequence gains >= threshold cp.
    bool see_ge(Move m, int threshold) const;
    // Returns true on 2-fold repetition strictly inside search (d <= search_ply) or 3-fold globally.
    bool is_repetition(int draw_ply_limit = 0) const;
    bool is_material_draw() const;
    bool has_non_pawn_material(Color c) const;

    int non_pawn_material(Color c) const;
    int phase_256() const; // 256 = opening/middlegame, 0 = pure endgame

    Move parse_uci_move(const std::string& uci) const;
    uint64_t perft(int depth);

private:
    std::array<Bitboard, PIECE_NB> pieces_{};
    std::array<Bitboard, 3> occ_{};
    std::array<Piece, 64> mailbox_{};

    Color side_ = WHITE;
    Square ep_sq_ = SQ_NONE;
    uint8_t castling_ = NO_CASTLING;
    int halfmove_ = 0;
    int fullmove_ = 1;
    int game_ply_ = 0;
    Key zobrist_ = 0;
    Key pawn_key_ = 0;

    std::vector<StateInfo> history_;

    void clear();
    void put_piece(Piece p, Square s);
    void remove_piece(Square s);
    void move_piece(Square from, Square to);
    void update_check_info(StateInfo& st) const;
    bool has_legal_ep() const;
};

} // namespace openmor
