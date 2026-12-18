#include "search.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace openmor {

namespace {

int LMR_TABLE[64][64]{};
bool lmr_initialized = false;

void init_lmr() {
    if (lmr_initialized) return;
    lmr_initialized = true;
    for (int d = 1; d < 64; ++d) {
        for (int m = 1; m < 64; ++m) {
            LMR_TABLE[d][m] = int(0.75 + std::log(double(d)) * std::log(double(m)) / 2.05);
        }
    }
}

int mvv_lva(const Board& board, Move m) {
    Piece victim = board.piece_on(move_to(m));
    PieceType vpt = is_ep(m) ? PAWN : piece_type(victim);
    PieceType apt = piece_type(board.piece_on(move_from(m)));
    int score = (vpt != PT_NONE ? PIECE_VALUES[vpt] * 10 : 0) - PIECE_VALUES[apt];
    if (is_promotion(m)) score += PIECE_VALUES[promo_type(m)] * 10;
    return score;
}

inline size_t cont_idx(Piece pp, Square pto, Piece cp, Square cto) {
    return (((size_t(pp) * 64 + size_t(pto)) * 12 + size_t(cp)) * 64) + size_t(cto);
}

inline int16_t apply_gravity(int16_t cur, int bonus) {
    int c = std::clamp(bonus, -400, 400);
    int v = int(cur) + c * 32 - (int(cur) * std::abs(c)) / 512;
    return int16_t(std::clamp(v, -16384, 16384));
}

} // namespace

Searcher::Searcher(TranspositionTable& tt, const NnueBank* nnue_bank)
    : tt_(tt), nnue_bank_(nnue_bank), cont_history_(12ULL * 64 * 12 * 64, 0) {
    init_lmr();
    clear_heuristics();
}

void Searcher::do_move(Board& board, int ply, Move m) {
    Piece mp = board.piece_on(move_from(m));
    if (use_nnue()) {
        nnue_.push_move(board, m, nnue_.current_net_id());
    }
    board.make_move(m);
    tt_.prefetch(board.key());
    move_stack_[ply] = m;
    piece_stack_[ply] = mp;
}

void Searcher::undo_move(Board& board, Move m) {
    board.unmake_move(m);
    if (use_nnue()) nnue_.pop();
}

void Searcher::do_null_move(Board& board, int ply) {
    if (use_nnue()) nnue_.push_null();
    board.make_null_move();
    move_stack_[ply] = MOVE_NONE;
    piece_stack_[ply] = NO_PIECE;
}

void Searcher::undo_null_move(Board& board) {
    board.unmake_null_move();
    if (use_nnue()) nnue_.pop();
}

EvalSummary Searcher::eval_node(const Board& board) {
    if (use_nnue()) {
        EvalSummary es;
        es.score = nnue_.evaluate(board, *nnue_bank_, search_slot_);
        es.phase = board.phase_256();
        compute_king_danger(board, es.king_danger);
        return es;
    }
    return evaluate_full(board, params_);
}

Score Searcher::eval_score(const Board& board) {
    if (use_nnue()) {
        return nnue_.evaluate(board, *nnue_bank_, search_slot_);
    }
    return evaluate(board, params_);
}

void Searcher::clear_heuristics() {
    std::memset(killers_, 0, sizeof(killers_));
    std::memset(countermoves_, 0, sizeof(countermoves_));
    std::memset(history_, 0, sizeof(history_));
    std::memset(cap_history_, 0, sizeof(cap_history_));
    std::fill(cont_history_.begin(), cont_history_.end(), 0);
    std::memset(pv_table_, 0, sizeof(pv_table_));
    std::memset(pv_len_, 0, sizeof(pv_len_));
    std::memset(move_stack_, 0, sizeof(move_stack_));
    std::memset(excluded_stack_, 0, sizeof(excluded_stack_));
    for (int i = 0; i < MAX_PLY; ++i) piece_stack_[i] = NO_PIECE;
}

bool Searcher::check_stop() {
    if (stop_.load(std::memory_order_relaxed)) return true;
    if (shared_stop_ && shared_stop_->load(std::memory_order_relaxed)) {
        stop_.store(true, std::memory_order_relaxed);
        return true;
    }
    if ((stats_.nodes & 2047ULL) == 0) {
        if (shared_nodes_ && stats_.nodes > reported_nodes_) {
            shared_nodes_->fetch_add(stats_.nodes - reported_nodes_, std::memory_order_relaxed);
            reported_nodes_ = stats_.nodes;
        }
        uint64_t total_n = shared_nodes_ ? shared_nodes_->load(std::memory_order_relaxed) : stats_.nodes;
        if (max_nodes_ > 0 && total_n >= max_nodes_) {
            stop_.store(true, std::memory_order_relaxed);
            if (shared_stop_) shared_stop_->store(true, std::memory_order_relaxed);
            return true;
        }
        if (thread_id_ == 0 && hard_limit_ms_ > 0) {
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - start_time_)
                               .count();
            if (elapsed >= hard_limit_ms_) {
                stop_.store(true, std::memory_order_relaxed);
                if (shared_stop_) shared_stop_->store(true, std::memory_order_relaxed);
                return true;
            }
        }
    }
    return false;
}

bool Searcher::is_attacking_move(const Board& board, Move m, Color us, Square enemy_ksq) const {
    Square to = move_to(m);
    Square from = move_from(m);
    Bitboard enemy_ring = KING_RING_BB[~us][enemy_ksq];
    if (enemy_ring & sq_bb(to)) return true;

    Piece p = board.piece_on(from);
    PieceType pt = is_promotion(m) ? promo_type(m) : piece_type(p);
    if (pt == PAWN) {
        int df = std::abs(file_of(to) - file_of(enemy_ksq));
        int rr = relative_rank_sq(us, to);
        if (df <= 1 && rr >= 4) return true;
    } else if (pt != KING) {
        Bitboard att = piece_attacks(pt, to, board.occupied() ^ sq_bb(from));
        if (att & enemy_ring) return true;
    }
    return false;
}

int Searcher::get_cont_history(int ply, Piece p, Square to) const {
    if (ply <= 0 || p == NO_PIECE) return 0;
    Piece prev_p = piece_stack_[ply - 1];
    Move prev_m = move_stack_[ply - 1];
    if (prev_p == NO_PIECE || prev_m == MOVE_NONE) return 0;
    return int(cont_history_[cont_idx(prev_p, move_to(prev_m), p, to)]);
}

int Searcher::score_move(const Board& board, Move m, Move tt_move, int ply,
                         Color us, Square enemy_ksq) const {
    if (m == tt_move) return 10'000'000;

    Piece p = board.piece_on(move_from(m));
    Square to = move_to(m);

    if (is_tactical(m)) {
        bool good = board.see_ge(m, 0);
        Piece victim = board.piece_on(to);
        PieceType cap_pt = is_ep(m) ? PAWN : piece_type(victim);
        int ch = (p != NO_PIECE && cap_pt != PT_NONE) ? int(cap_history_[p][to][cap_pt]) : 0;
        int mv = mvv_lva(board, m) + ch / 8;
        if (good) return 5'000'000 + mv;
        return -500'000 + mv;
    }

    if (ply < MAX_PLY) {
        if (m == killers_[ply][0]) return 4'000'000;
        if (m == killers_[ply][1]) return 3'900'000;
    }

    if (ply > 0 && move_stack_[ply - 1] != MOVE_NONE) {
        Move prev = move_stack_[ply - 1];
        if (m == countermoves_[~us][move_from(prev)][move_to(prev)]) {
            return 3'500'000;
        }
    }

    int score = int(history_[us][move_from(m)][to]) + get_cont_history(ply, p, to);
    if (params_.tal_mode && (KING_RING_BB[~us][enemy_ksq] & sq_bb(to))) {
        score += 3'000; // Gentle ordering preference without distorting history
    }
    return score;
}

void Searcher::update_history(Color us, Move m, int bonus) {
    Square from = move_from(m);
    Square to = move_to(m);
    history_[us][from][to] = apply_gravity(history_[us][from][to], bonus);
}

void Searcher::update_cont_history(int ply, Piece p, Square to, int bonus) {
    if (ply <= 0 || p == NO_PIECE) return;
    Piece prev_p = piece_stack_[ply - 1];
    Move prev_m = move_stack_[ply - 1];
    if (prev_p == NO_PIECE || prev_m == MOVE_NONE) return;
    size_t idx = cont_idx(prev_p, move_to(prev_m), p, to);
    cont_history_[idx] = apply_gravity(cont_history_[idx], bonus);
}

void Searcher::update_cap_history(Piece p, Square to, PieceType cap_pt, int bonus) {
    if (p == NO_PIECE || cap_pt == PT_NONE) return;
    cap_history_[p][to][cap_pt] = apply_gravity(cap_history_[p][to][cap_pt], bonus);
}

Score Searcher::qsearch(Board& board, int ply, int qply, Score alpha, Score beta) {
    if (check_stop()) return alpha;

    ++stats_.nodes;
    ++stats_.qnodes;
    if (ply > stats_.seldepth) stats_.seldepth = ply;

    if (ply >= MAX_PLY - 1) return eval_score(board);
    if (board.is_repetition(ply) || board.halfmove_clock() >= 100 || board.is_material_draw()) {
        if (params_.tal_mode) {
            int c = params_.contempt_cp / 2;
            return (ply & 1) ? c : -c;
        }
        return SCORE_DRAW;
    }

    bool in_chk = board.in_check();
    Score stand_pat = -SCORE_INF;
    if (!in_chk) {
        stand_pat = eval_score(board);
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;
    }

    MoveList list;
    board.generate_pseudo_legal(list, in_chk ? GEN_ALL : GEN_CAPTURES);

    // Fast direct + discovered quiet checks on qply == 0 catch sharp tactical combinations & king hunts
    if (!in_chk && qply == 0) {
        board.generate_quiet_checks(list);
    }

    int scores[MAX_MOVES];
    for (int i = 0; i < list.size(); ++i) {
        Move m = list.moves[i];
        scores[i] = is_tactical(m) ? (100000 + mvv_lva(board, m)) : 50000;
    }

    int legal_cnt = 0;
    for (int i = 0; i < list.size(); ++i) {
        int best_idx = i;
        for (int j = i + 1; j < list.size(); ++j) {
            if (scores[j] > scores[best_idx]) best_idx = j;
        }
        std::swap(list.moves[i], list.moves[best_idx]);
        std::swap(scores[i], scores[best_idx]);

        Move m = list.moves[i];
        if (!board.is_legal(m)) continue;
        ++legal_cnt;

        if (!in_chk) {
            int cap_val = is_ep(m) ? PIECE_VALUES[PAWN]
                        : (board.piece_on(move_to(m)) != NO_PIECE
                               ? PIECE_VALUES[piece_type(board.piece_on(move_to(m)))]
                               : 0);
            int promo_val = is_promotion(m) ? PIECE_VALUES[promo_type(m)] : 0;
            if (!board.gives_check(m) && stand_pat + cap_val + promo_val + 200 < alpha) {
                continue;
            }
            if (is_tactical(m) && !board.see_ge(m, 0) && !board.gives_check(m)) {
                continue;
            }
        }

        do_move(board, ply, m);
        Score s = -qsearch(board, ply + 1, qply + 1, -beta, -alpha);
        undo_move(board, m);

        if (stop_.load(std::memory_order_relaxed)) return alpha;
        if (s >= beta) return beta;
        if (s > alpha) alpha = s;
    }

    if (in_chk && legal_cnt == 0) {
        return -SCORE_MATE + ply;
    }
    return alpha;
}

Score Searcher::negamax(Board& board, int depth, int ply, Score alpha, Score beta, bool cutnode) {
    pv_len_[ply] = 0;

    if (check_stop()) return alpha;

    if (depth <= 0) {
        return qsearch(board, ply, 0, alpha, beta);
    }

    ++stats_.nodes;
    if (ply > stats_.seldepth) stats_.seldepth = ply;

    bool root_node = (ply == 0);
    bool pv_node = (beta - alpha > 1);
    bool in_chk = board.in_check();
    Move excluded = excluded_stack_[ply];

    if (!root_node) {
        if (ply >= MAX_PLY - 1) return eval_score(board);
        if (board.is_repetition(ply) || board.halfmove_clock() >= 100 || board.is_material_draw()) {
            if (params_.tal_mode) {
                int c = params_.contempt_cp / 2;
                return (ply & 1) ? c : -c;
            }
            return SCORE_DRAW;
        }
        alpha = std::max(alpha, -SCORE_MATE + ply);
        beta  = std::min(beta,  SCORE_MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    // TT Probe (skip TT cutoff during singular verification when excluded != MOVE_NONE)
    TTData tte{};
    bool tt_hit = tt_.probe(board.key(), tte);
    Move tt_move = (tt_hit && excluded == MOVE_NONE) ? tte.move : MOVE_NONE;
    Score tt_score_val = tt_hit ? score_from_tt(tte.score, ply) : SCORE_NONE;
    Bound tt_bound = tt_hit ? tte.bound() : BOUND_NONE;
    int tt_depth = tt_hit ? int(tte.depth) : 0;

    if (tt_hit && excluded == MOVE_NONE && !pv_node && (!root_node || root_excluded_.empty()) && tt_depth >= depth) {
        if (tt_bound == BOUND_EXACT ||
            (tt_bound == BOUND_LOWER && tt_score_val >= beta) ||
            (tt_bound == BOUND_UPPER && tt_score_val <= alpha)) {
            return tt_score_val;
        }
    }

    Score static_eval = 0;
    int our_danger = 0;
    bool kd_ready = false;
    auto get_our_danger = [&]() -> int {
        if (!kd_ready) {
            int kd[2]{0, 0};
            compute_king_danger(board, kd);
            our_danger = kd[board.side_to_move()];
            kd_ready = true;
        }
        return our_danger;
    };

    if (in_chk) {
        eval_stack_[ply] = EvalSummary{};
        eval_stack_[ply].score = -SCORE_INF;
        static_eval = -SCORE_INF;
    } else if (use_nnue()) {
        static_eval = (tt_hit && tte.static_eval != 0) ? Score(tte.static_eval) : eval_score(board);
        eval_stack_[ply].score = static_eval;
    } else {
        EvalSummary ev = evaluate_full(board, params_);
        eval_stack_[ply] = ev;
        static_eval = (tt_hit && tte.static_eval != 0) ? Score(tte.static_eval) : ev.score;
        our_danger = ev.king_danger[board.side_to_move()];
        kd_ready = true;
    }

    bool improving = false;
    if (!in_chk) {
        if (ply >= 2 && eval_stack_[ply - 2].score != -SCORE_INF) {
            improving = eval_stack_[ply].score > eval_stack_[ply - 2].score;
        } else if (ply >= 4 && eval_stack_[ply - 4].score != -SCORE_INF) {
            improving = eval_stack_[ply].score > eval_stack_[ply - 4].score;
        } else {
            improving = true;
        }
    }

    Color us = board.side_to_move();
    Color them = ~us;
    Square enemy_ksq = board.king_sq(them);

    if (excluded == MOVE_NONE) {
        // Razoring
        if (!pv_node && !in_chk && depth <= 2 && static_eval + 180 * depth < alpha) {
            Score qs = qsearch(board, ply, 0, alpha, beta);
            if (qs <= alpha) return qs;
        }

        // Reverse Futility Pruning
        if (!pv_node && !in_chk && depth <= 7 &&
            static_eval - (85 - 20 * int(improving)) * depth >= beta && std::abs(beta) < SCORE_MATE_IN &&
            get_our_danger() < 75) {
            return static_eval;
        }

        // Null Move Pruning
        if (!pv_node && !in_chk && depth >= 3 && static_eval >= beta &&
            board.has_non_pawn_material(us) &&
            (ply == 0 || move_stack_[ply - 1] != MOVE_NONE) &&
            get_our_danger() < 85) {
            int R = 3 + depth / 4 + std::min(2, (static_eval - beta) / 200);
            do_null_move(board, ply);
            Score null_score = -negamax(board, depth - R, ply + 1, -beta, -beta + 1, !cutnode);
            undo_null_move(board);
            if (stop_.load(std::memory_order_relaxed)) return alpha;
            if (null_score >= beta) {
                return (null_score >= SCORE_MATE_IN) ? beta : null_score;
            }
        }

        // ProbCut: deep winning capture/promotion exceeding beta + margin reliably cuts off
        if (!pv_node && !in_chk && depth >= 5 && std::abs(beta) < SCORE_MATE_IN) {
            Score pc_beta = beta + 180;
            int pc_depth = depth - 4;
            int min_see = std::max(1, pc_beta - static_eval);
            MoveList pc_caps;
            board.generate_pseudo_legal(pc_caps, GEN_CAPTURES);
            int pc_scores[MAX_MOVES];
            for (int pi = 0; pi < pc_caps.size(); ++pi) {
                pc_scores[pi] = mvv_lva(board, pc_caps.moves[pi]);
            }
            int tried = 0;
            for (int pi = 0; pi < pc_caps.size() && tried < 6; ++pi) {
                int best_pi = pi;
                for (int pj = pi + 1; pj < pc_caps.size(); ++pj) {
                    if (pc_scores[pj] > pc_scores[best_pi]) best_pi = pj;
                }
                std::swap(pc_caps.moves[pi], pc_caps.moves[best_pi]);
                std::swap(pc_scores[pi], pc_scores[best_pi]);
                Move cm = pc_caps.moves[pi];
                if (!board.is_legal(cm) || !board.see_ge(cm, min_see)) continue;
                ++tried;
                do_move(board, ply, cm);
                Score ps = -qsearch(board, ply + 1, 0, -pc_beta, -pc_beta + 1);
                if (ps >= pc_beta) {
                    ps = -negamax(board, pc_depth, ply + 1, -pc_beta, -pc_beta + 1, !cutnode);
                }
                undo_move(board, cm);
                if (stop_.load(std::memory_order_relaxed)) return alpha;
                if (ps >= pc_beta) return ps;
            }
        }
    }

    // Internal Iterative Reductions
    if (depth >= 4 && tt_move == MOVE_NONE && !in_chk && excluded == MOVE_NONE) {
        --depth;
    }

    MoveList list;
    board.generate_pseudo_legal(list, GEN_ALL);

    // Count legal moves fast when in check (enables CNS-inspired narrow-evasion extension)
    int legal_total = 0;
    if (in_chk) {
        for (Move lm : list) {
            if (board.is_legal(lm)) ++legal_total;
        }
        if (legal_total == 0) return -SCORE_MATE + ply;
    }

    int scores[MAX_MOVES];
    for (int i = 0; i < list.size(); ++i) {
        scores[i] = score_move(board, list.moves[i], tt_move, ply, us, enemy_ksq);
    }

    Move best_move = MOVE_NONE;
    Score best_score = -SCORE_INF;
    Score orig_alpha = alpha;
    int legal_moves = 0;
    int moves_searched = 0;
    Move quiets_tried[MAX_MOVES];
    int quiet_cnt = 0;
    Move caps_tried[MAX_MOVES];
    int cap_cnt = 0;

    // Track sharp root candidate scores for zero-overhead Tal tiebreaking
    Move root_sharp_best = MOVE_NONE;
    Score root_sharp_score = -SCORE_INF;

    for (int i = 0; i < list.size(); ++i) {
        int best_idx = i;
        for (int j = i + 1; j < list.size(); ++j) {
            if (scores[j] > scores[best_idx]) best_idx = j;
        }
        std::swap(list.moves[i], list.moves[best_idx]);
        std::swap(scores[i], scores[best_idx]);

        Move m = list.moves[i];
        if (m == excluded) continue;
        if (root_node && !root_excluded_.empty() &&
            std::find(root_excluded_.begin(), root_excluded_.end(), m) != root_excluded_.end()) {
            continue;
        }
        if (!board.is_legal(m)) continue;
        ++legal_moves;

        bool tactical = is_tactical(m);
        bool gives_chk = board.gives_check(m);

        // Late Move Pruning (LMP)
        if (!root_node && !pv_node && !in_chk && !tactical && !gives_chk &&
            depth <= 3 && moves_searched >= (3 + depth * depth) / (improving ? 1 : 2)) {
            continue;
        }

        // Futility pruning
        if (!root_node && !pv_node && !in_chk && !tactical && !gives_chk &&
            depth <= 6 && moves_searched > 0 && static_eval + 90 * depth <= alpha &&
            std::abs(alpha) < SCORE_MATE_IN) {
            continue;
        }

        // History pruning at very shallow depth for terrible quiet moves
        if (!root_node && !pv_node && !in_chk && !tactical && !gives_chk &&
            depth <= 2 && moves_searched >= 4 && scores[i] < -2000 * depth) {
            continue;
        }

        // Extensions: Check + Forced Single/Double Evasion + Singular Extensions!
        int ext = 0;
        if (gives_chk && board.see_ge(m, -100)) {
            ext = 1;
        } else if (in_chk && legal_total <= 2 && depth >= 2) {
            ext = 1; // CNS-style narrow evasion cascade
        } else if (!root_node && excluded == MOVE_NONE && m == tt_move &&
                   depth >= 7 && tt_depth >= depth - 3 &&
                   (tt_bound == BOUND_LOWER || tt_bound == BOUND_EXACT) &&
                   std::abs(tt_score_val) < SCORE_MATE_IN) {
            Score sing_beta = tt_score_val - 2 * depth;
            excluded_stack_[ply] = m;
            Score sing_score = negamax(board, (depth - 1) / 2, ply, sing_beta - 1, sing_beta, cutnode);
            excluded_stack_[ply] = MOVE_NONE;
            if (stop_.load(std::memory_order_relaxed)) return alpha;
            if (sing_score < sing_beta) {
                ext = (!pv_node && sing_score < sing_beta - 55 && ply < depth * 2) ? 2 : 1;
            } else if (sing_beta >= beta) {
                return sing_beta; // Multi-cut
            }
        }

        int new_depth = depth - 1 + ext;

        if (!tactical && quiet_cnt < MAX_MOVES) quiets_tried[quiet_cnt++] = m;
        if (tactical && cap_cnt < MAX_MOVES) caps_tried[cap_cnt++] = m;

        Piece moved_p = board.piece_on(move_from(m));
        do_move(board, ply, m);

        Score score = -SCORE_INF;
        if (moves_searched == 0) {
            score = -negamax(board, new_depth, ply + 1, -beta, -alpha, false);
        } else {
            int R = 0;
            if (depth >= 3 && moves_searched >= (pv_node ? 4 : 2) && !in_chk && !tactical) {
                R = LMR_TABLE[std::min(63, depth)][std::min(63, moves_searched)];
                if (pv_node) R -= 1;
                if (gives_chk) R -= 1;
                if (cutnode) R += 1;
                if (!improving) R += 1;
                int hist_val = int(history_[us][move_from(m)][move_to(m)]) +
                               (ply > 0 && piece_stack_[ply - 1] != NO_PIECE && move_stack_[ply - 1] != MOVE_NONE
                                    ? int(cont_history_[cont_idx(piece_stack_[ply - 1], move_to(move_stack_[ply - 1]), moved_p, move_to(m))])
                                    : 0);
                R -= std::clamp(hist_val / 4096, -2, 2);
                R = std::clamp(R, 0, std::max(0, new_depth - 1));
            }

            // Root sharp tiebreak during iterative deepening: only on top 8 moves at depth >= 6
            if (root_node && params_.tal_mode && params_.sharp_tiebreak_cp > 0 &&
                depth >= 6 && moves_searched <= 8 && std::abs(alpha) < SCORE_MATE_IN &&
                (gives_chk || is_attacking_move(board, m, us, enemy_ksq) || !board.see_ge(m, 0))) {
                Score probe_alpha = alpha - params_.sharp_tiebreak_cp;
                score = -negamax(board, new_depth - R, ply + 1, -probe_alpha - 1, -probe_alpha, true);
                if (R > 0 && score > probe_alpha) {
                    score = -negamax(board, new_depth, ply + 1, -beta, -probe_alpha, false);
                } else if (score > probe_alpha && score < beta) {
                    score = -negamax(board, new_depth, ply + 1, -beta, -probe_alpha, false);
                }
                if (!stop_.load(std::memory_order_relaxed) && score > probe_alpha && score > root_sharp_score) {
                    root_sharp_score = score;
                    root_sharp_best = m;
                }
            } else {
                score = -negamax(board, new_depth - R, ply + 1, -alpha - 1, -alpha, true);
                if (R > 0 && score > alpha) {
                    score = -negamax(board, new_depth, ply + 1, -alpha - 1, -alpha, !cutnode);
                }
                if (pv_node && score > alpha && score < beta) {
                    score = -negamax(board, new_depth, ply + 1, -beta, -alpha, false);
                }
            }
        }

        undo_move(board, m);
        ++moves_searched;

        if (stop_.load(std::memory_order_relaxed)) return alpha;

        if (score > best_score) {
            best_score = score;
            best_move = m;

            if (score > alpha) {
                alpha = score;
                pv_table_[ply][0] = m;
                int child_len = pv_len_[ply + 1];
                for (int k = 0; k < child_len; ++k) {
                    pv_table_[ply][k + 1] = pv_table_[ply + 1][k];
                }
                pv_len_[ply] = child_len + 1;

                if (alpha >= beta) {
                    int bonus = depth * depth;
                    if (!tactical) {
                        if (ply < MAX_PLY && killers_[ply][0] != m) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = m;
                        }
                        if (ply > 0 && move_stack_[ply - 1] != MOVE_NONE) {
                            Move prev = move_stack_[ply - 1];
                            countermoves_[~us][move_from(prev)][move_to(prev)] = m;
                        }
                        update_history(us, m, bonus);
                        update_cont_history(ply, moved_p, move_to(m), bonus);
                        for (int q = 0; q < quiet_cnt - 1; ++q) {
                            Move qm = quiets_tried[q];
                            update_history(us, qm, -bonus);
                            update_cont_history(ply, board.piece_on(move_from(qm)), move_to(qm), -bonus);
                        }
                    } else {
                        Piece cap_v = board.piece_on(move_to(m));
                        PieceType cpt = is_ep(m) ? PAWN : piece_type(cap_v);
                        update_cap_history(moved_p, move_to(m), cpt, bonus);
                    }
                    for (int c = 0; c < cap_cnt - 1; ++c) {
                        Move cm = caps_tried[c];
                        if (cm == m) continue;
                        Piece cap_v = board.piece_on(move_to(cm));
                        PieceType cpt = is_ep(cm) ? PAWN : piece_type(cap_v);
                        update_cap_history(board.piece_on(move_from(cm)), move_to(cm), cpt, -bonus);
                    }
                    break;
                }
            }
        }
    }

    if (legal_moves == 0) {
        if (excluded != MOVE_NONE) return alpha;
        return in_chk ? (-SCORE_MATE + ply) : SCORE_DRAW;
    }

    // Zero-overhead sharp tiebreak at root: if a sharp attacking/sacrificial move scored within sharp_tiebreak_cp of best_score
    // (and best_score isn't already a mate or forced win we'd throw away), choose the sharper move!
    if (root_node && params_.tal_mode && params_.sharp_tiebreak_cp > 0 &&
        root_sharp_best != MOVE_NONE && root_sharp_best != best_move &&
        std::abs(best_score) < 300 &&
        root_sharp_score >= best_score - params_.sharp_tiebreak_cp) {
        best_move = root_sharp_best;
        best_score = root_sharp_score;
        pv_table_[0][0] = best_move;
        pv_len_[0] = 1;
        ++stats_.sharp_tiebreaks;
    }

    if (excluded == MOVE_NONE && (!root_node || root_excluded_.empty())) {
        Bound b = (best_score >= beta)     ? BOUND_LOWER
                : (best_score > orig_alpha) ? BOUND_EXACT
                                            : BOUND_UPPER;
        tt_.store(board.key(), best_move, best_score, in_chk ? Score(0) : static_eval, depth, b, ply);
    }
    return best_score;
}

SearchResult Searcher::think(Board& board, const SearchLimits& limits, bool uci_output) {
    stop_.store(false, std::memory_order_relaxed);
    start_time_ = std::chrono::steady_clock::now();
    stats_ = SearchStats{};
    reported_nodes_ = 0;
    max_nodes_ = limits.max_nodes;
    if (thread_id_ == 0) tt_.new_search();

    if (limits.infinite) {
        soft_limit_ms_ = 0;
        hard_limit_ms_ = 0;
    } else if (limits.movetime >= 0) {
        soft_limit_ms_ = std::max<int64_t>(5, limits.movetime - 15);
        hard_limit_ms_ = std::max<int64_t>(5, limits.movetime - 10);
    } else {
        int64_t our_t = (board.side_to_move() == WHITE) ? limits.wtime : limits.btime;
        int64_t our_i = (board.side_to_move() == WHITE) ? limits.winc  : limits.binc;
        if (our_t >= 0) {
            int mtg = (limits.movestogo > 0) ? limits.movestogo : 28;
            int64_t base = our_t / mtg + (our_i * 3) / 4;
            soft_limit_ms_ = std::clamp<int64_t>((base * 78) / 100, 8, std::max<int64_t>(8, our_t / 2));
            hard_limit_ms_ = std::clamp<int64_t>((base * 260) / 100, 12, std::max<int64_t>(12, our_t - 35));
        } else {
            soft_limit_ms_ = 0;
            hard_limit_ms_ = 0;
        }
    }

    MoveList root_legal;
    board.generate_legal(root_legal, GEN_ALL);
    SearchResult result;
    if (root_legal.size() == 0) return result;
    result.best_move = root_legal.moves[0];
    if (shared_stop_ && shared_stop_->load(std::memory_order_relaxed)) {
        stop_.store(true, std::memory_order_relaxed);
        return result;
    }

    // Lock NNUE slot once at root so interior nodes and qsearch never ping-pong
    // between phase nets and force expensive accumulator refreshes.
    if (use_nnue()) {
        search_slot_ = nnue_bank_->select_slot(board, params_.tal_mode);
        nnue_.reset(board, *nnue_bank_, search_slot_);
    }

    // Stagger Lazy SMP helper start depths and periodically skip depths so threads
    // diverge naturally across the shared lockless transposition table.
    Score prev_score = 0;
    int start_depth = (thread_id_ > 0 && limits.max_depth >= 2) ? (1 + (thread_id_ & 1)) : 1;
    int pv_count = (thread_id_ == 0)
                 ? std::clamp(params_.multipv, 1, std::max(1, root_legal.size()))
                 : 1;
    for (int depth = start_depth; depth <= limits.max_depth; ++depth) {
        if (thread_id_ > 0 && depth >= 3 && ((depth + thread_id_) % 3 == 0) && depth + 1 <= limits.max_depth) {
            continue;
        }
        root_excluded_.clear();
        bool aborted = false;

        for (int pv_idx = 0; pv_idx < pv_count; ++pv_idx) {
            Score alpha = -SCORE_INF;
            Score beta  = SCORE_INF;
            Score delta = 35;

            if (pv_idx == 0 && depth >= 4 && std::abs(prev_score) < SCORE_MATE_IN) {
                alpha = std::max(-SCORE_INF, prev_score - delta);
                beta  = std::min(SCORE_INF,  prev_score + delta);
            }

            Score score = 0;
            while (true) {
                score = negamax(board, depth, 0, alpha, beta, false);
                if (stop_.load(std::memory_order_relaxed) ||
                    (shared_stop_ && shared_stop_->load(std::memory_order_relaxed))) {
                    stop_.store(true, std::memory_order_relaxed);
                    break;
                }

                if (score <= alpha && alpha > -SCORE_INF) {
                    alpha = std::max(-SCORE_INF, alpha - delta);
                    delta = std::min<Score>(delta * 2, SCORE_INF);
                    if (delta >= 500) alpha = -SCORE_INF;
                } else if (score >= beta && beta < SCORE_INF) {
                    beta = std::min(SCORE_INF, beta + delta);
                    delta = std::min<Score>(delta * 2, SCORE_INF);
                    if (delta >= 500) beta = SCORE_INF;
                } else {
                    break;
                }
            }

            if (stop_.load(std::memory_order_relaxed) && (depth > 1 || pv_idx > 0)) {
                aborted = true;
                break;
            }

            if (pv_idx == 0) {
                prev_score = score;
                result.best_move = (pv_len_[0] > 0) ? pv_table_[0][0] : result.best_move;
                result.ponder_move = (pv_len_[0] > 1) ? pv_table_[0][1] : MOVE_NONE;
                result.score = score;
                result.depth = depth;
            }
            if (shared_nodes_ && stats_.nodes > reported_nodes_) {
                shared_nodes_->fetch_add(stats_.nodes - reported_nodes_, std::memory_order_relaxed);
                reported_nodes_ = stats_.nodes;
            }
            if (pv_idx == 0) result.stats = stats_;

            if (uci_output) {
                auto ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
                                                   std::chrono::steady_clock::now() - start_time_)
                                                   .count());
                uint64_t disp_nodes = shared_nodes_ ? shared_nodes_->load(std::memory_order_relaxed) : stats_.nodes;
                uint64_t nps = (disp_nodes * 1000ULL) / uint64_t(ms);
                std::cout << "info depth " << depth
                          << " seldepth " << stats_.seldepth;
                if (pv_count > 1) std::cout << " multipv " << (pv_idx + 1);
                if (std::abs(score) >= SCORE_MATE_IN) {
                    int mate_plies = SCORE_MATE - std::abs(score);
                    int mate_moves = (mate_plies + 1) / 2;
                    std::cout << " score mate " << (score > 0 ? mate_moves : -mate_moves);
                } else {
                    std::cout << " score cp " << score;
                }
                std::cout << " nodes " << disp_nodes
                          << " nps " << nps
                          << " hashfull " << tt_.hashfull()
                          << " time " << ms
                          << " pv";
                if (pv_len_[0] > 0) {
                    for (int k = 0; k < pv_len_[0]; ++k) {
                        std::cout << " " << move_to_uci(pv_table_[0][k]);
                    }
                } else if (pv_idx == 0) {
                    std::cout << " " << move_to_uci(result.best_move);
                }
                std::cout << std::endl;
            }

            if (pv_len_[0] > 0) {
                root_excluded_.push_back(pv_table_[0][0]);
            }
            if (stop_.load(std::memory_order_relaxed)) {
                aborted = true;
                break;
            }
        }
        root_excluded_.clear();
        if (aborted) break;

        if (root_legal.size() == 1 && depth >= 4 && !limits.infinite) break;

        if (soft_limit_ms_ > 0) {
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - start_time_)
                               .count();
            if (elapsed >= soft_limit_ms_) break;
        }
    }

    // Dark Forest v3: run ONCE on Thread 0 final completed depth when sharp candidates sit close to best_move (single-PV play)
    if (thread_id_ == 0 && pv_count == 1 && params_.tal_mode && params_.dark_forest_max_cp > 0 &&
        result.depth >= 6 && std::abs(result.score) < 260 &&
        root_legal.size() > 1 && !stop_.load(std::memory_order_relaxed)) {

        bool has_time = true;
        if (hard_limit_ms_ > 0) {
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - start_time_)
                               .count();
            if (elapsed >= (hard_limit_ms_ * 80) / 100) has_time = false;
        }

        if (has_time) {
            Color us = board.side_to_move();
            Square enemy_ksq = board.king_sq(~us);
            int probe_d = std::max(3, result.depth - 2);

            struct DFCand { Move m; Score raw; int total; };
            std::vector<DFCand> cands;
            cands.push_back({result.best_move, result.score, result.score});

            int checked = 0;
            for (Move m : root_legal) {
                if (m == result.best_move) continue;
                bool sharp = board.gives_check(m) || is_attacking_move(board, m, us, enemy_ksq) || !board.see_ge(m, 0);
                if (!sharp) continue;
                if (checked >= 3) break;
                ++checked;

                do_move(board, 0, m);
                Score rs = -negamax(board, probe_d, 1, -result.score - params_.dark_forest_max_cp - 10, -result.score + params_.dark_forest_max_cp + 10, false);
                undo_move(board, m);
                if (stop_.load(std::memory_order_relaxed)) break;

                if (rs >= result.score - params_.dark_forest_max_cp && rs > -SCORE_MATE_IN) {
                    cands.push_back({m, rs, rs});
                }
            }

            if (!stop_.load(std::memory_order_relaxed) && cands.size() > 1) {
                for (auto& c : cands) {
                    int p = dark_forest_pressure(board, c.m, c.raw);
                    if (stop_.load(std::memory_order_relaxed)) break;
                    c.total = c.raw + p;
                }
                if (!stop_.load(std::memory_order_relaxed)) {
                    auto best_it = std::max_element(cands.begin(), cands.end(),
                        [](const DFCand& a, const DFCand& b) { return a.total < b.total; });
                    if (best_it->m != result.best_move && best_it->total > cands[0].total + 4) {
                        result.best_move = best_it->m;
                        result.ponder_move = MOVE_NONE;
                        result.score = best_it->raw;
                        ++stats_.sharp_tiebreaks;
                        if (uci_output) {
                            auto ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
                                                               std::chrono::steady_clock::now() - start_time_)
                                                               .count());
                            uint64_t disp_nodes = shared_nodes_ ? shared_nodes_->load(std::memory_order_relaxed) : stats_.nodes;
                            uint64_t nps = (disp_nodes * 1000ULL) / uint64_t(ms);
                            std::cout << "info depth " << result.depth << " seldepth " << stats_.seldepth
                                      << " score cp " << result.score
                                      << " nodes " << disp_nodes << " nps " << nps
                                      << " hashfull " << tt_.hashfull() << " time " << ms
                                      << " pv " << move_to_uci(result.best_move) << std::endl;
                        }
                    }
                }
            }
        }
    }

    return result;
}

int Searcher::dark_forest_pressure(Board& board, Move cand, Score raw_score) {
    Color us = board.side_to_move();
    Color them = ~us;
    bool is_sac = !is_castle(cand) && !board.see_ge(cand, -30);

    do_move(board, 0, cand);
    EvalSummary post_ev = eval_node(board);
    int enemy_kd = post_ev.king_danger[them];

    MoveList replies;
    board.generate_legal(replies, GEN_ALL);
    if (replies.size() <= 1) {
        undo_move(board, cand);
        return (enemy_kd >= 50 || is_sac) ? 18 : 0;
    }

    Score opp_best = SCORE_INF;
    Move opp_best_m = MOVE_NONE;
    int post_best_kd = 0;
    Score reply_scores[10]{};
    int cnt = std::min(replies.size(), 10);

    for (int i = 0; i < cnt; ++i) {
        Move r = replies.moves[i];
        do_move(board, 1, r);
        Score s = negamax(board, 2, 2, raw_score - 200, raw_score + 250, false);
        int kd = eval_node(board).king_danger[them];
        undo_move(board, r);
        reply_scores[i] = s;
        if (stop_.load(std::memory_order_relaxed)) {
            undo_move(board, cand);
            return 0;
        }
        if (s < opp_best) {
            opp_best = s;
            opp_best_m = r;
            post_best_kd = kd;
        }
    }
    undo_move(board, cand);

    // Filter trivial recaptures where opponent safely absorbs everything and extinguishes king attack
    if (opp_best_m != MOVE_NONE && is_capture(opp_best_m) &&
        move_to(opp_best_m) == move_to(cand) && post_best_kd < 65) {
        return 0;
    }

    int safe_replies = 0;
    for (int i = 0; i < cnt; ++i) {
        if (reply_scores[i] <= opp_best + 45) ++safe_replies;
    }

    int bonus = 0;
    if (params_.queen_attack_keep > 0 && board.pieces(WHITE, QUEEN) && board.pieces(BLACK, QUEEN) &&
        enemy_kd - post_ev.king_danger[us] >= 35) {
        bonus += params_.queen_attack_keep / 2;
    }
    if (safe_replies == 1) bonus += 12;
    else if (safe_replies == 2) bonus += 6;
    if (post_best_kd >= 75) bonus += 8;
    if (enemy_kd >= 90) bonus += 5;
    if (is_sac && post_best_kd >= 65) bonus += 8;
    return std::min(bonus, params_.dark_forest_max_cp);
}

} // namespace openmor
