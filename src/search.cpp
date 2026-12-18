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
            LMR_TABLE[d][m] = int(0.65 + std::log(double(d)) * std::log(double(m)) / 2.15);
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

} // namespace

Searcher::Searcher(TranspositionTable& tt) : tt_(tt) {
    init_lmr();
    clear_heuristics();
}

void Searcher::clear_heuristics() {
    std::memset(killers_, 0, sizeof(killers_));
    std::memset(countermoves_, 0, sizeof(countermoves_));
    std::memset(history_, 0, sizeof(history_));
    std::memset(pv_table_, 0, sizeof(pv_table_));
    std::memset(pv_len_, 0, sizeof(pv_len_));
    std::memset(move_stack_, 0, sizeof(move_stack_));
}

bool Searcher::check_stop() {
    if (stop_.load(std::memory_order_relaxed)) return true;
    if (max_nodes_ > 0 && stats_.nodes >= max_nodes_) {
        stop_.store(true, std::memory_order_relaxed);
        return true;
    }
    if ((stats_.nodes & 2047ULL) == 0 && hard_limit_ms_ > 0) {
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - start_time_)
                           .count();
        if (elapsed >= hard_limit_ms_) {
            stop_.store(true, std::memory_order_relaxed);
            return true;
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

bool Searcher::is_sacrifice_move(const Board& board, Move m) const {
    if (is_castle(m)) return false;
    return !board.see_ge(m, -40);
}

int Searcher::score_move(const Board& board, Move m, Move tt_move, int ply,
                         Color us, Square enemy_ksq, bool king_hot) const {
    if (m == tt_move) return 10'000'000;

    if (is_tactical(m)) {
        bool good = board.see_ge(m, 0);
        int mv = mvv_lva(board, m);
        if (good) return 5'000'000 + mv;
        if (params_.tal_mode && (KING_RING_BB[~us][enemy_ksq] & sq_bb(move_to(m)))) {
            return 1'200'000 + mv; // Keep king-zone sacrificial captures well ahead of junk
        }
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

    int score = int(history_[us][move_from(m)][move_to(m)]);
    if (params_.tal_mode) {
        if (is_attacking_move(board, m, us, enemy_ksq)) {
            score += king_hot ? 24'000 : 8'000;
        }
    }
    return score;
}

void Searcher::update_history(Color us, Move m, int bonus) {
    Square from = move_from(m);
    Square to = move_to(m);
    int val = history_[us][from][to];
    int clamped = std::clamp(bonus, -400, 400);
    val += clamped * 32 - (val * std::abs(clamped)) / 512;
    history_[us][from][to] = int16_t(std::clamp(val, -16384, 16384));
}

Score Searcher::qsearch(Board& board, int ply, int qply, Score alpha, Score beta) {
    if (check_stop()) return alpha;

    ++stats_.nodes;
    ++stats_.qnodes;
    if (ply > stats_.seldepth) stats_.seldepth = ply;

    if (ply >= MAX_PLY - 1) return evaluate(board, params_);
    if (board.is_repetition(ply) || board.halfmove_clock() >= 100 || board.is_material_draw()) {
        return SCORE_DRAW;
    }

    bool in_chk = board.in_check();
    Score stand_pat = -SCORE_INF;
    if (!in_chk) {
        stand_pat = evaluate(board, params_);
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;
    }

    MoveList list;
    board.generate_pseudo_legal(list, in_chk ? GEN_ALL : GEN_CAPTURES);

    // Also include checks on qply == 0 when not in check (catches hidden tactical forks/mates)
    if (!in_chk && qply == 0) {
        MoveList quiets;
        board.generate_pseudo_legal(quiets, GEN_QUIETS);
        for (Move m : quiets) {
            if (board.gives_check(m)) list.push(m);
        }
    }

    int scores[MAX_MOVES];
    Color us = board.side_to_move();
    Square enemy_ksq = board.king_sq(~us);
    for (int i = 0; i < list.size(); ++i) {
        Move m = list.moves[i];
        scores[i] = is_tactical(m) ? (100000 + mvv_lva(board, m)) : 50000;
        if (params_.tal_mode && (KING_RING_BB[~us][enemy_ksq] & sq_bb(move_to(m)))) {
            scores[i] += 5000;
        }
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
            // Delta pruning (widened if Tal mode & hitting king zone)
            int cap_val = is_ep(m) ? PIECE_VALUES[PAWN]
                        : (board.piece_on(move_to(m)) != NO_PIECE
                               ? PIECE_VALUES[piece_type(board.piece_on(move_to(m)))]
                               : 0);
            int promo_val = is_promotion(m) ? PIECE_VALUES[promo_type(m)] : 0;
            int margin = params_.tal_mode ? 320 : 200;
            if (!board.gives_check(m) && stand_pat + cap_val + promo_val + margin < alpha) {
                continue;
            }
            if (is_tactical(m) && !board.see_ge(m, params_.tal_mode ? -60 : 0) && !board.gives_check(m)) {
                continue;
            }
        }

        board.make_move(m);
        move_stack_[ply] = m;
        Score s = -qsearch(board, ply + 1, qply + 1, -beta, -alpha);
        board.unmake_move(m);

        if (stop_.load(std::memory_order_relaxed)) return alpha;
        if (s >= beta) return beta;
        if (s > alpha) alpha = s;
    }

    if (in_chk && legal_cnt == 0) {
        return -SCORE_MATE + ply;
    }
    return alpha;
}

Score Searcher::negamax(Board& board, int depth, int ply, Score alpha, Score beta, bool cutnode, int tal_ext_budget) {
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

    if (!root_node) {
        if (ply >= MAX_PLY - 1) return evaluate(board, params_);
        if (board.is_repetition(ply) || board.halfmove_clock() >= 100 || board.is_material_draw()) {
            return SCORE_DRAW;
        }
        // Mate distance pruning
        alpha = std::max(alpha, -SCORE_MATE + ply);
        beta  = std::min(beta,  SCORE_MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    // TT Probe
    bool tt_hit = false;
    TTEntry* tte = tt_.probe(board.key(), tt_hit);
    Move tt_move = tt_hit ? tte->move : MOVE_NONE;
    if (tt_hit && !pv_node && tte->depth >= depth) {
        Score tt_score = score_from_tt(tte->score, ply);
        Bound b = tte->bound();
        if (b == BOUND_EXACT ||
            (b == BOUND_LOWER && tt_score >= beta) ||
            (b == BOUND_UPPER && tt_score <= alpha)) {
            return tt_score;
        }
    }

    EvalSummary ev = evaluate_full(board, params_);
    eval_stack_[ply] = ev;
    Score static_eval = (tt_hit && tte->static_eval != 0) ? Score(tte->static_eval) : ev.score;
    Color us = board.side_to_move();
    Color them = ~us;
    Square enemy_ksq = board.king_sq(them);
    int our_danger = ev.king_danger[us];
    int enemy_danger = ev.king_danger[them];
    bool king_hot = (enemy_danger >= 50);

    // Razoring
    if (!pv_node && !in_chk && depth <= 2 && static_eval + 180 * depth < alpha) {
        Score qs = qsearch(board, ply, 0, alpha, beta);
        if (qs <= alpha) return qs;
    }

    // Reverse Futility Pruning (disabled when our own king is under serious fire)
    if (!pv_node && !in_chk && depth <= 7 && our_danger < 75 &&
        static_eval - 85 * depth >= beta && std::abs(beta) < SCORE_MATE_IN) {
        return static_eval;
    }

    // Null Move Pruning (disabled under high danger to our king)
    if (!pv_node && !in_chk && depth >= 3 && static_eval >= beta &&
        our_danger < 85 && board.has_non_pawn_material(us) &&
        (ply == 0 || move_stack_[ply - 1] != MOVE_NONE)) {
        int R = 3 + depth / 4 + std::min(2, (static_eval - beta) / 200);
        board.make_null_move();
        move_stack_[ply] = MOVE_NONE;
        Score null_score = -negamax(board, depth - R, ply + 1, -beta, -beta + 1, !cutnode, tal_ext_budget);
        board.unmake_null_move();
        if (stop_.load(std::memory_order_relaxed)) return alpha;
        if (null_score >= beta) {
            return (null_score >= SCORE_MATE_IN) ? beta : null_score;
        }
    }

    // Internal Iterative Reductions (if no TT move on deep node)
    if (depth >= 4 && tt_move == MOVE_NONE && !in_chk) {
        --depth;
    }

    MoveList list;
    board.generate_pseudo_legal(list, GEN_ALL);

    int scores[MAX_MOVES];
    for (int i = 0; i < list.size(); ++i) {
        scores[i] = score_move(board, list.moves[i], tt_move, ply, us, enemy_ksq, king_hot);
    }

    Move best_move = MOVE_NONE;
    Score best_score = -SCORE_INF;
    Score orig_alpha = alpha;
    int legal_moves = 0;
    int moves_searched = 0;
    Move quiets_tried[MAX_MOVES];
    int quiet_cnt = 0;

    for (int i = 0; i < list.size(); ++i) {
        int best_idx = i;
        for (int j = i + 1; j < list.size(); ++j) {
            if (scores[j] > scores[best_idx]) best_idx = j;
        }
        std::swap(list.moves[i], list.moves[best_idx]);
        std::swap(scores[i], scores[best_idx]);

        Move m = list.moves[i];
        if (!board.is_legal(m)) continue;
        ++legal_moves;

        bool tactical = is_tactical(m);
        bool gives_chk = board.gives_check(m);
        bool att_move = params_.tal_mode && is_attacking_move(board, m, us, enemy_ksq);
        bool is_sac = params_.tal_mode && is_sacrifice_move(board, m);

        // Futility pruning (never prune checks or Tal attacking moves!)
        if (!root_node && !pv_node && !in_chk && !tactical && !gives_chk && !att_move &&
            depth <= 6 && moves_searched > 0 && static_eval + 95 * depth <= alpha &&
            std::abs(alpha) < SCORE_MATE_IN) {
            continue;
        }

        // Extension logic
        int ext = 0;
        if (gives_chk) {
            ext = 1;
        } else if (params_.tal_mode && params_.attack_extend && tal_ext_budget > 0 &&
                   (att_move && is_sac && enemy_danger >= 80)) {
            ext = 1;
        }

        int new_depth = depth - 1 + ext;
        int next_budget = tal_ext_budget - (ext && !gives_chk ? 1 : 0);

        if (!tactical && quiet_cnt < MAX_MOVES) quiets_tried[quiet_cnt++] = m;

        board.make_move(m);
        tt_.prefetch(board.key());
        move_stack_[ply] = m;

        Score score = -SCORE_INF;
        if (moves_searched == 0) {
            score = -negamax(board, new_depth, ply + 1, -beta, -alpha, false, next_budget);
        } else {
            int R = 0;
            if (depth >= 3 && moves_searched >= (pv_node ? 4 : 2) && !in_chk && (!tactical || (params_.tal_mode && !board.see_ge(m, 0) && !att_move))) {
                R = LMR_TABLE[std::min(63, depth)][std::min(63, moves_searched)];
                if (pv_node) R -= 1;
                if (gives_chk) R -= 1;
                if (cutnode) R += 1;

                if (params_.tal_mode && params_.sac_lmr_exempt) {
                    if (att_move || (is_sac && enemy_danger >= 40)) {
                        R = std::max(0, R - 2);
                    } else if (params_.passive_prune_bias && king_hot && !tactical) {
                        R += 1;
                    }
                }
                R = std::clamp(R, 0, std::max(0, new_depth - 1));
            }

            // Reduced zero-window search
            score = -negamax(board, new_depth - R, ply + 1, -alpha - 1, -alpha, true, next_budget);

            // Re-search at full depth if LMR failed high
            if (R > 0 && score > alpha) {
                score = -negamax(board, new_depth, ply + 1, -alpha - 1, -alpha, !cutnode, next_budget);
            }
            // Re-search with full window on PV node
            if (pv_node && score > alpha && score < beta) {
                score = -negamax(board, new_depth, ply + 1, -beta, -alpha, false, next_budget);
            }
        }

        board.unmake_move(m);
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
                    if (!tactical) {
                        if (ply < MAX_PLY) {
                            if (killers_[ply][0] != m) {
                                killers_[ply][1] = killers_[ply][0];
                                killers_[ply][0] = m;
                            }
                        }
                        if (ply > 0 && move_stack_[ply - 1] != MOVE_NONE) {
                            Move prev = move_stack_[ply - 1];
                            countermoves_[~us][move_from(prev)][move_to(prev)] = m;
                        }
                        update_history(us, m, depth * depth);
                        for (int q = 0; q < quiet_cnt - 1; ++q) {
                            update_history(us, quiets_tried[q], -(depth * depth));
                        }
                    }
                    break;
                }
            }
        }
    }

    if (legal_moves == 0) {
        return in_chk ? (-SCORE_MATE + ply) : SCORE_DRAW;
    }

    Bound b = (best_score >= beta)     ? BOUND_LOWER
            : (best_score > orig_alpha) ? BOUND_EXACT
                                        : BOUND_UPPER;
    tt_.store(board.key(), best_move, best_score, static_eval, depth, b, ply);
    return best_score;
}

int Searcher::compute_fragility_bonus(Board& board, Move cand, int probe_depth, Score raw_score) {
    Color us = board.side_to_move();
    Color them = ~us;
    bool is_sac = is_sacrifice_move(board, cand);
    bool gives_chk = board.gives_check(cand);

    board.make_move(cand);
    move_stack_[0] = cand;
    EvalSummary post_ev = evaluate_full(board, params_);
    int enemy_danger = post_ev.king_danger[them];

    MoveList replies;
    board.generate_legal(replies, GEN_ALL);
    if (replies.size() <= 1) {
        board.unmake_move(cand);
        // Opponent forced into single legal reply: high tactical forcing bonus!
        return (is_sac || gives_chk || enemy_danger >= 60) ? (params_.fragility_bonus_max / 2) : 0;
    }

    // Find opponent's 1st and 2nd best defensive scores (from OUR perspective, lower = better for opponent)
    Score opp_best_for_us = SCORE_INF;
    Score opp_second_for_us = SCORE_INF;

    // Probe up to 12 most plausible replies cleanly
    int limit = std::min(replies.size(), 14);
    for (int i = 0; i < limit; ++i) {
        Move r = replies.moves[i];
        board.make_move(r);
        move_stack_[1] = r;
        Score s = negamax(board, probe_depth, 2, raw_score - 350, raw_score + 450, false, 0);
        board.unmake_move(r);

        if (stop_.load(std::memory_order_relaxed)) {
            board.unmake_move(cand);
            return 0;
        }
        if (s < opp_best_for_us) {
            opp_second_for_us = opp_best_for_us;
            opp_best_for_us = s;
        } else if (s < opp_second_for_us) {
            opp_second_for_us = s;
        }
    }

    board.unmake_move(cand);

    int narrowness = std::max(0, opp_second_for_us - opp_best_for_us);
    int bonus = 0;
    if (narrowness >= 45 || (is_sac && enemy_danger >= 60)) {
        bonus = narrowness / 5;
        if (enemy_danger >= 80) bonus += 16;
        if (is_sac) bonus += 18;
        if (gives_chk) bonus += 8;
    }
    return std::clamp(bonus, 0, params_.fragility_bonus_max);
}

SearchResult Searcher::think(Board& board, const SearchLimits& limits, bool uci_output) {
    stop_.store(false, std::memory_order_relaxed);
    start_time_ = std::chrono::steady_clock::now();
    stats_ = SearchStats{};
    max_nodes_ = limits.max_nodes;
    tt_.new_search();

    // Time allocation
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

    Score prev_score = 0;
    for (int depth = 1; depth <= limits.max_depth; ++depth) {
        Score alpha = -SCORE_INF;
        Score beta  = SCORE_INF;
        Score delta = 35;

        if (depth >= 4 && std::abs(prev_score) < SCORE_MATE_IN) {
            alpha = std::max(-SCORE_INF, prev_score - delta);
            beta  = std::min(SCORE_INF,  prev_score + delta);
        }

        Score score = 0;
        while (true) {
            score = negamax(board, depth, 0, alpha, beta, false, params_.tal_mode ? 2 : 0);
            if (stop_.load(std::memory_order_relaxed)) break;

            if (score <= alpha) {
                alpha = std::max(-SCORE_INF, alpha - delta);
                delta *= 2;
                if (delta >= 500) alpha = -SCORE_INF;
            } else if (score >= beta) {
                beta = std::min(SCORE_INF, beta + delta);
                delta *= 2;
                if (delta >= 500) beta = SCORE_INF;
            } else {
                break;
            }
        }

        if (stop_.load(std::memory_order_relaxed) && depth > 1) break;

        prev_score = score;
        Move iter_best = (pv_len_[0] > 0) ? pv_table_[0][0] : result.best_move;
        Move iter_ponder = (pv_len_[0] > 1) ? pv_table_[0][1] : MOVE_NONE;
        Score display_score = score;

        // Dark Forest / Defense-Fragility Root Selection (only when safe to test top aggressive alternatives)
        if (params_.tal_mode && params_.fragility_bonus_max > 0 &&
            depth >= 5 && std::abs(score) < SCORE_MATE_IN &&
            root_legal.size() > 1 && !stop_.load(std::memory_order_relaxed)) {

            bool time_ok = true;
            if (soft_limit_ms_ > 0) {
                auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - start_time_)
                                   .count();
                if (elapsed * 2 >= soft_limit_ms_) time_ok = false;
            }

            if (time_ok) {
                Color us = board.side_to_move();
                Square enemy_ksq = board.king_sq(~us);

                struct Cand { Move m; Score raw; int practical; };
                std::vector<Cand> cands;
                cands.push_back({iter_best, score, score});

                int extra = 0;
                for (Move m : root_legal) {
                    if (m == iter_best) continue;
                    bool interesting = board.gives_check(m) ||
                                       is_attacking_move(board, m, us, enemy_ksq) ||
                                       is_sacrifice_move(board, m);
                    if (!interesting) continue;
                    if (extra >= 4) break;
                    ++extra;

                    board.make_move(m);
                    move_stack_[0] = m;
                    Score rs = -negamax(board, depth - 1, 1, -score - 150, -score + 150, false, 1);
                    board.unmake_move(m);
                    if (stop_.load(std::memory_order_relaxed)) break;

                    // Only consider moves within reasonable compensation bounds (~115 cp)
                    if (rs >= score - 115 && rs > -SCORE_MATE_IN) {
                        cands.push_back({m, rs, rs});
                    }
                }

                if (!stop_.load(std::memory_order_relaxed) && cands.size() > 1) {
                    int probe_d = std::clamp(depth - 4, 1, 3);
                    for (auto& c : cands) {
                        int fb = compute_fragility_bonus(board, c.m, probe_d, c.raw);
                        if (stop_.load(std::memory_order_relaxed)) break;
                        c.practical = c.raw + fb;
                    }
                    if (!stop_.load(std::memory_order_relaxed)) {
                        auto best_it = std::max_element(cands.begin(), cands.end(),
                            [](const Cand& a, const Cand& b) { return a.practical < b.practical; });
                        if (best_it->m != iter_best && best_it->practical > cands[0].practical + 12) {
                            iter_best = best_it->m;
                            display_score = best_it->raw;
                            iter_ponder = MOVE_NONE;
                            ++stats_.fragility_overrides;
                        }
                    }
                }
            }
        }

        result.best_move = iter_best;
        result.ponder_move = iter_ponder;
        result.score = display_score;
        result.depth = depth;
        result.stats = stats_;

        if (uci_output) {
            auto ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
                                               std::chrono::steady_clock::now() - start_time_)
                                               .count());
            uint64_t nps = (stats_.nodes * 1000ULL) / uint64_t(ms);
            std::cout << "info depth " << depth << " seldepth " << stats_.seldepth;
            if (std::abs(display_score) >= SCORE_MATE_IN) {
                int mate_plies = SCORE_MATE - std::abs(display_score);
                int mate_moves = (mate_plies + 1) / 2;
                std::cout << " score mate " << (display_score > 0 ? mate_moves : -mate_moves);
            } else {
                std::cout << " score cp " << display_score;
            }
            std::cout << " nodes " << stats_.nodes
                      << " nps " << nps
                      << " hashfull " << tt_.hashfull()
                      << " time " << ms
                      << " pv";
            if (iter_best == pv_table_[0][0] && pv_len_[0] > 0) {
                for (int k = 0; k < pv_len_[0]; ++k) {
                    std::cout << " " << move_to_uci(pv_table_[0][k]);
                }
            } else {
                std::cout << " " << move_to_uci(iter_best);
            }
            std::cout << std::endl;
        }

        if (root_legal.size() == 1 && depth >= 4 && !limits.infinite) break;

        if (soft_limit_ms_ > 0) {
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - start_time_)
                               .count();
            if (elapsed >= soft_limit_ms_) break;
        }
    }

    return result;
}

} // namespace openmor
