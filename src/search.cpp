#include "search.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <thread>

// =============================================================================
// search.cpp — Alpha-Beta Negamax, Quiescence, Lazy SMP, and Dark Forest
// =============================================================================
// End-to-end flow for one move search:
//   1. think() sets time/node budgets, locks the NNUE phase slot once at root,
//      and runs iterative deepening (staggered across Lazy SMP helpers).
//   2. Each depth calls negamax() with aspiration windows (and MultiPV root
//      exclusions on thread 0), reusing the shared lockless transposition table.
//   3. negamax() probes the TT, evaluates statically (lazily computing king
//      danger), runs pre-loop pruning (razoring, RFP, NMP, ProbCut, IIR),
//      orders moves lazily with selection sort, applies forward pruning (LMP,
//      futility, history), extensions (check, narrow evasion, singular /
//      double-singular with multi-cut), PVS + history-modulated LMR, triangular
//      PV propagation, gravity history updates, and stores the TT entry.
//   4. At depth <= 0, qsearch() resolves captures, promotions, check evasions,
//      and first-ply quiet checks so static eval never judges mid-tactic.
//   5. After thread 0 finishes its last depth in single-PV Tal mode, Dark
//      Forest optionally re-evaluates close sharp root candidates by measuring
//      practical defensive pressure via dark_forest_pressure().
// =============================================================================

namespace openmor {

namespace {

// Logarithmic Late Move Reduction lookup indexed by [depth][moves_searched].
// Row 0 and column 0 remain 0; entries are clamped at index 63 at lookup time.
int LMR_TABLE[64][64]{};
bool lmr_initialized = false;

// Initializes the LMR table once using a classic logarithmic curve:
//   R(d, m) = floor(0.75 + ln(d) * ln(m) / 2.05)
// Why logarithmic? Deeper searches trust move ordering more, and later moves
// are increasingly unlikely to raise alpha, yet reductions must grow gently
// so tactical resources near the middle of the move list are not starved.
void init_lmr() {
    if (lmr_initialized) return;
    lmr_initialized = true;
    for (int d = 1; d < 64; ++d) {
        for (int m = 1; m < 64; ++m) {
            LMR_TABLE[d][m] = int(0.75 + std::log(double(d)) * std::log(double(m)) / 2.05);
        }
    }
}

// Most Valuable Victim - Least Valuable Attacker (MVV-LVA) ordering score.
// Scaling the victim by 10 ensures winning/high-value victims (e.g. PxQ) sort
// strictly ahead of equal or smaller victims (e.g. QxR), while subtracting the
// attacker value prefers cheaper captors for the same victim. En passant targets
// an empty square so its victim is explicitly treated as PAWN.
int mvv_lva(const Board& board, Move m) {
    Piece victim = board.piece_on(move_to(m));
    PieceType vpt = is_ep(m) ? PAWN : piece_type(victim);
    PieceType apt = piece_type(board.piece_on(move_from(m)));
    int score = (vpt != PT_NONE ? PIECE_VALUES[vpt] * 10 : 0) - PIECE_VALUES[apt];
    if (is_promotion(m)) score += PIECE_VALUES[promo_type(m)] * 10;
    return score;
}

// Flattens 4D 1-ply continuation-history coordinates into cont_history_:
//   (previous piece [0..11], previous to-sq [0..63],
//    current piece  [0..11], current  to-sq [0..63])
// Total size = 12 * 64 * 12 * 64 = 589,824 entries.
inline size_t cont_idx(Piece pp, Square pto, Piece cp, Square cto) {
    return (((size_t(pp) * 64 + size_t(pto)) * 12 + size_t(cp)) * 64) + size_t(cto);
}

// Gravity history update formula used by main, continuation, and capture histories:
//   c = clamp(bonus, -400, 400)
//   v = cur + c * 32 - (cur * |c|) / 512
//   return clamp(v, -16384, 16384)
// The linear term (c * 32) rewards/penalizes proportionally to depth^2, while
// the damping term (-cur * |c| / 512) decays existing magnitude toward zero.
// Because c * 32 - cur * |c| / 512 hits equilibrium at |cur| = 32 * 512 = 16384,
// entries naturally saturate inside [-16384, 16384] and adapt smoothly to new
// subtrees instead of freezing at extreme values or overflowing int16_t.
inline int16_t apply_gravity(int16_t cur, int bonus) {
    int c = std::clamp(bonus, -400, 400);
    int v = int(cur) + c * 32 - (int(cur) * std::abs(c)) / 512;
    return int16_t(std::clamp(v, -16384, 16384));
}

} // namespace

// Allocates the flat 1-ply continuation history table (~1.18 MB), ensures the
// LMR lookup table is populated, and resets all move-ordering heuristics.
Searcher::Searcher(TranspositionTable& tt, const NnueBank* nnue_bank)
    : tt_(tt), nnue_bank_(nnue_bank), cont_history_(12ULL * 64 * 12 * 64, 0) {
    init_lmr();
    clear_heuristics();
}

// Executes a normal move and keeps NNUE accumulators, TT prefetch, and ply
// stacks synchronized. push_move() must run BEFORE board.make_move() because it
// inspects the pre-move piece layout, and tt_.prefetch() overlaps DRAM latency
// of the child position's TT lookup with node setup work.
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

// Reverts a normal move; NNUE accumulator pop happens after unmake_move().
void Searcher::undo_move(Board& board, Move m) {
    board.unmake_move(m);
    if (use_nnue()) nnue_.pop();
}

// Passes the turn for Null Move Pruning. Recording MOVE_NONE / NO_PIECE acts as
// a sentinel that both forbids consecutive null moves and cleanly breaks
// countermove and continuation-history lookups across the pass.
void Searcher::do_null_move(Board& board, int ply) {
    if (use_nnue()) nnue_.push_null();
    board.make_null_move();
    move_stack_[ply] = MOVE_NONE;
    piece_stack_[ply] = NO_PIECE;
}

// Reverts a null move and pops its paired NNUE accumulator frame.
void Searcher::undo_null_move(Board& board) {
    board.unmake_null_move();
    if (use_nnue()) nnue_.pop();
}

// Full evaluation summary (score, game phase, and per-side king danger).
// Under NNUE, pairs the network score with fast classical king-danger stats
// used by Dark Forest; under classical eval, delegates directly to evaluate_full().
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

// Lightweight scalar static evaluation (skips phase and king-danger computation).
// Used in qsearch stand-pat, MAX_PLY cutoffs, and NNUE interior nodes.
Score Searcher::eval_score(const Board& board) {
    if (use_nnue()) {
        return nnue_.evaluate(board, *nnue_bank_, search_slot_);
    }
    return evaluate(board, params_);
}

// Resets all per-thread heuristic tables, PV buffers, and ply stacks to a clean
// state (with NO_PIECE sentinels in piece_stack_).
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

// Cooperative stop/time/node check called at the top of negamax() and qsearch().
// Uses relaxed atomics because exact instant cross-thread visibility is not
// required—polling within a few thousand nodes keeps synchronization overhead
// off the hot path.
bool Searcher::check_stop() {
    if (stop_.load(std::memory_order_relaxed)) return true;
    if (shared_stop_ && shared_stop_->load(std::memory_order_relaxed)) {
        stop_.store(true, std::memory_order_relaxed);
        return true;
    }
    // Check shared node counts and wall clock only every 2048 local nodes
    // (bitmask avoids integer division and keeps steady_clock::now() rare).
    if ((stats_.nodes & 2047ULL) == 0) {
        // Flush only the delta since our previous report to shared_nodes_.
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
        // Only the main thread (thread_id_ == 0) enforces the hard clock limit
        // and broadcasts the stop to all Lazy SMP helper threads via shared_stop_.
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

// Classifies whether move m creates immediate king-zone pressure against enemy_ksq.
// Used to identify sharp candidates for Tal-mode root tiebreaks and Dark Forest.
// Returns true if ANY of the following holds:
//   1. Destination lands directly inside the enemy king ring.
//   2. Pawn (or pawn promoting) advances within 1 file of the king onto relative
//      rank >= 4 (5th rank or further, since rank_of() is 0-indexed).
//   3. Non-pawn, non-king piece attacks the enemy king ring from `to`, clearing
//      `from` from occupancy so sliders see rays through their vacated square.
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

// Reads the 1-ply continuation history bonus for moving piece p to square `to`
// immediately after the opponent's previous move on ply - 1. Returns 0 at root
// or right after a null move where no valid previous piece/move exists.
int Searcher::get_cont_history(int ply, Piece p, Square to) const {
    if (ply <= 0 || p == NO_PIECE) return 0;
    Piece prev_p = piece_stack_[ply - 1];
    Move prev_m = move_stack_[ply - 1];
    if (prev_p == NO_PIECE || prev_m == MOVE_NONE) return 0;
    return int(cont_history_[cont_idx(prev_p, move_to(prev_m), p, to)]);
}

// Assigns a priority score for lazy selection-sort move ordering in negamax().
// Disjoint tiers ensure stronger cutoff sources are always searched first:
//   10,000,000           : TT hash move (best move from prior search/depth)
//    5,000,000 + mv      : Winning/equal tactical moves (SEE >= 0)
//    4,000,000           : Primary killer move at this ply
//    3,900,000           : Secondary killer move at this ply
//    3,500,000           : Countermove refuting opponent's previous move
//   [-32768 .. +35768]   : Quiet history + 1-ply continuation history
//                          (+3,000 Tal-mode bias for landing in enemy king ring)
//     -500,000 + mv      : Losing tactical moves (SEE < 0), deferred past quiets
// where mv = MVV-LVA + capture_history / 8 (scaled down so MVV-LVA dominates).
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

// Applies a gravity bonus (positive) or malus (negative) to main quiet history.
void Searcher::update_history(Color us, Move m, int bonus) {
    Square from = move_from(m);
    Square to = move_to(m);
    history_[us][from][to] = apply_gravity(history_[us][from][to], bonus);
}

// Applies a gravity bonus/malus to 1-ply continuation history relative to ply - 1.
void Searcher::update_cont_history(int ply, Piece p, Square to, int bonus) {
    if (ply <= 0 || p == NO_PIECE) return;
    Piece prev_p = piece_stack_[ply - 1];
    Move prev_m = move_stack_[ply - 1];
    if (prev_p == NO_PIECE || prev_m == MOVE_NONE) return;
    size_t idx = cont_idx(prev_p, move_to(prev_m), p, to);
    cont_history_[idx] = apply_gravity(cont_history_[idx], bonus);
}

// Applies a gravity bonus/malus to capture history keyed by (attacker, to, victim_pt).
void Searcher::update_cap_history(Piece p, Square to, PieceType cap_pt, int bonus) {
    if (p == NO_PIECE || cap_pt == PT_NONE) return;
    cap_history_[p][to][cap_pt] = apply_gravity(cap_history_[p][to][cap_pt], bonus);
}

// =============================================================================
// qsearch() — Quiescence Search (fail-hard alpha-beta)
// =============================================================================
// Called when negamax() reaches depth <= 0 to defeat the horizon effect: rather
// than scoring a noisy position mid-capture, qsearch() keeps exploring captures,
// promotions, check evasions, and (on qply == 0) quiet checks until the position
// becomes tactically "quiet" enough for static evaluation to be trustworthy.
Score Searcher::qsearch(Board& board, int ply, int qply, Score alpha, Score beta) {
    if (check_stop()) return alpha;

    ++stats_.nodes;
    ++stats_.qnodes;
    if (ply > stats_.seldepth) stats_.seldepth = ply;

    // Hard ply ceiling prevents stack overflow on extreme checking/capture chains.
    if (ply >= MAX_PLY - 1) return eval_score(board);

    // Draw check: 2-fold repetition inside search (3-fold globally), 50-move rule,
    // or insufficient material. Under tal_mode, apply half-contempt with alternating
    // sign ((ply & 1) ? c : -c): even plies belong to the root player and get -c
    // (discouraging draws), while odd plies belong to the opponent and get +c so
    // the negated score returned to the root side is still -c.
    if (board.is_repetition(ply) || board.halfmove_clock() >= 100 || board.is_material_draw()) {
        if (params_.tal_mode) {
            int c = params_.contempt_cp / 2;
            return (ply & 1) ? c : -c;
        }
        return SCORE_DRAW;
    }

    bool in_chk = board.in_check();
    Score stand_pat = -SCORE_INF;
    // Stand-pat: when NOT in check, the side to move may decline to capture and
    // accept the static evaluation instead. When in check, standing pat is illegal
    // because an evasion must be played, so stand_pat stays -SCORE_INF.
    if (!in_chk) {
        stand_pat = eval_score(board);
        if (stand_pat >= beta) return beta;   // Fail-hard beta cutoff.
        if (stand_pat > alpha) alpha = stand_pat;
    }

    // In check: must generate ALL moves (quiet evasions, blocks, king moves, captures).
    // Not in check: generate only captures and promotions.
    MoveList list;
    board.generate_pseudo_legal(list, in_chk ? GEN_ALL : GEN_CAPTURES);

    // Fast direct + discovered quiet checks on qply == 0 catch sharp tactical combinations & king hunts.
    if (!in_chk && qply == 0) {
        board.generate_quiet_checks(list);
    }

    // Order tactical moves above quiet checks/evasions using MVV-LVA.
    int scores[MAX_MOVES];
    for (int i = 0; i < list.size(); ++i) {
        Move m = list.moves[i];
        scores[i] = is_tactical(m) ? (100000 + mvv_lva(board, m)) : 50000;
    }

    int legal_cnt = 0;
    for (int i = 0; i < list.size(); ++i) {
        // In-place selection sort: picks only the next highest-scored move so an
        // early beta cutoff avoids sorting the rest of the move list.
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
            // Delta pruning: skip non-checking moves that still cannot raise alpha
            // even after adding full victim value, promotion gain, and a 200 cp margin.
            if (!board.gives_check(m) && stand_pat + cap_val + promo_val + 200 < alpha) {
                continue;
            }
            // SEE pruning: skip non-checking captures/promotions that lose material
            // in the static exchange sequence (SEE < 0). Quiet checks bypass this.
            if (is_tactical(m) && !board.see_ge(m, 0) && !board.gives_check(m)) {
                continue;
            }
        }

        do_move(board, ply, m);
        Score s = -qsearch(board, ply + 1, qply + 1, -beta, -alpha);
        undo_move(board, m);

        if (stop_.load(std::memory_order_relaxed)) return alpha;
        if (s >= beta) return beta;   // Fail-hard beta cutoff.
        if (s > alpha) alpha = s;
    }

    // No legal evasion while in check means checkmate; adding ply prefers faster mates.
    if (in_chk && legal_cnt == 0) {
        return -SCORE_MATE + ply;
    }
    return alpha;
}

// =============================================================================
// negamax() — Fail-Hard Alpha-Beta with PVS, TT, Pruning, Extensions, and LMR
// =============================================================================
// Parameters:
//   depth   : Remaining full-search plies (> 0; drops into qsearch() at <= 0).
//   ply     : Distance from root (0 at root; drives mate distance & stacks).
//   alpha   : Lower bound (best score the side to move can already guarantee).
//   beta    : Upper bound (best score the opponent will allow; fail-high if >= beta).
//   cutnode : Hint that this node is expected to fail high (used to tune LMR).
Score Searcher::negamax(Board& board, int depth, int ply, Score alpha, Score beta, bool cutnode) {
    // Clear this ply's PV slice before searching so callers never read stale lines.
    pv_len_[ply] = 0;

    if (check_stop()) return alpha;

    if (depth <= 0) {
        return qsearch(board, ply, 0, alpha, beta);
    }

    ++stats_.nodes;
    if (ply > stats_.seldepth) stats_.seldepth = ply;

    bool root_node = (ply == 0);
    // A node with a window wider than 1 centipawn is a PV (exact-score) node;
    // a window of [alpha, alpha + 1] is a null-window (zero-window) scout node.
    bool pv_node = (beta - alpha > 1);
    bool in_chk = board.in_check();
    // Non-zero only during a singular-extension verification search on this ply.
    Move excluded = excluded_stack_[ply];

    if (!root_node) {
        if (ply >= MAX_PLY - 1) return eval_score(board);
        // Repetition, 50-move, or material draw with alternating root-relative
        // half-contempt in tal_mode (same sign convention as qsearch()).
        if (board.is_repetition(ply) || board.halfmove_clock() >= 100 || board.is_material_draw()) {
            if (params_.tal_mode) {
                int c = params_.contempt_cp / 2;
                return (ply & 1) ? c : -c;
            }
            return SCORE_DRAW;
        }
        // Mate-distance pruning: no subtree at `ply` can be mated slower than
        // immediately (-SCORE_MATE + ply) or deliver mate faster than next move
        // (SCORE_MATE - ply - 1). Cuts off immediately if the window collapses.
        alpha = std::max(alpha, -SCORE_MATE + ply);
        beta  = std::min(beta,  SCORE_MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    // --- Transposition Table Probe ---
    // Suppress both the TT move and TT cutoffs during singular verification
    // (excluded != MOVE_NONE) so we test alternatives rather than reusing the
    // entry of the candidate move being verified.
    TTData tte{};
    bool tt_hit = tt_.probe(board.key(), tte);
    Move tt_move = (tt_hit && excluded == MOVE_NONE) ? tte.move : MOVE_NONE;
    // Convert any mate score stored relative to the node back to root-relative ply.
    Score tt_score_val = tt_hit ? score_from_tt(tte.score, ply) : SCORE_NONE;
    Bound tt_bound = tt_hit ? tte.bound() : BOUND_NONE;
    int tt_depth = tt_hit ? int(tte.depth) : 0;

    // Non-PV TT cutoff: safe when cached depth >= requested depth and the bound
    // proves an exact score, a fail-high (>= beta), or a fail-low (<= alpha).
    // Also skipped at root during MultiPV when moves are excluded.
    if (tt_hit && excluded == MOVE_NONE && !pv_node && (!root_node || root_excluded_.empty()) && tt_depth >= depth) {
        if (tt_bound == BOUND_EXACT ||
            (tt_bound == BOUND_LOWER && tt_score_val >= beta) ||
            (tt_bound == BOUND_UPPER && tt_score_val <= alpha)) {
            return tt_score_val;
        }
    }

    // --- Static Evaluation & Lazy King-Danger Guard ---
    // Under NNUE, king danger is computed lazily only if RFP or NMP actually
    // reaches its king-danger threshold check; under classical eval,
    // evaluate_full() produces both the score and king danger together.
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
        // Never trust static eval while in check; -SCORE_INF acts as a sentinel
        // telling the improving heuristic to skip this ply.
        eval_stack_[ply] = EvalSummary{};
        eval_stack_[ply].score = -SCORE_INF;
        static_eval = -SCORE_INF;
    } else if (use_nnue()) {
        // Reuse TT-cached static eval when non-zero to avoid redundant forward passes.
        static_eval = (tt_hit && tte.static_eval != 0) ? Score(tte.static_eval) : eval_score(board);
        eval_stack_[ply].score = static_eval;
    } else {
        EvalSummary ev = evaluate_full(board, params_);
        eval_stack_[ply] = ev;
        static_eval = (tt_hit && tte.static_eval != 0) ? Score(tte.static_eval) : ev.score;
        our_danger = ev.king_danger[board.side_to_move()];
        kd_ready = true;
    }

    // --- Improving Heuristic ---
    // Compares our static evaluation against our own previous turn (ply - 2),
    // falling back to ply - 4 if ply - 2 was unavailable or in check. Near the
    // root (no prior turn), defaults to true so pruning is not overly aggressive.
    // When improving, RFP tightens its margin and LMP/LMR loosen slightly.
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

    // Pre-move-loop selective pruning (disabled during singular verification).
    if (excluded == MOVE_NONE) {
        // 1. Razoring (depth <= 2, non-PV, not in check):
        //    When static eval sits far below alpha (by > 180 * depth), verify with
        //    qsearch(); if even captures/checks stay <= alpha, prune immediately.
        if (!pv_node && !in_chk && depth <= 2 && static_eval + 180 * depth < alpha) {
            Score qs = qsearch(board, ply, 0, alpha, beta);
            if (qs <= alpha) return qs;
        }

        // 2. Reverse Futility Pruning / static null-move pruning (depth <= 7):
        //    When static eval exceeds beta by a depth-scaled margin (65 * depth if
        //    improving, 85 * depth otherwise) and our king is safe (danger < 75),
        //    assume the opponent cannot pull the score back below beta.
        if (!pv_node && !in_chk && depth <= 7 &&
            static_eval - (85 - 20 * int(improving)) * depth >= beta && std::abs(beta) < SCORE_MATE_IN &&
            get_our_danger() < 75) {
            return static_eval;
        }

        // 3. Null Move Pruning (NMP, depth >= 3, non-PV, not in check):
        //    Give the opponent a free move ("pass"); if they still cannot drop our
        //    score below beta at reduced depth (depth - R), prune this subtree.
        //    Guards:
        //      - has_non_pawn_material(us): avoids zugzwang errors in pawn endings.
        //      - move_stack_[ply - 1] != MOVE_NONE: forbids consecutive null moves.
        //      - get_our_danger() < 85: avoids passing directly into mating attacks.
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
                // Clamp mate scores returned from a pass to beta so we never report
                // an unverified forced mate created by skipping a turn.
                return (null_score >= SCORE_MATE_IN) ? beta : null_score;
            }
        }

        // 4. ProbCut (depth >= 5, non-PV, not in check):
        //    If a winning capture/promotion (up to 6 tried, ordered by MVV-LVA)
        //    with SEE >= max(1, pc_beta - static_eval) clears pc_beta = beta + 180
        //    first in qsearch() and then at depth - 4, cut off early.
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
                // Quick qsearch filter before investing in the depth - 4 verification.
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

    // 5. Internal Iterative Reductions (IIR):
    //    Without a TT move at depth >= 4, ordering is weaker, so reduce depth by 1
    //    to populate the TT cheaply first instead of burning full depth blindly.
    if (depth >= 4 && tt_move == MOVE_NONE && !in_chk && excluded == MOVE_NONE) {
        --depth;
    }

    // --- Move Generation & Narrow-Evasion Check Count ---
    MoveList list;
    board.generate_pseudo_legal(list, GEN_ALL);

    // Count legal moves upfront when in check: catches checkmate immediately
    // and feeds the forced single/double evasion extension below.
    int legal_total = 0;
    if (in_chk) {
        for (Move lm : list) {
            if (board.is_legal(lm)) ++legal_total;
        }
        if (legal_total == 0) return -SCORE_MATE + ply;
    }

    // Pre-score every pseudo-legal move once for lazy selection sort below.
    int scores[MAX_MOVES];
    for (int i = 0; i < list.size(); ++i) {
        scores[i] = score_move(board, list.moves[i], tt_move, ply, us, enemy_ksq);
    }

    Move best_move = MOVE_NONE;
    Score best_score = -SCORE_INF;
    Score orig_alpha = alpha;      // Preserved to distinguish EXACT vs UPPER TT bounds.
    int legal_moves = 0;           // All legal non-excluded moves encountered (even if pruned).
    int moves_searched = 0;        // Legal moves actually searched recursively so far.
    Move quiets_tried[MAX_MOVES];  // Quiet moves searched before a cutoff (for history malus).
    int quiet_cnt = 0;
    Move caps_tried[MAX_MOVES];    // Tactical moves searched before a cutoff (for cap-history malus).
    int cap_cnt = 0;

    // Tracks the best sharp root candidate scored within sharp_tiebreak_cp of alpha
    // during iterative deepening so Tal mode can break close ties toward aggression.
    Move root_sharp_best = MOVE_NONE;
    Score root_sharp_score = -SCORE_INF;

    for (int i = 0; i < list.size(); ++i) {
        // Lazy in-place selection sort: only finds the next highest-priority move,
        // avoiding full sorting work whenever an early move causes a beta cutoff.
        int best_idx = i;
        for (int j = i + 1; j < list.size(); ++j) {
            if (scores[j] > scores[best_idx]) best_idx = j;
        }
        std::swap(list.moves[i], list.moves[best_idx]);
        std::swap(scores[i], scores[best_idx]);

        Move m = list.moves[i];
        // Skip the move under singular verification (singular extension search).
        if (m == excluded) continue;
        // Skip root moves already emitted for earlier MultiPV lines at this depth.
        if (root_node && !root_excluded_.empty() &&
            std::find(root_excluded_.begin(), root_excluded_.end(), m) != root_excluded_.end()) {
            continue;
        }
        if (!board.is_legal(m)) continue;
        ++legal_moves;

        bool tactical = is_tactical(m);
        bool gives_chk = board.gives_check(m);

        // --- In-Loop Forward Pruning (quiet, non-checking moves on non-PV, non-root nodes) ---

        // 1. Late Move Pruning (LMP, depth <= 3):
        //    After searching enough ordered quiets, skip the rest at shallow depths.
        //    Count thresholds: improving -> 4, 7, 12; not improving -> 2, 3, 6 (depths 1..3).
        if (!root_node && !pv_node && !in_chk && !tactical && !gives_chk &&
            depth <= 3 && moves_searched >= (3 + depth * depth) / (improving ? 1 : 2)) {
            continue;
        }

        // 2. Futility Pruning (depth <= 6, after at least 1 searched move):
        //    If static_eval + 90 * depth cannot even reach alpha, assume quiet moves
        //    without checks are unlikely to recover the deficit.
        if (!root_node && !pv_node && !in_chk && !tactical && !gives_chk &&
            depth <= 6 && moves_searched > 0 && static_eval + 90 * depth <= alpha &&
            std::abs(alpha) < SCORE_MATE_IN) {
            continue;
        }

        // 3. History Pruning (depth <= 2, from the 5th searched move onward):
        //    Drop quiet moves with deeply negative combined history (< -2000 at d1,
        //    < -4000 at d2), since they consistently fail to produce cutoffs.
        if (!root_node && !pv_node && !in_chk && !tactical && !gives_chk &&
            depth <= 2 && moves_searched >= 4 && scores[i] < -2000 * depth) {
            continue;
        }

        // --- Selective Search Extensions (mutually exclusive) ---
        int ext = 0;
        if (gives_chk && board.see_ge(m, -100)) {
            // Check extension: extend non-blundering checks (losing <= 100 cp by SEE)
            // so forcing lines and mating nets are resolved one ply deeper.
            ext = 1;
        } else if (in_chk && legal_total <= 2 && depth >= 2) {
            // Narrow-evasion extension: when only 1 or 2 legal escapes exist, extending
            // keeps forced tactical cascades from hitting the horizon prematurely.
            ext = 1;
        } else if (!root_node && excluded == MOVE_NONE && m == tt_move &&
                   depth >= 7 && tt_depth >= depth - 3 &&
                   (tt_bound == BOUND_LOWER || tt_bound == BOUND_EXACT) &&
                   std::abs(tt_score_val) < SCORE_MATE_IN) {
            // Singular Extension & Multi-Cut:
            // Test whether the TT move is uniquely better than every alternative by
            // searching this same position with `m` excluded at reduced depth
            // (depth - 1) / 2 and null window [sing_beta - 1, sing_beta], where
            // sing_beta = tt_score_val - 2 * depth.
            Score sing_beta = tt_score_val - 2 * depth;
            excluded_stack_[ply] = m;
            Score sing_score = negamax(board, (depth - 1) / 2, ply, sing_beta - 1, sing_beta, cutnode);
            excluded_stack_[ply] = MOVE_NONE;
            if (stop_.load(std::memory_order_relaxed)) return alpha;
            if (sing_score < sing_beta) {
                // No alternative stayed within 2 * depth of the TT move: `m` is singular.
                // Grant a double extension on non-PV nodes when the gap exceeds another
                // 55 cp and ply is still bounded (< depth * 2) to prevent tree explosion.
                ext = (!pv_node && sing_score < sing_beta - 55 && ply < depth * 2) ? 2 : 1;
            } else if (sing_beta >= beta) {
                // Multi-Cut: an alternative move beat sing_beta which is already >= beta,
                // strongly indicating this whole node fails high without searching `m`.
                return sing_beta;
            }
        }

        int new_depth = depth - 1 + ext;

        // Record tried moves so a later beta cutoff can apply negative history maluses.
        if (!tactical && quiet_cnt < MAX_MOVES) quiets_tried[quiet_cnt++] = m;
        if (tactical && cap_cnt < MAX_MOVES) caps_tried[cap_cnt++] = m;

        // Capture moving piece before do_move() vacates move_from(m).
        Piece moved_p = board.piece_on(move_from(m));
        do_move(board, ply, m);

        Score score = -SCORE_INF;
        if (moves_searched == 0) {
            // Principal Variation Search (PVS): search the first (highest-ordered)
            // legal move with the full [-beta, -alpha] window, expecting it to be best.
            score = -negamax(board, new_depth, ply + 1, -beta, -alpha, false);
        } else {
            // --- Late Move Reductions (LMR) ---
            // Quiet non-evasion moves searched later in the list are scouted at a
            // reduced depth first, assuming move ordering already found the best move.
            int R = 0;
            if (depth >= 3 && moves_searched >= (pv_node ? 4 : 2) && !in_chk && !tactical) {
                R = LMR_TABLE[std::min(63, depth)][std::min(63, moves_searched)];
                if (pv_node) R -= 1;    // Reduce less on PV nodes (need exact scores).
                if (gives_chk) R -= 1;  // Reduce less on checks (forcing).
                if (cutnode) R += 1;    // Reduce more on expected fail-high nodes.
                if (!improving) R += 1; // Reduce more when static eval is not improving.
                // History modulation: strong combined quiet + 1-ply continuation history
                // subtracts up to 2 plies of reduction; poor history adds up to 2 plies.
                int hist_val = int(history_[us][move_from(m)][move_to(m)]) +
                               (ply > 0 && piece_stack_[ply - 1] != NO_PIECE && move_stack_[ply - 1] != MOVE_NONE
                                    ? int(cont_history_[cont_idx(piece_stack_[ply - 1], move_to(move_stack_[ply - 1]), moved_p, move_to(m))])
                                    : 0);
                R -= std::clamp(hist_val / 4096, -2, 2);
                // Clamp so LMR never reduces below depth 1 when new_depth >= 1
                // (never drops straight into qsearch from an LMR scout).
                R = std::clamp(R, 0, std::max(0, new_depth - 1));
            }

            // Root sharp tiebreak probe (Tal mode, iterative deepening depth >= 6,
            // top candidate window moves_searched <= 8): lowers the scout threshold
            // to probe_alpha = alpha - sharp_tiebreak_cp so sharp alternatives within
            // sharp_tiebreak_cp of the current best move get verified accurately.
            // Note: do_move() above has already updated `board`, so is_attacking_move()
            // and see_ge() here inspect the post-move board state.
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
                // Standard PVS 3-step escalation:
                // 1. Reduced zero-window scout [-alpha - 1, -alpha] (assumed cutnode).
                score = -negamax(board, new_depth - R, ply + 1, -alpha - 1, -alpha, true);
                // 2. If reduced scout unexpectedly beat alpha, re-search at full new_depth
                //    with a zero window and flipped cutnode flag.
                if (R > 0 && score > alpha) {
                    score = -negamax(board, new_depth, ply + 1, -alpha - 1, -alpha, !cutnode);
                }
                // 3. On a PV node, if the zero-window search fell inside (alpha, beta),
                //    re-search with the full [-beta, -alpha] window to obtain an exact score.
                if (pv_node && score > alpha && score < beta) {
                    score = -negamax(board, new_depth, ply + 1, -beta, -alpha, false);
                }
            }
        }

        undo_move(board, m);
        ++moves_searched;

        // Abort before updating PV, histories, or TT with a half-searched score.
        if (stop_.load(std::memory_order_relaxed)) return alpha;

        if (score > best_score) {
            best_score = score;
            best_move = m;

            if (score > alpha) {
                alpha = score;
                // Triangular PV update: prepend `m` to the child's best line at ply + 1.
                pv_table_[ply][0] = m;
                int child_len = pv_len_[ply + 1];
                for (int k = 0; k < child_len; ++k) {
                    pv_table_[ply][k + 1] = pv_table_[ply + 1][k];
                }
                pv_len_[ply] = child_len + 1;

                // --- Beta Cutoff & Heuristic Learning ---
                if (alpha >= beta) {
                    // Quadratic bonus rewards cutoffs achieved deeper in the tree.
                    int bonus = depth * depth;
                    if (!tactical) {
                        // Rotate the two quiet killer slots at this ply (avoid duplicates).
                        if (ply < MAX_PLY && killers_[ply][0] != m) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = m;
                        }
                        // Record quiet countermove keyed by the opponent's prior move.
                        if (ply > 0 && move_stack_[ply - 1] != MOVE_NONE) {
                            Move prev = move_stack_[ply - 1];
                            countermoves_[~us][move_from(prev)][move_to(prev)] = m;
                        }
                        // Reward the cutoff quiet move in main and 1-ply continuation history.
                        update_history(us, m, bonus);
                        update_cont_history(ply, moved_p, move_to(m), bonus);
                        // Penalize (malus) every earlier quiet move that failed to cut off.
                        // `quiet_cnt - 1` skips `m` itself, which was appended last.
                        for (int q = 0; q < quiet_cnt - 1; ++q) {
                            Move qm = quiets_tried[q];
                            update_history(us, qm, -bonus);
                            update_cont_history(ply, board.piece_on(move_from(qm)), move_to(qm), -bonus);
                        }
                    } else {
                        // Reward the cutoff tactical move in capture history.
                        Piece cap_v = board.piece_on(move_to(m));
                        PieceType cpt = is_ep(m) ? PAWN : piece_type(cap_v);
                        update_cap_history(moved_p, move_to(m), cpt, bonus);
                    }
                    // Penalize earlier tried tactical moves (loops up to cap_cnt - 2, skipping `m`).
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

    // No legal moves searched: during singular verification, excluding the only
    // legal move means no alternative exists (return alpha / fail-low). Otherwise
    // it is checkmate (-SCORE_MATE + ply) or stalemate (SCORE_DRAW).
    if (legal_moves == 0) {
        if (excluded != MOVE_NONE) return alpha;
        return in_chk ? (-SCORE_MATE + ply) : SCORE_DRAW;
    }

    // Zero-overhead sharp tiebreak at root: if a sharp attacking/sacrificial move scored within sharp_tiebreak_cp of best_score
    // (and best_score is within (-300, 300) so we don't risk throwing away a winning advantage or forced mate), choose the sharper move.
    // Replaces pv_table_[0] with the single chosen move (length 1) since its full child PV was not retained.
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

    // --- Transposition Table Store ---
    // Skip storing during singular verification or partial MultiPV root searches,
    // whose bounds do not reflect the full legal move set at this position.
    if (excluded == MOVE_NONE && (!root_node || root_excluded_.empty())) {
        Bound b = (best_score >= beta)      ? BOUND_LOWER  // Fail-high: true score >= best_score.
                : (best_score > orig_alpha) ? BOUND_EXACT  // Inside window: exact minimax score.
                                            : BOUND_UPPER; // Fail-low: true score <= best_score.
        // Store 0 for static_eval while in check so future probes treat it as uncached.
        tt_.store(board.key(), best_move, best_score, in_chk ? Score(0) : static_eval, depth, b, ply);
    }
    return best_score;
}

// =============================================================================
// think() — Time Management, Iterative Deepening, MultiPV, Lazy SMP & Dark Forest
// =============================================================================
SearchResult Searcher::think(Board& board, const SearchLimits& limits, bool uci_output) {
    stop_.store(false, std::memory_order_relaxed);
    start_time_ = std::chrono::steady_clock::now();
    stats_ = SearchStats{};
    reported_nodes_ = 0;
    max_nodes_ = limits.max_nodes;
    // Advance TT generation once per move search (main thread only) so old entries age out.
    if (thread_id_ == 0) tt_.new_search();

    // --- Time Management ---
    // soft_limit_ms_: checked only BETWEEN completed depths so an in-progress
    //   iteration isn't discarded unless the hard deadline fires.
    // hard_limit_ms_: checked every 2048 nodes by thread 0 to prevent flagging.
    if (limits.infinite) {
        soft_limit_ms_ = 0;
        hard_limit_ms_ = 0;
    } else if (limits.movetime >= 0) {
        // Reserve a small 15 ms / 10 ms margin for unwinding threads and stdout flush.
        soft_limit_ms_ = std::max<int64_t>(5, limits.movetime - 15);
        hard_limit_ms_ = std::max<int64_t>(5, limits.movetime - 10);
    } else {
        int64_t our_t = (board.side_to_move() == WHITE) ? limits.wtime : limits.btime;
        int64_t our_i = (board.side_to_move() == WHITE) ? limits.winc  : limits.binc;
        if (our_t >= 0) {
            // Sudden-death fallback assumes ~28 moves remaining; spend 75% of increment.
            int mtg = (limits.movestogo > 0) ? limits.movestogo : 28;
            int64_t base = our_t / mtg + (our_i * 3) / 4;
            // Soft target = 78% of base (capped at half remaining clock).
            soft_limit_ms_ = std::clamp<int64_t>((base * 78) / 100, 8, std::max<int64_t>(8, our_t / 2));
            // Hard ceiling = 260% of base (capped at remaining clock minus 35 ms safety buffer).
            hard_limit_ms_ = std::clamp<int64_t>((base * 260) / 100, 12, std::max<int64_t>(12, our_t - 35));
        } else {
            soft_limit_ms_ = 0;
            hard_limit_ms_ = 0;
        }
    }

    // Generate legal root moves upfront; seed result.best_move with the first legal
    // move so we always return a valid move even if stopped immediately.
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

    // --- Iterative Deepening & Lazy SMP Worker Staggering ---
    // Odd helper threads start at depth 2 while even helpers start at depth 1, and
    // helpers periodically skip depths where (depth + thread_id_) % 3 == 0. This
    // makes threads explore different depths and tree shapes across the shared
    // lockless TT with zero locking overhead.
    Score prev_score = 0;
    Score last_mate_score = SCORE_NONE;
    int mate_stable = 0;
    int start_depth = (thread_id_ > 0 && limits.max_depth >= 2) ? (1 + (thread_id_ & 1)) : 1;
    // Only thread 0 runs MultiPV > 1; helper threads always search pv_count = 1.
    int pv_count = (thread_id_ == 0)
                 ? std::clamp(params_.multipv, 1, std::max(1, root_legal.size()))
                 : 1;
    for (int depth = start_depth; depth <= limits.max_depth; ++depth) {
        if (thread_id_ > 0 && depth >= 3 && ((depth + thread_id_) % 3 == 0) && depth + 1 <= limits.max_depth) {
            continue;
        }
        root_excluded_.clear();
        bool aborted = false;

        // MultiPV loop: emits pv_count distinct lines by appending each found root
        // move to root_excluded_ before searching the next line at the same depth.
        for (int pv_idx = 0; pv_idx < pv_count; ++pv_idx) {
            Score alpha = -SCORE_INF;
            Score beta  = SCORE_INF;
            Score delta = 35;

            // --- Aspiration Windows ---
            // Starting at depth 4 on the primary PV (when not in a mate score), wrap
            // prev_score in a +/-35 cp window to accelerate cutoffs. Secondary MultiPV
            // lines and shallower/mate depths use a full [-SCORE_INF, SCORE_INF] window.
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

                // On fail-low or fail-high, widen only the violated bound by delta and
                // double delta; once delta >= 500, open that side all the way to infinity.
                if (score <= alpha && alpha > -SCORE_INF) {
                    alpha = std::max(-SCORE_INF, alpha - delta);
                    delta = std::min<Score>(delta * 2, SCORE_INF);
                    if (delta >= 500) alpha = -SCORE_INF;
                } else if (score >= beta && beta < SCORE_INF) {
                    beta = std::min(SCORE_INF, beta + delta);
                    delta = std::min<Score>(delta * 2, SCORE_INF);
                    if (delta >= 500) beta = SCORE_INF;
                } else {
                    break; // Exact score settled inside (alpha, beta).
                }
            }

            // Discard partial results when aborted mid-depth (except depth 1 / pv 0 so
            // an immediate stop still populates a completed baseline if possible).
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
            // Flush any unreported local nodes to shared_nodes_ after each PV line.
            if (shared_nodes_ && stats_.nodes > reported_nodes_) {
                shared_nodes_->fetch_add(stats_.nodes - reported_nodes_, std::memory_order_relaxed);
                reported_nodes_ = stats_.nodes;
            }
            if (pv_idx == 0) result.stats = stats_;

            // Format and print standard UCI "info" telemetry.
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
                    // Convert internal mate-ply score into signed UCI mate-in-N moves
                    // (rounding remaining plies up: 1 ply -> mate in 1, 3 plies -> mate in 2).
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

            // Exclude this line's root move so the next MultiPV iteration finds a distinct move.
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

        // Avoid burning clock on a single forced legal move once depth >= 4 (outside infinite mode).
        if (root_legal.size() == 1 && depth >= 4 && !limits.infinite) break;

        // Once a single-PV forced mate stays stable well past the mating distance, stop
        // deepening to avoid runaway high-depth check/mate tree explosions and wasted CPU.
        // In infinite mode, thread 0 idles below until UCI `stop` arrives.
        if (pv_count == 1 && std::abs(result.score) >= SCORE_MATE_IN) {
            int mate_plies = SCORE_MATE - std::abs(result.score);
            if (result.score == last_mate_score) {
                ++mate_stable;
            } else {
                last_mate_score = result.score;
                mate_stable = 1;
            }
            if ((limits.infinite || soft_limit_ms_ > 0) &&
                mate_stable >= 8 && depth >= std::max(16, mate_plies + 10)) {
                break;
            }
        } else {
            last_mate_score = SCORE_NONE;
            mate_stable = 0;
        }

        // Soft clock check: stop cleanly between completed iterations.
        if (soft_limit_ms_ > 0) {
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - start_time_)
                               .count();
            if (elapsed >= soft_limit_ms_) break;
        }
    }

    // =========================================================================
    // Dark Forest Root Tiebreaking (single-PV Tal mode, thread 0 only)
    // =========================================================================
    // Runs ONCE after the final completed depth when:
    //   - thread 0, single-PV, tal_mode enabled, dark_forest_max_cp > 0
    //   - completed depth >= 6, position stays balanced (|score| < 260 cp)
    //   - more than 1 legal move exists and search was not stopped
    //   - elapsed time < 80% of hard_limit_ms_ (leaving a 20% safety buffer)
    // Re-searches up to 3 sharp alternatives at depth - 2 (min 3). Any candidate
    // scoring within dark_forest_max_cp of result.score is ranked by
    // (raw_score + dark_forest_pressure), and replaces result.best_move only if
    // its total beats the baseline total by strictly more than 4 cp.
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

            // Collect up to 3 non-PV sharp candidates (checks, king-zone attackers, or SEE < 0).
            int checked = 0;
            for (Move m : root_legal) {
                if (m == result.best_move) continue;
                bool sharp = board.gives_check(m) || is_attacking_move(board, m, us, enemy_ksq) || !board.see_ge(m, 0);
                if (!sharp) continue;
                if (checked >= 3) break;
                ++checked;

                // Window is negated around -result.score because negamax() runs from
                // the opponent's perspective at ply 1 after do_move(board, 0, m).
                do_move(board, 0, m);
                Score rs = -negamax(board, probe_d, 1, -result.score - params_.dark_forest_max_cp - 10, -result.score + params_.dark_forest_max_cp + 10, false);
                undo_move(board, m);
                if (stop_.load(std::memory_order_relaxed)) break;

                // Admit candidates within dark_forest_max_cp of best_move (excluding mated lines).
                if (rs >= result.score - params_.dark_forest_max_cp && rs > -SCORE_MATE_IN) {
                    cands.push_back({m, rs, rs});
                }
            }

            if (!stop_.load(std::memory_order_relaxed) && cands.size() > 1) {
                // Score baseline (cands[0]) and every admitted sharp alternative fairly.
                for (auto& c : cands) {
                    int p = dark_forest_pressure(board, c.m, c.raw);
                    if (stop_.load(std::memory_order_relaxed)) break;
                    c.total = c.raw + p;
                }
                if (!stop_.load(std::memory_order_relaxed)) {
                    auto best_it = std::max_element(cands.begin(), cands.end(),
                        [](const DFCand& a, const DFCand& b) { return a.total < b.total; });
                    // Require > 4 cp total margin over the baseline move before switching.
                    if (best_it->m != result.best_move && best_it->total > cands[0].total + 4) {
                        result.best_move = best_it->m;
                        result.ponder_move = MOVE_NONE; // Full continuation PV not extracted here.
                        result.score = best_it->raw;    // Report objective raw score, not boosted total.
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

    // Per UCI protocol, `go infinite` must not emit `bestmove` until stopped.
    if (thread_id_ == 0 && limits.infinite) {
        while (!stop_.load(std::memory_order_relaxed) &&
               !(shared_stop_ && shared_stop_->load(std::memory_order_relaxed))) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    return result;
}

// =============================================================================
// dark_forest_pressure() — Practical Defensive-Complexity Bonus (cp)
// =============================================================================
// Estimates how difficult candidate move `cand` is for the opponent to defend
// accurately, rewarding attacking tension, scarce safe replies, and sacrifices
// that maintain king danger even after best defense. Capped at dark_forest_max_cp.
int Searcher::dark_forest_pressure(Board& board, Move cand, Score raw_score) {
    Color us = board.side_to_move();
    Color them = ~us;
    // Treat non-castling moves losing more than 30 cp in SEE as sacrificial probes.
    bool is_sac = !is_castle(cand) && !board.see_ge(cand, -30);

    do_move(board, 0, cand);
    EvalSummary post_ev = eval_node(board);
    int enemy_kd = post_ev.king_danger[them];

    MoveList replies;
    board.generate_legal(replies, GEN_ALL);
    // Forced reply (0 or 1 legal moves): award +18 cp only if king danger >= 50 or sacrificial.
    if (replies.size() <= 1) {
        undo_move(board, cand);
        return (enemy_kd >= 50 || is_sac) ? 18 : 0;
    }

    // Probe up to the first 10 legal opponent replies at depth 2 (ply 2).
    // Note: negamax() is called from `us`'s perspective after the opponent's reply
    // WITHOUT negation, so the opponent's best defense is the reply minimizing `s`.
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

    // Filter trivial recaptures: if the opponent's best reply simply captures on
    // cand's destination square and drops king danger below 65, award 0 pressure.
    if (opp_best_m != MOVE_NONE && is_capture(opp_best_m) &&
        move_to(opp_best_m) == move_to(cand) && post_best_kd < 65) {
        return 0;
    }

    // Count how many probed replies stay within 45 cp of the opponent's best defense
    // (fewer "safe" replies means a narrower tactical tightrope for the defender).
    int safe_replies = 0;
    for (int i = 0; i < cnt; ++i) {
        if (reply_scores[i] <= opp_best + 45) ++safe_replies;
    }

    int bonus = 0;
    // Queen-attack retention: when both sides retain queens on `board` (undone back
    // to root above) and our king-danger lead after `cand` is >= 35, reward half of
    // queen_attack_keep.
    if (params_.queen_attack_keep > 0 && board.pieces(WHITE, QUEEN) && board.pieces(BLACK, QUEEN) &&
        enemy_kd - post_ev.king_danger[us] >= 35) {
        bonus += params_.queen_attack_keep / 2;
    }
    // Narrow-defense bonuses for tightrope positions.
    if (safe_replies == 1) bonus += 12;
    else if (safe_replies == 2) bonus += 6;
    // Persistent king danger after the opponent's best defense.
    if (post_best_kd >= 75) bonus += 8;
    // Immediate king danger created right after `cand`.
    if (enemy_kd >= 90) bonus += 5;
    // Sacrifice that keeps enemy king danger >= 65 even after best defense.
    if (is_sac && post_best_kd >= 65) bonus += 8;
    return std::min(bonus, params_.dark_forest_max_cp);
}

} // namespace openmor
