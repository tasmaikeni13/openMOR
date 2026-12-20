#pragma once

// =============================================================================
// search.hpp — Principal Variation Search, Quiescence, and Lazy SMP Interface
// =============================================================================
// This header declares the time/node limit configuration, search telemetry,
// return value, and Searcher class that drives OpenMOR's move selection.
//
// Core search architecture implemented in search.cpp:
//   - Iterative deepening with aspiration windows and MultiPV root exclusions.
//   - Fail-hard Negamax alpha-beta with Principal Variation Search (PVS).
//   - Lockless transposition table (TT) probes/cutoffs and move ordering
//     (TT move, MVV-LVA + capture history + SEE, killers, countermove, quiet
//     history + 1-ply continuation history, and optional Tal king-ring bias).
//   - Selective pruning (razoring, reverse futility, null-move, ProbCut, IIR,
//     LMP, futility, and shallow history pruning) and extensions (check,
//     narrow-evasion, and singular/double-singular extensions with multi-cut).
//   - History-modulated Late Move Reductions (LMR) via a logarithmic table.
//   - Quiescence search (stand-pat, delta/SEE filtering, qply-0 quiet checks).
//   - Lazy SMP parallelism: worker threads share the lockless TT plus relaxed
//     atomic stop/node counters while keeping private history/stack state.
//   - Optional Tal-mode tactical sharpness tiebreaking and Dark Forest root
//     pressure analysis.
// =============================================================================

#include "board.hpp"
#include "eval.hpp"
#include "nnue.hpp"
#include "tt.hpp"
#include <atomic>
#include <chrono>
#include <vector>

namespace openmor {

// Time, depth, and node budgets passed to Searcher::think() (from UCI "go").
// Negative clock/movetime values mean "unset" for that constraint.
struct SearchLimits {
    int64_t wtime = -1;            // White's remaining clock in milliseconds (-1 = unset).
    int64_t btime = -1;            // Black's remaining clock in milliseconds (-1 = unset).
    int64_t winc  = 0;             // White's increment per move in milliseconds.
    int64_t binc  = 0;             // Black's increment per move in milliseconds.
    int movestogo = 0;             // Moves left until next time control (0 = sudden death / default).
    int64_t movetime = -1;         // Exact target time per move in ms (-1 = use clocks).
    int max_depth = MAX_PLY - 4;   // Maximum iterative-deepening depth (leaves room near MAX_PLY).
    uint64_t max_nodes = 0;        // Hard node cap across threads if > 0 (0 = unlimited).
    bool infinite = false;         // When true, ignore clock limits and search until stopped.
};

// Counters collected by a single Searcher thread during one think() call.
struct SearchStats {
    uint64_t nodes = 0;            // Total interior + quiescence nodes visited by this thread.
    uint64_t qnodes = 0;           // Subset of nodes visited inside qsearch().
    int seldepth = 0;              // Deepest ply reached (including extensions and qsearch).
    int sharp_tiebreaks = 0;       // Count of root switches triggered by sharp tiebreak or Dark Forest.
};

// Final output of Searcher::think() for the caller (UCI loop or match runner).
struct SearchResult {
    Move best_move = MOVE_NONE;    // Selected legal move to play (MOVE_NONE only if no legal moves).
    Move ponder_move = MOVE_NONE;  // Expected opponent reply from PV[1] (MOVE_NONE if unavailable).
    Score score = 0;               // Score in centipawns (or mate encoding) from side-to-move's view.
    int depth = 0;                 // Last fully completed iterative-deepening depth.
    SearchStats stats{};           // Per-thread statistics snapshot from the completed search.
};

// Stateful per-thread search worker. Each Lazy SMP thread owns its own Searcher
// instance (private killers, histories, PV table, stacks, and NNUE accumulator)
// while sharing the TranspositionTable and optional atomic stop/node pointers.
class Searcher {
public:
    // Binds the shared TT (mandatory) and optional read-only NNUE model bank.
    explicit Searcher(TranspositionTable& tt, const NnueBank* nnue_bank = nullptr);

    void set_nnue_bank(const NnueBank* bank) { nnue_bank_ = bank; }
    void set_params(const TalParams& p) { params_ = p; }
    const TalParams& params() const { return params_; }
    void set_thread_id(int tid) { thread_id_ = tid; }            // 0 = main thread; >0 = Lazy SMP helper.
    void set_shared_stop(std::atomic<bool>* s) { shared_stop_ = s; }
    void set_shared_nodes(std::atomic<uint64_t>* n) { shared_nodes_ = n; }

    // Signals this worker to unwind cleanly at its next stop check.
    void request_stop() { stop_.store(true, std::memory_order_relaxed); }

    // Zeroes all move-ordering heuristics, PV buffers, and ply stacks (e.g. on ucinewgame).
    void clear_heuristics();

    // Runs iterative deepening from the given root position until depth/time/node/stop limit.
    // Set uci_output=false for helper threads or silent internal callers.
    SearchResult think(Board& board, const SearchLimits& limits, bool uci_output = true);

private:
    // --- Shared dependencies and evaluation configuration ---
    TranspositionTable& tt_;               // Shared lockless TT (written/probed by all threads).
    const NnueBank* nnue_bank_ = nullptr;  // Optional shared collection of phase-specialized NNUE nets.
    NnueEvaluator nnue_{};                 // Per-thread incremental NNUE accumulator stack.
    TalParams params_{};                   // Style/evaluation tuning knobs (Tal mode, MultiPV, etc.).
    int search_slot_ = 0;                  // NNUE phase net slot locked once at root for the whole search.

    // --- Stop coordination, Lazy SMP counters, and time budget ---
    std::atomic<bool> stop_{false};                   // Local abort flag checked throughout recursion.
    int thread_id_ = 0;                               // 0 owns TT generation bump, hard clock, and MultiPV.
    std::atomic<bool>* shared_stop_ = nullptr;        // Optional cross-thread stop flag (relaxed atomics).
    std::atomic<uint64_t>* shared_nodes_ = nullptr;   // Optional cross-thread aggregate node counter.
    uint64_t reported_nodes_ = 0;                     // Local node count already flushed into shared_nodes_.
    std::chrono::steady_clock::time_point start_time_;
    int64_t soft_limit_ms_ = 0;                       // Checked only between completed iterations (0 = off).
    int64_t hard_limit_ms_ = 0;                       // Checked periodically mid-search by thread 0 (0 = off).
    uint64_t max_nodes_ = 0;                          // Aggregate node ceiling (0 = unlimited).
    SearchStats stats_{};

    // --- Move-ordering heuristic tables (private per thread for zero contention) ---
    // Killers: two most recent quiet moves per ply that caused a beta cutoff.
    Move killers_[MAX_PLY][2]{};
    // Countermoves: quiet refutation indexed by [opponent_color][prev_from][prev_to].
    Move countermoves_[2][64][64]{};
    // Main butterfly history: gravity-clamped score indexed by [us][from][to].
    int16_t history_[2][64][64]{};
    // Capture history: gravity-clamped score indexed by [moving_piece][to_sq][captured_pt].
    int16_t cap_history_[12][64][6]{};
    // 1-ply continuation history: 12*64*12*64 = 589,824 int16 entries (~1.18 MB),
    // heap-allocated in a vector to keep sizeof(Searcher) small. Indexed by
    // (prev_piece, prev_to, curr_piece, curr_to) to capture move-pair synergy.
    std::vector<int16_t> cont_history_;

    // --- Principal variation and per-ply search stacks ---
    // Triangular PV table: pv_table_[ply][0..pv_len_[ply]-1] holds the best line from ply.
    Move pv_table_[MAX_PLY][MAX_PLY]{};
    int pv_len_[MAX_PLY]{};
    // Move and moving piece played at each ply (MOVE_NONE / NO_PIECE for null moves).
    Move move_stack_[MAX_PLY]{};
    Piece piece_stack_[MAX_PLY]{};
    // Cached static evaluation and king danger per ply (score = -SCORE_INF while in check).
    EvalSummary eval_stack_[MAX_PLY]{};
    // Move excluded from exploration at ply during singular-extension verification searches.
    Move excluded_stack_[MAX_PLY]{};
    // Root moves already emitted at the current depth during MultiPV > 1 analysis.
    std::vector<Move> root_excluded_{};

    // --- Inline NNUE gate and move/eval wrappers ---
    bool use_nnue() const { return params_.use_nnue && nnue_bank_ && nnue_bank_->ready(); }
    void do_move(Board& board, int ply, Move m);
    void undo_move(Board& board, Move m);
    void do_null_move(Board& board, int ply);
    void undo_null_move(Board& board);
    EvalSummary eval_node(const Board& board);
    Score eval_score(const Board& board);

    // --- Core search routines ---
    bool check_stop();
    Score negamax(Board& board, int depth, int ply, Score alpha, Score beta, bool cutnode);
    Score qsearch(Board& board, int ply, int qply, Score alpha, Score beta);

    // --- Move ordering, tactical sharpness probes, and gravity history updates ---
    int score_move(const Board& board, Move m, Move tt_move, int ply, Color us, Square enemy_ksq) const;
    bool is_attacking_move(const Board& board, Move m, Color us, Square enemy_ksq) const;
    int dark_forest_pressure(Board& board, Move cand, Score raw_score);
    void update_history(Color us, Move m, int bonus);
    void update_cont_history(int ply, Piece p, Square to, int bonus);
    void update_cap_history(Piece p, Square to, PieceType cap_pt, int bonus);
    int get_cont_history(int ply, Piece p, Square to) const;
};

} // namespace openmor
