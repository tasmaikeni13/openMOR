#pragma once

#include "board.hpp"
#include "eval.hpp"
#include "nnue.hpp"
#include "tt.hpp"
#include <atomic>
#include <chrono>
#include <vector>

namespace openmor {

struct SearchLimits {
    int64_t wtime = -1;
    int64_t btime = -1;
    int64_t winc  = 0;
    int64_t binc  = 0;
    int movestogo = 0;
    int64_t movetime = -1;
    int max_depth = MAX_PLY - 4;
    uint64_t max_nodes = 0;
    bool infinite = false;
};

struct SearchStats {
    uint64_t nodes = 0;
    uint64_t qnodes = 0;
    int seldepth = 0;
    int sharp_tiebreaks = 0;
};

struct SearchResult {
    Move best_move = MOVE_NONE;
    Move ponder_move = MOVE_NONE;
    Score score = 0;
    int depth = 0;
    SearchStats stats{};
};

class Searcher {
public:
    explicit Searcher(TranspositionTable& tt, const NnueBank* nnue_bank = nullptr);

    void set_nnue_bank(const NnueBank* bank) { nnue_bank_ = bank; }
    void set_params(const TalParams& p) { params_ = p; }
    const TalParams& params() const { return params_; }
    void set_thread_id(int tid) { thread_id_ = tid; }
    void set_shared_stop(std::atomic<bool>* s) { shared_stop_ = s; }
    void set_shared_nodes(std::atomic<uint64_t>* n) { shared_nodes_ = n; }
    void request_stop() { stop_.store(true, std::memory_order_relaxed); }
    void clear_heuristics();

    SearchResult think(Board& board, const SearchLimits& limits, bool uci_output = true);

private:
    TranspositionTable& tt_;
    const NnueBank* nnue_bank_ = nullptr;
    NnueEvaluator nnue_{};
    TalParams params_{};
    int search_slot_ = 0;

    std::atomic<bool> stop_{false};
    int thread_id_ = 0;
    std::atomic<bool>* shared_stop_ = nullptr;
    std::atomic<uint64_t>* shared_nodes_ = nullptr;
    uint64_t reported_nodes_ = 0;
    std::chrono::steady_clock::time_point start_time_;
    int64_t soft_limit_ms_ = 0;
    int64_t hard_limit_ms_ = 0;
    uint64_t max_nodes_ = 0;
    SearchStats stats_{};

    Move killers_[MAX_PLY][2]{};
    Move countermoves_[2][64][64]{};
    int16_t history_[2][64][64]{};
    int16_t cap_history_[12][64][6]{};
    std::vector<int16_t> cont_history_;

    Move pv_table_[MAX_PLY][MAX_PLY]{};
    int pv_len_[MAX_PLY]{};
    Move move_stack_[MAX_PLY]{};
    Piece piece_stack_[MAX_PLY]{};
    EvalSummary eval_stack_[MAX_PLY]{};
    Move excluded_stack_[MAX_PLY]{};
    // Root moves already emitted at the current depth during MultiPV > 1 analysis
    std::vector<Move> root_excluded_{};

    bool use_nnue() const { return params_.use_nnue && nnue_bank_ && nnue_bank_->ready(); }
    void do_move(Board& board, int ply, Move m);
    void undo_move(Board& board, Move m);
    void do_null_move(Board& board, int ply);
    void undo_null_move(Board& board);
    EvalSummary eval_node(const Board& board);
    Score eval_score(const Board& board);

    bool check_stop();
    Score negamax(Board& board, int depth, int ply, Score alpha, Score beta, bool cutnode);
    Score qsearch(Board& board, int ply, int qply, Score alpha, Score beta);

    int score_move(const Board& board, Move m, Move tt_move, int ply, Color us, Square enemy_ksq) const;
    bool is_attacking_move(const Board& board, Move m, Color us, Square enemy_ksq) const;
    int dark_forest_pressure(Board& board, Move cand, Score raw_score);
    void update_history(Color us, Move m, int bonus);
    void update_cont_history(int ply, Piece p, Square to, int bonus);
    void update_cap_history(Piece p, Square to, PieceType cap_pt, int bonus);
    int get_cont_history(int ply, Piece p, Square to) const;
};

} // namespace openmor
