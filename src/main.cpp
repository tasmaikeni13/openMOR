#include "board.hpp"
#include "eval.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include "tt.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace openmor;

namespace {

std::string to_lower(std::string s) {
    for (char& ch : s) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

std::string find_asset(const std::filesystem::path& exe_dir, const std::vector<std::string>& rels) {
    for (const auto& rel : rels) {
        std::filesystem::path p1 = std::filesystem::current_path() / rel;
        if (std::filesystem::exists(p1)) return p1.string();
        if (!exe_dir.empty()) {
            std::filesystem::path p2 = exe_dir / rel;
            if (std::filesystem::exists(p2)) return p2.string();
            std::filesystem::path p3 = exe_dir.parent_path() / rel;
            if (std::filesystem::exists(p3)) return p3.string();
        }
    }
    return "";
}

void load_default_nnues(NnueBank& bank, const char* argv0) {
    std::filesystem::path exe_dir;
    if (argv0) exe_dir = std::filesystem::path(argv0).parent_path();

    std::string custom_tal = find_asset(exe_dir, {"data/nets/openmor_tal.nnue", "openmor_tal.nnue"});
    if (!custom_tal.empty()) {
        bank.load_all_from(custom_tal);
        return;
    }

    std::string mg = find_asset(exe_dir, {"data/nets/base/fingolfin.nnue", "nets/fingolfin.nnue"});
    std::string eg = find_asset(exe_dir, {"data/nets/base/finarfin.nnue", "nets/finarfin.nnue"});
    std::string sc = find_asset(exe_dir, {"data/nets/base/feanor.nnue", "nets/feanor.nnue"});
    if (!mg.empty()) bank.load_slot(0, mg);
    if (!eg.empty()) bank.load_slot(1, eg);
    if (!sc.empty()) bank.load_slot(2, sc);
}

void run_perft_divide(Board& board, int depth) {
    auto t0 = std::chrono::steady_clock::now();
    uint64_t total = 0;
    MoveList list;
    board.generate_legal(list, GEN_ALL);
    for (Move m : list) {
        board.make_move(m);
        uint64_t nodes = (depth <= 1) ? 1ULL : board.perft(depth - 1);
        board.unmake_move(m);
        std::cout << move_to_uci(m) << ": " << nodes << "\n";
        total += nodes;
    }
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
    std::cout << "Nodes searched: " << total << " (" << ms << " ms)\n";
}

bool run_nnue_verification(const NnueBank& bank) {
    if (!bank.ready()) {
        std::cerr << "NNUE bank not loaded\n";
        return false;
    }
    static const char* FENS[] = {
        Board::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"
    };

    auto eval_inc = std::make_unique<NnueEvaluator>();
    int checked = 0;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_rng = [&]() -> uint64_t {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return rng * 0x2545F4914F6CDD1DULL;
    };

    for (const char* fen : FENS) {
        Board b;
        b.set_fen(fen);
        int slot0 = bank.select_slot(b, true);
        eval_inc->reset(b, bank, slot0);

        for (int game = 0; game < 30; ++game) {
            Board cur = b;
            eval_inc->reset(cur, bank, bank.select_slot(cur, true));
            std::vector<Move> played;

            for (int ply = 0; ply < 24; ++ply) {
                MoveList list;
                cur.generate_legal(list, GEN_ALL);
                if (list.size() == 0) break;

                Move m = list.moves[next_rng() % uint64_t(list.size())];
                eval_inc->push_move(cur, m, eval_inc->current_net_id());
                cur.make_move(m);
                played.push_back(m);

                int slot = bank.select_slot(cur, true);
                Score inc_s = eval_inc->evaluate(cur, bank, slot);
                Score ref_s = eval_inc->evaluate_refresh_only(cur, bank.get(slot));
                ++checked;
                if (inc_s != ref_s) {
                    std::cerr << "NNUE MISMATCH at fen=" << cur.fen()
                              << " inc=" << inc_s << " ref=" << ref_s << "\n";
                    return false;
                }
            }
            for (int i = int(played.size()) - 1; i >= 0; --i) {
                cur.unmake_move(played[i]);
                eval_inc->pop();
            }
        }
    }
    std::cout << "NNUE incremental == refresh verified across " << checked << " positions!\n";
    return true;
}

void run_bench(TranspositionTable& tt, Searcher& searcher) {
    static const char* BENCH_FENS[] = {
        Board::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bqk2r/pp1nbppp/2p1pn2/3p2B1/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQkq - 2 7",
        "r2q1rk1/1p1nbppp/p2pbn2/4p3/4P1P1/1NN1BP2/PPPQ3P/2KR1B1R w - - 0 12",
        "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB2PPP/R4RK1 w - - 0 1",
        "r1b2rk1/2q2ppp/p2ppn2/1p6/3QP3/1BN2P2/PPP3PP/R4RK1 w - - 0 14"
    };
    uint64_t total_nodes = 0;
    auto t0 = std::chrono::steady_clock::now();
    tt.clear();
    searcher.clear_heuristics();

    for (const char* fen : BENCH_FENS) {
        Board b;
        b.set_fen(fen);
        SearchLimits lim;
        lim.max_depth = 8;
        SearchResult res = searcher.think(b, lim, false);
        total_nodes += res.stats.nodes;
    }
    auto ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now() - t0)
                                       .count());
    uint64_t nps = (total_nodes * 1000ULL) / uint64_t(ms);
    std::cout << "Bench: " << total_nodes << " nodes in " << ms << " ms (" << nps << " nps)\n";
}

void print_uci_options(const TalParams& p) {
    std::cout << "id name OpenMOR\n"
              << "id author OpenMOR Contributors\n"
              << "option name Hash type spin default 64 min 1 max 2048\n"
              << "option name Threads type spin default 1 min 1 max 16\n"
              << "option name MultiPV type spin default 1 min 1 max 5\n"
              << "option name TalMode type check default " << (p.tal_mode ? "true" : "false") << "\n"
              << "option name UseNNUE type check default " << (p.use_nnue ? "true" : "false") << "\n"
              << "option name NnueMG type string default <auto>\n"
              << "option name NnueEG type string default <auto>\n"
              << "option name NnueSac type string default <auto>\n"
              << "option name DynamicAttackPct type spin default " << p.dynamic_attack_pct << " min 50 max 250\n"
              << "option name GeometryWeightPct type spin default " << p.geometry_weight_pct << " min 50 max 250\n"
              << "option name QueenAttackKeep type spin default " << p.queen_attack_keep << " min 0 max 100\n"
              << "option name Contempt type spin default " << p.contempt_cp << " min 0 max 150\n"
              << "option name SharpTiebreak type spin default " << p.sharp_tiebreak_cp << " min 0 max 80\n"
              << "option name DarkForestMax type spin default " << p.dark_forest_max_cp << " min 0 max 60\n"
              << "uciok" << std::endl;
}

} // namespace

int main(int argc, char** argv) {
    init_tables();
    auto board_ptr = std::make_unique<Board>();
    Board& board = *board_ptr;
    auto tt_ptr = std::make_unique<TranspositionTable>(64);
    TranspositionTable& tt = *tt_ptr;
    auto nnue_bank_ptr = std::make_unique<NnueBank>();
    NnueBank& nnue_bank = *nnue_bank_ptr;
    load_default_nnues(nnue_bank, argc > 0 ? argv[0] : nullptr);
    TalParams params;
    int num_threads = 1;
    std::atomic<bool> shared_stop{false};
    std::atomic<uint64_t> shared_nodes{0};
    std::vector<std::unique_ptr<Searcher>> workers;
    // Dynamically resize heap-allocated per-thread Searcher instances (keeps ~700KB search tables
    // off Windows 1MB thread stacks) while sharing the lockless TT and read-only NNUE weights.
    auto resize_workers = [&](int n) {
        num_threads = std::clamp(n, 1, 16);
        while (int(workers.size()) < num_threads) {
            auto w = std::make_unique<Searcher>(tt, &nnue_bank);
            int tid = int(workers.size());
            w->set_thread_id(tid);
            w->set_shared_stop(&shared_stop);
            w->set_shared_nodes(&shared_nodes);
            w->set_params(params);
            workers.push_back(std::move(w));
        }
        if (int(workers.size()) > num_threads) {
            workers.resize(num_threads);
        }
    };
    resize_workers(1);
    Searcher& searcher = *workers[0];

    if (argc >= 3 && std::string(argv[1]) == "--perft") {
        int depth = std::stoi(argv[2]);
        std::string fen = (argc >= 4) ? argv[3] : Board::STARTPOS_FEN;
        if (!board.set_fen(fen)) {
            std::cerr << "Invalid FEN\n";
            return 1;
        }
        run_perft_divide(board, depth);
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "--test-nnue") {
        return run_nnue_verification(nnue_bank) ? 0 : 1;
    }
    if (argc >= 2 && std::string(argv[1]) == "bench") {
        run_bench(tt, searcher);
        return 0;
    }

    std::thread search_thread;
    auto join_search = [&]() {
        shared_stop.store(true, std::memory_order_relaxed);
        for (auto& w : workers) w->request_stop();
        if (search_thread.joinable()) search_thread.join();
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream ss(line);
        std::string token;
        if (!(ss >> token)) continue;

        if (token == "uci") {
            print_uci_options(params);
        } else if (token == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (token == "ucinewgame") {
            join_search();
            tt.clear();
            for (auto& w : workers) w->clear_heuristics();
        } else if (token == "setoption") {
            join_search();
            std::string word, name, val;
            bool reading_name = false, reading_val = false;
            while (ss >> word) {
                std::string lw = to_lower(word);
                if (lw == "name") { reading_name = true; reading_val = false; continue; }
                if (lw == "value") { reading_name = false; reading_val = true; continue; }
                if (reading_name) {
                    if (!name.empty()) name += ' ';
                    name += lw;
                } else if (reading_val) {
                    if (!val.empty()) val += ' ';
                    val += word; // preserve path casing for file paths
                }
            }
            std::string lval = to_lower(val);
            try {
                if (name == "hash") tt.resize(std::stoull(lval));
                else if (name == "threads") resize_workers(std::stoi(lval));
                else if (name == "multipv") params.multipv = std::clamp(std::stoi(lval), 1, 5);
                else if (name == "talmode") params.tal_mode = (lval == "true" || lval == "1");
                else if (name == "usennue") params.use_nnue = (lval == "true" || lval == "1");
                else if (name == "nnuemg" && val != "<auto>") nnue_bank.load_slot(0, val);
                else if (name == "nnueeg" && val != "<auto>") nnue_bank.load_slot(1, val);
                else if (name == "nnuesac" && val != "<auto>") nnue_bank.load_slot(2, val);
                else if (name == "dynamicattackpct") params.dynamic_attack_pct = std::stoi(lval);
                else if (name == "geometryweightpct") params.geometry_weight_pct = std::stoi(lval);
                else if (name == "queenattackkeep") params.queen_attack_keep = std::stoi(lval);
                else if (name == "contempt") params.contempt_cp = std::stoi(lval);
                else if (name == "sharptiebreak") params.sharp_tiebreak_cp = std::stoi(lval);
                else if (name == "darkforestmax") params.dark_forest_max_cp = std::stoi(lval);
            } catch (...) {}
            for (auto& w : workers) w->set_params(params);
        } else if (token == "position") {
            join_search();
            std::string sub;
            ss >> sub;
            if (sub == "startpos") {
                board.set_fen(Board::STARTPOS_FEN);
                if (ss >> sub && sub == "moves") {
                    std::string mstr;
                    while (ss >> mstr) {
                        Move m = board.parse_uci_move(mstr);
                        if (m != MOVE_NONE) board.make_move(m);
                    }
                }
            } else if (sub == "fen") {
                std::string fen_str, part;
                while (ss >> part) {
                    if (part == "moves") break;
                    if (!fen_str.empty()) fen_str += ' ';
                    fen_str += part;
                }
                board.set_fen(fen_str);
                if (part == "moves") {
                    std::string mstr;
                    while (ss >> mstr) {
                        Move m = board.parse_uci_move(mstr);
                        if (m != MOVE_NONE) board.make_move(m);
                    }
                }
            }
        } else if (token == "go") {
            join_search();
            SearchLimits limits;
            bool is_perft = false;
            int perft_d = 1;
            std::string sub;
            while (ss >> sub) {
                if (sub == "wtime") ss >> limits.wtime;
                else if (sub == "btime") ss >> limits.btime;
                else if (sub == "winc") ss >> limits.winc;
                else if (sub == "binc") ss >> limits.binc;
                else if (sub == "movestogo") ss >> limits.movestogo;
                else if (sub == "movetime") ss >> limits.movetime;
                else if (sub == "depth") ss >> limits.max_depth;
                else if (sub == "nodes") ss >> limits.max_nodes;
                else if (sub == "infinite") limits.infinite = true;
                else if (sub == "perft") { is_perft = true; ss >> perft_d; }
            }
            if (is_perft) {
                run_perft_divide(board, perft_d);
            } else {
                Board search_board = board;
                for (auto& w : workers) w->set_params(params);
                shared_stop.store(false, std::memory_order_relaxed);
                shared_nodes.store(0, std::memory_order_relaxed);
                // Launch helper workers first, run Thread 0 with UCI output & time control,
                // then broadcast stop and join all helpers before printing bestmove.
                search_thread = std::thread([&workers, &shared_stop, num_threads, search_board, limits]() mutable {
                    std::vector<std::thread> helper_threads;
                    if (num_threads > 1 && limits.max_depth >= 2) {
                        SearchLimits hlim = limits;
                        hlim.infinite = true;
                        hlim.wtime = hlim.btime = -1;
                        hlim.movetime = -1;
                        for (int t = 1; t < num_threads; ++t) {
                            Searcher* hw = workers[t].get();
                            Board hb = search_board;
                            helper_threads.emplace_back([hw, hb, hlim]() mutable {
                                hw->think(hb, hlim, false);
                            });
                        }
                    }
                    SearchResult res = workers[0]->think(search_board, limits, true);
                    shared_stop.store(true, std::memory_order_relaxed);
                    for (auto& w : workers) w->request_stop();
                    for (auto& ht : helper_threads) {
                        if (ht.joinable()) ht.join();
                    }
                    std::cout << "bestmove " << move_to_uci(res.best_move);
                    if (res.ponder_move != MOVE_NONE) {
                        std::cout << " ponder " << move_to_uci(res.ponder_move);
                    }
                    std::cout << std::endl;
                });
            }
        } else if (token == "stop") {
            join_search();
        } else if (token == "eval") {
            if (params.use_nnue && nnue_bank.ready()) {
                int slot = nnue_bank.select_slot(board, params.tal_mode);
                Score ns = NnueEvaluator().evaluate_refresh_only(board, nnue_bank.get(slot));
                int kd[2]{};
                compute_king_danger(board, kd);
                std::cout << "FEN: " << board.fen() << "\n"
                          << "NNUE Eval (stm, slot=" << slot << "): " << ns
                          << " cp | KingDanger W/B: " << kd[WHITE] << "/" << kd[BLACK] << std::endl;
            } else {
                EvalSummary ev = evaluate_full(board, params);
                std::cout << "FEN: " << board.fen() << "\n"
                          << "Eval (stm): " << ev.score << " cp | Phase: " << ev.phase
                          << " | KingDanger W/B: " << ev.king_danger[WHITE]
                          << "/" << ev.king_danger[BLACK] << std::endl;
            }
        } else if (token == "bench") {
            join_search();
            run_bench(tt, searcher);
        } else if (token == "quit") {
            join_search();
            break;
        }
    }

    join_search();
    return 0;
}
