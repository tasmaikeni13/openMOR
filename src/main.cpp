#include "board.hpp"
#include "eval.hpp"
#include "search.hpp"
#include "tt.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <iostream>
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
    std::cout << "id name OpenMOR 0.1\n"
              << "id author OpenMOR Contributors\n"
              << "option name Hash type spin default 64 min 1 max 2048\n"
              << "option name Threads type spin default 1 min 1 max 1\n"
              << "option name TalMode type check default " << (p.tal_mode ? "true" : "false") << "\n"
              << "option name AttackWeight type spin default " << p.attack_weight_pct << " min 50 max 300\n"
              << "option name StormWeight type spin default " << p.storm_weight_pct << " min 50 max 300\n"
              << "option name MobilityWeight type spin default " << p.mobility_weight_pct << " min 50 max 250\n"
              << "option name Contempt type spin default " << p.contempt_cp << " min 0 max 200\n"
              << "option name QueenKeepBonus type spin default " << p.queen_keep_bonus << " min 0 max 150\n"
              << "option name FragilityBonus type spin default " << p.fragility_bonus_max << " min 0 max 250\n"
              << "option name SacLmrExempt type check default " << (p.sac_lmr_exempt ? "true" : "false") << "\n"
              << "option name AttackExtend type check default " << (p.attack_extend ? "true" : "false") << "\n"
              << "option name PassivePruneBias type check default " << (p.passive_prune_bias ? "true" : "false") << "\n"
              << "uciok" << std::endl;
}

} // namespace

int main(int argc, char** argv) {
    init_tables();
    Board board;
    TranspositionTable tt(64);
    Searcher searcher(tt);
    TalParams params;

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
    if (argc >= 2 && std::string(argv[1]) == "bench") {
        run_bench(tt, searcher);
        return 0;
    }

    std::thread search_thread;
    auto join_search = [&]() {
        searcher.request_stop();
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
            searcher.clear_heuristics();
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
                    val += to_lower(word);
                }
            }
            try {
                if (name == "hash") tt.resize(std::stoull(val));
                else if (name == "talmode") params.tal_mode = (val == "true" || val == "1");
                else if (name == "attackweight") params.attack_weight_pct = std::stoi(val);
                else if (name == "stormweight") params.storm_weight_pct = std::stoi(val);
                else if (name == "mobilityweight") params.mobility_weight_pct = std::stoi(val);
                else if (name == "contempt") params.contempt_cp = std::stoi(val);
                else if (name == "queenkeepbonus") params.queen_keep_bonus = std::stoi(val);
                else if (name == "fragilitybonus") params.fragility_bonus_max = std::stoi(val);
                else if (name == "saclmrexempt") params.sac_lmr_exempt = (val == "true" || val == "1") ? 1 : 0;
                else if (name == "attackextend") params.attack_extend = (val == "true" || val == "1") ? 1 : 0;
                else if (name == "passiveprunebias") params.passive_prune_bias = (val == "true" || val == "1") ? 1 : 0;
            } catch (...) {}
            searcher.set_params(params);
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
                searcher.set_params(params);
                search_thread = std::thread([&searcher, search_board, limits]() mutable {
                    SearchResult res = searcher.think(search_board, limits, true);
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
            EvalSummary ev = evaluate_full(board, params);
            std::cout << "FEN: " << board.fen() << "\n"
                      << "Eval (stm): " << ev.score << " cp | Phase: " << ev.phase
                      << " | KingDanger W/B: " << ev.king_danger[WHITE]
                      << "/" << ev.king_danger[BLACK] << std::endl;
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
