#pragma once

#include "board.hpp"

namespace openmor {

struct TalParams {
    // Set tal_mode = false for plain baseline during A/B comparisons
    bool tal_mode = true;
    bool use_nnue = true;

    // Symmetric dynamic evaluation scaling (never hallucinates asymmetrically)
    int dynamic_attack_pct  = 122; // Symmetric scaling (%) on king-ring danger
    int geometry_weight_pct = 125; // Symmetric scaling (%) on batteries, 2-hop knights, loose targets
    int queen_attack_keep   = 32;  // Symmetric bonus to attacker when both queens are on & king_danger lead >= 30
    int contempt_cp         = 34;  // Draw-avoidance contempt (applied strictly on draw nodes)

    // Root tactical tiebreak + Dark Forest v3 (only probes top 2-3 close moves at deep root)
    int sharp_tiebreak_cp   = 22;
    int dark_forest_max_cp  = 34;
    int multipv             = 1;   // Number of root PV lines for analysis mode (1..5)
};

struct EvalSummary {
    Score score = 0;          // From side-to-move's perspective (cp)
    int king_danger[2] = {};  // [WHITE] = danger TO white king, [BLACK] = danger TO black king
    int phase = 256;          // 256 = full MG, 0 = pure EG
};

EvalSummary evaluate_full(const Board& board, const TalParams& params);
Score evaluate(const Board& board, const TalParams& params);
void compute_king_danger(const Board& board, int kd[2]);

} // namespace openmor
