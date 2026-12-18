#pragma once

#include "board.hpp"

namespace openmor {

struct TalParams {
    // Set tal_mode = false for plain baseline during A/B comparisons
    bool tal_mode = true;

    // Symmetric dynamic evaluation scaling (never hallucinates asymmetrically)
    int dynamic_attack_pct  = 115; // Symmetric scaling (%) on king-ring danger
    int geometry_weight_pct = 120; // Symmetric scaling (%) on batteries, 2-hop knights, loose targets
    int contempt_cp         = 18;  // Draw-avoidance contempt (applied strictly on draw nodes)

    // Root tactical tiebreak (zero extra search cost): prefer sharp attacking/sacrificial moves within margin
    int sharp_tiebreak_cp   = 10;
};

struct EvalSummary {
    Score score = 0;          // From side-to-move's perspective (cp)
    int king_danger[2] = {};  // [WHITE] = danger TO white king, [BLACK] = danger TO black king
    int phase = 256;          // 256 = full MG, 0 = pure EG
};

EvalSummary evaluate_full(const Board& board, const TalParams& params);
Score evaluate(const Board& board, const TalParams& params);

} // namespace openmor
