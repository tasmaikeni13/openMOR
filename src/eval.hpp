#pragma once

#include "board.hpp"

namespace openmor {

struct TalParams {
    // Set tal_mode = false for a clean neutral baseline (v0) during A/B experiments
    bool tal_mode = true;

    // Evaluation / style parameters (all exposed via UCI for tuning)
    int attack_weight_pct   = 145;  // Multiplier (%) on our king-ring attack vs enemy
    int storm_weight_pct    = 140;  // Pawn storm toward enemy king
    int mobility_weight_pct = 115;  // Active piece mobility bonus
    int contempt_cp         = 35;   // Draw avoidance / tension bonus
    int queen_keep_bonus    = 25;   // Bonus for keeping queens on when attacking

    // Search-level Tal mechanics
    int fragility_bonus_max = 65;   // Max cp bonus at MIN/root nodes for narrow/fragile enemy defense
    int sac_lmr_exempt      = 1;    // Exempt sacrifices / king-zone intrusions from LMR
    int attack_extend       = 1;    // Extend forcing king-attack / only-move sequences
    int passive_prune_bias  = 1;    // Prune passive retreats harder when attacking
};

struct EvalSummary {
    Score score = 0;          // From side-to-move's perspective (cp)
    int king_danger[2] = {};  // [WHITE] = danger TO white king, [BLACK] = danger TO black king
    int phase = 256;          // 256 = full MG, 0 = pure EG
};

EvalSummary evaluate_full(const Board& board, const TalParams& params);
Score evaluate(const Board& board, const TalParams& params);

} // namespace openmor
