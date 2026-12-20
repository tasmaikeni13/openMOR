#pragma once

// ============================================================================
// Classical Evaluation Interface (openMOR)
// ============================================================================
// Declares the configuration struct (`TalParams`), detailed evaluation output
// (`EvalSummary`), and entry points for openMOR's handcrafted tapered
// middlegame/endgame evaluator and standalone king-danger estimator.
//
// Core design principles used here:
//   - Tapered evaluation: middlegame (MG) and endgame (EG) scores are tracked
//     separately and linearly blended using the game phase (`0..256`).
//   - Strict symmetry: every positional, tactical, geometry, and king-danger
//     term is computed identically for White and Black and combined as
//     (White - Black) before converting to side-to-move perspective.
//     Asymmetric attack bonuses cause odd/even horizon oscillation in search.
//   - Shared king-danger model: `compute_king_danger` exposes the exact same
//     quadratic king-ring danger calculation used inside `evaluate_full` so
//     search heuristics can query king safety without running full evaluation.
// ============================================================================

#include "board.hpp"

namespace openmor {

// Tuning knobs controlling evaluation behavior and root/search sharpness.
// Passed by const reference into evaluation and search routines so A/B tests
// can compare baseline play (`tal_mode = false`) against dynamic scaling.
struct TalParams {
    // Master toggle for dynamic attack/geometry scaling and queen-retention.
    // Set tal_mode = false for plain baseline (100% weights, no queen-keep
    // premium) during A/B comparisons.
    bool tal_mode = true;

    // Selects NNUE evaluation (when a network bank is loaded) vs. classical
    // evaluation inside the search layer.
    bool use_nnue = true;

    // Symmetric dynamic evaluation scaling (never hallucinates asymmetrically;
    // both sides' scores are scaled identically before taking their difference).
    int dynamic_attack_pct  = 122; // Symmetric scaling (%) on MG king-ring danger difference
    int geometry_weight_pct = 125; // Symmetric scaling (%) on MG geometry (batteries, 2-hop knights, levers, pins, loose targets, safe checks)
    int queen_attack_keep   = 32;  // Symmetric MG bonus (cp) when both queens are on & king_danger lead >= 30
    int contempt_cp         = 34;  // Draw-avoidance contempt (cp), consumed by search strictly on draw nodes

    // Search-layer tactical tiebreak & analysis options (unused inside eval.cpp itself).
    int sharp_tiebreak_cp   = 22;  // Tiebreak threshold (cp) favoring sharper lines at the root
    int dark_forest_max_cp  = 34;  // Max eval gap (cp) for deep root probing of close candidate moves
    int multipv             = 1;   // Number of root PV lines for analysis mode (1..5)
};

// Full evaluation result returned to callers that inspect king danger or phase
// in addition to the scalar centipawn score.
struct EvalSummary {
    Score score = 0;          // Final tapered score from side-to-move's perspective (cp)
    int king_danger[2] = {};  // Indexed by DEFENDER color: [WHITE] = danger TO white king, [BLACK] = danger TO black king
    int phase = 256;          // Material-based game phase clamped to [0, 256]: 256 = full MG, 0 = pure EG
};

// Runs the complete classical tapered evaluation and populates score, king
// danger for both kings, and current game phase.
EvalSummary evaluate_full(const Board& board, const TalParams& params);

// Convenience wrapper returning only the side-to-move centipawn score.
Score evaluate(const Board& board, const TalParams& params);

// Standalone king-safety estimator filling kd[WHITE] (danger TO White's king)
// and kd[BLACK] (danger TO Black's king) using the same quadratic attack-unit
// formula as `evaluate_full`, skipping PSTs, pawns, mobility, and geometry.
void compute_king_danger(const Board& board, int kd[2]);

} // namespace openmor
