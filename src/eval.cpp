// ============================================================================
// Classical Tapered Evaluation & King Danger (openMOR)
// ============================================================================
// Computes a handcrafted chess evaluation in centipawns from the side-to-move's
// perspective.
//
// How tapered evaluation works:
//   Every positional term carries TWO values packed into a single 32-bit `Eval`
//   via `S(mg, eg)` (see types.hpp): middlegame score in the low 16 bits and
//   endgame score in the high 16 bits (`eg_val` adds 0x8000 before >> 16 to
//   cancel borrow when `mg` is negative). Accumulating `acc[c] += S(mg, eg)`
//   updates both phases in one integer add. At the end, `mg` and `eg` are
//   linearly interpolated by `phase = board.phase_256()` (256 = full starting
//   non-pawn material of 6520, 0 = kings + pawns only) so piece trades never
//   cause sudden evaluation cliffs.
//
// Why strict symmetry matters:
//   Every term (material, PST, pawn structure, mobility, king shield, king
//   danger, pawn storm, board geometry, and queen-retention premium) is
//   evaluated identically for White and Black and combined as (White - Black).
//   Only the small constant tempo bonus (+12 cp) favors the side to move.
//   Asymmetric attack bonuses would flip sign at every ply, causing odd/even
//   horizon oscillation and hallucinated sacrifices at the search frontier.
// ============================================================================

#include "eval.hpp"
#include <algorithm>
#include <cstdlib>

namespace openmor {

namespace {

// Base material values packed as S(middlegame, endgame) in centipawns.
// Pawns, rooks, and queens grow more valuable in the endgame (promotion races
// and open lines); knights lose a little value on open, two-wing boards;
// bishops stay nearly constant. King material is 0 (kings cannot be captured).
constexpr Eval PIECE_EVAL[PIECE_TYPE_NB] = {
    S(95, 110),   // PAWN
    S(325, 315),  // KNIGHT
    S(345, 340),  // BISHOP
    S(510, 545),  // ROOK
    S(990, 1020), // QUEEN
    S(0, 0)       // KING
};

// Piece-square tables (PSTs) indexed by `relative_square(c, s)`:
//   - Row 0 (indices  0.. 7) = White's 1st rank (a1..h1)
//   - Row 7 (indices 56..63) = White's 8th rank (a8..h8)
// For Black, `relative_square(BLACK, s)` flips ranks vertically (`s ^ 56`),
// swapping rank 1 <-> 8 while keeping files a..h unchanged.
//
// Pawn PST: ranks 1 and 8 are 0 (pawns never stand there). Unmoved central
// pawns on d2/e2 are penalized (-18 MG) to encourage fighting for the center,
// while f2/g2 carry slight positive MG bonuses for keeping the kingside shield
// intact. Ranks 6 and 7 surge sharply in the endgame due to promotion threats.
constexpr Eval PAWN_PST[64] = {
    S(  0,  0), S(  0,  0), S(  0,  0), S(  0,  0), S(  0,  0), S(  0,  0), S(  0,  0), S(  0,  0),
    S(-10,-10), S( -4, -8), S(  0,-10), S(-18,-10), S(-18,-10), S(  6, -8), S(  8,-10), S( -8,-10),
    S( -6, -6), S(  0, -6), S(  6, -6), S( 10, -4), S( 12, -4), S( 10, -6), S(  4, -6), S( -6, -6),
    S( -4,  2), S(  4,  2), S( 12,  4), S( 22,  8), S( 24,  8), S( 12,  4), S(  6,  2), S( -4,  0),
    S(  2, 10), S( 10, 12), S( 16, 14), S( 26, 20), S( 28, 20), S( 18, 14), S( 12, 10), S(  2,  8),
    S( 10, 26), S( 16, 28), S( 24, 30), S( 30, 36), S( 32, 36), S( 26, 30), S( 18, 26), S(  8, 24),
    S( 28, 55), S( 34, 58), S( 40, 62), S( 46, 68), S( 46, 68), S( 40, 62), S( 34, 58), S( 26, 55),
    S(  0,  0), S(  0,  0), S(  0,  0), S(  0,  0), S(  0,  0), S(  0,  0), S(  0,  0), S(  0,  0)
};

// Knight PST: steep corner and rim penalties ("a knight on the rim is dim",
// down to -45 MG on a1/h1) versus strong central outposts on ranks 4..6.
// Notice the slight kingside/e5-f6 bias reflecting typical attacking squares.
constexpr Eval KNIGHT_PST[64] = {
    S(-45,-40), S(-25,-28), S(-20,-20), S(-15,-16), S(-15,-16), S(-20,-20), S(-25,-28), S(-45,-40),
    S(-28,-25), S(-12,-14), S( -4, -8), S(  2, -4), S(  2, -4), S( -4, -8), S(-12,-14), S(-28,-25),
    S(-16,-14), S(  0, -4), S( 14,  4), S( 16,  8), S( 16,  8), S( 14,  4), S(  0, -4), S(-16,-14),
    S(-10, -8), S(  6,  4), S( 18, 12), S( 26, 18), S( 26, 18), S( 18, 12), S(  6,  4), S(-10, -8),
    S( -6, -6), S( 12,  6), S( 24, 16), S( 32, 22), S( 32, 22), S( 26, 16), S( 14,  6), S( -6, -6),
    S( -8, -8), S( 14,  2), S( 28, 12), S( 30, 18), S( 30, 18), S( 32, 12), S( 16,  2), S( -8, -8),
    S(-20,-16), S(  0, -6), S( 14,  4), S( 20,  8), S( 20,  8), S( 14,  4), S(  0, -6), S(-20,-16),
    S(-40,-35), S(-18,-22), S( -8,-14), S( -4,-10), S( -4,-10), S( -8,-14), S(-18,-22), S(-40,-35)
};

// Bishop PST: discourages corners and edge squares, rewards long central
// diagonals and fianchetto posts (b2/g2 in MG, plus active b7/g7).
constexpr Eval BISHOP_PST[64] = {
    S(-20,-22), S(-10,-12), S(-12,-12), S(-10,-10), S(-10,-10), S(-12,-12), S(-10,-12), S(-20,-22),
    S( -6,-10), S( 12,  0), S(  4,  0), S(  4,  2), S(  4,  2), S(  4,  0), S( 14,  0), S( -6,-10),
    S( -4, -6), S(  8,  2), S( 16,  8), S( 14,  8), S( 14,  8), S( 18,  8), S(  8,  2), S( -4, -6),
    S( -2, -4), S( 12,  4), S( 14, 10), S( 24, 14), S( 24, 14), S( 14, 10), S( 12,  4), S( -2, -4),
    S( -2, -4), S( 14,  4), S( 18, 10), S( 24, 14), S( 24, 14), S( 18, 10), S( 14,  4), S( -2, -4),
    S( -6, -6), S( 12,  2), S( 16,  8), S( 16,  8), S( 16,  8), S( 18,  8), S( 12,  2), S( -6, -6),
    S(-10,-10), S(  6,  0), S(  4,  0), S(  6,  2), S(  6,  2), S(  4,  0), S(  6,  0), S(-10,-10),
    S(-18,-18), S(-10,-10), S( -8,-10), S( -8, -8), S( -8, -8), S( -8,-10), S(-10,-10), S(-18,-18)
};

// Rook PST: favors centralized home-rank placement (d1/e1/f1), rewards
// infiltration onto the opponent's pawns on the 7th rank (+22..+32 MG), and
// keeps high scores on the back rank (8th rank).
constexpr Eval ROOK_PST[64] = {
    S( -6, -4), S( -2, -2), S(  4,  0), S( 10,  2), S( 10,  2), S(  6,  0), S( -2, -2), S( -6, -4),
    S( -6, -4), S(  0, -2), S(  4,  0), S(  8,  2), S(  8,  2), S(  6,  0), S(  0, -2), S( -6, -4),
    S( -4, -2), S(  0,  0), S(  4,  2), S(  6,  4), S(  6,  4), S(  4,  2), S(  0,  0), S( -4, -2),
    S( -2,  2), S(  4,  4), S(  6,  6), S( 10,  8), S( 10,  8), S(  6,  6), S(  4,  4), S( -2,  2),
    S(  2,  6), S(  6,  8), S( 10, 10), S( 14, 12), S( 14, 12), S( 10, 10), S(  6,  8), S(  2,  6),
    S(  6,  8), S( 12, 10), S( 14, 12), S( 18, 14), S( 18, 14), S( 16, 12), S( 12, 10), S(  6,  8),
    S( 22, 18), S( 28, 22), S( 30, 24), S( 32, 24), S( 32, 24), S( 30, 24), S( 28, 22), S( 22, 18),
    S( 12, 12), S( 14, 14), S( 16, 16), S( 18, 16), S( 18, 16), S( 16, 16), S( 14, 14), S( 12, 12)
};

// Queen PST: modest centralization bonus in MG (discouraging risky early queen
// marches while penalizing trapped corners), rising strongly in the EG where
// a centralized queen dominates both flanks with little mating counterplay.
constexpr Eval QUEEN_PST[64] = {
    S(-14,-28), S(-10,-20), S( -6,-16), S( -2,-12), S( -2,-12), S( -6,-16), S(-10,-20), S(-14,-28),
    S( -8,-18), S(  2,-10), S(  4, -6), S(  6, -4), S(  6, -4), S(  4, -6), S(  2,-10), S( -8,-18),
    S( -4,-12), S(  4, -4), S(  8,  4), S(  8,  8), S(  8,  8), S(  8,  4), S(  4, -4), S( -4,-12),
    S( -2, -8), S(  4,  4), S(  8, 10), S( 12, 16), S( 12, 16), S(  8, 10), S(  4,  4), S( -2, -8),
    S( -2, -6), S(  4,  6), S( 10, 12), S( 14, 18), S( 14, 18), S( 10, 12), S(  6,  6), S( -2, -6),
    S( -4, -8), S(  6,  4), S( 12, 10), S( 14, 14), S( 14, 14), S( 14, 10), S(  8,  4), S( -4, -8),
    S( -8,-12), S(  2, -2), S(  8,  4), S( 10,  8), S( 10,  8), S(  8,  4), S(  2, -2), S( -8,-12),
    S(-14,-22), S( -8,-14), S( -4,-10), S(  0, -8), S(  0, -8), S( -4,-10), S( -8,-14), S(-14,-22)
};

// King PST: classic middlegame-to-endgame inversion!
//   - MG: strongly prefers castled corner shelters (b1 +30, g1 +32) and
//     heavily punishes wandering into the center or up the board (down to -50).
//   - EG: flips sign completely — corners are passive traps (-45 on a1/h1),
//     while centralizing on d4/e4/d5/e5 earns up to +24 to escort passers.
constexpr Eval KING_PST[64] = {
    S( 24,-45), S( 30,-26), S( 16,-18), S( -8,-14), S( -8,-14), S(  8,-18), S( 32,-26), S( 24,-45),
    S( 16,-24), S( 20,-10), S(  4, -2), S(-16,  4), S(-16,  4), S(  0, -2), S( 22,-10), S( 18,-24),
    S( -8,-16), S( -8,  0), S(-14,  8), S(-24, 14), S(-24, 14), S(-14,  8), S( -8,  0), S( -8,-16),
    S(-24,-14), S(-24,  4), S(-28, 14), S(-34, 22), S(-34, 22), S(-28, 14), S(-24,  4), S(-24,-14),
    S(-34,-16), S(-34,  4), S(-36, 16), S(-42, 24), S(-42, 24), S(-36, 16), S(-34,  4), S(-34,-16),
    S(-42,-20), S(-42,  0), S(-42, 12), S(-46, 20), S(-46, 20), S(-42, 12), S(-42,  0), S(-42,-20),
    S(-46,-28), S(-46,-12), S(-46,  0), S(-48,  8), S(-48,  8), S(-46,  0), S(-46,-12), S(-46,-28),
    S(-50,-42), S(-50,-28), S(-50,-16), S(-50,-10), S(-50,-10), S(-50,-16), S(-50,-28), S(-50,-42)
};

// Passed-pawn bonus indexed by 0-based relative rank `rr` (1 = 2nd rank .. 6 = 7th rank).
// Grows super-linearly because each step closer to promotion drastically reduces
// the defender's chances to blockade or intercept; EG rewards are ~1.5x-2x MG.
constexpr Eval PASSED_BONUS[8] = {
    S(0, 0), S(5, 10), S(10, 18), S(18, 30), S(32, 52), S(56, 85), S(95, 140), S(0, 0)
};

// Piece mobility tables indexed by number of safe attack squares (squares not
// occupied by friendly pieces and not controlled by enemy pawns).
// Entries flatten at high mobility counts (diminishing marginal returns), while
// 0..2 safe moves carry steep penalties for cramped or nearly trapped pieces.
constexpr Eval KNIGHT_MOB[9] = { // 0..8 max knight leaps
    S(-24,-24), S(-12,-12), S(-4,-4), S(2,2), S(8,8), S(14,12), S(18,16), S(22,18), S(25,20)
};

constexpr Eval BISHOP_MOB[14] = { // 0..13 max bishop squares from d4/e4/d5/e5
    S(-28,-28), S(-16,-16), S(-8,-8), S(-2,-2), S(4,4), S(9,9), S(14,14),
    S(18,18), S(22,22), S(25,25), S(28,28), S(30,30), S(32,32), S(34,34)
};

constexpr Eval ROOK_MOB[15] = { // 0..14 max rook squares on an empty board
    S(-20,-24), S(-12,-14), S(-6,-8), S(-2,-2), S(2,4), S(6,10), S(10,16), S(14,22),
    S(17,26), S(20,30), S(22,34), S(24,37), S(26,39), S(27,41), S(28,42)
};

constexpr Eval QUEEN_MOB[28] = { // 0..27 max queen squares on an empty board (clamped defensively)
    S(-20,-30), S(-14,-22), S(-8,-14), S(-4,-8), S(0,-2), S(3,4), S(6,10),
    S(9,16), S(12,22), S(14,26), S(16,30), S(18,34), S(20,38), S(22,42),
    S(23,45), S(24,47), S(25,49), S(26,51), S(27,52), S(28,53), S(29,54),
    S(30,55), S(30,56), S(31,57), S(31,58), S(32,58), S(32,59), S(32,60)
};

// Chebyshev (L-infinity) distance = exact number of king moves between s1 and s2
// on an empty board. Used to score king races toward passed pawns.
inline int chebyshev(Square s1, Square s2) {
    return std::max(std::abs(file_of(s1) - file_of(s2)), std::abs(rank_of(s1) - rank_of(s2)));
}

} // namespace

EvalSummary evaluate_full(const Board& board, const TalParams& params) {
    EvalSummary res;
    // Game phase in [0, 256], computed as (combined_npm * 256) / 6520 clamped:
    //   256 = opening/full middlegame (both sides have 2N + 2B + 2R + Q)
    //     0 = pure pawn + king endgame
    res.phase = board.phase_256();

    // Per-color accumulators indexed by the color *earning* the points:
    Eval acc[2] = {0, 0};          // Packed S(mg, eg) material + PST + structure + mobility + shield
    int attack_units[2] = {0, 0};  // Weighted pressure inflicted BY color `c` onto enemy king zone
    int attacker_cnt[2] = {0, 0};  // Distinct pieces of color `c` hitting (or X-raying) enemy king ring
    int storm_score[2] = {0, 0};   // MG-only pawn-storm advance bonus near enemy king
    int geom_score[2] = {0, 0};    // Board-geometry setup & tactical targets (levers, 2-hop knights, alignments, pins, loose targets, safe checks)

    const Bitboard occ = board.occupied();
    const Square wksq = board.king_sq(WHITE);
    const Square bksq = board.king_sq(BLACK);

    // Precompute both sides' pawn-attack maps once because each color's loop
    // needs `enemy_pawn_att` to filter safe mobility, loose targets, and checks.
    Bitboard pawn_att[2] = {
        pawn_attacks_bb(WHITE, board.pieces(WHITE, PAWN)),
        pawn_attacks_bb(BLACK, board.pieces(BLACK, PAWN))
    };

    // Evaluate White and Black with identical code so every term is strictly symmetric.
    for (int ci = 0; ci < 2; ++ci) {
        Color c = Color(ci);
        Color them = ~c;
        Square our_ksq = (c == WHITE) ? wksq : bksq;
        Square enemy_ksq = (c == WHITE) ? bksq : wksq;

        Bitboard our_pawns = board.pieces(c, PAWN);
        Bitboard enemy_pawns = board.pieces(them, PAWN);
        Bitboard enemy_pawn_att = pawn_att[them];
        Bitboard our_pawn_att = pawn_att[c];
        // Safe mobility squares exclude friendly blockers and enemy-pawn-controlled
        // squares (a pawn can usually capture or chase away any piece stepping there).
        Bitboard mobility_area = ~(board.pieces(c) | enemy_pawn_att);
        // King ring = enemy king square + 8 adjacent squares + 1 extra rank forward
        // from the *defender's* side (shifted +8 for White's king, -8 for Black's).
        Bitboard enemy_ring = KING_RING_BB[them][enemy_ksq];
        // Union of all real (non-X-ray) attacks by color `c`'s pawns and non-king
        // pieces; populated across the loops below and reused for loose targets & safe checks.
        Bitboard our_all_att = our_pawn_att;

        // --------------------------------------------------------------------
        // Pawns: material/PST, structure (doubled/isolated/chain/passed),
        //        king-side pawn storm, and pawn levers near the enemy king.
        // --------------------------------------------------------------------
        Bitboard b = our_pawns;
        while (b) {
            Square s = pop_lsb(b);
            int f = file_of(s);
            int rr = relative_rank_sq(c, s); // 0 = home 1st rank .. 7 = promotion rank
            acc[c] += PIECE_EVAL[PAWN] + PAWN_PST[relative_square(c, s)];

            // Doubled pawn: another friendly pawn sits ahead on the same file.
            // Penalizes each rear pawn once (a doubled pair pays -S(12,20) once; tripled twice).
            if (our_pawns & FORWARD_FILE_MASK[c][s]) acc[c] -= S(12, 20);
            // Isolated pawn: no friendly pawn on either adjacent file to support/defend it.
            if (!(our_pawns & ADJACENT_FILES_BB[f])) acc[c] -= S(14, 18);
            // Protected pawn (part of a pawn chain defended diagonally by a friendly pawn).
            if (our_pawn_att & sq_bb(s)) acc[c] += S(8, 10);

            // Passed pawn: no enemy pawn ahead on the same file or adjacent files.
            if (!(enemy_pawns & PASSED_PAWN_MASK[c][s])) {
                Eval pb = PASSED_BONUS[rr];
                // Endgame king-race term: rewards enemy king being far away (weight +5)
                // and penalizes our own king being far away (weight -2), scaled by rank `rr`
                // so advanced passers care much more about king proximity.
                int eg_kdist = chebyshev(s, enemy_ksq) * 5 - chebyshev(s, our_ksq) * 2;
                acc[c] += pb + S(0, eg_kdist * rr);
                // Protected or side-by-side connected passer (phalanx) bonus.
                if ((our_pawn_att & sq_bb(s)) || (our_pawns & ADJACENT_FILES_BB[f] & RANK_BB[rank_of(s)])) {
                    acc[c] += S(10, 16);
                }
            }

            // Pawn storm: friendly pawn within 1 file of the enemy king and at least
            // on its 4th rank (rr >= 3). Quadratic growth: rr=3->5, 4->20, 5->45, 6->80 (MG only).
            if (std::abs(f - file_of(enemy_ksq)) <= 1 && rr >= 3) {
                int sbonus = (rr - 2) * (rr - 2) * 5;
                storm_score[c] += sbonus;
                // Pawn lever: storming pawn directly attacks an enemy pawn near their king,
                // threatening to trade pawns and pry open lines/files.
                if (PAWN_ATTACKS[c][s] & enemy_pawns) {
                    geom_score[c] += 12;
                }
            }
        }

        // --------------------------------------------------------------------
        // Knights: mobility, pawn-supported outposts, direct king-ring attacks,
        //          and 2-hop knight staging toward the enemy king ring.
        // --------------------------------------------------------------------
        b = board.pieces(c, KNIGHT);
        while (b) {
            Square s = pop_lsb(b);
            int rr = relative_rank_sq(c, s);
            acc[c] += PIECE_EVAL[KNIGHT] + KNIGHT_PST[relative_square(c, s)];

            Bitboard att = KNIGHT_ATTACKS[s];
            our_all_att |= att;
            int mob = popcount(att & mobility_area);
            acc[c] += KNIGHT_MOB[mob];

            // Outpost: knight on 4th-6th rank (rr in 3..5), defended by a friendly pawn,
            // with no enemy pawn ahead on adjacent files capable of kicking it away.
            if (rr >= 3 && rr <= 5 && (our_pawn_att & sq_bb(s))) {
                Bitboard enemy_ahead = PASSED_PAWN_MASK[c][s] & ADJACENT_FILES_BB[file_of(s)] & enemy_pawns;
                if (!enemy_ahead) acc[c] += S(24, 16);
            }

            if (att & enemy_ring) {
                // Direct king-ring attack: +1 attacker, +2 attack units per ring square hit.
                ++attacker_cnt[c];
                attack_units[c] += 2 * popcount(att & enemy_ring);
            } else {
                // 2-hop knight staging: knight doesn't hit the ring yet, so count how many
                // safe 1-hop squares (`att & mobility_area`) reach the enemy king ring on
                // the very next jump. Capped at 14 points (max 3 hops saturate ~14).
                Bitboard safe_hops = att & mobility_area;
                int two_hop = 0;
                while (safe_hops) {
                    Square h = pop_lsb(safe_hops);
                    if (KNIGHT_ATTACKS[h] & enemy_ring) ++two_hop;
                }
                if (two_hop > 0) geom_score[c] += std::min(14, two_hop * 5);
            }
        }

        // --------------------------------------------------------------------
        // Bishops: bishop pair, mobility, queen-battery X-ray king attacks,
        //          and diagonal alignment/pin-battery geometry to enemy king.
        // --------------------------------------------------------------------
        b = board.pieces(c, BISHOP);
        // Bishop pair bonus when owning 2+ bishops (fast count check without color-parity test).
        if (more_than_one(b)) acc[c] += S(32, 48);
        while (b) {
            Square s = pop_lsb(b);
            acc[c] += PIECE_EVAL[BISHOP] + BISHOP_PST[relative_square(c, s)];

            Bitboard att = bishop_attacks(s, occ);
            our_all_att |= att;
            acc[c] += BISHOP_MOB[popcount(att & mobility_area)];

            // X-ray king-ring check: remove friendly queens from occupancy so a bishop
            // stacked behind our queen on a diagonal battery still counts as attacking.
            Bitboard x_att = bishop_attacks(s, occ ^ board.pieces(c, QUEEN));
            if (x_att & enemy_ring) {
                ++attacker_cnt[c];
                attack_units[c] += 2 * popcount(x_att & enemy_ring);
            }
            // Diagonal geometric alignment toward the enemy king (pin/skewer/battery potential):
            // rewards 0 blockers (+24), 1 blocker (+16), or 2 blockers (+8) strictly between them.
            if (LINE_BB[s][enemy_ksq] && (bishop_attacks(s, 0) & sq_bb(enemy_ksq))) {
                int blockers = popcount(BETWEEN_BB[s][enemy_ksq] & occ);
                if (blockers <= 2) geom_score[c] += (3 - blockers) * 8;
            }
        }

        // --------------------------------------------------------------------
        // Rooks: mobility, open/semi-open files, X-ray batteries, king-line
        //        alignment, 7th-rank domination, and connected rooks.
        // --------------------------------------------------------------------
        b = board.pieces(c, ROOK);
        Bitboard our_rooks = b;
        while (b) {
            Square s = pop_lsb(b);
            int f = file_of(s);
            acc[c] += PIECE_EVAL[ROOK] + ROOK_PST[relative_square(c, s)];

            Bitboard att = rook_attacks(s, occ);
            our_all_att |= att;
            acc[c] += ROOK_MOB[popcount(att & mobility_area)];

            // Open / semi-open file evaluation (no friendly pawn on file `f`).
            if (!(our_pawns & FILE_BB[f])) {
                if (!(enemy_pawns & FILE_BB[f])) {
                    // Fully open file: stronger bonus and larger king-file pressure.
                    acc[c] += S(24, 14);
                    if (std::abs(f - file_of(enemy_ksq)) <= 1) {
                        attack_units[c] += 4;
                        geom_score[c] += 12;
                    }
                } else {
                    // Semi-open file (only enemy pawn remains as a target/barrier).
                    acc[c] += S(12, 8);
                    if (std::abs(f - file_of(enemy_ksq)) <= 1) {
                        attack_units[c] += 2;
                        geom_score[c] += 7;
                    }
                }
            }

            // X-ray king-ring check: looks through friendly queens AND other friendly rooks
            // so doubled rooks or a rook-queen battery both register as king attackers (+3/sq).
            Bitboard x_att = rook_attacks(s, occ ^ board.pieces(c, QUEEN, ROOK));
            if (x_att & enemy_ring) {
                ++attacker_cnt[c];
                attack_units[c] += 3 * popcount(x_att & enemy_ring);
            }
            // Orthogonal alignment toward the enemy king (0->+21, 1->+14, 2->+7).
            if (LINE_BB[s][enemy_ksq] && (rook_attacks(s, 0) & sq_bb(enemy_ksq))) {
                int blockers = popcount(BETWEEN_BB[s][enemy_ksq] & occ);
                if (blockers <= 2) geom_score[c] += (3 - blockers) * 7;
            }
        }
        // Rooks on the 7th rank (White: rank 7; Black: rank 2): awarded per rook when
        // either the enemy king is trapped on the back rank or enemy pawns sit on that rank.
        Bitboard rank7 = (c == WHITE) ? RANK_7 : RANK_2;
        Bitboard r7 = our_rooks & rank7;
        if (r7 && ((rank_of(enemy_ksq) == (c == WHITE ? 7 : 0)) || (enemy_pawns & rank7))) {
            acc[c] += S(22, 32) * popcount(r7);
        }
        // Connected rooks: bonus if the lowest-indexed rook sees another friendly rook
        // along an unblocked rank or file (defending each other / preparing to double).
        if (more_than_one(our_rooks)) {
            Square r1 = lsb(our_rooks);
            if (rook_attacks(r1, occ) & (our_rooks ^ sq_bb(r1))) acc[c] += S(14, 10);
        }

        // --------------------------------------------------------------------
        // Queens: mobility and highest-weight direct king-ring pressure (+5/sq).
        // --------------------------------------------------------------------
        b = board.pieces(c, QUEEN);
        while (b) {
            Square s = pop_lsb(b);
            acc[c] += PIECE_EVAL[QUEEN] + QUEEN_PST[relative_square(c, s)];

            Bitboard att = queen_attacks(s, occ);
            our_all_att |= att;
            acc[c] += QUEEN_MOB[std::min(27, popcount(att & mobility_area))];

            if (att & enemy_ring) {
                ++attacker_cnt[c];
                attack_units[c] += 5 * popcount(att & enemy_ring);
            }
        }

        // --------------------------------------------------------------------
        // Tactical Threats & Loose Enemy Targets (Board Geometry)
        // --------------------------------------------------------------------
        Bitboard enemy_non_pawns = board.pieces(them, KNIGHT, BISHOP, ROOK, QUEEN);
        // Pawn attacking an enemy minor/major piece forces tempo-gaining retreat or trade.
        Bitboard pawn_threats = our_pawn_att & enemy_non_pawns;
        if (pawn_threats) acc[c] += S(28, 20) * popcount(pawn_threats);

        // Loose attacked targets: enemy pieces NOT defended by enemy pawns AND currently
        // hit by any of our attacks (common overload, fork, and pin setups).
        Bitboard loose_attacked = enemy_non_pawns & ~enemy_pawn_att & our_all_att;
        if (loose_attacked) geom_score[c] += 10 * popcount(loose_attacked);

        // Pinned enemy pieces: `blockers_for(them)` holds pieces of *either* color standing
        // between `them`'s king and an enemy slider; intersecting with `board.pieces(them)`
        // isolates their own pinned pieces (including pinned pawns).
        Bitboard enemy_pinned = board.blockers_for(them) & board.pieces(them);
        if (enemy_pinned) geom_score[c] += 18 * popcount(enemy_pinned);

        // Safe-check potential: squares from which a knight/bishop/rook attack on the enemy
        // king is reachable in our collective attack map (`our_all_att`), while not occupied
        // by our own pieces, not controlled by enemy pawns, and not adjacent to the enemy king.
        // Note: queen checks naturally align with bishop/rook rays and trigger those checks too.
        Bitboard enemy_safe_check_mask = ~(board.pieces(c) | enemy_pawn_att | KING_ATTACKS[enemy_ksq]);
        if (KNIGHT_ATTACKS[enemy_ksq] & our_all_att & enemy_safe_check_mask) geom_score[c] += 10;
        {
            Bitboard b_chks = bishop_attacks(enemy_ksq, occ) & enemy_safe_check_mask;
            Bitboard r_chks = rook_attacks(enemy_ksq, occ) & enemy_safe_check_mask;
            if (b_chks & our_all_att) geom_score[c] += 8;
            if (r_chks & our_all_att) geom_score[c] += 10;
        }

        // --------------------------------------------------------------------
        // King PST & Pawn Shield
        // --------------------------------------------------------------------
        acc[c] += KING_PST[relative_square(c, our_ksq)];
        // Clamp center file to [1..6] so the 3-file shield window [kf-1, kf, kf+1]
        // always stays inside board files [a..h] even when the king is on a or h.
        int kf = std::clamp(file_of(our_ksq), 1, 6);
        int kr = relative_rank_sq(c, our_ksq);
        if (kr <= 1) {
            // King is on its home 1st or 2nd rank: inspect the 3 pawn-shield files.
            int shield = 0;
            for (int df = -1; df <= 1; ++df) {
                int f = kf + df;
                Bitboard fp = our_pawns & FILE_BB[f];
                if (!fp) {
                    // Missing shield pawn leaves a direct corridor onto the king.
                    shield -= 22;
                    attack_units[them] += 4;
                } else {
                    // Select the shield pawn closest to our home rank:
                    // lowest bit index for White, highest bit index (MSB) for Black.
                    Square p_sq = (c == WHITE) ? lsb(fp) : Square(63 - std::countl_zero(fp));
                    int pr = relative_rank_sq(c, p_sq);
                    if (pr == 1) shield += 14;      // Intact on home 2nd rank
                    else if (pr == 2) shield += 6;  // Stepped forward one square (slight weakness)
                    else shield -= 12;              // Pushed too far (compromised shelter)
                }
                // No enemy pawn blocking this file means enemy sliders have easier open-file access.
                if (!(enemy_pawns & FILE_BB[f])) {
                    attack_units[them] += 2;
                }
            }
            // Pawn shield matters strictly in the middlegame (EG king safety flips to activity).
            acc[c] += S(shield, 0);
        } else {
            // King wandered beyond its 2nd rank: flat exposure penalty given to opponent's attack units.
            attack_units[them] += 6;
        }
    }

    // ------------------------------------------------------------------------
    // Quadratic King-Danger Aggregation
    // ------------------------------------------------------------------------
    // Note indexing flip: `danger_to[defender]` stores danger *inflicted by* `attacker`.
    int danger_to[2] = {0, 0};
    for (int ci = 0; ci < 2; ++ci) {
        Color attacker = Color(ci);
        Color defender = ~attacker;
        int units = attack_units[attacker];
        int cnt = attacker_cnt[attacker];
        // Non-linear escalation triggers when at least 2 distinct pieces attack the ring,
        // OR at least 1 piece attacks while the attacker still possesses a queen on the board.
        if (cnt >= 2 || (cnt >= 1 && board.pieces(attacker, QUEEN))) {
            // `cnt * 3` rewards coordinated multi-piece attacks; squaring captures the
            // super-linear leap from harmless probing to forced checkmate threats.
            int scaled = units + cnt * 3;
            int kd = (scaled * scaled) / 5;
            // Queenless attacks are far less likely to mate, so discount to 45%.
            if (!board.pieces(attacker, QUEEN)) kd = (kd * 45) / 100;
            // Cap at 650 cp so king danger never explodes past major material deficits.
            danger_to[defender] = std::min(kd, 650);
        } else {
            // Lone non-queen attacker (or none): keep score linear and tightly capped at 40 cp.
            danger_to[defender] = std::min(units * 2, 40);
        }
    }

    res.king_danger[WHITE] = danger_to[WHITE];
    res.king_danger[BLACK] = danger_to[BLACK];

    // ------------------------------------------------------------------------
    // Symmetric Combination, Scaling, Endgame Draw Discount, and Tapering
    // ------------------------------------------------------------------------
    // Subtracting White - Black preserves exact zero-sum symmetry across turns,
    // eliminating odd/even horizon oscillation from one-sided attack bonuses.
    int mg = mg_val(acc[WHITE]) - mg_val(acc[BLACK]);
    int eg = eg_val(acc[WHITE]) - eg_val(acc[BLACK]);

    // When `tal_mode` is false, revert both dynamic percentages to neutral 100%.
    int dyn_pct = params.tal_mode ? params.dynamic_attack_pct : 100;
    int geo_pct = params.tal_mode ? params.geometry_weight_pct : 100;

    // Remember sign: `danger_to[BLACK]` is good for WHITE, `danger_to[WHITE]` is good for BLACK.
    mg += ((danger_to[BLACK] - danger_to[WHITE]) * dyn_pct) / 100;
    mg += storm_score[WHITE] - storm_score[BLACK];
    mg += ((geom_score[WHITE] - geom_score[BLACK]) * geo_pct) / 100;
    // Board geometry matters less once pieces come off, so EG applies a fixed 40% weight.
    eg += ((geom_score[WHITE] - geom_score[BLACK]) * 40) / 100;

    // Symmetric attacker queen-retention incentive: when both queens are on the board,
    // whoever leads in king danger by >= 30 gets a premium (encouraging the attacker to
    // avoid queen trades and the defender to seek them).
    if (params.tal_mode && params.queen_attack_keep > 0 &&
        board.pieces(WHITE, QUEEN) && board.pieces(BLACK, QUEEN)) {
        int lead = danger_to[BLACK] - danger_to[WHITE];
        if (lead >= 30) mg += params.queen_attack_keep;
        else if (lead <= -30) mg -= params.queen_attack_keep;
    }

    // Opposite-colored bishop endgame draw scaling: when phase < 64 (~25% material left),
    // no rooks or queens remain, and each side has exactly one bishop on opposite color
    // complexes (0xAA55AA55AA55AA55ULL has bits set on all 32 dark squares where file+rank is even),
    // discount the endgame score to 55% because bishops cannot contest each other's color.
    if (res.phase < 64 && !board.pieces(WHITE, ROOK, QUEEN) && !board.pieces(BLACK, ROOK, QUEEN)) {
        Bitboard wb = board.pieces(WHITE, BISHOP), bb = board.pieces(BLACK, BISHOP);
        if (popcount(wb) == 1 && popcount(bb) == 1) {
            constexpr Bitboard DARK_SQ = 0xAA55AA55AA55AA55ULL;
            if (((wb & DARK_SQ) != 0) != ((bb & DARK_SQ) != 0)) {
                eg = (eg * 55) / 100;
            }
        }
    }

    // Linear tapered blend using pure integer arithmetic for determinism:
    //   phase = 256 -> 100% mg, 0% eg
    //   phase =   0 ->   0% mg, 100% eg
    int total = (mg * res.phase + eg * (256 - res.phase)) / 256;
    Color us = board.side_to_move();
    // Small constant tempo bonus (+12 cp for the side with the move).
    total += (us == WHITE) ? 12 : -12;

    // Convert from White-relative score to side-to-move (negamax) convention.
    res.score = (us == WHITE) ? total : -total;
    return res;
}

// Convenience entry point returning only the final side-to-move score.
Score evaluate(const Board& board, const TalParams& params) {
    return evaluate_full(board, params).score;
}

// Lightweight standalone king-danger computation mirroring the exact attack-unit,
// open-file, X-ray, shield, gating, queenless 45% discount, and capping logic from
// `evaluate_full`, without paying for PSTs, pawn structure, mobility, or geometry.
// Outputs kd[WHITE] = danger TO White's king, kd[BLACK] = danger TO Black's king.
void compute_king_danger(const Board& board, int kd[2]) {
    const Bitboard occ = board.occupied();
    const Square wksq = board.king_sq(WHITE);
    const Square bksq = board.king_sq(BLACK);

    for (int ci = 0; ci < 2; ++ci) {
        Color attacker = Color(ci);
        Color defender = ~attacker;
        Square def_ksq = (defender == WHITE) ? wksq : bksq;
        Bitboard ring = KING_RING_BB[defender][def_ksq];
        Bitboard our_pawns = board.pieces(attacker, PAWN);
        Bitboard def_pawns = board.pieces(defender, PAWN);

        int units = 0;
        int cnt = 0;

        // Knight direct ring attacks (+2 units per ring square).
        Bitboard b = board.pieces(attacker, KNIGHT);
        while (b) {
            Bitboard att = KNIGHT_ATTACKS[pop_lsb(b)] & ring;
            if (att) { ++cnt; units += 2 * popcount(att); }
        }
        // Bishop X-ray ring attacks through attacker's queen (+2 units per ring square).
        b = board.pieces(attacker, BISHOP);
        while (b) {
            Bitboard att = bishop_attacks(pop_lsb(b), occ ^ board.pieces(attacker, QUEEN)) & ring;
            if (att) { ++cnt; units += 2 * popcount(att); }
        }
        // Rook open/semi-open file bonus near defending king (+4 open / +2 semi-open)
        // plus X-ray ring attacks through attacker's queens and rooks (+3 units/square).
        b = board.pieces(attacker, ROOK);
        while (b) {
            Square s = pop_lsb(b);
            int f = file_of(s);
            if (!(our_pawns & FILE_BB[f]) && std::abs(f - file_of(def_ksq)) <= 1) {
                units += (!(def_pawns & FILE_BB[f])) ? 4 : 2;
            }
            Bitboard att = rook_attacks(s, occ ^ board.pieces(attacker, QUEEN, ROOK)) & ring;
            if (att) { ++cnt; units += 3 * popcount(att); }
        }
        // Queen direct ring attacks (+5 units per ring square).
        b = board.pieces(attacker, QUEEN);
        while (b) {
            Bitboard att = queen_attacks(pop_lsb(b), occ) & ring;
            if (att) { ++cnt; units += 5 * popcount(att); }
        }

        // Defender pawn-shield integrity penalty on the 3 clamped files around def_ksq:
        // +4 per missing defender pawn, +2 per missing attacker pawn (open/semi-open file),
        // or flat +6 if the defender's king left its home 2 ranks.
        int kf = std::clamp(file_of(def_ksq), 1, 6);
        int kr = relative_rank_sq(defender, def_ksq);
        if (kr <= 1) {
            for (int df = -1; df <= 1; ++df) {
                int f = kf + df;
                if (!(def_pawns & FILE_BB[f])) units += 4;
                if (!(our_pawns & FILE_BB[f])) units += 2;
            }
        } else {
            units += 6;
        }

        // Apply the same attacker-count/queen gate, quadratic scaling, queenless 45%
        // discount, and 650/40 caps used in `evaluate_full`.
        if (cnt >= 2 || (cnt >= 1 && board.pieces(attacker, QUEEN))) {
            int scaled = units + cnt * 3;
            int danger = (scaled * scaled) / 5;
            if (!board.pieces(attacker, QUEEN)) danger = (danger * 45) / 100;
            kd[defender] = std::min(danger, 650);
        } else {
            kd[defender] = std::min(units * 2, 40);
        }
    }
}

} // namespace openmor
