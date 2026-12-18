#include "eval.hpp"
#include <algorithm>
#include <cstdlib>

namespace openmor {

namespace {

// Tapered Piece Values (mg, eg)
constexpr Eval PIECE_EVAL[PIECE_TYPE_NB] = {
    S(95, 110),   // PAWN
    S(325, 315),  // KNIGHT
    S(345, 340),  // BISHOP
    S(510, 545),  // ROOK
    S(990, 1020), // QUEEN
    S(0, 0)       // KING
};

// Piece-Square Tables (from White's perspective, a1=0..h8=63 -> rank 0..7)
// Stored rank 7 down to rank 0 for readability, indexed via relative_square(c, sq) ^ 56 when accessing?
// Let's store rank 0 (1st rank) to rank 7 (8th rank) directly!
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

constexpr Eval PASSED_BONUS[8] = {
    S(0, 0), S(5, 10), S(10, 18), S(18, 30), S(32, 52), S(56, 85), S(95, 140), S(0, 0)
};

constexpr Eval KNIGHT_MOB[9] = {
    S(-24,-24), S(-12,-12), S(-4,-4), S(2,2), S(8,8), S(14,12), S(18,16), S(22,18), S(25,20)
};

constexpr Eval BISHOP_MOB[14] = {
    S(-28,-28), S(-16,-16), S(-8,-8), S(-2,-2), S(4,4), S(9,9), S(14,14),
    S(18,18), S(22,22), S(25,25), S(28,28), S(30,30), S(32,32), S(34,34)
};

constexpr Eval ROOK_MOB[15] = {
    S(-20,-24), S(-12,-14), S(-6,-8), S(-2,-2), S(2,4), S(6,10), S(10,16), S(14,22),
    S(17,26), S(20,30), S(22,34), S(24,37), S(26,39), S(27,41), S(28,42)
};

constexpr Eval QUEEN_MOB[28] = {
    S(-20,-30), S(-14,-22), S(-8,-14), S(-4,-8), S(0,-2), S(3,4), S(6,10),
    S(9,16), S(12,22), S(14,26), S(16,30), S(18,34), S(20,38), S(22,42),
    S(23,45), S(24,47), S(25,49), S(26,51), S(27,52), S(28,53), S(29,54),
    S(30,55), S(30,56), S(31,57), S(31,58), S(32,58), S(32,59), S(32,60)
};

inline int chebyshev(Square s1, Square s2) {
    return std::max(std::abs(file_of(s1) - file_of(s2)), std::abs(rank_of(s1) - rank_of(s2)));
}

} // namespace

EvalSummary evaluate_full(const Board& board, const TalParams& params) {
    EvalSummary res;
    res.phase = board.phase_256();

    Eval acc[2] = {0, 0};
    int attack_units[2] = {0, 0}; // attack_units[c] = pressure BY color c against ~c's king
    int attacker_cnt[2] = {0, 0};
    int mob_score[2] = {0, 0};
    int storm_score[2] = {0, 0};

    const Bitboard occ = board.occupied();
    const Square wksq = board.king_sq(WHITE);
    const Square bksq = board.king_sq(BLACK);

    for (int ci = 0; ci < 2; ++ci) {
        Color c = Color(ci);
        Color them = ~c;
        Square our_ksq = (c == WHITE) ? wksq : bksq;
        Square enemy_ksq = (c == WHITE) ? bksq : wksq;

        Bitboard our_pawns = board.pieces(c, PAWN);
        Bitboard enemy_pawns = board.pieces(them, PAWN);
        Bitboard enemy_pawn_att = pawn_attacks_bb(them, enemy_pawns);
        Bitboard our_pawn_att = pawn_attacks_bb(c, our_pawns);
        Bitboard mobility_area = ~(board.pieces(c) | enemy_pawn_att);
        Bitboard enemy_ring = KING_RING_BB[them][enemy_ksq];

        // Pawns
        Bitboard b = our_pawns;
        while (b) {
            Square s = pop_lsb(b);
            int f = file_of(s);
            int rr = relative_rank_sq(c, s);
            acc[c] += PIECE_EVAL[PAWN] + PAWN_PST[relative_square(c, s)];

            // Doubled
            if (our_pawns & FORWARD_FILE_MASK[c][s]) {
                acc[c] -= S(12, 20);
            }
            // Isolated
            if (!(our_pawns & ADJACENT_FILES_BB[f])) {
                acc[c] -= S(14, 18);
            }
            // Passed pawn
            if (!(enemy_pawns & PASSED_PAWN_MASK[c][s])) {
                Eval pb = PASSED_BONUS[rr];
                int eg_kdist = chebyshev(s, enemy_ksq) * 5 - chebyshev(s, our_ksq) * 2;
                acc[c] += pb + S(0, eg_kdist * rr);
                if ((our_pawn_att & sq_bb(s)) || (our_pawns & ADJACENT_FILES_BB[f] & RANK_BB[rank_of(s)])) {
                    acc[c] += S(10, 16);
                }
            }
            // Pawn storm toward enemy king (especially ranks 4..6 on king files)
            if (std::abs(f - file_of(enemy_ksq)) <= 1 && rr >= 3) {
                int sbonus = (rr - 2) * (rr - 2) * 5;
                storm_score[c] += sbonus;
            }
        }

        // Knights
        b = board.pieces(c, KNIGHT);
        while (b) {
            Square s = pop_lsb(b);
            int rr = relative_rank_sq(c, s);
            acc[c] += PIECE_EVAL[KNIGHT] + KNIGHT_PST[relative_square(c, s)];

            Bitboard att = KNIGHT_ATTACKS[s];
            int mob = popcount(att & mobility_area);
            mob_score[c] += mg_val(KNIGHT_MOB[mob]); // handled via tapered below too
            acc[c] += KNIGHT_MOB[mob];

            // Outpost
            if (rr >= 3 && rr <= 5 && (our_pawn_att & sq_bb(s))) {
                Bitboard enemy_ahead = PASSED_PAWN_MASK[c][s] & ADJACENT_FILES_BB[file_of(s)] & enemy_pawns;
                if (!enemy_ahead) acc[c] += S(24, 16);
            }

            if (att & enemy_ring) {
                ++attacker_cnt[c];
                attack_units[c] += 2 * popcount(att & enemy_ring);
            }
        }

        // Bishops
        b = board.pieces(c, BISHOP);
        if (more_than_one(b)) acc[c] += S(32, 48); // Bishop pair
        while (b) {
            Square s = pop_lsb(b);
            acc[c] += PIECE_EVAL[BISHOP] + BISHOP_PST[relative_square(c, s)];

            Bitboard att = bishop_attacks(s, occ);
            int mob = popcount(att & mobility_area);
            mob_score[c] += mg_val(BISHOP_MOB[mob]);
            acc[c] += BISHOP_MOB[mob];

            // X-ray through queen toward enemy king ring
            Bitboard x_att = bishop_attacks(s, occ ^ board.pieces(c, QUEEN));
            if (x_att & enemy_ring) {
                ++attacker_cnt[c];
                attack_units[c] += 2 * popcount(x_att & enemy_ring);
            }
        }

        // Rooks
        b = board.pieces(c, ROOK);
        while (b) {
            Square s = pop_lsb(b);
            int f = file_of(s);
            acc[c] += PIECE_EVAL[ROOK] + ROOK_PST[relative_square(c, s)];

            Bitboard att = rook_attacks(s, occ);
            int mob = popcount(att & mobility_area);
            mob_score[c] += mg_val(ROOK_MOB[mob]);
            acc[c] += ROOK_MOB[mob];

            if (!(our_pawns & FILE_BB[f])) {
                if (!(enemy_pawns & FILE_BB[f])) {
                    acc[c] += S(24, 14); // Open file
                    if (std::abs(f - file_of(enemy_ksq)) <= 1) attack_units[c] += 4;
                } else {
                    acc[c] += S(12, 8);  // Semi-open file
                    if (std::abs(f - file_of(enemy_ksq)) <= 1) attack_units[c] += 2;
                }
            }

            Bitboard x_att = rook_attacks(s, occ ^ board.pieces(c, QUEEN, ROOK));
            if (x_att & enemy_ring) {
                ++attacker_cnt[c];
                attack_units[c] += 3 * popcount(x_att & enemy_ring);
            }
        }

        // Queens
        b = board.pieces(c, QUEEN);
        while (b) {
            Square s = pop_lsb(b);
            acc[c] += PIECE_EVAL[QUEEN] + QUEEN_PST[relative_square(c, s)];

            Bitboard att = queen_attacks(s, occ);
            int mob = std::min(27, popcount(att & mobility_area));
            mob_score[c] += mg_val(QUEEN_MOB[mob]);
            acc[c] += QUEEN_MOB[mob];

            if (att & enemy_ring) {
                ++attacker_cnt[c];
                attack_units[c] += 5 * popcount(att & enemy_ring);
            }
        }

        // King PST + Pawn shield
        acc[c] += KING_PST[relative_square(c, our_ksq)];
        int kf = std::clamp(file_of(our_ksq), 1, 6);
        int kr = relative_rank_sq(c, our_ksq);
        if (kr <= 1) {
            int shield = 0;
            for (int df = -1; df <= 1; ++df) {
                int f = kf + df;
                Bitboard fp = our_pawns & FILE_BB[f];
                if (!fp) {
                    shield -= 22;
                    attack_units[them] += 4; // Missing shield pawn exposes king
                } else {
                    Square p_sq = (c == WHITE) ? lsb(fp) : Square(63 - std::countl_zero(fp));
                    int pr = relative_rank_sq(c, p_sq);
                    if (pr == 1) shield += 14;
                    else if (pr == 2) shield += 6;
                    else shield -= 12;
                }
                if (!(enemy_pawns & FILE_BB[f])) {
                    attack_units[them] += 2;
                }
            }
            acc[c] += S(shield, 0);
        } else {
            // Exposed uncastled / advanced king in middlegame
            attack_units[them] += 6;
        }
    }

    // Compute quadratic King Danger (attack_units[c] is pressure BY c against ~c's king)
    int danger_to[2] = {0, 0};
    for (int ci = 0; ci < 2; ++ci) {
        Color attacker = Color(ci);
        Color defender = ~attacker;
        int units = attack_units[attacker];
        int cnt = attacker_cnt[attacker];
        if (cnt >= 2 || (cnt >= 1 && board.pieces(attacker, QUEEN))) {
            int scaled = units + cnt * 3;
            int kd = (scaled * scaled) / 5;
            if (!board.pieces(attacker, QUEEN)) kd = (kd * 45) / 100;
            danger_to[defender] = std::min(kd, 650);
        } else {
            danger_to[defender] = std::min(units * 2, 40);
        }
    }

    res.king_danger[WHITE] = danger_to[WHITE];
    res.king_danger[BLACK] = danger_to[BLACK];

    // Combine base tapered eval
    int mg = mg_val(acc[WHITE]) - mg_val(acc[BLACK]);
    int eg = eg_val(acc[WHITE]) - eg_val(acc[BLACK]);

    Color us = board.side_to_move();
    Color them = ~us;

    if (params.tal_mode) {
        // Asymmetric attack weighting: our attack on enemy king counts MORE than symmetric safety,
        // plus storm bonus & queen-tension bonus when attacking!
        int our_attack_mg = (danger_to[them] * params.attack_weight_pct) / 100;
        int their_attack_mg = danger_to[us];

        int storm_diff = ((storm_score[us] - storm_score[them]) * params.storm_weight_pct) / 100;
        int mob_bonus = ((mob_score[us] - mob_score[them]) * (params.mobility_weight_pct - 100)) / 100;
        int sign_us = (us == WHITE) ? 1 : -1;

        mg += sign_us * (our_attack_mg - their_attack_mg + storm_diff + mob_bonus);

        // Initiative / Queen preservation when there's king pressure
        if (board.pieces(us, QUEEN) && danger_to[them] >= 40) {
            mg += sign_us * params.queen_keep_bonus;
        }
    } else {
        mg += danger_to[BLACK] - danger_to[WHITE];
        mg += storm_score[WHITE] - storm_score[BLACK];
    }

    int total = (mg * res.phase + eg * (256 - res.phase)) / 256;

    // Tempo bonus
    int tempo = (us == WHITE) ? 14 : -14;
    total += tempo;

    Score stm_score = (us == WHITE) ? total : -total;

    // Contempt / complexity tension bonus in Tal mode during middlegame
    if (params.tal_mode && res.phase > 40) {
        int tension = (params.contempt_cp * res.phase) / 256;
        stm_score += tension / 2;
    }

    res.score = stm_score;
    return res;
}

Score evaluate(const Board& board, const TalParams& params) {
    return evaluate_full(board, params).score;
}

} // namespace openmor
