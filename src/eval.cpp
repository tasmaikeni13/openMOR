#include "eval.hpp"
#include <algorithm>
#include <cstdlib>

namespace openmor {

namespace {

constexpr Eval PIECE_EVAL[PIECE_TYPE_NB] = {
    S(95, 110),   // PAWN
    S(325, 315),  // KNIGHT
    S(345, 340),  // BISHOP
    S(510, 545),  // ROOK
    S(990, 1020), // QUEEN
    S(0, 0)       // KING
};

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
    int attack_units[2] = {0, 0};
    int attacker_cnt[2] = {0, 0};
    int storm_score[2] = {0, 0};
    int geom_score[2] = {0, 0}; // Board-geometry setup & tactical targets

    const Bitboard occ = board.occupied();
    const Square wksq = board.king_sq(WHITE);
    const Square bksq = board.king_sq(BLACK);

    // Precompute pawn-defended masks & full attack bitboards for tactical target geometry
    Bitboard pawn_att[2] = {
        pawn_attacks_bb(WHITE, board.pieces(WHITE, PAWN)),
        pawn_attacks_bb(BLACK, board.pieces(BLACK, PAWN))
    };

    for (int ci = 0; ci < 2; ++ci) {
        Color c = Color(ci);
        Color them = ~c;
        Square our_ksq = (c == WHITE) ? wksq : bksq;
        Square enemy_ksq = (c == WHITE) ? bksq : wksq;

        Bitboard our_pawns = board.pieces(c, PAWN);
        Bitboard enemy_pawns = board.pieces(them, PAWN);
        Bitboard enemy_pawn_att = pawn_att[them];
        Bitboard our_pawn_att = pawn_att[c];
        Bitboard mobility_area = ~(board.pieces(c) | enemy_pawn_att);
        Bitboard enemy_ring = KING_RING_BB[them][enemy_ksq];
        Bitboard our_all_att = our_pawn_att;

        // Pawns + storm + pawn levers near enemy king
        Bitboard b = our_pawns;
        while (b) {
            Square s = pop_lsb(b);
            int f = file_of(s);
            int rr = relative_rank_sq(c, s);
            acc[c] += PIECE_EVAL[PAWN] + PAWN_PST[relative_square(c, s)];

            if (our_pawns & FORWARD_FILE_MASK[c][s]) acc[c] -= S(12, 20);
            if (!(our_pawns & ADJACENT_FILES_BB[f])) acc[c] -= S(14, 18);
            if (our_pawn_att & sq_bb(s)) acc[c] += S(8, 10);

            if (!(enemy_pawns & PASSED_PAWN_MASK[c][s])) {
                Eval pb = PASSED_BONUS[rr];
                int eg_kdist = chebyshev(s, enemy_ksq) * 5 - chebyshev(s, our_ksq) * 2;
                acc[c] += pb + S(0, eg_kdist * rr);
                if ((our_pawn_att & sq_bb(s)) || (our_pawns & ADJACENT_FILES_BB[f] & RANK_BB[rank_of(s)])) {
                    acc[c] += S(10, 16);
                }
            }

            if (std::abs(f - file_of(enemy_ksq)) <= 1 && rr >= 3) {
                int sbonus = (rr - 2) * (rr - 2) * 5;
                storm_score[c] += sbonus;
                // Pawn lever ready to tear open enemy king files
                if (PAWN_ATTACKS[c][s] & enemy_pawns) {
                    geom_score[c] += 12;
                }
            }
        }

        // Knights: mobility, outposts, king-ring attacks, AND 2-hop knight staging to enemy king ring!
        b = board.pieces(c, KNIGHT);
        while (b) {
            Square s = pop_lsb(b);
            int rr = relative_rank_sq(c, s);
            acc[c] += PIECE_EVAL[KNIGHT] + KNIGHT_PST[relative_square(c, s)];

            Bitboard att = KNIGHT_ATTACKS[s];
            our_all_att |= att;
            int mob = popcount(att & mobility_area);
            acc[c] += KNIGHT_MOB[mob];

            if (rr >= 3 && rr <= 5 && (our_pawn_att & sq_bb(s))) {
                Bitboard enemy_ahead = PASSED_PAWN_MASK[c][s] & ADJACENT_FILES_BB[file_of(s)] & enemy_pawns;
                if (!enemy_ahead) acc[c] += S(24, 16);
            }

            if (att & enemy_ring) {
                ++attacker_cnt[c];
                attack_units[c] += 2 * popcount(att & enemy_ring);
            } else {
                // 2-hop knight staging: knight can jump into safe square attacking enemy king ring
                Bitboard safe_hops = att & mobility_area;
                int two_hop = 0;
                while (safe_hops) {
                    Square h = pop_lsb(safe_hops);
                    if (KNIGHT_ATTACKS[h] & enemy_ring) ++two_hop;
                }
                if (two_hop > 0) geom_score[c] += std::min(14, two_hop * 5);
            }
        }

        // Bishops: mobility, X-ray batteries aligned with enemy king
        b = board.pieces(c, BISHOP);
        if (more_than_one(b)) acc[c] += S(32, 48);
        while (b) {
            Square s = pop_lsb(b);
            acc[c] += PIECE_EVAL[BISHOP] + BISHOP_PST[relative_square(c, s)];

            Bitboard att = bishop_attacks(s, occ);
            our_all_att |= att;
            acc[c] += BISHOP_MOB[popcount(att & mobility_area)];

            Bitboard x_att = bishop_attacks(s, occ ^ board.pieces(c, QUEEN));
            if (x_att & enemy_ring) {
                ++attacker_cnt[c];
                attack_units[c] += 2 * popcount(x_att & enemy_ring);
            }
            // Diagonal geometric alignment toward enemy king / enemy queen (pin/skewer/battery potential)
            if (LINE_BB[s][enemy_ksq] && (bishop_attacks(s, 0) & sq_bb(enemy_ksq))) {
                int blockers = popcount(BETWEEN_BB[s][enemy_ksq] & occ);
                if (blockers <= 2) geom_score[c] += (3 - blockers) * 8;
            }
        }

        // Rooks: mobility, open files, 7th rank, connected, vertical/horizontal king-file batteries
        b = board.pieces(c, ROOK);
        Bitboard our_rooks = b;
        while (b) {
            Square s = pop_lsb(b);
            int f = file_of(s);
            acc[c] += PIECE_EVAL[ROOK] + ROOK_PST[relative_square(c, s)];

            Bitboard att = rook_attacks(s, occ);
            our_all_att |= att;
            acc[c] += ROOK_MOB[popcount(att & mobility_area)];

            if (!(our_pawns & FILE_BB[f])) {
                if (!(enemy_pawns & FILE_BB[f])) {
                    acc[c] += S(24, 14);
                    if (std::abs(f - file_of(enemy_ksq)) <= 1) {
                        attack_units[c] += 4;
                        geom_score[c] += 12;
                    }
                } else {
                    acc[c] += S(12, 8);
                    if (std::abs(f - file_of(enemy_ksq)) <= 1) {
                        attack_units[c] += 2;
                        geom_score[c] += 7;
                    }
                }
            }

            Bitboard x_att = rook_attacks(s, occ ^ board.pieces(c, QUEEN, ROOK));
            if (x_att & enemy_ring) {
                ++attacker_cnt[c];
                attack_units[c] += 3 * popcount(x_att & enemy_ring);
            }
            if (LINE_BB[s][enemy_ksq] && (rook_attacks(s, 0) & sq_bb(enemy_ksq))) {
                int blockers = popcount(BETWEEN_BB[s][enemy_ksq] & occ);
                if (blockers <= 2) geom_score[c] += (3 - blockers) * 7;
            }
        }
        Bitboard rank7 = (c == WHITE) ? RANK_7 : RANK_2;
        Bitboard r7 = our_rooks & rank7;
        if (r7 && ((rank_of(enemy_ksq) == (c == WHITE ? 7 : 0)) || (enemy_pawns & rank7))) {
            acc[c] += S(22, 32) * popcount(r7);
        }
        if (more_than_one(our_rooks)) {
            Square r1 = lsb(our_rooks);
            if (rook_attacks(r1, occ) & (our_rooks ^ sq_bb(r1))) acc[c] += S(14, 10);
        }

        // Queens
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

        // Tactical Threats & Loose Enemy Targets (Board Geometry!)
        Bitboard enemy_non_pawns = board.pieces(them, KNIGHT, BISHOP, ROOK, QUEEN);
        Bitboard pawn_threats = our_pawn_att & enemy_non_pawns;
        if (pawn_threats) acc[c] += S(28, 20) * popcount(pawn_threats);

        // Enemy pieces NOT defended by enemy pawns AND currently attacked by us (overload / fork / pin targets)
        Bitboard loose_attacked = enemy_non_pawns & ~enemy_pawn_att & our_all_att;
        if (loose_attacked) geom_score[c] += 10 * popcount(loose_attacked);

        // Enemy pieces pinned to their king (`blockers_for(them)`)
        Bitboard enemy_pinned = board.blockers_for(them) & board.pieces(them);
        if (enemy_pinned) geom_score[c] += 18 * popcount(enemy_pinned);

        // Safe checks bonus (if our pieces can deliver a check on a square not controlled by enemy pawns/king)
        Bitboard enemy_safe_check_mask = ~(board.pieces(c) | enemy_pawn_att | KING_ATTACKS[enemy_ksq]);
        if (KNIGHT_ATTACKS[enemy_ksq] & our_all_att & enemy_safe_check_mask) geom_score[c] += 10;
        {
            Bitboard b_chks = bishop_attacks(enemy_ksq, occ) & enemy_safe_check_mask;
            Bitboard r_chks = rook_attacks(enemy_ksq, occ) & enemy_safe_check_mask;
            if (b_chks & our_all_att) geom_score[c] += 8;
            if (r_chks & our_all_att) geom_score[c] += 10;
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
                    attack_units[them] += 4;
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
            attack_units[them] += 6;
        }
    }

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

    int mg = mg_val(acc[WHITE]) - mg_val(acc[BLACK]);
    int eg = eg_val(acc[WHITE]) - eg_val(acc[BLACK]);

    int dyn_pct = params.tal_mode ? params.dynamic_attack_pct : 100;
    int geo_pct = params.tal_mode ? params.geometry_weight_pct : 100;

    mg += ((danger_to[BLACK] - danger_to[WHITE]) * dyn_pct) / 100;
    mg += storm_score[WHITE] - storm_score[BLACK];
    mg += ((geom_score[WHITE] - geom_score[BLACK]) * geo_pct) / 100;
    eg += ((geom_score[WHITE] - geom_score[BLACK]) * 40) / 100;

    // Symmetric attacker queen-retention incentive: when both queens are on the board,
    // whoever leads in king danger keeps an initiative premium (attacker avoids Q-trades, defender seeks them)
    if (params.tal_mode && params.queen_attack_keep > 0 &&
        board.pieces(WHITE, QUEEN) && board.pieces(BLACK, QUEEN)) {
        int lead = danger_to[BLACK] - danger_to[WHITE];
        if (lead >= 30) mg += params.queen_attack_keep;
        else if (lead <= -30) mg -= params.queen_attack_keep;
    }

    // Opposite-colored bishop endgame draw scaling
    if (res.phase < 64 && !board.pieces(WHITE, ROOK, QUEEN) && !board.pieces(BLACK, ROOK, QUEEN)) {
        Bitboard wb = board.pieces(WHITE, BISHOP), bb = board.pieces(BLACK, BISHOP);
        if (popcount(wb) == 1 && popcount(bb) == 1) {
            constexpr Bitboard DARK_SQ = 0xAA55AA55AA55AA55ULL;
            if (((wb & DARK_SQ) != 0) != ((bb & DARK_SQ) != 0)) {
                eg = (eg * 55) / 100;
            }
        }
    }

    int total = (mg * res.phase + eg * (256 - res.phase)) / 256;
    Color us = board.side_to_move();
    total += (us == WHITE) ? 12 : -12;

    res.score = (us == WHITE) ? total : -total;
    return res;
}

Score evaluate(const Board& board, const TalParams& params) {
    return evaluate_full(board, params).score;
}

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

        Bitboard b = board.pieces(attacker, KNIGHT);
        while (b) {
            Bitboard att = KNIGHT_ATTACKS[pop_lsb(b)] & ring;
            if (att) { ++cnt; units += 2 * popcount(att); }
        }
        b = board.pieces(attacker, BISHOP);
        while (b) {
            Bitboard att = bishop_attacks(pop_lsb(b), occ ^ board.pieces(attacker, QUEEN)) & ring;
            if (att) { ++cnt; units += 2 * popcount(att); }
        }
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
        b = board.pieces(attacker, QUEEN);
        while (b) {
            Bitboard att = queen_attacks(pop_lsb(b), occ) & ring;
            if (att) { ++cnt; units += 5 * popcount(att); }
        }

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
