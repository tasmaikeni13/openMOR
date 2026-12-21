"""
OpenMOR Attack-Style Telemetry Analyzer.

Parses completed games from a PGN file and quantifies aggressive, attacking,
sacrificial, and pressurizing chess across multiple orthogonal axes:
  - Sustained multi-ply sacrifices (distinguished from 1-ply recaptures)
  - Sound sacrifices (games won or drawn) vs total sacrifice attempts
  - Pawn-gambit / 1-pawn sustained initiative sacrifices
  - Early sacrifices (starting at ply <= 40, i.e., move 20 or earlier)
  - Sacrifice magnitude tiers (minor: 2-3p, major: 4-7p, queen: >= 8p)
  - King-zone pressure: checks given, non-pawn entries into the enemy 3x3 king
    ring, and average number of enemy king-ring squares attacked per move
  - Tempo & tactical sharpness: capture/check forcing ratio and opposite-castling rate
  - Space & activity pressure: middlegame legal-mobility advantage
  - Conversion quality: decisive rate, short wins (<= 38 moves), and bad draws
  - Composite Tal Aggression Index combining the primary attacking signals
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import chess
import chess.pgn

# Integer material values expressed in pawn units (P=1, N=3, B=3, R=5, Q=9, K=0).
PIECE_VAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def material_units(board: chess.Board, color: chess.Color) -> int:
    """Sum remaining non-king material for `color` in integer pawn units."""
    total = 0
    for pt, val in PIECE_VAL.items():
        if pt == chess.KING:
            continue
        total += len(board.pieces(pt, color)) * val
    return total


def king_ring_squares(ksq: chess.Square) -> set[int]:
    """Return all board squares within Chebyshev distance <= 1 of `ksq` (3x3 king box)."""
    kf = chess.square_file(ksq)
    kr = chess.square_rank(ksq)
    ring = set()
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            f, r = kf + df, kr + dr
            if 0 <= f < 8 and 0 <= r < 8:
                ring.add(chess.square(f, r))
    return ring


def king_ring_attack_count(board: chess.Board, attacker: chess.Color) -> int:
    """Count enemy king-ring squares currently attacked by pieces of `attacker`."""
    eks = board.king(not attacker)
    if eks is None:
        return 0
    ring = king_ring_squares(eks)
    return sum(1 for sq in ring if board.is_attacked_by(attacker, sq))


def castling_wing(ksq: chess.Square | None) -> int:
    """Classify king wing once out of the center files: -1 queenside, 0 center, +1 kingside."""
    if ksq is None:
        return 0
    f = chess.square_file(ksq)
    if f <= 2:
        return -1
    if f >= 6:
        return 1
    return 0


@dataclass
class StyleStats:
    """Aggregated match outcome and attacking-style telemetry for one engine."""

    engine: str
    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    score_pct: float = 0.0
    win_pct: float = 0.0
    draw_pct: float = 0.0
    decisive_pct: float = 0.0
    sac_games_pct: float = 0.0                # Sound >=2p sustained sacs (W or D)
    sac_wins_pct: float = 0.0                 # Share of WINS featuring a >=2p sustained sac
    sac_attempts_pct: float = 0.0             # Any >=2p sustained material drop (incl. losses)
    pawn_gambit_games_pct: float = 0.0        # Sound >=1p sustained gambit/sac games (W or D)
    early_sac_pct: float = 0.0                # Sound >=2p sac starting at ply <= 40 (<= move 20)
    queen_sac_games: int = 0
    major_sac_games: int = 0
    minor_sac_games: int = 0
    short_wins_pct: float = 0.0               # Wins in <= 38 full moves
    avg_win_moves: float = 0.0
    avg_game_moves: float = 0.0
    bad_draws_pct: float = 0.0                # Drawn with settled edge >=2p or in <=25 moves
    avg_checks_per_game: float = 0.0
    avg_captures_per_game: float = 0.0
    forcing_moves_pct: float = 0.0            # % of engine moves that gave check or captured
    opposite_castling_pct: float = 0.0        # % of games where kings castled to opposite wings
    avg_kring_entries_per_game: float = 0.0   # Non-pawn moves entering enemy 3x3 king ring
    avg_kring_pressure: float = 0.0           # Mean enemy king-ring squares attacked (middlegame)
    avg_mobility_delta: float = 0.0           # Mean legal-move count minus opponent's (sampled)
    tal_aggression_index: float = 0.0


def analyze_pgn(pgn_path: Path, target_substring: str) -> StyleStats:
    """Parse `pgn_path` and compute full `StyleStats` for `target_substring`."""
    stats = StyleStats(engine=target_substring)
    win_lengths: list[int] = []
    game_lengths: list[int] = []

    sac_attempt_cnt = 0
    sac_sound_cnt = 0
    sac_win_cnt = 0
    pawn_gambit_sound_cnt = 0
    early_sac_cnt = 0
    short_wins = 0
    bad_draws = 0
    opp_castle_cnt = 0

    total_checks = 0
    total_captures = 0
    total_forcing = 0
    total_our_moves = 0
    total_kring_entries = 0

    kring_pressure_sum = 0.0
    kring_pressure_samples = 0
    mob_delta_sum = 0.0
    mob_delta_samples = 0

    with pgn_path.open("r", encoding="utf-8", errors="replace") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            white = game.headers.get("White", "")
            black = game.headers.get("Black", "")
            if target_substring.lower() in white.lower():
                our_color = chess.WHITE
            elif target_substring.lower() in black.lower():
                our_color = chess.BLACK
            else:
                continue

            result_str = game.headers.get("Result", "*")
            if result_str not in ("1-0", "0-1", "1/2-1/2"):
                continue

            stats.games += 1
            won = (result_str == "1-0" and our_color == chess.WHITE) or (
                result_str == "0-1" and our_color == chess.BLACK
            )
            drew = result_str == "1/2-1/2"
            if won:
                stats.wins += 1
            elif drew:
                stats.draws += 1
            else:
                stats.losses += 1

            board = game.board()
            moves = list(game.mainline_moves())
            full_moves = (len(moves) + 1) // 2
            game_lengths.append(full_moves)
            if won:
                win_lengths.append(full_moves)
                if full_moves <= 38:
                    short_wins += 1

            mat_diffs: list[int] = [material_units(board, our_color) - material_units(board, not our_color)]
            our_checks = 0
            our_captures = 0
            our_forcing = 0
            our_moves = 0
            our_kring = 0
            saw_opp_castle = False
            max_mat_adv = mat_diffs[0]

            for ply_idx, move in enumerate(moves):
                mover = board.turn
                enemy_ksq = board.king(not mover)
                kring = king_ring_squares(enemy_ksq) if enemy_ksq is not None else set()
                moved_piece = board.piece_at(move.from_square)

                # Inspect pre-move flags before pushing.
                gives_check = board.gives_check(move)
                is_cap = board.is_capture(move)
                board.push(move)

                diff = material_units(board, our_color) - material_units(board, not our_color)
                mat_diffs.append(diff)

                if mover == our_color:
                    our_moves += 1
                    if gives_check:
                        our_checks += 1
                    if is_cap:
                        our_captures += 1
                    if gives_check or is_cap:
                        our_forcing += 1
                    if move.to_square in kring and moved_piece and moved_piece.piece_type != chess.PAWN:
                        our_kring += 1

                    # Sample king-ring attack pressure during active middlegames (>= 12 pieces).
                    if 16 <= ply_idx <= 80 and len(board.piece_map()) >= 12:
                        kring_pressure_sum += king_ring_attack_count(board, our_color)
                        kring_pressure_samples += 1

                        # Sample legal-move activity advantage every 6 plies to keep runtime fast.
                        if ply_idx % 6 == 0 and not board.is_check():
                            opp_mob = board.legal_moves.count()
                            # Flip turn safely via a copy only when opponent king is not in check.
                            copy = board.copy(stack=False)
                            copy.turn = our_color
                            if not copy.was_into_check():
                                our_mob = copy.legal_moves.count()
                                mob_delta_sum += (our_mob - opp_mob)
                                mob_delta_samples += 1

                # Detect opposite-side castling once both kings leave the center in the middlegame.
                if not saw_opp_castle and 10 <= ply_idx <= 50:
                    w_wing = castling_wing(board.king(chess.WHITE))
                    b_wing = castling_wing(board.king(chess.BLACK))
                    if w_wing != 0 and b_wing != 0 and w_wing != b_wing:
                        saw_opp_castle = True

            if saw_opp_castle:
                opp_castle_cnt += 1

            # Settled material peak ignores 1-ply trade spikes.
            for i in range(len(mat_diffs) - 1):
                settled = min(mat_diffs[i], mat_diffs[i + 1])
                if settled > max_mat_adv:
                    max_mat_adv = settled

            # Detect sustained sacrifices (>= 2p for major/minor/queen tiers, >= 1p for gambits).
            q_sac = False
            max_sac_depth = 0
            earliest_sac_ply = None
            has_pawn_gambit = False

            for i in range(1, len(mat_diffs) - 3):
                turn_who_moved = chess.WHITE if (i % 2 == 1) else chess.BLACK
                if turn_who_moved != our_color:
                    continue

                prev_diff = mat_diffs[i - 1]
                cur_diff = mat_diffs[i]
                drop = prev_diff - cur_diff

                # Direct sustained drop (>= 2p or >= 1p gambit).
                if drop >= 1 and all((prev_diff - mat_diffs[j]) >= 1 for j in range(i + 1, min(len(mat_diffs), i + 4))):
                    if prev_diff >= -1 or won or drew:
                        has_pawn_gambit = True
                if drop >= 2 and all((prev_diff - mat_diffs[j]) >= 2 for j in range(i + 1, min(len(mat_diffs), i + 4))):
                    if prev_diff >= -2 or won or drew:
                        if drop > max_sac_depth:
                            max_sac_depth = drop
                        if drop >= 8:
                            q_sac = True
                        if earliest_sac_ply is None:
                            earliest_sac_ply = i
                # Offered / hanging sacrifice accepted on the following ply.
                elif i + 4 < len(mat_diffs):
                    opp_cap_diff = prev_diff - mat_diffs[i + 1]
                    if opp_cap_diff >= 1 and all((prev_diff - mat_diffs[j]) >= 1 for j in range(i + 2, i + 5)):
                        if prev_diff >= -1 or won or drew:
                            has_pawn_gambit = True
                    if opp_cap_diff >= 2 and all((prev_diff - mat_diffs[j]) >= 2 for j in range(i + 2, i + 5)):
                        if prev_diff >= -2 or won or drew:
                            if opp_cap_diff > max_sac_depth:
                                max_sac_depth = opp_cap_diff
                            if opp_cap_diff >= 8:
                                q_sac = True
                            if earliest_sac_ply is None:
                                earliest_sac_ply = i

            if has_pawn_gambit and (won or drew):
                pawn_gambit_sound_cnt += 1

            if max_sac_depth >= 2:
                sac_attempt_cnt += 1
                if won or drew:
                    sac_sound_cnt += 1
                    if won:
                        sac_win_cnt += 1
                    if earliest_sac_ply is not None and earliest_sac_ply <= 40:
                        early_sac_cnt += 1
                    if q_sac:
                        stats.queen_sac_games += 1
                    elif max_sac_depth >= 4:
                        stats.major_sac_games += 1
                    else:
                        stats.minor_sac_games += 1

            if drew and (max_mat_adv >= 2 or full_moves <= 25):
                bad_draws += 1

            total_checks += our_checks
            total_captures += our_captures
            total_forcing += our_forcing
            total_our_moves += our_moves
            total_kring_entries += our_kring

    if stats.games > 0:
        g = stats.games
        stats.score_pct = round(100.0 * (stats.wins + 0.5 * stats.draws) / g, 2)
        stats.win_pct = round(100.0 * stats.wins / g, 2)
        stats.draw_pct = round(100.0 * stats.draws / g, 2)
        stats.decisive_pct = round(100.0 * (stats.wins + stats.losses) / g, 2)
        stats.sac_games_pct = round(100.0 * sac_sound_cnt / g, 2)
        stats.sac_attempts_pct = round(100.0 * sac_attempt_cnt / g, 2)
        stats.pawn_gambit_games_pct = round(100.0 * pawn_gambit_sound_cnt / g, 2)
        stats.early_sac_pct = round(100.0 * early_sac_cnt / g, 2)
        stats.short_wins_pct = round(100.0 * short_wins / g, 2)
        stats.bad_draws_pct = round(100.0 * bad_draws / g, 2)
        stats.opposite_castling_pct = round(100.0 * opp_castle_cnt / g, 2)
        stats.avg_game_moves = round(sum(game_lengths) / g, 1)
        stats.avg_checks_per_game = round(total_checks / g, 2)
        stats.avg_captures_per_game = round(total_captures / g, 2)
        stats.avg_kring_entries_per_game = round(total_kring_entries / g, 2)
    if total_our_moves > 0:
        stats.forcing_moves_pct = round(100.0 * total_forcing / total_our_moves, 2)
    if kring_pressure_samples > 0:
        stats.avg_kring_pressure = round(kring_pressure_sum / kring_pressure_samples, 2)
    if mob_delta_samples > 0:
        stats.avg_mobility_delta = round(mob_delta_sum / mob_delta_samples, 2)
    if stats.wins > 0:
        stats.sac_wins_pct = round(100.0 * sac_win_cnt / stats.wins, 2)
        stats.avg_win_moves = round(sum(win_lengths) / len(win_lengths), 1)

    # Composite Tal Aggression Index weighting sound sacs, early initiative, forcing play,
    # king-zone infiltration, and penalizing passive/wasted draws.
    stats.tal_aggression_index = round(
        stats.sac_games_pct * 1.6
        + stats.early_sac_pct * 1.4
        + stats.short_wins_pct * 0.8
        + stats.avg_kring_entries_per_game * 2.2
        + stats.avg_checks_per_game * 1.5
        - stats.bad_draws_pct * 1.5,
        2,
    )
    return stats


def main() -> int:
    """CLI entry point: print JSON or human-readable attacking-style report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("pgn", type=Path)
    parser.add_argument("--engine", default="OpenMOR")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    stats = analyze_pgn(args.pgn, args.engine)
    if args.json:
        print(json.dumps(asdict(stats), indent=2))
    else:
        print(f"=== Style Telemetry: {stats.engine} ({stats.games} games) ===")
        print(
            f"W/D/L: {stats.wins}/{stats.draws}/{stats.losses} | Score: {stats.score_pct}% "
            f"| Decisive: {stats.decisive_pct}% | Draw%: {stats.draw_pct}%"
        )
        print(
            f"Sound Sac Games (>=2p): {stats.sac_games_pct}% (Attempts: {stats.sac_attempts_pct}%) "
            f"| Sac Wins: {stats.sac_wins_pct}% | Early Sacs (<=20m): {stats.early_sac_pct}% "
            f"| Gambit+Sac (>=1p): {stats.pawn_gambit_games_pct}%"
        )
        print(f"Sac Tiers (2-3p / 4-7p / Q): {stats.minor_sac_games} / {stats.major_sac_games} / {stats.queen_sac_games}")
        print(
            f"Short Wins (<=38m): {stats.short_wins_pct}% | Avg Win Moves: {stats.avg_win_moves} "
            f"| Avg Game Moves: {stats.avg_game_moves} | Bad Draws: {stats.bad_draws_pct}%"
        )
        print(
            f"Checks/Game: {stats.avg_checks_per_game} | Captures/Game: {stats.avg_captures_per_game} "
            f"| Forcing%: {stats.forcing_moves_pct}% | Opp. Castling%: {stats.opposite_castling_pct}%"
        )
        print(
            f"King-Ring Entries/Game: {stats.avg_kring_entries_per_game} "
            f"| King-Ring Pressure: {stats.avg_kring_pressure} sq | Mobility Delta: {stats.avg_mobility_delta:+.2f}"
        )
        print(f"Tal Aggression Index: {stats.tal_aggression_index}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
