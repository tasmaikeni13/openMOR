"""
OpenMOR Tal-Style Telemetry Analyzer (EAS-inspired PGN evaluator).
Measures genuine multi-ply sacrifices, early sacrifices, king-zone pressure,
short wins, bad draws, and W/D/L performance from fastchess PGN outputs.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import chess
import chess.pgn

PIECE_VAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def material_cp(board: chess.Board, color: chess.Color) -> int:
    total = 0
    for pt, val in PIECE_VAL.items():
        if pt == chess.KING:
            continue
        total += len(board.pieces(pt, color)) * val
    return total


def king_ring_squares(ksq: chess.Square) -> set[int]:
    kf = chess.square_file(ksq)
    kr = chess.square_rank(ksq)
    ring = set()
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            f, r = kf + df, kr + dr
            if 0 <= f < 8 and 0 <= r < 8:
                ring.add(chess.square(f, r))
    return ring


@dataclass
class StyleStats:
    engine: str
    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    score_pct: float = 0.0
    win_pct: float = 0.0
    draw_pct: float = 0.0
    sac_games_pct: float = 0.0      # Sacrifices in games NOT lost (wins or draws)
    sac_wins_pct: float = 0.0       # % of wins featuring a genuine sacrifice
    sac_attempts_pct: float = 0.0   # All multi-ply material drops (including losses)
    early_sac_pct: float = 0.0
    queen_sac_games: int = 0
    major_sac_games: int = 0   # >= 4 pawns
    minor_sac_games: int = 0   # 2..3 pawns
    short_wins_pct: float = 0.0
    avg_win_moves: float = 0.0
    bad_draws_pct: float = 0.0
    avg_checks_per_game: float = 0.0
    avg_kring_entries_per_game: float = 0.0
    tal_aggression_index: float = 0.0


def analyze_pgn(pgn_path: Path, target_substring: str) -> StyleStats:
    stats = StyleStats(engine=target_substring)
    win_lengths: list[int] = []
    sac_attempt_cnt = 0
    sac_sound_cnt = 0
    sac_win_cnt = 0
    early_sac_cnt = 0
    short_wins = 0
    bad_draws = 0
    total_checks = 0
    total_kring_entries = 0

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
            if won:
                win_lengths.append(full_moves)
                if full_moves <= 38:
                    short_wins += 1

            # Track material trajectory to identify real multi-ply sacrifices (not trivial recaptures)
            mat_diffs: list[int] = [material_cp(board, our_color) - material_cp(board, ~our_color)]
            our_checks = 0
            our_kring = 0
            max_mat_adv = mat_diffs[0]

            # Record material diff after each ply
            q_sac = False
            max_sac_depth = 0
            earliest_sac_ply = None

            # Track when our queen was traded/dropped
            for ply_idx, move in enumerate(moves):
                mover = board.turn
                enemy_ksq = board.king(~mover)
                kring = king_ring_squares(enemy_ksq) if enemy_ksq is not None else set()
                moved_piece = board.piece_at(move.from_square)

                gives_check = board.gives_check(move)
                board.push(move)

                diff = material_cp(board, our_color) - material_cp(board, ~our_color)
                mat_diffs.append(diff)

                if mover == our_color:
                    if gives_check:
                        our_checks += 1
                    if move.to_square in kring and moved_piece and moved_piece.piece_type != chess.PAWN:
                        our_kring += 1

            # Track settled material advantage (minimum across consecutive plies so mid-capture sequences don't count)
            for i in range(len(mat_diffs) - 1):
                settled = min(mat_diffs[i], mat_diffs[i + 1])
                if settled > max_mat_adv:
                    max_mat_adv = settled

            # Analyze multi-ply sustained sacrifices:
            # At ply i (after our move), our material drops by >= 2 relative to before our move (or prev stable)
            # AND remains down >= 2 for at least 3 subsequent plies (excluding forced losing endgames where we lost!)
            for i in range(1, len(mat_diffs) - 3):
                # Only check plies right after OUR move
                # If start turn was WHITE, ply_idx 0 (White's 1st move) produces mat_diffs[1]
                turn_who_moved = chess.WHITE if (i % 2 == 1) else chess.BLACK
                if turn_who_moved != our_color:
                    continue

                prev_diff = mat_diffs[i - 1]
                cur_diff = mat_diffs[i]
                # Check if opponent immediately had a recapture or we dropped material voluntarily on our move
                # Or we gave up >= 2 units and kept it down for >= 3 plies (at i+1, i+2, i+3)
                drop = prev_diff - cur_diff
                if drop >= 2 and all((prev_diff - mat_diffs[j]) >= 2 for j in range(i + 1, min(len(mat_diffs), i + 4))):
                    # Exclude hopeless endgames where we were already <= -4 and lost
                    if prev_diff >= -2 or won or drew:
                        if drop > max_sac_depth:
                            max_sac_depth = drop
                        if drop >= 8:
                            q_sac = True
                        if earliest_sac_ply is None:
                            earliest_sac_ply = i
                # Also detect intentional sacrifice via offering piece (our move left piece hanging, opponent captures at i+1,
                # and stays down at i+2, i+3, i+4)
                elif i + 4 < len(mat_diffs):
                    opp_cap_diff = prev_diff - mat_diffs[i + 1]
                    if opp_cap_diff >= 2 and all((prev_diff - mat_diffs[j]) >= 2 for j in range(i + 2, i + 5)):
                        if prev_diff >= -2 or won or drew:
                            if opp_cap_diff > max_sac_depth:
                                max_sac_depth = opp_cap_diff
                            if opp_cap_diff >= 8:
                                q_sac = True
                            if earliest_sac_ply is None:
                                earliest_sac_ply = i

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
            total_kring_entries += our_kring

    if stats.games > 0:
        g = stats.games
        stats.score_pct = round(100.0 * (stats.wins + 0.5 * stats.draws) / g, 2)
        stats.win_pct = round(100.0 * stats.wins / g, 2)
        stats.draw_pct = round(100.0 * stats.draws / g, 2)
        stats.sac_games_pct = round(100.0 * sac_sound_cnt / g, 2)
        stats.sac_attempts_pct = round(100.0 * sac_attempt_cnt / g, 2)
        stats.early_sac_pct = round(100.0 * early_sac_cnt / g, 2)
        stats.short_wins_pct = round(100.0 * short_wins / g, 2)
        stats.bad_draws_pct = round(100.0 * bad_draws / g, 2)
        stats.avg_checks_per_game = round(total_checks / g, 2)
        stats.avg_kring_entries_per_game = round(total_kring_entries / g, 2)
    if stats.wins > 0:
        stats.sac_wins_pct = round(100.0 * sac_win_cnt / stats.wins, 2)
        stats.avg_win_moves = round(sum(win_lengths) / len(win_lengths), 1)

    # Composite OpenMOR Aggression Index (rewards sound/winning sacrifices, not blunders!)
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
        print(f"W/D/L: {stats.wins}/{stats.draws}/{stats.losses} | Score: {stats.score_pct}% | Draw%: {stats.draw_pct}%")
        print(f"Sound Sac Games: {stats.sac_games_pct}% (Attempts: {stats.sac_attempts_pct}%) | Sac Wins: {stats.sac_wins_pct}% | Early Sacs (<=20m): {stats.early_sac_pct}%")
        print(f"Sac Tiers (2-3p / 4-7p / Q): {stats.minor_sac_games} / {stats.major_sac_games} / {stats.queen_sac_games}")
        print(f"Short Wins (<=38m): {stats.short_wins_pct}% | Avg Win Moves: {stats.avg_win_moves} | Bad Draws: {stats.bad_draws_pct}%")
        print(f"Checks/Game: {stats.avg_checks_per_game} | King-Ring Entries/Game: {stats.avg_kring_entries_per_game}")
        print(f"Tal Aggression Index: {stats.tal_aggression_index}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
