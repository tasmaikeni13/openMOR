"""
OpenMOR Tal-Style Telemetry Analyzer (EAS-inspired PGN evaluator).

Parses completed games from a PGN file and quantifies aggressive, attacking chess:
  - Sustained multi-ply sacrifices (distinguished from 1-ply trade recaptures)
  - Sound sacrifices (games won or drawn) vs total sacrifice attempts (including losses)
  - Early sacrifices (starting at ply <= 40, i.e., move 20 or earlier)
  - Sacrifice magnitude tiers (minor: 2-3 pawns, major: 4-7 pawns, queen: >= 8 pawns)
  - King-zone pressure (checks given and non-pawn moves entering the enemy king ring)
  - Conversion quality (short wins in <= 38 moves vs bad draws)
  - Composite Tal Aggression Index combining the signals above
"""

# Enable PEP 563 postponed evaluation of type annotations.
from __future__ import annotations

import argparse
import io
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

# python-chess provides board state, legal-move replay, check detection, and PGN parsing.
import chess
import chess.pgn

# Coarse integer material values expressed in pawn units (NOT centipawns: 1 instead of 100).
# Bishops and knights are valued equally at 3; kings contribute 0 because they cannot be traded.
PIECE_VAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def material_cp(board: chess.Board, color: chess.Color) -> int:
    """Sum remaining non-king material for `color` in integer pawn units.

    Note: despite the `_cp` suffix in the function name, values use `PIECE_VAL`
    (P=1, N=3, B=3, R=5, Q=9), so the returned total is in pawn units, not centipawns.
    """
    total = 0
    for pt, val in PIECE_VAL.items():
        if pt == chess.KING:
            continue
        # `board.pieces(pt, color)` returns a SquareSet of all pieces of that type/side.
        total += len(board.pieces(pt, color)) * val
    return total


def king_ring_squares(ksq: chess.Square) -> set[int]:
    """Return all valid board squares within Chebyshev distance <= 1 of `ksq`.

    This forms the 3x3 box centered on the king (including `ksq` itself when `df=0, dr=0`),
    clipped to files 0..7 and ranks 0..7: 4 squares on a corner, 6 on an edge, 9 inside.
    """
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
    """Aggregated W/D/L and Tal-style telemetry for one engine across a PGN file.

    Unless noted otherwise, percentage fields use total completed `games` as their
    denominator; `sac_wins_pct` uses `wins` as its denominator.
    """

    engine: str
    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    score_pct: float = 0.0                # 100 * (wins + 0.5 * draws) / games
    win_pct: float = 0.0                  # 100 * wins / games
    draw_pct: float = 0.0                 # 100 * draws / games
    sac_games_pct: float = 0.0            # % of games with a sustained sac that was NOT lost (W or D)
    sac_wins_pct: float = 0.0             # % of WINS featuring a sustained sacrifice (denom = wins)
    sac_attempts_pct: float = 0.0         # % of games with any sustained material drop (incl. losses)
    early_sac_pct: float = 0.0            # % of games with a sound sac starting at ply <= 40 (<= move 20)
    queen_sac_games: int = 0              # Count of sound-sac games with max drop >= 8 pawn units
    major_sac_games: int = 0              # Count of sound-sac games (non-queen) with drop >= 4 pawn units
    minor_sac_games: int = 0              # Count of sound-sac games (non-queen) with drop in 2..3 pawn units
    short_wins_pct: float = 0.0           # % of games won in <= 38 full moves
    avg_win_moves: float = 0.0            # Mean full-move count across won games (0.0 if no wins)
    bad_draws_pct: float = 0.0            # % of games drawn despite settled edge >= 2 or <= 25 full moves
    avg_checks_per_game: float = 0.0      # Mean checks delivered by target engine per game
    avg_kring_entries_per_game: float = 0.0  # Mean non-pawn moves into enemy 3x3 king ring per game
    tal_aggression_index: float = 0.0     # Composite weighted style score (see formula in analyze_pgn)


def analyze_pgn(pgn_path: Path, target_substring: str) -> StyleStats:
    """Parse `pgn_path` and compute `StyleStats` for games played by `target_substring`.

    Matching is case-insensitive against the PGN `White` header first, then `Black`.
    Unfinished or unknown-result games are skipped. See inline comments for the exact
    multi-ply sacrifice detector, settled material tracking, and Tal Aggression Index.
    """
    stats = StyleStats(engine=target_substring)
    win_lengths: list[int] = []
    # Raw game counters before converting to percentages/averages at the end.
    sac_attempt_cnt = 0
    sac_sound_cnt = 0
    sac_win_cnt = 0
    early_sac_cnt = 0
    short_wins = 0
    bad_draws = 0
    total_checks = 0
    total_kring_entries = 0

    # `errors="replace"` prevents stray non-UTF-8 bytes in player/event tags from aborting parsing.
    with pgn_path.open("r", encoding="utf-8", errors="replace") as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            # Determine which side belongs to the target engine (White checked first if both match).
            white = game.headers.get("White", "")
            black = game.headers.get("Black", "")
            if target_substring.lower() in white.lower():
                our_color = chess.WHITE
            elif target_substring.lower() in black.lower():
                our_color = chess.BLACK
            else:
                continue

            # Ignore incomplete or adjudicated-unknown games (e.g., Result "*").
            result_str = game.headers.get("Result", "*")
            if result_str not in ("1-0", "0-1", "1/2-1/2"):
                continue

            # Tally W/D/L from our engine's color perspective.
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

            # Replay the mainline from the game's starting board (supports FEN StartPos books too).
            board = game.board()
            moves = list(game.mainline_moves())
            # Ceiling division converts half-moves (plies) to 1-based full moves (e.g., 75 plies -> 38 moves).
            full_moves = (len(moves) + 1) // 2
            if won:
                win_lengths.append(full_moves)
                if full_moves <= 38:
                    short_wins += 1

            # Material-balance trajectory from our POV (ours - opponent's), in integer pawn units.
            # Index 0 holds the starting position; index i holds the balance after ply i - 1.
            mat_diffs: list[int] = [material_cp(board, our_color) - material_cp(board, ~our_color)]
            our_checks = 0
            our_kring = 0
            max_mat_adv = mat_diffs[0]

            # Per-game sacrifice tracking state across the upcoming detection pass.
            q_sac = False
            max_sac_depth = 0
            earliest_sac_ply = None

            # Replay every ply to collect material balances, checks, and enemy king-ring entries.
            for ply_idx, move in enumerate(moves):
                mover = board.turn
                enemy_ksq = board.king(~mover)
                kring = king_ring_squares(enemy_ksq) if enemy_ksq is not None else set()
                moved_piece = board.piece_at(move.from_square)

                # Must evaluate `gives_check(move)` BEFORE pushing, since it inspects the pre-move board.
                gives_check = board.gives_check(move)
                board.push(move)

                diff = material_cp(board, our_color) - material_cp(board, ~our_color)
                mat_diffs.append(diff)

                # Count attacking signals only on our own moves; ignore pawn moves for king-ring
                # entries so normal pawn storms don't inflate piece-infiltration counts.
                if mover == our_color:
                    if gives_check:
                        our_checks += 1
                    if move.to_square in kring and moved_piece and moved_piece.piece_type != chess.PAWN:
                        our_kring += 1

            # Track peak "settled" material advantage using min(mat_diffs[i], mat_diffs[i + 1]).
            # During a normal trade (e.g., we capture a queen at i, opponent recaptures at i + 1),
            # mat_diffs[i] spikes briefly to +9 before returning to 0; taking the consecutive min
            # ignores that transient spike so only durable edges count toward `bad_draws`.
            for i in range(len(mat_diffs) - 1):
                settled = min(mat_diffs[i], mat_diffs[i + 1])
                if settled > max_mat_adv:
                    max_mat_adv = settled

            # Detect multi-ply sustained sacrifices rather than 1-ply trade captures.
            # Upper bound `len(mat_diffs) - 3` guarantees plies i+1, i+2, i+3 exist to check persistence.
            for i in range(1, len(mat_diffs) - 3):
                # Only evaluate indices immediately AFTER our own move.
                # Assumes White moved first: odd i follows White's move, even i follows Black's.
                turn_who_moved = chess.WHITE if (i % 2 == 1) else chess.BLACK
                if turn_who_moved != our_color:
                    continue

                prev_diff = mat_diffs[i - 1]
                cur_diff = mat_diffs[i]
                # Case 1 (direct sacrifice): on our own move we dropped >= 2 pawn units (e.g.,
                # giving up a piece/exchange directly) AND stayed down >= 2 relative to prev_diff
                # for all 3 following plies (i+1, i+2, i+3), ruling out quick tactical recaptures.
                drop = prev_diff - cur_diff
                if drop >= 2 and all((prev_diff - mat_diffs[j]) >= 2 for j in range(i + 1, min(len(mat_diffs), i + 4))):
                    # Hopeless-endgame guard: ignore desperation drops in lost games where we were
                    # already down >= 3 pawn units (prev_diff < -2). Always keep drops in W/D games.
                    if prev_diff >= -2 or won or drew:
                        if drop > max_sac_depth:
                            max_sac_depth = drop
                        # A drop >= 8 catches queen sacrifices (9) or queen-for-pawn (8).
                        if drop >= 8:
                            q_sac = True
                        if earliest_sac_ply is None:
                            earliest_sac_ply = i
                # Case 2 (offered / hanging sacrifice): our move left material en prise, the opponent
                # accepted the offer on ply i+1 (dropping our balance by >= 2), AND we remained down
                # >= 2 relative to prev_diff for 3 full plies afterward (i+2, i+3, i+4).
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

            # Classify sacrifice outcomes and mutually exclusive magnitude tiers (at most 1 bucket per game).
            if max_sac_depth >= 2:
                sac_attempt_cnt += 1
                # "Sound" sacrifices are games where we held at least a draw (win or draw).
                if won or drew:
                    sac_sound_cnt += 1
                    if won:
                        sac_win_cnt += 1
                    # Ply <= 40 corresponds to move 20 or earlier (20 full moves = 40 plies).
                    if earliest_sac_ply is not None and earliest_sac_ply <= 40:
                        early_sac_cnt += 1
                    if q_sac:
                        stats.queen_sac_games += 1
                    elif max_sac_depth >= 4:
                        stats.major_sac_games += 1
                    else:
                        stats.minor_sac_games += 1

            # Flag "bad draws": either failing to convert a >= 2 pawn settled advantage, or
            # agreeing to / repeating into a premature draw in 25 full moves or fewer.
            if drew and (max_mat_adv >= 2 or full_moves <= 25):
                bad_draws += 1

            total_checks += our_checks
            total_kring_entries += our_kring

    # Convert accumulated counts into percentages and per-game means (guarded against 0 games/wins).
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
        # `sac_wins_pct` measures what share of our WINS involved a sacrifice (denom = wins).
        stats.sac_wins_pct = round(100.0 * sac_win_cnt / stats.wins, 2)
        stats.avg_win_moves = round(sum(win_lengths) / len(win_lengths), 1)

    # Composite Tal Aggression Index:
    #   +1.6 * sac_games_pct              (strongest reward for sound sacrifices)
    #   +1.4 * early_sac_pct              (bonus when the sacrifice launches early, <= move 20)
    #   +0.8 * short_wins_pct             (rewards decisive, forcing conversions in <= 38 moves)
    #   +2.2 * avg_kring_entries_per_game (rewards sustained piece pressure near enemy king)
    #   +1.5 * avg_checks_per_game        (rewards forcing king-hunt sequences)
    #   -1.5 * bad_draws_pct              (penalizes wasted advantages and quick passive draws)
    # Note: `sac_attempts_pct` is intentionally excluded so blunders in lost games cannot inflate it.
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
    """CLI entry point: analyze a PGN file and print either JSON or a human-readable report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("pgn", type=Path)
    parser.add_argument("--engine", default="OpenMOR")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    stats = analyze_pgn(args.pgn, args.engine)
    if args.json:
        # Serialize all dataclass fields verbatim for downstream scripts or dashboards.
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


# Standard script entry point: propagate `main()`'s integer exit status to the OS.
if __name__ == "__main__":
    sys.exit(main())
