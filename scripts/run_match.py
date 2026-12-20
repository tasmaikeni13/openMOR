"""
Automated OpenMOR vs Stockfish Elo-ladder & A/B SPRT test runner via fastchess.
Collects both Elo performance and Tal-style aggression telemetry.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from style_metrics import analyze_pgn

ROOT = Path(__file__).resolve().parent.parent
FASTCHESS = ROOT / "tools" / "fastchess" / "fastchess-windows-x86-64" / "fastchess.exe"
STOCKFISH = ROOT / "tools" / "stockfish" / "stockfish" / "stockfish-windows-x86-64-universal.exe"
OPENMOR = ROOT / "build" / "openmor.exe"
DEFAULT_BOOK = ROOT / "data" / "openings" / "noob_3moves.epd"
MATCH_DIR = ROOT / "data" / "matches"


def elo_diff(score: float) -> float:
    s = min(max(score, 0.001), 0.999)
    return -400.0 * math.log10(1.0 / s - 1.0)


def run_fastchess(
    e1_name: str,
    e1_cmd: Path,
    e1_opts: dict[str, str],
    e2_name: str,
    e2_cmd: Path,
    e2_opts: dict[str, str],
    games: int,
    tc: str,
    concurrency: int,
    book: Path,
    pgn_dest: Path,
) -> None:
    MATCH_DIR.mkdir(parents=True, exist_ok=True)
    # Stage PGN in TEMP to avoid Windows Controlled Folder Access issues from child binaries
    tmp_dir = Path(tempfile.gettempdir())
    stage_pgn = tmp_dir / f"openmor_{pgn_dest.name}"
    if stage_pgn.exists():
        stage_pgn.unlink()

    cmd = [
        str(FASTCHESS),
        "-engine",
        f"cmd={e1_cmd}",
        f"name={e1_name}",
        "option.Hash=64",
        "option.Threads=1",
    ]
    for k, v in e1_opts.items():
        cmd.append(f"option.{k}={v}")

    cmd += [
        "-engine",
        f"cmd={e2_cmd}",
        f"name={e2_name}",
        "option.Hash=64",
        "option.Threads=1",
    ]
    for k, v in e2_opts.items():
        cmd.append(f"option.{k}={v}")

    cmd += [
        "-each",
        f"tc={tc}",
        "proto=uci",
        "-rounds",
        str(games // 2),
        "-games",
        "2",
        "-repeat",
        "-concurrency",
        str(concurrency),
        "-openings",
        f"file={book}",
        "format=epd",
        "order=random",
        "-recover",
        "-pgnout",
        f"file={stage_pgn}",
    ]

    print("Running:", " ".join(cmd))
    proc = subprocess.run(cmd, text=True)
    if stage_pgn.exists():
        shutil.copy2(stage_pgn, pgn_dest)
        stage_pgn.unlink()
    if proc.returncode != 0:
        raise RuntimeError(f"fastchess failed with exit code {proc.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ladder", "ab"], default="ladder")
    parser.add_argument("--elos", default="1400,1800,2200")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--tc", default="5+0.05")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--book", type=Path, default=DEFAULT_BOOK)
    parser.add_argument("--tag", default="openmor")
    args = parser.parse_args()

    if args.mode == "ab":
        pgn = MATCH_DIR / f"ab_{args.tag}.pgn"
        run_fastchess(
            "OpenMOR_Tal",
            OPENMOR,
            {"TalMode": "true"},
            "OpenMOR_Neutral",
            OPENMOR,
            {"TalMode": "false"},
            args.games,
            args.tc,
            args.concurrency,
            args.book,
            pgn,
        )
        tal_stats = analyze_pgn(pgn, "OpenMOR_Tal")
        neu_stats = analyze_pgn(pgn, "OpenMOR_Neutral")
        diff = elo_diff(tal_stats.score_pct / 100.0)
        print(f"\n=== A/B Summary ({args.tag}) ===")
        print(f"OpenMOR_Tal vs Neutral: {tal_stats.wins}-{tal_stats.draws}-{tal_stats.losses} ({tal_stats.score_pct}% | {diff:+.1f} Elo)")
        print(f"  Tal Style    -> SacGames: {tal_stats.sac_games_pct}%, EarlySac: {tal_stats.early_sac_pct}%, ShortWins: {tal_stats.short_wins_pct}%, BadDraws: {tal_stats.bad_draws_pct}%, Index: {tal_stats.tal_aggression_index}")
        print(f"  Neutral Style-> SacGames: {neu_stats.sac_games_pct}%, EarlySac: {neu_stats.early_sac_pct}%, ShortWins: {neu_stats.short_wins_pct}%, BadDraws: {neu_stats.bad_draws_pct}%, Index: {neu_stats.tal_aggression_index}")
        return 0

    elos = [int(x.strip()) for x in args.elos.split(",") if x.strip()]
    for elo in elos:
        pgn = MATCH_DIR / f"{args.tag}_vs_sf{elo}.pgn"
        run_fastchess(
            "OpenMOR",
            OPENMOR,
            {"TalMode": "true"},
            f"SF_{elo}",
            STOCKFISH,
            {"UCI_LimitStrength": "true", "UCI_Elo": str(elo)},
            args.games,
            args.tc,
            args.concurrency,
            args.book,
            pgn,
        )
        st = analyze_pgn(pgn, "OpenMOR")
        est = elo + elo_diff(st.score_pct / 100.0)
        print(f"\n=== Ladder Rung SF {elo} ({args.tag}) ===")
        print(f"W/D/L: {st.wins}/{st.draws}/{st.losses} | Score: {st.score_pct}% | Est Elo: ~{est:.0f}")
        print(f"SacGames: {st.sac_games_pct}% | SacWins: {st.sac_wins_pct}% | EarlySacs: {st.early_sac_pct}% | ShortWins: {st.short_wins_pct}% | BadDraws: {st.bad_draws_pct}% | TalIndex: {st.tal_aggression_index}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
