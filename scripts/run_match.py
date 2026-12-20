"""
Automated OpenMOR vs Stockfish Elo-ladder & A/B test runner via fastchess.

Runs two fixed-game match workflows:
  1. `ladder`: Plays OpenMOR (`TalMode=true`) against strength-limited Stockfish
     across one or more anchor Elo rungs and estimates OpenMOR's Elo from its
     match score using the logistic Elo formula.
  2. `ab`: Plays OpenMOR with `TalMode=true` against the same binary with
     `TalMode=false` over paired, color-swapped openings to measure both relative
     Elo delta and style differences.

Every completed match PGN is passed to `style_metrics.analyze_pgn` to report
Tal-style aggression telemetry alongside W/D/L results.
"""

# Enable PEP 563 postponed evaluation of type annotations for cleaner Python typing.
from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Local telemetry analyzer that extracts sacrifice, king-attack, and W/D/L stats from PGNs.
from style_metrics import analyze_pgn

# Resolve project root as the parent of `scripts/`, then derive default tool and data paths.
ROOT = Path(__file__).resolve().parent.parent
FASTCHESS = ROOT / "tools" / "fastchess" / "fastchess-windows-x86-64" / "fastchess.exe"
STOCKFISH = ROOT / "tools" / "stockfish" / "stockfish" / "stockfish-windows-x86-64-universal.exe"
OPENMOR = ROOT / "build" / "openmor.exe"
# Balanced 3-move EPD opening book used to diversify game starts across rounds.
DEFAULT_BOOK = ROOT / "data" / "openings" / "noob_3moves.epd"
# Destination directory where finished match PGNs are copied after fastchess exits.
MATCH_DIR = ROOT / "data" / "matches"


def elo_diff(score: float) -> float:
    """Convert a match score in [0, 1] into an estimated Elo difference.

    Inverts the standard logistic Elo expected-score curve:
        s = 1 / (1 + 10 ** (-dElo / 400))
    Solving for dElo yields:
        dElo = -400 * log10(1 / s - 1)

    Reference points:
        score = 0.50   ->    0.0 Elo (even match)
        score = 0.75   -> +190.8 Elo
        score = 0.9091 -> +400.0 Elo

    Scores are clamped to [0.001, 0.999] to prevent ZeroDivisionError at 0.0 and
    math domain errors at 1.0, bounding the returned delta to roughly [-1200, +1200] Elo.
    """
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
    """Invoke `fastchess` for a paired-color UCI match and copy out the PGN.

    Parameters:
        e1_name, e2_name: Display names written into PGN White/Black headers.
        e1_cmd, e2_cmd: Paths to the two UCI engine executables.
        e1_opts, e2_opts: Engine-specific UCI options (passed as `option.<k>=<v>`).
        games: Total target games; converted to `games // 2` color-swapped pairs.
        tc: Time control string in fastchess format (e.g., `5+0.05` = 5s + 0.05s/move).
        concurrency: Number of games to run in parallel.
        book: EPD opening book file sampled in random order.
        pgn_dest: Final destination path for the saved match PGN.

    Raises:
        RuntimeError: If `fastchess` exits with a non-zero return code (after copying
            any partial staged PGN to `pgn_dest` for inspection).
    """
    MATCH_DIR.mkdir(parents=True, exist_ok=True)
    # Stage PGN output inside the OS temp directory first. On Windows, Controlled
    # Folder Access can block third-party child binaries such as fastchess.exe from
    # writing directly into protected locations (e.g., Desktop), whereas %TEMP% is
    # typically writable. Python then copies the finished file to `pgn_dest`.
    tmp_dir = Path(tempfile.gettempdir())
    stage_pgn = tmp_dir / f"openmor_{pgn_dest.name}"
    # Remove any stale staged file so fastchess starts with a fresh PGN rather than appending.
    if stage_pgn.exists():
        stage_pgn.unlink()

    # Configure engine 1 with fixed 64 MB hash and 1 thread so parallel games stay fair
    # and deterministic in CPU/memory footprint across concurrency slots.
    cmd = [
        str(FASTCHESS),
        "-engine",
        f"cmd={e1_cmd}",
        f"name={e1_name}",
        "option.Hash=64",
        "option.Threads=1",
    ]
    # Forward any caller-specified UCI options for engine 1 (e.g., TalMode=true).
    for k, v in e1_opts.items():
        cmd.append(f"option.{k}={v}")

    # Configure engine 2 identically before applying its custom UCI options.
    cmd += [
        "-engine",
        f"cmd={e2_cmd}",
        f"name={e2_name}",
        "option.Hash=64",
        "option.Threads=1",
    ]
    for k, v in e2_opts.items():
        cmd.append(f"option.{k}={v}")

    # Shared match configuration:
    #   -each tc=... proto=uci : apply time control and UCI protocol to both engines.
    #   -rounds N -games 2 -repeat : play 2 games per round from the exact same opening
    #       with swapped colors (eliminates first-move/opening color bias). Floor
    #       division `games // 2` guarantees full pairs (odd inputs drop 1 game).
    #   -concurrency K : execute K games simultaneously on available CPU cores.
    #   -openings ... format=epd order=random : sample openings randomly from EPD book.
    #   -recover : continue the match if an engine occasionally stalls or crashes.
    #   -pgnout file=... : write completed games to the temp-staged PGN path.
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
    # Run synchronously so fastchess progress streams directly to the terminal.
    proc = subprocess.run(cmd, text=True)
    # Copy out the staged PGN before checking the exit code so partial matches can still
    # be inspected if fastchess terminates early. `copy2` preserves timestamps/metadata.
    if stage_pgn.exists():
        shutil.copy2(stage_pgn, pgn_dest)
        stage_pgn.unlink()
    if proc.returncode != 0:
        raise RuntimeError(f"fastchess failed with exit code {proc.returncode}")


def main() -> int:
    """Parse CLI arguments and run either an A/B comparison or a Stockfish Elo ladder."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ladder", "ab"], default="ladder")
    # Comma-separated Stockfish UCI_Elo anchor ratings used in `ladder` mode.
    parser.add_argument("--elos", default="1400,1800,2200")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--tc", default="5+0.05")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--book", type=Path, default=DEFAULT_BOOK)
    # Label prefix/suffix embedded in output PGN filenames and summary headers.
    parser.add_argument("--tag", default="openmor")
    args = parser.parse_args()

    # A/B mode: isolate the effect of `TalMode` by pitting the exact same OpenMOR
    # executable against itself with `TalMode=true` vs `TalMode=false`.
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
        # Analyze the same PGN from each participant's perspective using engine name filters.
        tal_stats = analyze_pgn(pgn, "OpenMOR_Tal")
        neu_stats = analyze_pgn(pgn, "OpenMOR_Neutral")
        # Positive Elo delta favors OpenMOR_Tal over OpenMOR_Neutral.
        diff = elo_diff(tal_stats.score_pct / 100.0)
        print(f"\n=== A/B Summary ({args.tag}) ===")
        print(f"OpenMOR_Tal vs Neutral: {tal_stats.wins}-{tal_stats.draws}-{tal_stats.losses} ({tal_stats.score_pct}% | {diff:+.1f} Elo)")
        print(f"  Tal Style    -> SacGames: {tal_stats.sac_games_pct}%, EarlySac: {tal_stats.early_sac_pct}%, ShortWins: {tal_stats.short_wins_pct}%, BadDraws: {tal_stats.bad_draws_pct}%, Index: {tal_stats.tal_aggression_index}")
        print(f"  Neutral Style-> SacGames: {neu_stats.sac_games_pct}%, EarlySac: {neu_stats.early_sac_pct}%, ShortWins: {neu_stats.short_wins_pct}%, BadDraws: {neu_stats.bad_draws_pct}%, Index: {neu_stats.tal_aggression_index}")
        return 0

    # Ladder mode: benchmark OpenMOR (TalMode=true) against strength-limited Stockfish
    # rungs sequentially, converting each rung's score into an anchored Elo estimate.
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
        # Estimated rating = Stockfish anchor Elo + logistic delta from match score.
        # Note: because `elo_diff` clamps score to [0.001, 0.999], `est` stays within
        # roughly `elo +/- 1200`.
        est = elo + elo_diff(st.score_pct / 100.0)
        print(f"\n=== Ladder Rung SF {elo} ({args.tag}) ===")
        print(f"W/D/L: {st.wins}/{st.draws}/{st.losses} | Score: {st.score_pct}% | Est Elo: ~{est:.0f}")
        print(f"SacGames: {st.sac_games_pct}% | SacWins: {st.sac_wins_pct}% | EarlySacs: {st.early_sac_pct}% | ShortWins: {st.short_wins_pct}% | BadDraws: {st.bad_draws_pct}% | TalIndex: {st.tal_aggression_index}")
    return 0


# Standard script entry point: propagate `main()`'s integer exit status to the OS.
if __name__ == "__main__":
    sys.exit(main())
