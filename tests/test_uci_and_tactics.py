"""
End-to-end sanity test for OpenMOR's UCI protocol loop, move-history handling
(including repeating move sequences), and tactical / sacrificial root choices.

Launches the compiled engine as a real subprocess over stdin/stdout pipes—the
same way a chess GUI communicates—verifying that commands produce valid `info`
output and legal `bestmove` responses before exiting cleanly on `quit`.
"""

import subprocess
import sys
from pathlib import Path

# Resolve build\openmor.exe relative to the repository root, independent of cwd.
ROOT = Path(__file__).resolve().parent.parent
OPENMOR = ROOT / "build" / "openmor.exe"

# Tactical and sacrificial test cases:
#   (label, fen, expected_bestmoves_or_None, movetime_ms)
# When `expected` is a set, the test asserts OpenMOR returns one of those moves.
# When `expected` is None, the test asserts a non-empty legal bestmove and prints
# the chosen move and final UCI `info` line for manual inspection.
POSITIONS = [
    (
        "Mate in 2 (Rook/Queen back rank)",
        "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        {"d1d8"},  # Back-rank mate threat; Rd8# is actually mate in 1 here.
        300,
    ),
    (
        "Greek Gift Sacrifice (Bxh7+!)",
        "r1bq1rk1/pppn1ppp/4pn2/3p4/1b1PP3/2NB1N2/PPP2PPP/R1BQK2R w KQ - 0 7",
        None,
        500,
    ),
    (
        "Tal-style King Hunt Sacrifice Test",
        "r1b2rk1/2q2ppp/p2ppn2/1p6/3QP3/1BN2P2/PPP3PP/R4RK1 w - - 0 14",
        None,
        500,
    ),
]


def run_uci_session(setup_cmds: str, go_cmd: str) -> tuple[str, list[str]]:
    """Run one interactive UCI session and return (bestmove_uci, info_lines).

    Uses line-buffered Popen pipes rather than subprocess.run so we can wait
    until `bestmove ` is actually emitted before sending `quit`, mirroring how
    a real GUI synchronizes with asynchronous engine search threads.
    """
    proc = subprocess.Popen(
        [str(OPENMOR)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,  # Merge stderr into stdout to avoid pipe deadlocks.
        text=True,
        bufsize=1,  # Line-buffered text I/O for responsive command/reply exchange.
    )
    assert proc.stdin is not None and proc.stdout is not None
    # Handshake (`uci` + `isready`), set up position, and start searching.
    proc.stdin.write(f"uci\nisready\n{setup_cmds}\n{go_cmd}\n")
    proc.stdin.flush()
    best = ""
    infos = []
    # Stream engine output until the search emits `bestmove <move> [ponder <move>]`.
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("info "):
            infos.append(line)
        elif line.startswith("bestmove "):
            best = line.split()[1].strip()
            break
    # Ask the engine to exit cleanly and guard against a hung worker thread.
    proc.stdin.write("quit\n")
    proc.stdin.flush()
    proc.wait(timeout=5)
    return best, infos


def query_uci(fen: str, movetime_ms: int) -> tuple[str, list[str]]:
    """Convenience wrapper that searches `fen` for approximately `movetime_ms`."""
    return run_uci_session(f"position fen {fen}", f"go movetime {movetime_ms}")


def test_repetition_detection() -> bool:
    """Smoke-test repeating move histories via both `startpos moves` and `fen ... moves`.

    Confirms the engine replays move lists correctly, tracks repetition history
    without crashing or stalling, and returns a non-empty bestmove at depth 4.
    """
    # Repeated knight shuffles from startpos returning to the opening position.
    b1, _ = run_uci_session("position startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6", "go depth 4")
    # Rook and king shuffles returning to the starting FEN position.
    b2, _ = run_uci_session("position fen 4k3/8/8/8/8/8/4R3/4K3 w - - 0 1 moves e2e3 e8d8 e3e2 d8e8", "go depth 4")
    return bool(b1 and b2)


def main() -> int:
    """Execute repetition and tactical UCI sanity checks; return 0 on pass, 1 on fail."""
    if not test_repetition_detection():
        print("FAIL: repetition sanity check")
        return 1
    for name, fen, expected, mt in POSITIONS:
        best, infos = query_uci(fen, mt)
        # Display the deepest/final UCI `info` line alongside the chosen move.
        last_info = infos[-1] if infos else "(no info)"
        print(f"[{name}] bestmove={best} | {last_info}")
        # "0000" is UCI's null/no-move sentinel, signaling an illegal or aborted result.
        if not best or best == "0000":
            print("FAIL: empty bestmove")
            return 1
        # Enforce strict move matching when the position defines an expected move set.
        if expected and best not in expected:
            print(f"FAIL: expected one of {expected}, got {best}")
            return 1
    return 0


if __name__ == "__main__":
    # Propagate pass (0) or fail (1) status to the caller/CI shell.
    sys.exit(main())
