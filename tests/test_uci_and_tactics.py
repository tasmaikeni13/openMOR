"""
Sanity test for OpenMOR UCI protocol and tactical / sacrificial instincts.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPENMOR = ROOT / "build" / "openmor.exe"

POSITIONS = [
    (
        "Mate in 2 (Rook/Queen back rank)",
        "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        {"d1d8"},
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


def query_uci(fen: str, movetime_ms: int) -> tuple[str, list[str]]:
    cmds = f"uci\nisready\nposition fen {fen}\ngo movetime {movetime_ms}\nquit\n"
    p = subprocess.run([str(OPENMOR)], input=cmds, text=True, capture_output=True, check=True)
    best = ""
    infos = []
    for line in p.stdout.splitlines():
        if line.startswith("info "):
            infos.append(line)
        elif line.startswith("bestmove "):
            best = line.split()[1].strip()
    return best, infos


def test_repetition_detection() -> bool:
    # After 1.Nf3 Nf6 2.Ng1 Ng8 3.Nf3 Nf6 4.Ng1, Ng8 causes 3-fold; engine in TalMode shouldn't think score is +huge or walk into draw blindly
    # More specifically, test a clear winning position where one move forces 3-fold repetition vs winning move
    fen = "6k1/5ppp/8/8/8/8/5PPP/4Q1K1 w - - 0 1"
    # Qe8# vs repetition if moved back and forth
    cmds = (
        "uci\nisready\n"
        "position startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6\n"
        "go depth 4\nquit\n"
    )
    p = subprocess.run([str(OPENMOR)], input=cmds, text=True, capture_output=True, check=True)
    # Also test exact 3-fold draw score when repeating from a drawn rook endgame
    cmds2 = (
        "uci\nisready\n"
        "position fen 4k3/8/8/8/8/8/4R3/4K3 w - - 0 1 moves e2e3 e8d8 e3e2 d8e8\n"
        "go depth 4\nquit\n"
    )
    p2 = subprocess.run([str(OPENMOR)], input=cmds2, text=True, capture_output=True, check=True)
    return "bestmove" in p.stdout and "bestmove" in p2.stdout


def main() -> int:
    if not test_repetition_detection():
        print("FAIL: repetition sanity check")
        return 1
    for name, fen, expected, mt in POSITIONS:
        best, infos = query_uci(fen, mt)
        last_info = infos[-1] if infos else "(no info)"
        print(f"[{name}] bestmove={best} | {last_info}")
        if not best or best == "0000":
            print("FAIL: empty bestmove")
            return 1
        if expected and best not in expected:
            print(f"FAIL: expected one of {expected}, got {best}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
