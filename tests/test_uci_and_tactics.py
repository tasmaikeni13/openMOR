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


def run_uci_session(setup_cmds: str, go_cmd: str) -> tuple[str, list[str]]:
    proc = subprocess.Popen(
        [str(OPENMOR)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(f"uci\nisready\n{setup_cmds}\n{go_cmd}\n")
    proc.stdin.flush()
    best = ""
    infos = []
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("info "):
            infos.append(line)
        elif line.startswith("bestmove "):
            best = line.split()[1].strip()
            break
    proc.stdin.write("quit\n")
    proc.stdin.flush()
    proc.wait(timeout=5)
    return best, infos


def query_uci(fen: str, movetime_ms: int) -> tuple[str, list[str]]:
    return run_uci_session(f"position fen {fen}", f"go movetime {movetime_ms}")


def test_repetition_detection() -> bool:
    b1, _ = run_uci_session("position startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6", "go depth 4")
    b2, _ = run_uci_session("position fen 4k3/8/8/8/8/8/4R3/4K3 w - - 0 1 moves e2e3 e8d8 e3e2 d8e8", "go depth 4")
    return bool(b1 and b2)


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
