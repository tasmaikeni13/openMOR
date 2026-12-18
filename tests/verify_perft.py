"""Verify OpenMOR move generation perft node counts against Stockfish 19 across edge-case suites."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPENMOR = ROOT / "build" / "openmor.exe"
STOCKFISH = ROOT / "tools" / "stockfish" / "stockfish" / "stockfish-windows-x86-64-universal.exe"

CASES = [
    ("Startpos d5", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5),
    ("Kiwipete d4", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4),
    ("Pos3 d5", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5),
    ("Pos4 d4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4),
    ("Pos5 d4", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4),
    ("Pos6 d4", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4),
    ("EP Pin Check d4", "8/8/8/2k5/3Pp3/8/8/3K4 b - d3 0 1", 5),
    ("Castle + Promo d4", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 4),
]

def sf_perft(fen: str, depth: int) -> tuple[dict[str, int], int]:
    cmd = f"position fen {fen}\ngo perft {depth}\nquit\n"
    p = subprocess.run([str(STOCKFISH)], input=cmd, text=True, capture_output=True, check=True)
    moves = {}
    total = -1
    for line in p.stdout.splitlines():
        line = line.strip()
        if ":" in line and not line.startswith("Nodes"):
            k, v = line.split(":", 1)
            k = k.strip()
            if len(k) in (4, 5) and k[0] in "abcdefgh":
                moves[k] = int(v.strip())
        elif line.startswith("Nodes searched:"):
            total = int(line.split(":")[1].strip())
    return moves, total

def om_perft(fen: str, depth: int) -> tuple[dict[str, int], int, str]:
    p = subprocess.run([str(OPENMOR), "--perft", str(depth), fen], text=True, capture_output=True, check=True)
    moves = {}
    total = -1
    timing = ""
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("Nodes searched:"):
            rest = line.split(":", 1)[1].strip()
            total = int(rest.split()[0])
            timing = rest
        elif ":" in line:
            k, v = line.split(":", 1)
            moves[k.strip()] = int(v.strip())
    return moves, total, timing

def main() -> int:
    for name, fen, depth in CASES:
        sf_moves, sf_total = sf_perft(fen, depth)
        om_moves, om_total, timing = om_perft(fen, depth)
        if sf_total != om_total or sf_moves != om_moves:
            print(f"[FAIL] {name}: SF={sf_total} OpenMOR={om_total}")
            for k in sorted(set(sf_moves) | set(om_moves)):
                if sf_moves.get(k) != om_moves.get(k):
                    print(f"   {k}: SF={sf_moves.get(k)} OpenMOR={om_moves.get(k)}")
            return 1
        print(f"[PASS] {name}: {timing}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
