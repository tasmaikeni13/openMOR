"""Verify OpenMOR move generation perft node counts against Stockfish 19 across edge-case suites.

Perft ("performance test") counts every legal leaf position reachable at an exact
ply depth from a starting FEN. Running *perft divide* (reporting the subtree node
count for each individual legal root move) catches subtle bugs in move generation,
pin handling, en passant, castling, promotion, and make/unmake symmetry—and
immediately pinpoints the exact root move where OpenMOR diverges from Stockfish.
"""

import subprocess
import sys
from pathlib import Path

# Resolve paths relative to this script's repository root, independent of cwd.
ROOT = Path(__file__).resolve().parent.parent
OPENMOR = ROOT / "build" / "openmor.exe"
STOCKFISH = ROOT / "tools" / "stockfish" / "stockfish" / "stockfish-windows-x86-64-universal.exe"

# Standard perft verification suite: (label, fen, depth).
# Each position stresses a distinct family of legal-move corner cases.
CASES = [
    ("Startpos d5", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5),
    # Kiwipete: rich tactical middlegame with castling, pins, captures, and en passant.
    ("Kiwipete d4", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4),
    # Classic rook-and-pawn endgame testing horizontal en-passant pins (e.g. after c7-c5,
    # bxc6 e.p. clears both pawns from rank 5), checks, and promotions.
    ("Pos3 d5", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5),
    # Asymmetric position testing promotions, castling rights loss, and discovered checks.
    ("Pos4 d4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4),
    # Promotion on the 7th rank combined with pins, checks, and castling rights.
    ("Pos5 d4", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4),
    # Symmetric middlegame verifying balanced deep branching.
    ("Pos6 d4", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4),
    # Minimal en-passant legality test (Black can capture e4xd3 e.p., removing both d4
    # and e4 pawns from rank 4; verifies EP generation, unmake, and king-safety checks).
    ("EP Pin Check d4", "8/8/8/2k5/3Pp3/8/8/3K4 b - d3 0 1", 5),
    # Pure kings-and-rooks layout exercising castling paths, checks, and rights tracking.
    ("Castle + Promo d4", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", 4),
]

def sf_perft(fen: str, depth: int) -> tuple[dict[str, int], int]:
    """Run Stockfish's UCI `go perft <depth>` and return (per_move_counts, total_nodes)."""
    # Send the full non-interactive command sequence and close stdin via `quit`.
    cmd = f"position fen {fen}\ngo perft {depth}\nquit\n"
    p = subprocess.run([str(STOCKFISH)], input=cmd, text=True, capture_output=True, check=True)
    moves = {}
    total = -1
    for line in p.stdout.splitlines():
        line = line.strip()
        # Stockfish prints `<uci_move>: <count>` lines plus banner/info lines containing ':'.
        if ":" in line and not line.startswith("Nodes"):
            k, v = line.split(":", 1)
            k = k.strip()
            # Filter strictly to UCI move keys: 4 chars (e.g. e2e4) or 5 with promotion (e.g. e7e8q).
            if len(k) in (4, 5) and k[0] in "abcdefgh":
                moves[k] = int(v.strip())
        elif line.startswith("Nodes searched:"):
            total = int(line.split(":")[1].strip())
    return moves, total

def om_perft(fen: str, depth: int) -> tuple[dict[str, int], int, str]:
    """Run OpenMOR's CLI `--perft` divide mode and return (per_move_counts, total_nodes, timing_text)."""
    # Uses standalone CLI mode directly instead of spawning a UCI session.
    p = subprocess.run([str(OPENMOR), "--perft", str(depth), fen], text=True, capture_output=True, check=True)
    moves = {}
    total = -1
    timing = ""
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("Nodes searched:"):
            # OpenMOR formats this line as `Nodes searched: <total> (<ms> ms)`.
            rest = line.split(":", 1)[1].strip()
            total = int(rest.split()[0])
            timing = rest
        elif ":" in line:
            # Every other line containing ':' is `<uci_move>: <nodes>`.
            k, v = line.split(":", 1)
            moves[k.strip()] = int(v.strip())
    return moves, total, timing

def main() -> int:
    """Compare every test case's total and per-root-move divide counts against Stockfish."""
    for name, fen, depth in CASES:
        sf_moves, sf_total = sf_perft(fen, depth)
        om_moves, om_total, timing = om_perft(fen, depth)
        # Check BOTH total nodes and the full per-move dictionary so canceling errors
        # (one illegal extra move balancing one missing legal move) still fail loudly.
        if sf_total != om_total or sf_moves != om_moves:
            print(f"[FAIL] {name}: SF={sf_total} OpenMOR={om_total}")
            # Walk the sorted union of keys to report missing, extra, or miscounted root moves.
            for k in sorted(set(sf_moves) | set(om_moves)):
                if sf_moves.get(k) != om_moves.get(k):
                    print(f"   {k}: SF={sf_moves.get(k)} OpenMOR={om_moves.get(k)}")
            return 1
        print(f"[PASS] {name}: {timing}")
    return 0

if __name__ == "__main__":
    # Propagate 0 (all cases matched) or 1 (first discrepancy) as the process exit code.
    sys.exit(main())
