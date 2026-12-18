# OpenMOR — *Open Magician of Riga*

A from-scratch C++20 chess engine engineered natively around the attacking, sacrificial, high-pressure philosophy of **Mikhail Tal** — built to overwhelm human Grandmasters and push toward **2900–3000+ CCRL Elo** while prioritizing attacks, sacrifices, and tactical chaos over sterile safety.

## Core Philosophy
Modern engines like Stockfish evaluate positions assuming a godlike minimax defender and aggressively prune speculative lines. **OpenMOR** is designed around practical winning chances and unrelenting initiative:

1. **Defense-Fragility ("Dark Forest" Search):** Evaluates not just the opponent's best defense, but how *narrow* and error-prone that defense is. If a sacrifice leads to `-0.4` against one computer-only tightrope move and `+3.5` against every natural reply, OpenMOR chooses the storm.
2. **Attack-First Search Geometry:** Exempts checks, king-zone intrusions, pawn storms, and sacrificial jumps from Late Move Reductions (LMR) and futility pruning while compressing passive defensive retreats.
3. **Asymmetric King Danger & Anti-Draw Core:** Quadratic king-ring pressure scaling, initiative bonuses, queen-retention pressure, and strong draw-avoidance contempt.
4. **Two-Axis Benchmarking:** Every iteration is tested via `fastchess` against a Stockfish `UCI_Elo` ladder **and** an EAS-inspired PGN style telemetry pipeline tracking genuine multi-ply sacrifices, early sacrifices, short wins, king-ring pressure, and bad-draw suppression.

## Project Layout
* `src/` — From-scratch C++20 engine (BMI2/PEXT & Magic bitboards, `StateInfo` stack, SEE, TT, PVS, Fragility search, UCI).
* `tests/` — Stockfish-verified `perft` validation suite.
* `scripts/` — `fastchess` Elo-ladder / A/B SPRT runner and PGN Tal-style telemetry analyzer.
* `build.ps1` — Static C++20 release build script (`openmor.exe`).
