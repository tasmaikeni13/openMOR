# OpenMOR

OpenMOR (*Open Magician of Riga*) is a C++20 UCI chess engine built from scratch to play attacking, sacrificial chess modeled on Mikhail Tal's style while staying strong enough to outcalculate any human Grandmaster.

Most "aggressive" engine personalities just add a static king-safety bonus to a conservative search, or turn off pruning globally and bleed hundreds of Elo. OpenMOR combines a custom-tuned AVX2 SCReLU NNUE with symmetric king-danger search guards, root tie-breaking (`Dark Forest`), and lockless multi-threaded Lazy SMP.

At `4s + 0.04s` against Stockfish (`UCI_LimitStrength`), OpenMOR beats the untuned base Patricia nets head-to-head by **`+52.51 Elo` (`16–14–10`, `57.50%`, `94.43% LOS`)** on a single thread, scores **57.50% (`19–8–13`) against `SF 3000`** and **50.00% (`16–8–16`) against `SF 3150`** (`TalMode=true`, 1t), and delivers **`22.5%–27.5%` sound sacrifices** with sustained king-ring pressure (`1.41–1.53` attacked squares/move vs Stockfish's `0.84–1.00`).

---

## Measured Strength and Style

All matches were run under `fastchess` at `4s + 0.04s` on `data/openings/noob_3moves.epd` against untuned base Patricia nets (`fingolfin` / `finarfin` / `feanor`) or Stockfish (`UCI_LimitStrength`). Sacrifice, forcing-move, king-ring pressure, and mobility telemetry are measured by [scripts/style_metrics.py](scripts/style_metrics.py), which only credits *sound* sacrifices (`>= 2` pawns down for `>= 3` consecutive plies inside a game OpenMOR actually wins or draws).

| Matchup | Threads | W–D–L | Score | Elo Delta | Sound Sacs | Early Sacs (`≤20m`) | King-Ring Pressure | Mobility Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OpenMOR` (`TalMode=true`) vs Base Patricia** (`40g`) | 1t | `16–14–10` | **57.50%** | **`+52.51 ± 66.48`** | **`22.5%`** | `7.5%` | `1.05` | `+2.02` |
| **`OpenMOR` (`TalMode=false`) vs `TalMode=true`** (`40g`) | 1t | `17–18–5` | **65.00%** | **`+107.54`** | **`27.5%`** | `7.5%` | `1.24` | `+1.61` |
| **`OpenMOR` (`TalMode=true`) vs `SF 3000`** (`40g`)* | 1t | `19–8–13` | `57.50%` | `+52.51` | `15.0%` | **`10.0%`** | **`1.51`** (SF `0.85`) | **`+3.44`** (SF `-2.07`) |
| **`OpenMOR` (`TalMode=true`) vs `SF 3150`** (`40g`)* | 1t | `16–8–16` | `50.00%` | `0.00` | `17.5%` | `5.0%` | **`1.52`** (SF `0.89`) | **`+3.20`** (SF `-1.11`) |
| **`OpenMOR` (`TalMode=false`) vs `SF 3150`** (`40g`) | 1t | `9–17–14` | `43.75%` | `-43.66 ± 78.21` | `12.5%` | `5.0%` | **`1.41`** (SF `0.92`) | **`+4.50`** (SF `-2.00`) |
| **`OpenMOR` (`TalMode=false`) vs `SF 3190`** (`24g`) | 4t vs 4t | `2–11–11` | `31.25%` | `-136.97 ± 110.86` | `25.0%` | **`12.5%`** | **`1.53`** (SF `1.00`) | **`+2.29`** (SF `-0.73`) |

*\*High-concurrency runs (`concurrency=8` on 12 logical CPUs) incurred 3–4 time forfeits; the lower-concurrency `TalMode=false` runs (`concurrency=4` and `1`) had zero timeouts. Because the training set excludes draws and `<10`-piece endgames, keeping `finarfin.nnue` in slot 1 via `setoption name NnueEG value data/nets/base/finarfin.nnue` can reduce endgame conversion draws (`BadDraws`).*

### Thread Scaling (`i5-12450HX`, `movetime 500`)

| Threads | Total NPS (`kiwipete` / `najdorf`) |
| :---: | :---: |
| `1` | `2.23M – 2.31M` nps |
| `4` | `7.66M – 8.74M` nps |
| `8` | `11.04M – 11.18M` nps |
| `12` | `12.93M – 13.05M` nps |

---

## How OpenMOR Works

Building OpenMOR required throwing out several intuition-driven ideas that failed in A/B testing (`-319 Elo` on one-sided eval bonuses and `-285 Elo` on sweeping LMR exemptions that cost `3.1` plies of depth). What actually held up across testing:

1. **Aggressive Custom NNUE (`data/nets/openmor_tal.nnue`):**
   - Dual-perspective `768×2 → 1024 → 1` AVX2 SCReLU network (`QA=255, QB=64, SCALE=400`) with lazy incremental accumulators verified bit-exact across `3,596` positions.
   - Fine-tuned from MIT-licensed `Adam-Kulju/Patricia` weights (`feanor.nnue`) using **ASAM (`Adaptive Sharpness-Aware Minimization`)** over `AdamW` (`rho=0.05`, `eta=0.01`, `anchor=5e-4`, `lr=1e-4`, `eval_k=350`, `wdl_lambda=0.25`) strictly on **`904,572` quiet positions** extracted from **`18,828` unique winning games (`<= 2005`, no draws, no losses, no external self-play data)** across **37 historical attacking masters** (Morphy, Anderssen, Alekhine, Keres, Bronstein, Tal, Fischer, Spassky, Stein, Larsen, Kasparov, Judit Polgár, Shirov, Anand, Ivanchuk, Morozevich, Topalov, and more) rescored at `depth=7` by Stockfish (`val_mse: 0.019148 → 0.014864` on a leak-free game-level split, restoring the best checkpoint from epoch 2).
   - Beat the untuned base Patricia weights by **`+52.51 Elo` (`16–14–10`, `57.50%`, `94.43% LOS`)** head-to-head while lifting sound sacrifices (`22.5%` vs `20.0%`, major sacs `3` vs `1`) and gambit+sacrifice games (`60.0%` vs `52.5%`), and hit **`27.5%` sound sacrifices (`75.0%` gambit+sac)** with `TalMode=false`.

2. **Clean Calculation Search & Board Geometry:**
   - Bitboard move generator (`BMI2 _pext_u64` with magic bitboard fallback), SEE capture pruning, direct/discovered `generate_quiet_checks()` in `qsearch`, ProbCut, Singular and Double Singular extensions, narrow-evasion check extensions (`<= 2` legal replies), IIR, and history-modulated LMR.
   - Lightweight bitboard `compute_king_danger` runs lazily only when NMP/RFP safety guards fire, keeping the attacker from blindly pruning away counterplay against its own king.

3. **Symmetric Tal Pressure & `Dark Forest`:**
   - Draw-avoidance `Contempt` (`34 cp`), symmetric `QueenAttackKeep` retention when leading in king danger (`>= 30`), and zero-overhead root `SharpTiebreak` (`22 cp`).
   - On the final completed root depth (`>= 6`, `|score| < 260 cp`), **Dark Forest** runs shallow follow-up probes on up to 3 close sharp moves (`<= 34 cp`), filtering out trivial recaptures and rewarding sacrifices that leave the defender with only `1–2` safe replies and sustained king danger.

4. **Lockless Lazy SMP (`Threads 1..16`):**
   - 16-byte transposition table entries packed into two relaxed `uint64_t` atomics using Hyatt XOR verification (`(key_xor ^ raw_data) == key`), preventing torn multi-thread reads without locks.
   - Heap-allocated per-thread `Searcher` instances stagger start depths and skip intervals so worker threads explore complementary variations across the shared TT.

---

## Building & Running

OpenMOR compiles cleanly with C++20 on GCC/Clang/MinGW with AVX2 and BMI2:

```powershell
# Windows (uses bundled portable g++ if present, or system g++)
.\build.ps1

# Linux / macOS
g++ -std=c++20 -O3 -march=native -mavx2 -mbmi2 -pthread -I src \
    src/main.cpp src/attacks.cpp src/board.cpp src/eval.cpp src/search.cpp src/nnue.cpp \
    -o openmor
```

Run verification and benchmarks:

```powershell
.\build\openmor.exe --test-nnue        # Verify incremental vs full-refresh NNUE parity (3596 pos)
.\build\openmor.exe bench              # Standard 6-position depth-8 node/NPS check
python tests\verify_perft.py           # 8/8 perft suites (Startpos d5, Kiwipete d4, EP pins, castling)
python tests\test_uci_and_tactics.py   # Repetition & tactical benchmark checks
```

### Study & Play GUI

OpenMOR ships with a local Lichess-style analysis and play interface (`gui/openmor_gui.py`) that opens in a desktop app window:

```powershell
python gui\openmor_gui.py
```

Features include live MultiPV (`1–5` lines) engine analysis with a vertical eval bar and translucent PV arrows, **real-time dual chess clocks with increments** (`1+0`, `2+1`, `3+0`, `3+2`, `5+0`, `5+3`, `10+0`, `10+5`, `15+10`, `30+0`, custom base+increment, fixed movetime, and untimed play using UCI `go wtime btime winc binc`), side picker (White / Black / Random), full move-history replay for repetition/50-move accuracy, captured pieces and material advantage, Takeback (`Z`), Hint arrow (`H`), Draw offer / claim, Resign, clickable SVG Eval Graph, automated Game Review (`?!`/`?`/`??`, ACPL & accuracy %), `.pgn` upload and Export/Copy/Download PGN, a 37-player attacking-master game browser, selectable board themes, coordinates toggle, synthesized Web Audio sounds, `localStorage` persistence, and right-click board annotations (`Right-Click` green, `Shift+Right` red, `Alt/Ctrl+Right` blue, `Shift+Alt+Right` yellow).

### Key UCI Options

* `Hash` (`64` MB, `1..2048`) — Transposition table size.
* `Threads` (`1`, `1..16`) — Lazy SMP worker threads (`setoption name Threads value 4` or `8` recommended on multicore CPUs).
* `MultiPV` (`1`, `1..5`) — Number of root variations to emit during analysis.
* `TalMode` (`true`) — Enables attacking NNUE slot, contempt, and Dark Forest root pressure.
* `UseNNUE` (`true`) — Uses `data/nets/openmor_tal.nnue` (or falls back to handcrafted Board Geometry eval if `false`).
* `Contempt` (`34`), `SharpTiebreak` (`22`), `DarkForestMax` (`34`), `QueenAttackKeep` (`32`) — Tunable attacking parameters.

---

## Repository Layout

* `src/` — Engine core (`types`, `bitboard`, `attacks`, `board`, `tt`, `eval`, `nnue`, `search`, `main`).
* `gui/` — Local Study & Play desktop web app (`openmor_gui.py`, `index.html`, and `cburnett` SVG pieces).
* `data/nets/openmor_tal.nnue` — Fine-tuned Tal NNUE weights (`768×2 → 1024 → 1`).
* `data/openings/noob_3moves.epd` — 3-move unbalanced test openings used for engine matches.
* `scripts/` — `fastchess` match runner (`run_match.py`), attacking-style telemetry (`style_metrics.py`), and attacking-masters PGN pipeline / ASAM NNUE fine-tuner (`train_tal_nnue.py`).
* `tests/` — `perft` correctness and UCI tactical test suites.

---

## Credits & Data Sources

* Base MIT NNUE weights (`fingolfin`, `finarfin`, `feanor`) from [Adam-Kulju/Patricia](https://github.com/Adam-Kulju/Patricia).
* Historical attacking-master PGN archives downloaded from [PGN Mentor](https://www.pgnmentor.com/files.html), filtered strictly to unique winning games (`<= 2005`) and rescored with Stockfish.
