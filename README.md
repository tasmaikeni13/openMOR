# OpenMOR

OpenMOR (*Open Magician of Riga*) is a C++20 UCI chess engine built from scratch to play attacking, sacrificial chess modeled on Mikhail Tal's style while staying strong enough to outcalculate any human Grandmaster.

Most "aggressive" engine personalities just add a static king-safety bonus to a conservative search, or turn off pruning globally and bleed hundreds of Elo. OpenMOR combines a custom-tuned AVX2 SCReLU NNUE with symmetric king-danger search guards, root tie-breaking (`Dark Forest v3`), and lockless multi-threaded Lazy SMP.

At `4s + 0.04s` against Stockfish 19 (`UCI_LimitStrength`), OpenMOR scores **51.25% (`14–13–13`) against `SF 3150`** on a single thread and **55.00% (`14–16–10`, `+34.86 Elo`) against `SF 3190`** on 4 threads while keeping **20.0% sound sacrifices** (`35.71%` sac win rate).

---

## Measured Strength and Style

All matches were run under `fastchess` at `4s + 0.04s` on `data/openings/noob_3moves.epd` against Stockfish 19 (`UCI_LimitStrength`). Sacrifice telemetry is measured by [scripts/style_metrics.py](scripts/style_metrics.py), which only credits *sound* sacrifices (`>= 2` pawns down for `>= 2` consecutive plies inside a game OpenMOR actually wins or draws).

| Matchup | Threads | W–D–L | Score | Elo Delta | Sound Sacs | Highlights |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **OpenMOR vs `SF 3000`** (`40g`) | 1t | `24–7–9` | **68.75%** | `+136.97 ± 113.58` | `12.5%` | `WL/DD Ratio 5.00` |
| **OpenMOR vs `SF 3150`** (`40g`) | 1t | `14–13–13` | **51.25%** | `+8.69 ± 100.50` | `17.5%` | `28.57%` Sac Wins, `7.5%` Short Wins |
| **OpenMOR vs `SF 3190`** (`24g`) | 1t | `6–7–11` | **39.58%** | `-73.46 ± 101.13` | `20.83%` | `8.33%` Early Sacs (`<=20m`) |
| **OpenMOR vs `SF 3190`** (`40g`) | 4t | `14–16–10` | **55.00%** | **`+34.86 ± 72.38`** | **`20.0%`** | `35.71%` Sac Wins (`4` Minor, `4` Major) |
| **OpenMOR `4t` vs `1t`** (`24g`) | 4t vs 1t | `8–13–3` | **60.42%** | `+73.46 ± 90.85` | `12.5%` | `8.33%` Short Wins, `45.5` avg win moves |

### Thread Scaling (`i5-12450HX`, `movetime 500`)

| Threads | Total NPS (`kiwipete` / `najdorf`) |
| :---: | :---: |
| `1` | `2.14M` nps |
| `4` | `7.15M – 7.57M` nps |
| `8` | `11.06M – 11.14M` nps |
| `12` | `12.66M – 13.33M` nps |

---

## How OpenMOR Works

Building OpenMOR required throwing out several intuition-driven ideas that failed in A/B testing (`-319 Elo` on one-sided eval bonuses and `-285 Elo` on sweeping LMR exemptions that cost `3.1` plies of depth). What actually held up across testing:

1. **Aggressive Custom NNUE (`data/nets/openmor_tal.nnue`):**
   - Dual-perspective `768×2 → 1024 → 1` AVX2 SCReLU network (`QA=255, QB=64, SCALE=400`) with lazy incremental accumulators verified bit-exact across `3,596` positions.
   - Fine-tuned from MIT-licensed `Adam-Kulju/Patricia` weights (`feanor.nnue`) across 3 epochs on `1,653,768` real chess positions: `1,500,000` filtered sharp UHO middlegames and endgames from `linrock/bullet-training-data` (`91.2%` decisive) combined with `25,628` positions from 800 Mikhail Tal tournament games rescored by Stockfish 19 (`depth=7`, weighted `6×`), using calibrated WDL targets (`val_mse: 0.009921 → 0.009526`).
   - Added `+227.56 Elo` (`27–9–4`, `78.75%`, `100% LOS`) head-to-head over the untuned base weights while doubling `Sound Sacs` (`22.5%` vs `0.0%`).

2. **Clean Calculation Search & Board Geometry:**
   - Bitboard move generator (`BMI2 _pext_u64` with magic bitboard fallback), SEE capture pruning, direct/discovered `generate_quiet_checks()` in `qsearch`, ProbCut, Singular and Double Singular extensions, narrow-evasion check extensions (`<= 2` legal replies), IIR, and history-modulated LMR.
   - Lightweight bitboard `compute_king_danger` runs lazily only when NMP/RFP safety guards fire, keeping the attacker from blindly pruning away counterplay against its own king.

3. **Symmetric Tal Pressure & `Dark Forest v3`:**
   - Draw-avoidance `Contempt` (`34 cp`), symmetric `QueenAttackKeep` retention when leading in king danger (`>= 30`), and zero-overhead root `SharpTiebreak` (`22 cp`).
   - On the final completed root depth (`>= 6`, `|score| < 260 cp`), **Dark Forest v3** runs shallow follow-up probes on up to 3 close sharp moves (`<= 34 cp`), filtering out trivial recaptures and rewarding sacrifices that leave the defender with only `1–2` safe replies and sustained king danger.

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

Features include live MultiPV (`1–5` lines) engine analysis with a vertical eval bar and translucent PV arrows, Lazy SMP `Threads` / `Contempt` / `DarkForestMax` controls, drag-and-drop & promotion play vs OpenMOR, PGN/FEN loading (plus one-click Mikhail Tal tournament games), and right-click board annotations (`Right-Click` green, `Shift+Right` red, `Alt/Ctrl+Right` blue, `Shift+Alt+Right` yellow).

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
* `scripts/` — `fastchess` match runner (`run_match.py`), sacrifice/style telemetry (`style_metrics.py`), and NNUE fine-tuning / dataset streaming (`train_tal_nnue.py`).
* `tests/` — `perft` correctness and UCI tactical test suites.

---

## Credits & Data Sources

* Base MIT NNUE weights (`fingolfin`, `finarfin`, `feanor`) from [Adam-Kulju/Patricia](https://github.com/Adam-Kulju/Patricia).
* Training self-play positions streamed from [linrock/bullet-training-data](https://huggingface.co/datasets/linrock/bullet-training-data) (`S1/UHO.pdist`), combined with Mikhail Tal historical PGN games rescored by Stockfish 19.
