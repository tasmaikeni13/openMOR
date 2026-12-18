# OpenMOR Changelog

All iterations are evaluated across **two axes** using `fastchess` + Stockfish 19 (`UCI_LimitStrength`) and `scripts/style_metrics.py`:
1. **Strength (Elo / W-D-L)**
2. **Tal Style Telemetry** (Sound Sacrifices %, Early Sacrifices %, Short Wins %, Bad Draws %, Tal Aggression Index)

---

## OpenMOR — Standalone Release (Lockless Lazy SMP & Calibrated Tal Pressure)
**What changed & why:**
* **Lockless Hyatt XOR Transposition Table (`src/tt.hpp`):** Replaced raw 16-byte TT entries with relaxed atomic `std::bit_cast` (`key_xor`, `raw_data`) pairs so concurrent worker threads never observe torn move/score writes without mutex locks.
* **Multi-Thread Lazy SMP (`src/search.hpp`, `src/search.cpp`, `src/main.cpp`):** Enabled `Threads 1..16` with heap-allocated per-worker `Searcher` instances, staggered helper start depths, shared stop synchronization (`shared_stop_` checked inside aspiration bounds and shutdown), and combined SMP `nodes`/`nps` reporting.
* **Standalone Polish & Documentation:** Updated UCI identity to standalone `OpenMOR` (`id name OpenMOR`), added inline architectural comments across engine modules, tightened Tal heuristic defaults for the trained net (`Contempt=34`, `SharpTiebreak=22`, `DarkForestMax=34`, `QueenAttackKeep=32`), fixed UCI test protocol handling in `tests/test_uci_and_tactics.py`, and cleaned temporary scratch artifacts.

**Final Verified Results (`4s+0.04s`, `noob_3moves.epd`):**
* **Throughput Scaling (`movetime 500`):** `2.14M nps` (`1t`) → `7.15M–7.57M nps` (`4t`) → `11.06M–11.14M nps` (`8t`) → `12.66M–13.33M nps` (`12t`).
* **Lazy SMP Scaling (`Threads=4` vs `Threads=1`, 24 games):** **`8–13–3` (`60.42%`, `+73.46 ± 90.85 Elo`, `95.30% LOS`)** | `Short Wins 8.33%` | `Early Sacs 8.33%` | `Avg Win Moves 45.5`.
* **OpenMOR (`Threads=4`) vs `SF 3190` (40 games, Stockfish max limit-strength):** **`14–16–10` (`55.00%`, `+34.86 ± 72.38 Elo`, `83.26% LOS`, Est. ~3225 Elo)** | **`Sound Sac Games 20.0%`** (`Attempts 37.5%`, **`Sac Wins 35.71%`**, `4` Minor + `4` Major Sacs).

---

## v0.8 — Custom Fine-Tuned `openmor_tal.nnue` (`+228 Elo`, `~3140 Elo` 1-Thread)
**What changed & why:**
* **Verified PyTorch-to-C++ Parity & Scale Calibration (`scripts/train_tal_nnue.py`):** Confirmed exact SCReLU `768×2 → 1024 → 1` forward-pass equivalence against `openmor.exe eval` across 13 test boards (`max_abs_err = 0.852 cp`). Calibrated per-dataset WDL temperatures (`@940` for `S1/UHO.pdist`, `@472` for Stockfish 19 depth-7) and added a `5.0x` faster bit-exact vectorized NumPy `BulletFormat` decoder plus base-weight L2 regularization (`2e-4`) and a 40k held-out validation split.
* **Real Aggressive & Mikhail Tal Dataset:**
  * `1,500,000` filtered sharp/decisive positions (`91.2%` decisive, `7.2%` endgames retained) streamed from `linrock/bullet-training-data` (`S1/UHO.pdist`).
  * `25,628` real positions from `800` Mikhail Tal tournament games (`tal_all.pgn`, skipping mid-capture frames) rescored at `depth=7` with Stockfish 19 (`92.6%` decisive, weighted `6×`).
* **Custom Fine-Tuning (`feanor.nnue → openmor_tal.nnue`):** Trained 3 epochs on `1,653,768` positions (`lr=2e-4`, `wdl-lambda=0.25`, `tal-weight=1.35` vs `0.65` draws), lowering held-out `val_mse` monotonically (`0.009921 → 0.009600 → 0.009526`). Quantized back to `int16` (`|out_w| <= 127`) and verified zero accumulator drift across `3,596` `--test-nnue` checks.

**Results (`openmor_tal.nnue` auto-loaded):**
* **Bench (depth 8, 6 positions):** `77,124 nodes` in `40 ms` (**`1.93M NPS`**; `21%` smaller tree than `v0.7` base), peaking **`2.27M–2.35M NPS`** on tactical tests.
* **Head-to-Head `OpenMOR_v08` vs `OpenMOR_v07_base` (`4s+0.04s`, 1t, 40 games):** **`27–9–4` (`78.75%`, `+227.56 ± 125.41 Elo`, `100.00% LOS`)** | `Sound Sacs 22.5%` (incl. `2` Queen sacs) | `Index 34.74` (vs `17.43`).
* **OpenMOR v0.8 vs Stockfish 19 (`4s+0.04s`, 1 thread):**
  * vs **SF 3000 (40 games):** **`24–7–9` (`68.75%`, `+136.97 ± 113.58 Elo`, Est. ~3137)** | `Sound Sacs 12.5%` | `Index 18.12`
  * vs **SF 3150 (40 games):** **`14–13–13` (`51.25%`, `+8.69 ± 100.50 Elo`, Est. ~3159)** | `Sound Sacs 17.5%` (`28.57%` Sac Wins) | `Short Wins 7.5%`
  * vs **SF 3190 (24 games):** **`6–7–11` (`39.58%`, `-73.46 ± 101.13 Elo`, Est. ~3117)** | `Sound Sacs 20.83%` (`Early Sacs 8.33%`) | `Index 27.91`

---

## v0.7 — Root NNUE Slot Locking, Lazy King-Danger Guards & Task-Vector Evaluation
**What changed & why:**
* **Eliminated Mid-Search Accumulator Thrashing (`src/search.hpp`, `src/search.cpp`):** Locked `search_slot_` once at `think()` start instead of calling `select_slot()` per capture/ply, keeping L2 cache residency and 100% incremental NNUE accumulator updates across interior nodes and qsearch.
* **Lazy King-Danger & Check Eval Skip (`src/search.cpp`):** Removed unconditional per-node `compute_king_danger()` inside `negamax()`, evaluating king danger lazily only when RFP or NMP guards trigger, reusing TT-cached `static_eval`, and skipping eval inside check (`-SCORE_INF` sentinel for `improving`). Moved `QueenAttackKeep` retention check to root `dark_forest_pressure`.
* **Non-Gradient Weight Editing Test (`scripts/train_tal_nnue.py`):** Generated and benchmarked Sacrifice Task-Vector weights (`openmor_tv30.nnue`, `W_feanor + 0.30*(W_feanor - W_fingolfin)`) and fixed non-contiguous NumPy array view handling in `filter_aggressive_chunk`.

**Results:**
* **Bench (depth 8, 6 positions):** `97,617 nodes` in `50 ms` (**`1.95M NPS`**, up from `873k NPS` in `v0.6`), peaking **`2.19M–2.22M NPS`** (`depth 15`) on single-thread tactical suites.
* **Head-to-Head `v0.7` vs `v0.6` (`4s+0.04s`, 40 games):** `8–23–9` (`48.75%`, `-8.7 ± 75 Elo`, parity within error bars with `+0.26` higher average depth `11.78` vs `11.52`).
* **vs SF 3000 (`4s+0.04s`, 24 games):** `10–4–10` (`50.0%` | `Early Sacs 12.5%` | `Short Wins 12.5%` | `Avg Win Moves 47.3` vs `68.7` | `Bad Draws 16.67%` | `Index 42.68`).
* **vs SF 3150 (`4s+0.04s`, 24 games):** `1–2–21` (`8.33%`, high variance on random opening draw).
* **Task-Vector `tv30` (`alpha=+0.30`) vs SF 3000 (`4s+0.04s`, 24 games):** `9–5–10` (`47.92%` | `Short Wins 16.67%` | `Sound Sacs 8.33%`), showing uncalibrated weight extrapolation drops accuracy compared to gradient fine-tuning.

---

## v0.6 — From-Scratch AVX2 SCReLU NNUE Engine (`768×2 → 1024 → 1`) + Fine-Tuning Toolkit
**What changed & why:**
* **AVX2 Incremental NNUE Evaluator (`src/nnue.hpp`, `src/nnue.cpp`):** Implemented a clean from-scratch `768×2 → 1024 → 1` SCReLU dual-perspective accumulator stack (`QA=255, QB=64, SCALE=400`) with lazy materialization and 3-slot phase/sacrifice switching (`fingolfin` MG, `finarfin` EG, `feanor` Sacrifice MIT base nets).
* **Hybrid Safety Guard (`src/eval.cpp`, `src/search.cpp`):** Combined NNUE evaluation with fast bitboard `compute_king_danger` guards for NMP/RFP and Dark Forest v3 tiebreaking.
* **Verified Zero Accumulator Drift:** `--test-nnue` confirmed incremental updates match full refresh bit-for-bit across `3,596` positions.
* **Training & Weight-Editing Lab (`scripts/train_tal_nnue.py`):** Added Sacrifice Task-Vector weight steering (`W_feanor + α*(W_feanor - W_fingolfin)`), Hugging Face `BulletFormat` aggressive streaming filter, Stockfish-19 Mikhail Tal PGN rescoring, and CUDA SCReLU fine-tuning.

**Results:**
* **Bench (depth 8, 6 positions):** `91,673 nodes` in `105 ms` (`873k nps`).
* **OpenMOR v0.6 vs Stockfish 19 (`4s+0.04s`, 1 thread, 24 games/rung):**
  * vs **SF 2800:** **`11–4–9` (`54.17%`, Est. ~2829)** | `Sacs 20.83%` | `BadDraws 0.0%` | `Index 67.0`
  * vs **SF 3000:** **`13–6–5` (`66.67%`, Est. ~3120)** | `Sacs 29.17%` | `Index 53.84`
  * vs **SF 3150:** **`2–8–14` (`25.00%`, Est. ~2959)** | `Sacs 16.67%` | `Index 21.25`

---

## v0.5 — Symmetric Queen-Attack Retention & Dark Forest v3 Final-Depth Tiebreaker
**What changed & why:**
* **Symmetric Queen-Retention Bonus (`src/eval.cpp`):** When both Queens are on the board, whichever side leads in king danger (`>= 30`) gets `+22 cp` initiative credit — motivating the attacker to avoid Queen trades while remaining 100% symmetric (zero horizon oscillation).
* **Dark Forest v3 (`src/search.cpp`):** Runs *once* on the final completed depth (`>= 6`, `|score| < 260 cp`) across up to 3 sharp candidate moves within `24 cp`, filtering trivial recaptures and rewarding narrow opponent survival (`<= 2` safe replies) and sustained post-reply king danger (`>= 65–75`).

**Results:**
* **Bench (depth 8, 6 positions):** `142,848 nodes` in **`107 ms` (`1.34M NPS`)**.
* **A/B vs `OpenMOR_Neutral` (40 games, `4s+0.04s`):** `9–15–16` (**41.25%**, `-61.4 Elo`), with **Bad Draws slashed by more than half** (`12.5%` vs Neutral `30.0%`), **Early Sacrifices `7.5%`** (vs `5.0%`), and **Tal Aggression Index `53.28`** (vs Neutral `23.66`).

---

## v0.4 — Fast Direct/Discovered Quiet Checks, Double Singular & Search Speedup
**What changed & why:**
* **Fast Quiet Check Generator (`src/board.cpp`):** Replaced expensive `GEN_QUIETS` + `gives_check()` loop at `qsearch(qply==0)` with direct bitboard check-square & discovered-check generation (`generate_quiet_checks`).
* **Calculation & Pruning Polish (`src/search.cpp`):**
  * Fixed `ProbCut` SEE floor (`max(1, pc_beta - static_eval)`) with MVV-LVA sorting across top 6 captures.
  * Added **Double Singular Extensions** (`ext = 2` when `sing_score < sing_beta - 55`).
  * Added **History-modulated LMR** (`hist_val / 4096`, clamped `[-2, 2]`).
  * Calibrated `SharpTiebreak` (`16 -> 10 cp`), `DynamicAttackPct` (`120 -> 115`), `Contempt` (`22 -> 18 cp`).

**Results:**
* **Bench (depth 8, 6 positions):** `248,212 nodes` in **`104 ms` (`2.39M NPS`)** — **10.6× faster** than `v0.1` (`1109 ms`) and nearly **2× faster NPS** than `v0.3`.
* **A/B vs `OpenMOR_Neutral` (40 games, `4s+0.04s`):** `10–19–11` (**48.75%**, **`-8.7 Elo`** — closed the gap from `-319 Elo` in `v0.1` to near statistical parity, though tuning down `SharpTiebreak`/`DynamicAttackPct` also made `TalMode` milder: `SacGames 7.5%`, `Index 6.97`).
* **Tal_v04 vs Stockfish (`4s+0.04s`, 24 games/rung):**
  * vs **SF 2600:** `8–5–11` (**43.75%**, Est. **~2556**) | `Sacs 16.67%` | `Index 33.42`
  * vs **SF 2800:** `4–1–19` (**18.75%**, Est. **~2545**) | `Sacs 8.33%` | `Index 23.82`

---

## v0.3 — Symmetric Board Geometry, Singular Extensions & Zero-Overhead Sharp Tiebreak
**What changed & why:**
* Fixed the `-285 Elo` / `3.1-ply` depth loss uncovered in `v0.2` ablations (`EvalBiasOnly: -104`, `SearchExemptOnly: -89`, `PassiveBiasOnly: -104`, `FragilityOnly: -73`).
* **Symmetric Board-Geometry & Tactical Setup Eval (`src/eval.cpp`):** Replaced one-sided `root_color` eval inflation with symmetric geometric evaluation:
  * 2-hop knight staging into the enemy king ring
  * Bishop/Rook X-ray/pin alignments toward the enemy king through <= 2 blockers
  * Pawn-break levers near the enemy king
  * Loose (non-pawn-defended) attacked enemy targets + pinned enemy pieces + safe-check square control
* **Calculation Upgrades (`src/search.cpp`):** Added **Singular Extensions**, **ProbCut**, CNS-inspired **narrow-evasion extensions** (`<= 2` legal check evasions), and shallow **history pruning**.
* **Zero-Overhead Sharp Root Tiebreak + Draw Contempt (`src/search.cpp`):** Replaced expensive 40-subtree root fragility probing with a zero-overhead root tiebreak (`SharpTiebreak`, default `16 cp`) that prefers checks/king-ring intrusions/sacrifices only when objectively near-equal, plus root-consistent draw contempt (`Contempt = 22 cp`).

**Results:**
* **Bench (depth 8, 6 positions):** `251,934 nodes` in `189 ms` (**1.33M NPS**; down from `899,891 nodes / 1109 ms` in `v0.1` and `352,766 nodes / 202 ms` in `v0.2`).
* **A/B vs `OpenMOR_Neutral` (40 games, `4s+0.04s`):** `9–13–18` (**38.75%**, `-79.5 Elo` — gap slashed nearly 4× vs `v0.1`), while **Sound Sacrifices** jumped to **15.0%** (vs Neutral `10.0%`), **Early Sacrifices** hit **5.0%** (vs `0.0%`), **Bad Draws** halved (`7.5%` vs `15.0%`), and **Tal Aggression Index** jumped **4×** (`41.63` vs `10.78`).

---

## v0.2 — Root-Consistent Eval, Continuation History & Dark Forest v2
**What changed & why:**
* **Eval Oscillation Fix (`src/eval.cpp`):** Moved asymmetric Tal attack weights from `side_to_move` to `root_color` to stop odd/even ply negamax oscillation; added pawn chains, 7th-rank rooks, connected rooks, pawn/minor threats, and opposite-colored bishop endgame scaling.
* **Search Upgrades (`src/search.cpp`):** Added improving heuristic, Late Move Pruning (LMP), 1-ply continuation history, capture history, and tighter `SEE >= 0` QSearch.
* **Dark Forest v2 (`src/search.cpp`):** Filtered out trivial recapture false positives and tightened root override floor from `-115 cp` to `-40/-65 cp`.

**Results:**
* **Bench (depth 8, 6 positions):** `352,766 nodes` in `202 ms` (**1.75M NPS**, 2.55× fewer nodes and 5.5× faster than `v0.1`).
* **A/B vs `OpenMOR_Neutral` (40 games, `5s+0.05s`):** `3–7–30` (`16.25%`, `-284.9 Elo`), revealing via depth diagnostics (`13.19` vs `16.32` avg plies) and 4-way ablations that broad LMR/LMP exemptions + root re-probing were costing ~3 plies of tactical depth.

---

## v0.1 — Initial From-Scratch C++20 Engine, Perft Core & Benchmark Lab
**What changed & why:**
* Built C++20 bitboard core (`BMI2/PEXT` + magic fallback), `StateInfo` stack, SEE, 16-byte TT, PVS, LMR, NMP, RFP, UCI loop, and initial Tal-mode experiments (`eval.cpp` + `search.cpp`).
* Verified 100% legal move generation across 8 `perft` suites against Stockfish 19 (`tests/verify_perft.py`).
* Caught and fixed a 3-fold repetition history-index bug during initial `fastchess` testing and built `scripts/style_metrics.py` + `scripts/run_match.py`.

**Results:**
* **Bench (depth 8, 6 positions):** `899,891 nodes` in `1109 ms` (`811k NPS`).
* **Neutral Baseline vs Stockfish (`4s+0.04s`, 30 games/rung):**
  * vs **SF 1600:** `28–1–1` (**95.0%**, Est. **~2112**)
  * vs **SF 2000:** `26–0–4` (**86.7%**, Est. **~2325**)
  * vs **SF 2300:** `24–0–6` (**80.0%**, Est. **~2541**) | Sound Sac Games: `46.67%`
* **A/B (`TalMode` vs `Neutral`, 40 games, `5s+0.05s`):** `0–11–29` (`-319.0 Elo`), pinpointing `stm`-oscillating eval and over-loose fragility overrides.
