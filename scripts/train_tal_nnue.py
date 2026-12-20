"""
OpenMOR Tal-NNUE Research Toolkit.

Provides four standalone CLI workflows for building an aggressive SCReLU NNUE:
  1. `task-vector`: Non-gradient weight-space steering along the Sacrifice - Base vector.
  2. `stream-data`: Stream Zstd-compressed BulletFormat shards from Hugging Face and
                    filter for sharp, decisive middlegame chess (while retaining a
                    small slice of draws and endgames).
  3. `tal-pgn`:     Load (or download) Mikhail Tal's games PGN, pick quiet positions,
                    and rescore them with the local Stockfish binary into BulletFormat.
  4. `finetune`:    Fine-tune a quantized 768x2 -> 1024 -> 1 SCReLU NNUE in PyTorch
                    with per-dataset WDL temperature calibration, base-weight L2
                    anchoring, decisive-game weighting, and overflow-safe int16 export.
"""

# Enable PEP 563 postponed evaluation of type annotations.
from __future__ import annotations

import argparse
import io
import os
import struct
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

# Project directory layout relative to `scripts/train_tal_nnue.py`.
ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "data" / "nets" / "base"
NET_DIR = ROOT / "data" / "nets"
TRAIN_DIR = ROOT / "data" / "train"
STOCKFISH = ROOT / "tools" / "stockfish" / "stockfish" / "stockfish-windows-x86-64-universal.exe"

# Network architecture & integer quantization constants mirrored by the C++ engine:
#   INPUT_SIZE  = 2 colors * 6 piece types (P,N,B,R,Q,K) * 64 squares = 768 features/side.
#   HIDDEN_SIZE = 1024 accumulator neurons per perspective (concatenated width = 2048).
#   QA = 255    : Feature-transformer quantization scale (maps float [0, 1] -> int16 [0, 255]).
#   QB = 64     : Output-weight quantization scale (clamped to [-127, 127] so QA * out_w <=
#                 255 * 127 = 32,385 < 32,767, preventing signed int16 SIMD overflow).
#   SCALE = 400 : Converts unscaled float network output into centipawns.
INPUT_SIZE = 768
HIDDEN_SIZE = 1024
QA = 255
QB = 64
SCALE = 400
# Exact raw binary file size in bytes (all parameters stored sequentially as little-endian int16):
#   ft_w  : 768 * 1024 = 786,432 int16s
#   ft_b  : 1,024        int16s
#   out_w : 1024 * 2   = 2,048   int16s
#   out_b : 1            int16
#   Total : 789,505 int16s * 2 bytes = 1,579,010 bytes (~1.58 MB).
EXPECTED_BYTES = (INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE * 2 + 1) * 2

# 32-byte little-endian BulletFormat `ChessBoard` binary record layout:
#   Offset  Size  Field     Dtype       Description
#   0..7    8 B   occ       <u8         Occupancy bitboard from side-to-move (STM) perspective
#   8..23   16 B  pcs       u1[16]      Up to 32 pieces packed as 4-bit nibbles (2 per byte:
#                                       even index in low nibble, odd index in high nibble),
#                                       ordered by ascending set-bit index of `occ`. Each nibble
#                                       holds `(side << 3) | piece_type` (side: 0=STM, 1=opp;
#                                       piece_type: 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K).
#   24..25  2 B   score     <i2         Search eval in centipawns from STM perspective
#   26      1 B   result    u1          Game outcome from STM perspective (0=loss, 1=draw, 2=win)
#   27      1 B   ksq       u1          STM king square (0..63, rank-flipped if Black to move)
#   28      1 B   opp_ksq   u1          Opponent king square (0..63, from opponent's perspective)
#   29..31  3 B   extra     u1[3]       Reserved padding bytes aligning record to 32 bytes
BULLET_DTYPE = np.dtype(
    [
        ("occ", "<u8"),
        ("pcs", "u1", 16),
        ("score", "<i2"),
        ("result", "u1"),
        ("ksq", "u1"),
        ("opp_ksq", "u1"),
        ("extra", "u1", 3),
    ]
)


def load_nnue_bin(path: Path) -> dict[str, np.ndarray]:
    """Read a raw little-endian int16 NNUE file into a dict of writable NumPy arrays.

    Validates exact byte length (`EXPECTED_BYTES = 1,579,010`) and slices the flat
    int16 stream into `(ft_w, ft_b, out_w, out_b)` using row-major shapes matching
    the C++ engine and PyTorch `nn.EmbeddingBag(768, 1024)`.
    """
    raw = path.read_bytes()
    if len(raw) != EXPECTED_BYTES:
        raise ValueError(f"{path}: expected {EXPECTED_BYTES} bytes, got {len(raw)}")
    # View raw bytes as little-endian signed 16-bit integers without copying yet.
    arr = np.frombuffer(raw, dtype="<i2")
    # Cumulative element offsets: p0 = 786,432; p1 = 787,456; p2 = 789,504; end = 789,505.
    p0 = INPUT_SIZE * HIDDEN_SIZE
    p1 = p0 + HIDDEN_SIZE
    p2 = p1 + HIDDEN_SIZE * 2
    # `.copy()` detaches each slice from the immutable `bytes` buffer so callers can modify freely.
    return {
        "ft_w": arr[:p0].reshape(INPUT_SIZE, HIDDEN_SIZE).copy(),
        "ft_b": arr[p0:p1].copy(),
        "out_w": arr[p1:p2].copy(),
        "out_b": arr[p2 : p2 + 1].copy(),
    }


def save_nnue_bin(path: Path, weights: dict[str, np.ndarray]) -> None:
    """Round, clamp, and serialize NNUE tensors as little-endian int16 binary weights.

    Expects `weights` already scaled into integer quantization units (i.e., `ft_w/ft_b`
    scaled by `QA`, `out_w` by `QB`, and `out_b` by `QA * QB`). Uses round-to-nearest-even
    (`np.rint`) before clipping.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # Clamp feature-transformer tensors and output bias symmetrically to [-32767, 32767]
    # (avoids the asymmetric int16 minimum -32768).
    ft_w = np.clip(np.rint(weights["ft_w"]), -32767, 32767).astype("<i2")
    ft_b = np.clip(np.rint(weights["ft_b"]), -32767, 32767).astype("<i2")
    # Clamp output weights to [-127, 127] so `act * out_w` (max 255 * 127 = 32,385 <= 32,767)
    # stays overflow-free inside signed 16-bit SIMD `mullo_epi16` instructions.
    out_w = np.clip(np.rint(weights["out_w"]), -127, 127).astype("<i2")
    out_b = np.clip(np.rint(weights["out_b"]), -32767, 32767).astype("<i2")
    # Write tensors sequentially in the exact layout expected by `load_nnue_bin` and the C++ engine.
    with path.open("wb") as f:
        f.write(ft_w.tobytes())
        f.write(ft_b.tobytes())
        f.write(out_w.tobytes())
        f.write(out_b.tobytes())
    print(f"Saved quantized NNUE ({path.stat().st_size} bytes) -> {path}")


def cmd_task_vector(alpha: float, out_path: Path) -> None:
    """Apply non-gradient Task-Vector weight steering and export a quantized `.nnue`.

    Defines the Sacrifice task vector as the elementwise difference between a
    sacrifice-oriented net `s` (`feanor.nnue`) and a positional base net `b`
    (`fingolfin.nnue`):
        tau       = s - b
        W_steered = s + alpha * (s - b)

    Key values of `alpha`:
        alpha = -1.0 -> recovers the base net `b`
        alpha =  0.0 -> reproduces `s` unchanged
        alpha >  0.0 -> extrapolates further along the sacrifice direction away from `b`

    Arithmetic runs in `float32` to avoid int16 truncation/overflow before `save_nnue_bin`
    rounds and clamps the result back to int16.
    """
    base = load_nnue_bin(BASE_DIR / "fingolfin.nnue")
    sac = load_nnue_bin(BASE_DIR / "feanor.nnue")
    steered = {}
    for k in ("ft_w", "ft_b", "out_w", "out_b"):
        b = base[k].astype(np.float32)
        s = sac[k].astype(np.float32)
        steered[k] = s + alpha * (s - b)
    save_nnue_bin(out_path, steered)
    print(f"Applied Sacrifice Task Vector (alpha={alpha:+.2f}): W_feanor + alpha*(W_feanor - W_fingolfin)")


def filter_aggressive_chunk(records: np.ndarray, keep_draw_frac: float = 0.08) -> np.ndarray:
    """Vectorized filter retaining sharp, decisive middlegame chess from Bullet records.

    Also retains a controlled fraction of drawn positions (especially imbalanced or sharp
    ones) and endgames so downstream fine-tuning keeps sound endgame and defensive play
    instead of collapsing onto pure middlegame tactics.
    """
    # `records["occ"]` is a strided slice of the 32-byte struct; make it contiguous so
    # `.view(np.uint8)` can reinterpret every uint64 cleanly as 8 raw bytes.
    occ = np.ascontiguousarray(records["occ"])
    # Fast vectorized popcount using a 256-entry lookup table mapping byte value -> # of 1 bits.
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    piece_counts = pop_lut[occ.view(np.uint8).reshape(-1, 8)].sum(axis=1)

    # Unpack 16 bytes of packed 4-bit piece nibbles into shape (N, 32):
    # low nibble (& 0x0F) holds even piece slots; high nibble (>> 4) holds odd slots.
    pcs_bytes = records["pcs"]
    lo = pcs_bytes & 0x0F
    hi = (pcs_bytes >> 4) & 0x0F
    nibbles = np.empty((len(records), 32), dtype=np.uint8)
    nibbles[:, 0::2] = lo
    nibbles[:, 1::2] = hi

    # Mask out trailing zero-padded nibbles beyond each position's true `piece_counts[i]`.
    idx = np.arange(32)[None, :] < piece_counts[:, None]
    pt = nibbles & 0x07            # Bits 0..2: 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K
    side = (nibbles >> 3) & 0x01   # Bit 3:     0=STM, 1=opponent
    # Material lookup in pawn units (indices 6 and 7 padded with 0 for safe indexing).
    val_lut = np.array([1, 3, 3, 5, 9, 0, 0, 0], dtype=np.int16)
    vals = val_lut[pt] * idx.astype(np.int16)
    stm_mat = np.where(side == 0, vals, 0).sum(axis=1)
    opp_mat = np.where(side == 1, vals, 0).sum(axis=1)
    mat_diff = np.abs(stm_mat - opp_mat)
    # Check whether at least one queen (piece code 4) exists among valid piece slots.
    has_queen = ((pt == 4) & idx).any(axis=1)

    scores = np.abs(records["score"])
    res = records["result"]  # 0 = loss, 1 = draw, 2 = win (from STM perspective)

    # Phase and sharpness predicates (positions with < 5 pieces are excluded completely).
    is_middlegame = piece_counts >= 12
    is_endgame = (piece_counts >= 5) & (piece_counts < 12)
    is_sharp = (mat_diff >= 2) | (scores >= 65) | (has_queen & (piece_counts >= 16))
    is_decisive = res != 1

    # Middlegame retention rules:
    #   - 100% of decisive + sharp positions
    #   - 100% of materially imbalanced positions (mat_diff >= 2), including sac draws
    #   -  35% of remaining decisive middlegames (for broader positional coverage)
    #   -  `keep_draw_frac` (default 8%) of sharp drawn middlegames
    keep_mg = is_middlegame & (
        (is_decisive & is_sharp)
        | (mat_diff >= 2)
        | (is_decisive & (np.random.rand(len(records)) < 0.35))
        | ((~is_decisive) & is_sharp & (np.random.rand(len(records)) < keep_draw_frac))
    )
    # Endgame retention rules: 25% of decisive endgames and 4% of drawn endgames to avoid
    # forgetting endgame conversion/drawing fundamentals while prioritizing middlegames.
    keep_eg = is_endgame & (
        (is_decisive & (np.random.rand(len(records)) < 0.25))
        | ((~is_decisive) & (np.random.rand(len(records)) < 0.04))
    )
    keep = keep_mg | keep_eg
    return records[keep]


def cmd_stream_data(target_positions: int, out_path: Path, repo_file: str) -> None:
    """Stream Zstd-compressed BulletFormat shards from Hugging Face and filter on the fly.

    Decompresses HTTP response streams incrementally in 4 MiB chunks so multi-gigabyte
    training archives never need to be stored locally before filtering.
    """
    # Lazy imports keep other subcommands usable without `requests` / `zstandard` installed.
    import requests
    import zstandard as zstd

    out_path.parent.mkdir(parents=True, exist_ok=True)
    shards = [s.strip() for s in repo_file.split(",") if s.strip()]
    print(f"Streaming real Bullet records ({len(shards)} shard(s)) -> target {target_positions:,} sharp positions")

    kept_total = 0
    seen_total = 0

    with out_path.open("wb") as out_f:
        for shard in shards:
            if kept_total >= target_positions:
                break
            url = f"https://huggingface.co/datasets/linrock/bullet-training-data/resolve/main/{shard}"
            print(f"  shard: {url}")
            dctx = zstd.ZstdDecompressor()
            with requests.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                with dctx.stream_reader(resp.raw) as reader:
                    # Carry trailing bytes modulo 32 between reads so records split across
                    # chunk boundaries remain properly aligned.
                    leftover = b""
                    while kept_total < target_positions:
                        chunk = reader.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        buf = leftover + chunk
                        n_rec = len(buf) // 32
                        if n_rec == 0:
                            leftover = buf
                            continue
                        usable = n_rec * 32
                        leftover = buf[usable:]
                        # Zero-copy structured view over the aligned 32-byte records.
                        recs = np.frombuffer(buf[:usable], dtype=BULLET_DTYPE)
                        seen_total += len(recs)
                        filt = filter_aggressive_chunk(recs)
                        if len(filt) > 0:
                            # Truncate the final chunk so output contains at most `target_positions`.
                            need = target_positions - kept_total
                            if len(filt) > need:
                                filt = filt[:need]
                            out_f.write(filt.tobytes())
                            kept_total += len(filt)
                        # Log progress roughly once every 500,000 scanned records.
                        if seen_total % (500_000) < len(recs):
                            print(f"  seen={seen_total:,} kept={kept_total:,} ({100.0*kept_total/max(1,seen_total):.1f}%)")
    print(f"Done streaming! Saved {kept_total:,} real aggressive positions ({out_path.stat().st_size/1e6:.1f} MB) -> {out_path}")


def pack_board_to_bullet(board, score_cp: int, result_u8: int) -> bytes:
    """Serialize a `python-chess` Board, eval, and result into a 32-byte Bullet record.

    Enforces the exact BulletFormat invariants expected by `decode_bullet_batch`:
      - Board coordinates are oriented from STM's perspective via vertical rank flip
        `sq ^ 56` (56 = 0b111000 flips rank bits 3..5 while preserving file bits 0..2).
      - Piece nibbles are written in strictly ascending bit order of `occ`.
      - `opp_ksq` is stored from the opponent's own perspective.
    """
    stm = board.turn
    occ = 0
    pcs_list = []
    # Map python-chess piece types (1=P..6=K) to Bullet 0-based codes (0=P..5=K).
    pt_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
    # Pass 1: build the STM-oriented 64-bit occupancy bitboard.
    for sq in range(64):
        p = board.piece_at(sq)
        if p is None:
            continue
        rel_sq = sq if stm else (sq ^ 56)
        occ |= 1 << rel_sq
    # Pass 2: iterate `rel_sq` 0..63 so `pcs_list` strictly matches ascending set bits in `occ`.
    for rel_sq in range(64):
        if not (occ & (1 << rel_sq)):
            continue
        sq = rel_sq if stm else (rel_sq ^ 56)
        p = board.piece_at(sq)
        # Bit 3 distinguishes side: 0 = STM piece, 8 (0b1000) = opponent piece.
        side_bit = 0 if (p.color == stm) else 8
        pcs_list.append((rel_sq, side_bit | pt_map[p.piece_type]))

    # Pack two 4-bit piece codes per byte (even index -> low nibble, odd index -> high nibble).
    pcs_bytes = bytearray(16)
    for i, (_, code) in enumerate(pcs_list):
        if i % 2 == 0:
            pcs_bytes[i // 2] |= code & 0x0F
        else:
            pcs_bytes[i // 2] |= (code & 0x0F) << 4

    ksq = board.king(stm)
    opp_ksq = board.king(not stm)
    # STM king is flipped when Black is to move; opponent king is flipped when White is to move
    # so each king square is expressed from its own owner's perspective.
    rel_ksq = ksq if stm else (ksq ^ 56)
    rel_opp = (opp_ksq ^ 56) if stm else opp_ksq
    # Clamp centipawn score to [-30000, 30000] to fit safely inside signed int16 (`<h`).
    clamped_score = max(-30000, min(30000, int(score_cp)))
    # `<Q16shBBB3s` = 8 + 16 + 2 + 1 + 1 + 1 + 3 = 32 bytes matching `BULLET_DTYPE`.
    return struct.pack("<Q16shBBB3s", occ, bytes(pcs_bytes), clamped_score, result_u8, rel_ksq, rel_opp, b"\x00\x00\x00")


def _score_fens_worker(args: tuple[list[tuple[str, int]], int]) -> list[bytes]:
    """Multiprocessing worker that analyzes a chunk of FENs with a dedicated Stockfish process."""
    import chess
    import chess.engine

    fens_res, depth = args
    out: list[bytes] = []
    # Spawn one single-threaded Stockfish instance per worker process (32 MB hash each).
    engine = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH))
    engine.configure({"Threads": 1, "Hash": 32})
    try:
        for fen, res_u8 in fens_res:
            b = chess.Board(fen)
            info = engine.analyse(b, chess.engine.Limit(depth=depth))
            # Convert evaluation to STM's POV; forced mates map to +/- (10000 - ply_to_mate).
            sc = info["score"].pov(b.turn).score(mate_score=10000)
            # Filter out extreme/forced-mate scores (|sc| >= 2500 cp) whose sigmoid targets
            # saturate near 0 or 1 and add little nuanced training signal.
            if sc is not None and abs(sc) < 2500:
                out.append(pack_board_to_bullet(b, sc, res_u8))
    finally:
        # Always terminate the child engine process even if an exception occurs mid-chunk.
        engine.quit()
    return out


def cmd_tal_pgn(max_games: int, depth: int, workers: int, out_path: Path, pgn_file: Path | None = None) -> None:
    """Extract quiet middlegame positions from Tal games and rescore them with Stockfish.

    Positions are written to `out_path` as packed 32-byte BulletFormat records combining
    the game's true W/D/L outcome with Stockfish's depth-limited centipawn evaluation.
    """
    import chess.pgn
    import requests

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    # PGN source priority: explicit `--pgn` > local `tal_all.pgn` > downloaded `tal_games.pgn`.
    if pgn_file is not None:
        pgn_path = pgn_file
    elif (TRAIN_DIR / "tal_all.pgn").exists():
        pgn_path = TRAIN_DIR / "tal_all.pgn"
    else:
        pgn_path = TRAIN_DIR / "tal_games.pgn"
        if not pgn_path.exists():
            url = "https://raw.githubusercontent.com/brianerdelyi/ChessPGN/main/Life%20and%20Games%20of%20Mikhail%20Tal.pgn"
            print(f"Downloading Mikhail Tal games -> {pgn_path}")
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            pgn_path.write_bytes(r.content)

    # Collect (FEN, STM-relative result) tasks with a deterministic seed for reproducibility.
    tasks: list[tuple[str, int]] = []
    rng = np.random.default_rng(1337)
    with pgn_path.open("r", encoding="utf-8", errors="replace") as f:
        for g_idx in range(max_games):
            g = chess.pgn.read_game(f)
            if g is None:
                break
            res_str = g.headers.get("Result", "*")
            if res_str not in ("1-0", "0-1", "1/2-1/2"):
                continue
            # Subsample draws to ~12% to bias the rescored set toward decisive attacking games.
            if res_str == "1/2-1/2" and rng.random() > 0.12:
                continue
            moves = list(g.mainline_moves())
            b = g.board()
            for ply, m in enumerate(moves):
                b.push(m)
                nxt = moves[ply + 1] if ply + 1 < len(moves) else None
                # Quiet-position filter: avoid mid-capture/promotion tactical spikes and checks,
                # skip the opening (ply < 12), and require >= 10 pieces on the board.
                quiet_next = nxt is not None and (not b.is_capture(nxt)) and (nxt.promotion is None)
                if ply >= 12 and quiet_next and not b.is_check() and len(b.piece_map()) >= 10:
                    # Convert final PGN result into STM-relative Bullet encoding (2=win, 1=draw, 0=loss).
                    if res_str == "1-0":
                        res_u8 = 2 if b.turn else 0
                    elif res_str == "0-1":
                        res_u8 = 0 if b.turn else 2
                    else:
                        res_u8 = 1
                    tasks.append((b.fen(), res_u8))

    print(f"Rescoring {len(tasks):,} Mikhail Tal positions with Stockfish 19 (depth={depth}, workers={workers})...")
    # Partition tasks into balanced contiguous slices using ceiling division.
    chunk_size = max(1, (len(tasks) + workers - 1) // workers)
    chunks = [(tasks[i : i + chunk_size], depth) for i in range(0, len(tasks), chunk_size)]

    # Dispatch chunks across worker processes and stream packed 32-byte records to disk.
    written = 0
    with out_path.open("wb") as out_f, ProcessPoolExecutor(max_workers=workers) as ex:
        for res_bytes in ex.map(_score_fens_worker, chunks):
            for rec in res_bytes:
                out_f.write(rec)
                written += 1
    print(f"Saved {written:,} Stockfish-rescored Tal positions -> {out_path}")


def decode_bullet_batch(recs: np.ndarray):
    """Vectorized conversion of N BulletFormat records into PyTorch EmbeddingBag inputs.

    Returns:
        (stm_indices, nstm_indices, offsets)
        - `stm_indices`: 1D int64 array of active feature IDs (0..767) from STM's perspective.
        - `nstm_indices`: 1D int64 array of mirrored feature IDs from opponent's perspective.
        - `offsets`: 1D int64 array of length N giving the start index of each record's bag.
    """
    n = len(recs)
    # Reinterpret each contiguous uint64 occupancy word as 8 little-endian bytes, then expand
    # to an (N, 64) bit matrix where column c corresponds to STM-oriented square c (0..63).
    occ_u8 = np.ascontiguousarray(recs["occ"]).view(np.uint8).reshape(n, 8)
    bits = np.unpackbits(occ_u8, axis=1, bitorder="little")
    # `np.nonzero` scans row-major: (record 0 ascending squares, record 1 ascending squares, ...),
    # aligning 1-to-1 with the packed nibbles in `pcs`.
    _, lsb = np.nonzero(bits)
    counts = bits.sum(axis=1, dtype=np.int64)
    # Build exclusive prefix sums [0, c_0, c_0 + c_1, ...] required by `nn.EmbeddingBag`.
    offsets = np.zeros(n, dtype=np.int64)
    if n > 1:
        offsets[1:] = np.cumsum(counts[:-1])

    # Unpack 4-bit piece codes (even slot = low nibble, odd slot = high nibble) and gather
    # only the valid slots (< piece count per record) into a flat 1D vector matching `lsb`.
    pcs_bytes = recs["pcs"]
    nibbles = np.empty((n, 32), dtype=np.uint8)
    nibbles[:, 0::2] = pcs_bytes & 0x0F
    nibbles[:, 1::2] = (pcs_bytes >> 4) & 0x0F
    mask = np.arange(32, dtype=np.int64)[None, :] < counts[:, None]
    codes = nibbles[mask].astype(np.int64)

    pt = codes & 0x07            # Piece type 0..5 (P, N, B, R, Q, K)
    side = (codes >> 3) & 0x01   # Side bit 0=STM, 1=opponent
    lsb = lsb.astype(np.int64)
    # Encode both perspectives into [0, 767] (384 = 6 piece types * 64 squares per color):
    #   STM  : [friendly/enemy] * 384 + pt * 64 + sq
    #   NSTM : swap friendly/enemy (`side ^ 1`) and mirror ranks vertically (`lsb ^ 56`)
    #          so both halves share a single 768 -> 1024 feature transformer symmetrically.
    stm_indices = side * 384 + pt * 64 + lsb
    nstm_indices = (side ^ 1) * 384 + pt * 64 + (lsb ^ 56)
    return stm_indices, nstm_indices, offsets


def cmd_finetune(
    data_specs: list[str],
    base_net: Path,
    out_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    wdl_lambda: float,
    tal_weight: float,
) -> None:
    """Fine-tune a 768x2 -> 1024 -> 1 SCReLU NNUE in PyTorch and export int16 weights.

    Key training components:
      - Per-dataset WDL sigmoid temperature `eval_k` (from `path[@eval_k[@repeat]]` specs)
      - Blended target combining calibrated eval WDL with actual game outcome (`wdl_lambda`)
      - Higher sample weight on decisive games (`tal_weight`) vs draws (`0.65`)
      - Base-weight L2 anchor preventing catastrophic forgetting of the starting network
      - Cosine annealing LR schedule with 5% floor and QAT-like `out_w` range projection
    """
    # Lazy imports keep non-training subcommands fast and free of PyTorch dependency.
    import os
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    # Prefer CUDA GPU when available; otherwise utilize all logical CPU cores.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 12)
    print(f"Fine-tuning OpenMOR NNUE on device={device} (threads={torch.get_num_threads()}, base={base_net.name})")

    # Load one or more Bullet binary files using `path[@eval_k[@repeat]]` spec syntax:
    #   - `eval_k` (default 400.0): dataset-specific sigmoid divisor mapping centipawn evals
    #     to WDL probabilities; prevents scale drift when mixing engines/search depths.
    #   - `repeat` (default 1): integer oversampling multiplier for smaller curated sets.
    arrays = []
    eval_ks = []
    for spec in data_specs:
        parts = spec.split("@")
        p = Path(parts[0])
        k_val = float(parts[1]) if len(parts) >= 2 else 400.0
        rep = int(parts[2]) if len(parts) >= 3 else 1
        if p.exists() and p.stat().st_size > 0:
            arr = np.fromfile(p, dtype=BULLET_DTYPE)
            for _ in range(rep):
                arrays.append(arr)
                eval_ks.append(np.full(len(arr), k_val, dtype=np.float32))
            print(f"  loaded {len(arr):,} x{rep} records from {p.name} (eval_k={k_val:.0f})")
    if not arrays:
        raise RuntimeError("No training data records found!")
    all_recs = np.concatenate(arrays)
    all_ks = np.concatenate(eval_ks)
    rng = np.random.default_rng(42)
    print(f"Total training positions: {len(all_recs):,}")

    # Load the starting quantized `.nnue` weights before dequantizing into float32.
    bw = load_nnue_bin(base_net)

    class SCReLUNet(nn.Module):
        """Dual-perspective SCReLU NNUE mirroring the C++ engine's forward pass.

        Input features (768 per side) -> shared linear accumulator (1024 per side) ->
        SCReLU activation `clamp(x, 0, 1)^2` -> concatenate [STM, NSTM] (2048) ->
        linear output head (1) scaled by `SCALE` (400) to centipawns.
        """

        def __init__(self):
            super().__init__()
            # `EmbeddingBag(..., mode="sum")` sums active feature rows directly, avoiding
            # materializing dense 768-element one-hot vectors for sparse chess boards.
            self.ft = nn.EmbeddingBag(INPUT_SIZE, HIDDEN_SIZE, mode="sum")
            self.ft_bias = nn.Parameter(torch.zeros(HIDDEN_SIZE))
            self.out = nn.Linear(HIDDEN_SIZE * 2, 1)

        def forward(self, stm_idx, stm_off, nstm_idx, nstm_off):
            h_stm = self.ft(stm_idx, stm_off) + self.ft_bias
            h_nstm = self.ft(nstm_idx, nstm_off) + self.ft_bias
            # Squared Clipped ReLU bounds each neuron smoothly to [0, 1].
            a_stm = torch.clamp(h_stm, 0.0, 1.0) ** 2
            a_nstm = torch.clamp(h_nstm, 0.0, 1.0) ** 2
            # STM half always occupies indices [0:1024]; opponent half occupies [1024:2048].
            cat = torch.cat([a_stm, a_nstm], dim=1)
            return self.out(cat).squeeze(-1) * SCALE

    # Dequantize base int16 parameters into float32 model space:
    #   ft_w, ft_b -> divide by QA (255)
    #   out_w      -> divide by QB (64)
    #   out_b      -> divide by QA * QB (16,320), matching the C++ SCReLU rescaling factor
    #                 where `((sum((QA*a)^2 * (QB*w)) / QA) + QA*QB*b) * SCALE / (QA*QB)`
    #                 simplifies algebraically to `(sum(a^2 * w) + b) * SCALE`.
    model = SCReLUNet().to(device)
    with torch.no_grad():
        model.ft.weight.copy_(torch.from_numpy(bw["ft_w"].astype(np.float32) / QA))
        model.ft_bias.copy_(torch.from_numpy(bw["ft_b"].astype(np.float32) / QA))
        model.out.weight.copy_(torch.from_numpy(bw["out_w"].astype(np.float32).reshape(1, -1) / QB))
        model.out.bias.copy_(torch.tensor([float(bw["out_b"][0]) / (QA * QB)], dtype=torch.float32))

    # AdamW with light decoupled weight decay; main regularization comes from base-weight anchoring.
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    # Shuffle once with fixed seed 42 before carving out a ~3.3% held-out validation set
    # clamped to [1,000, 40,000] positions. (Note: if a dataset used `repeat > 1`,
    # duplicated records can appear in both splits because concatenation precedes shuffling.)
    shuf = rng.permutation(len(all_recs))
    all_recs = all_recs[shuf]
    all_ks = all_ks[shuf]
    val_n = min(40_000, max(1_000, len(all_recs) // 30))
    val_recs, val_ks = all_recs[:val_n], all_ks[:val_n]
    train_recs, train_ks = all_recs[val_n:], all_ks[val_n:]
    print(f"Split: train={len(train_recs):,} | val={len(val_recs):,}")

    # Snapshot initial float weights as frozen anchors for L2 regularization during fine-tuning.
    base_ft_w = model.ft.weight.detach().clone()
    base_out_w = model.out.weight.detach().clone()

    # Cosine annealing schedule decaying smoothly from `lr` to `0.05 * lr` over all mini-batches.
    total_steps = epochs * ((len(train_recs) + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=lr * 0.05)

    for ep in range(epochs):
        model.train()
        # Reshuffle training data at the start of every epoch.
        perm = rng.permutation(len(train_recs))
        recs_ep = train_recs[perm]
        ks_ep = train_ks[perm]
        running_loss = 0.0
        batches = 0

        for start in range(0, len(recs_ep), batch_size):
            batch = recs_ep[start : start + batch_size]
            batch_k = torch.from_numpy(ks_ep[start : start + batch_size]).to(device)
            # Decode sparse active feature indices on CPU with vectorized NumPy, then move to device.
            stm_i, nstm_i, off = decode_bullet_batch(batch)

            t_stm_i = torch.from_numpy(stm_i).to(device)
            t_nstm_i = torch.from_numpy(nstm_i).to(device)
            t_off = torch.from_numpy(off).to(device)

            scores = torch.from_numpy(batch["score"].astype(np.float32)).to(device)
            # Map Bullet integer outcomes {0=loss, 1=draw, 2=win} onto WDL space {0.0, 0.5, 1.0}.
            results = torch.from_numpy(batch["result"].astype(np.float32) / 2.0).to(device)

            # Target blending & decisive-game sample weighting:
            #   1) `eval_wdl = sigmoid(scores / batch_k)` converts each eval to [0, 1] using
            #      its dataset's own calibration temperature `batch_k`.
            #   2) Blend soft eval with true game outcome via `wdl_lambda`.
            #   3) Emphasize decisive games (`tal_weight`, default 1.25) over draws (0.65).
            eval_wdl = torch.sigmoid(scores / batch_k)
            target = (1.0 - wdl_lambda) * eval_wdl + wdl_lambda * results
            sample_w = torch.where(results != 0.5, torch.tensor(tal_weight, device=device), torch.tensor(0.65, device=device))

            # Both perspectives share `t_off` because every position has the same piece count on both sides.
            pred_cp = model(t_stm_i, t_off, t_nstm_i, t_off)
            # Map predicted centipawns to WDL space using the engine's fixed SCALE divisor (400.0).
            pred_wdl = torch.sigmoid(pred_cp / 400.0)

            loss_vec = (pred_wdl - target) ** 2
            # Base-weight L2 anchor pulls weights gently toward the starting net so aggressive
            # fine-tuning does not erode general chess strength.
            anchor = 2e-4 * (
                F.mse_loss(model.ft.weight, base_ft_w) + F.mse_loss(model.out.weight, base_out_w)
            )
            loss = (loss_vec * sample_w).mean() + anchor

            optimizer.zero_grad()
            loss.backward()
            # Clip global gradient norm to 1.0 to stabilize updates on sharp tactical batches.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            # QAT-like projection: keep output weights inside [-127/QB, +127/QB] so multiplying
            # by QB at export produces overflow-free int16 values in [-127, 127].
            with torch.no_grad():
                max_w = 127.0 / QB
                model.out.weight.clamp_(-max_w, max_w)

            running_loss += float(loss.item())
            batches += 1

        # Validation pass: compute unweighted mean WDL MSE on held-out positions (no anchor term).
        model.eval()
        val_loss = 0.0
        val_b = 0
        with torch.no_grad():
            for vs in range(0, len(val_recs), batch_size):
                vb = val_recs[vs : vs + batch_size]
                vk = torch.from_numpy(val_ks[vs : vs + batch_size]).to(device)
                v_si, v_ni, v_off = decode_bullet_batch(vb)
                v_pred = model(torch.from_numpy(v_si).to(device), torch.from_numpy(v_off).to(device),
                               torch.from_numpy(v_ni).to(device), torch.from_numpy(v_off).to(device))
                v_sc = torch.from_numpy(vb["score"].astype(np.float32)).to(device)
                v_res = torch.from_numpy(vb["result"].astype(np.float32) / 2.0).to(device)
                v_tgt = (1.0 - wdl_lambda) * torch.sigmoid(v_sc / vk) + wdl_lambda * v_res
                val_loss += float(((torch.sigmoid(v_pred / 400.0) - v_tgt) ** 2).mean().item())
                val_b += 1

        print(f"Epoch {ep+1}/{epochs} | train_loss={running_loss / max(1, batches):.6f} | val_mse={val_loss / max(1, val_b):.6f}")

    # Re-quantize float32 parameters back into integer units (inverse of load scaling) and export.
    with torch.no_grad():
        export_w = {
            "ft_w": model.ft.weight.detach().cpu().numpy() * QA,
            "ft_b": model.ft_bias.detach().cpu().numpy() * QA,
            "out_w": model.out.weight.detach().cpu().numpy().reshape(-1) * QB,
            "out_b": model.out.bias.detach().cpu().numpy() * (QA * QB),
        }
    save_nnue_bin(out_path, export_w)


def main() -> int:
    """Parse subcommand CLI arguments and dispatch to the selected NNUE toolkit workflow."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    # Subcommand 1: non-gradient task-vector weight steering (`s + alpha * (s - b)`).
    p_tv = sub.add_parser("task-vector")
    p_tv.add_argument("--alpha", type=float, default=0.35)
    p_tv.add_argument("--out", type=Path, default=NET_DIR / "openmor_tv.nnue")

    # Subcommand 2: stream & filter BulletFormat `.zst` shards from Hugging Face.
    p_sd = sub.add_parser("stream-data")
    p_sd.add_argument("--positions", type=int, default=2_000_000)
    p_sd.add_argument("--repo-file", default="S1/UHO.pdist.iter-10.bullet.bin.zst")
    p_sd.add_argument("--out", type=Path, default=TRAIN_DIR / "aggressive_bullet.bin")

    # Subcommand 3: extract quiet Tal game positions and rescore via parallel Stockfish workers.
    p_tp = sub.add_parser("tal-pgn")
    p_tp.add_argument("--pgn", type=Path, default=None)
    p_tp.add_argument("--max-games", type=int, default=200)
    p_tp.add_argument("--depth", type=int, default=8)
    p_tp.add_argument("--workers", type=int, default=8)
    p_tp.add_argument("--out", type=Path, default=TRAIN_DIR / "tal_rescored.bin")

    # Subcommand 4: PyTorch fine-tuning of a base SCReLU NNUE with quantized export.
    p_ft = sub.add_parser("finetune")
    p_ft.add_argument("--data", type=str, nargs="+", required=True)
    p_ft.add_argument("--base", type=Path, default=BASE_DIR / "feanor.nnue")
    p_ft.add_argument("--out", type=Path, default=NET_DIR / "openmor_tal.nnue")
    p_ft.add_argument("--epochs", type=int, default=4)
    p_ft.add_argument("--batch-size", type=int, default=8192)
    p_ft.add_argument("--lr", type=float, default=3e-4)
    p_ft.add_argument("--wdl-lambda", type=float, default=0.45)
    p_ft.add_argument("--tal-weight", type=float, default=1.25)

    args = parser.parse_args()
    if args.cmd == "task-vector":
        cmd_task_vector(args.alpha, args.out)
    elif args.cmd == "stream-data":
        cmd_stream_data(args.positions, args.out, args.repo_file)
    elif args.cmd == "tal-pgn":
        cmd_tal_pgn(args.max_games, args.depth, args.workers, args.out, args.pgn)
    elif args.cmd == "finetune":
        cmd_finetune(args.data, args.base, args.out, args.epochs, args.batch_size, args.lr, args.wdl_lambda, args.tal_weight)
    return 0


# Standard script entry point: propagate `main()`'s integer exit status to the OS.
if __name__ == "__main__":
    sys.exit(main())
