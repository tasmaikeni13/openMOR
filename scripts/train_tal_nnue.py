"""
OpenMOR Attacking-NNUE Research and Training Toolkit.

Provides standalone CLI workflows for building an aggressive, sacrificial SCReLU
evaluation network for OpenMOR:
  1. `fetch-pgns`:   Download the curated set of freely available attacking-player
                     PGN archives from PGN Mentor into `data/train/pgn/`.
  2. `process-pgns`: Merge and deduplicate player PGNs, filter to winning games
                     played within the target year window, extract quiet middlegame
                     and early-endgame positions, and rescore them in parallel with
                     Stockfish into 32-byte BulletFormat records plus companion
                     per-record game IDs (for leak-free game-level splitting).
  3. `stream-data`:  Stream Zstd-compressed BulletFormat shards from Hugging Face
                     and retain sharp positions as a broad strength anchor.
  4. `task-vector`:  Non-gradient weight-space steering along (Sacrifice - Base).
  5. `calibrate-k`:  Fit the optimal WDL sigmoid temperature `eval_k` for any
                     BulletFormat dataset by minimizing outcome Brier loss.
  6. `finetune`:     Fine-tune a quantized (768 -> 1024) x 2 -> 1 SCReLU NNUE in
                     PyTorch using ASAM (Adaptive Sharpness-Aware Minimization)
                     wrapped around AdamW, leak-free game-level train/val splits,
                     dual validation tracking (anchor vs style), L2 anchoring to
                     base weights, and overflow-safe int16 binary export.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import os
import re
import struct
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

# Project directory layout resolved relative to `scripts/train_tal_nnue.py`.
ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "data" / "nets" / "base"
NET_DIR = ROOT / "data" / "nets"
TRAIN_DIR = ROOT / "data" / "train"
PGN_ZIP_DIR = TRAIN_DIR / "pgn_zips"
PGN_DIR = TRAIN_DIR / "pgn"
STOCKFISH = ROOT / "tools" / "stockfish" / "stockfish" / "stockfish-windows-x86-64-universal.exe"

# Attacking-player archives available for direct download on PGN Mentor.
# Each entry maps the archive filename stem to explicit lowercase substring tokens
# used to identify that specific player when matching winning PGN headers (avoiding
# cross-player surname collisions such as matching other Polgar sisters for Judit).
ATTACKER_ARCHIVES: dict[str, tuple[str, ...]] = {
    # Romantic & 19th-Century Pioneers
    "DeLaBourdonnais": ("labourdonnais", "bourdonnais"),
    "McDonnell": ("mcdonnell",),
    "Anderssen": ("anderssen",),
    "Morphy": ("morphy",),
    "Zukertort": ("zukertort",),
    "Blackburne": ("blackburne",),
    "Chigorin": ("chigorin",),
    "Pillsbury": ("pillsbury",),
    # Early-to-Mid 20th Century
    "Marshall": ("marshall",),
    "Spielmann": ("spielmann",),
    "Alekhine": ("alekhine",),
    "TorreRepetto": ("torre repetto", "torre, carlos", "carlos torre"),
    "Keres": ("keres",),
    "Bronstein": ("bronstein",),
    "Boleslavsky": ("boleslavsky",),
    "Geller": ("geller",),
    "Kotov": ("kotov",),
    # Golden Age of Attack
    "Tal": ("tal, m", "tal,m"),
    "Fischer": ("fischer",),
    "Spassky": ("spassky",),
    "Stein": ("stein, l", "stein,l"),
    "Larsen": ("larsen",),
    "Ljubojevic": ("ljubojevic",),
    "Polugaevsky": ("polugaevsky",),
    # Late 20th Century Attackers
    "Kasparov": ("kasparov",),
    "PolgarJ": ("polgar, judit", "polgar,ju", "polgar, j"),
    "Shirov": ("shirov",),
    "Morozevich": ("morozevich",),
    "Topalov": ("topalov",),
    "Anand": ("anand",),
    "Ivanchuk": ("ivanchuk",),
    "Short": ("short, n", "short,n"),
    "Nunn": ("nunn, j", "nunn,j"),
    "Timman": ("timman",),
    "Mamedyarov": ("mamedyarov",),
    "Radjabov": ("radjabov",),
    "Grischuk": ("grischuk",),
}

# Network topology and fixed-point quantization constants mirrored by `src/nnue.hpp`:
#   INPUT_SIZE  = 2 colors * 6 piece types * 64 squares = 768 sparse features per side.
#   HIDDEN_SIZE = 1024 accumulator neurons per perspective (2048 concatenated at output).
#   QA = 255    : Feature-transformer quantization scale (float [0, 1] -> int16 [0, 255]).
#   QB = 64     : Output-weight quantization scale (clamped to [-127, 127] so QA * out_w
#                 never exceeds 32,385 < INT16_MAX, avoiding AVX2 mullo_epi16 overflow).
#   SCALE = 400 : Centipawn multiplier applied to the raw scalar output logit.
INPUT_SIZE = 768
HIDDEN_SIZE = 1024
QA = 255
QB = 64
SCALE = 400
# Exact raw little-endian int16 byte count:
#   (768*1024 + 1024 + 1024*2 + 1) * 2 = 1,579,010 bytes.
EXPECTED_BYTES = (INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE * 2 + 1) * 2

# 32-byte little-endian BulletFormat `ChessBoard` binary record layout:
#   0..7    <u8     occ      Occupancy bitboard oriented from side-to-move (STM) POV
#   8..23   u1[16]  pcs      Up to 32 pieces as 4-bit nibbles (low nibble = even slot),
#                            ordered by ascending set bit of `occ`; nibble = (side<<3)|pt
#   24..25  <i2     score    Search evaluation in centipawns from STM POV
#   26      u1      result   Game outcome from STM POV (0=loss, 1=draw, 2=win)
#   27      u1      ksq      STM king square (rank-flipped when Black to move)
#   28      u1      opp_ksq  Opponent king square (from opponent's own perspective)
#   29..31  u1[3]   extra    Reserved padding keeping struct size aligned to 32 bytes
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

_PGN_HEADER_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]\s*$')


def game_ids_sidecar(data_path: Path) -> Path:
    """Return the companion `.games.npy` path storing one uint32 game ID per record."""
    return data_path.with_suffix(data_path.suffix + ".games.npy")


def load_nnue_bin(path: Path) -> dict[str, np.ndarray]:
    """Read a raw little-endian int16 NNUE file into writable NumPy tensor copies."""
    raw = path.read_bytes()
    if len(raw) != EXPECTED_BYTES:
        raise ValueError(f"{path}: expected {EXPECTED_BYTES} bytes, got {len(raw)}")
    arr = np.frombuffer(raw, dtype="<i2")
    p0 = INPUT_SIZE * HIDDEN_SIZE
    p1 = p0 + HIDDEN_SIZE
    p2 = p1 + HIDDEN_SIZE * 2
    return {
        "ft_w": arr[:p0].reshape(INPUT_SIZE, HIDDEN_SIZE).copy(),
        "ft_b": arr[p0:p1].copy(),
        "out_w": arr[p1:p2].copy(),
        "out_b": arr[p2 : p2 + 1].copy(),
    }


def save_nnue_bin(path: Path, weights: dict[str, np.ndarray]) -> None:
    """Round, clamp, and serialize NNUE tensors as little-endian int16 binary weights."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep feature weights/biases and output bias symmetrically within [-32767, 32767].
    ft_w = np.clip(np.rint(weights["ft_w"]), -32767, 32767).astype("<i2")
    ft_b = np.clip(np.rint(weights["ft_b"]), -32767, 32767).astype("<i2")
    # Clamp output weights to [-127, 127] so `255 * out_w` fits safely in signed int16 SIMD.
    out_w = np.clip(np.rint(weights["out_w"]), -127, 127).astype("<i2")
    out_b = np.clip(np.rint(weights["out_b"]), -32767, 32767).astype("<i2")
    with path.open("wb") as f:
        f.write(ft_w.tobytes())
        f.write(ft_b.tobytes())
        f.write(out_w.tobytes())
        f.write(out_b.tobytes())
    print(f"Saved quantized NNUE ({path.stat().st_size:,} bytes) -> {path}")


def cmd_task_vector(alpha: float, out_path: Path) -> None:
    """Apply non-gradient Task-Vector steering: `W = W_feanor + alpha * (W_feanor - W_fingolfin)`."""
    base = load_nnue_bin(BASE_DIR / "fingolfin.nnue")
    sac = load_nnue_bin(BASE_DIR / "feanor.nnue")
    steered = {}
    for k in ("ft_w", "ft_b", "out_w", "out_b"):
        b = base[k].astype(np.float32)
        s = sac[k].astype(np.float32)
        steered[k] = s + alpha * (s - b)
    save_nnue_bin(out_path, steered)
    print(f"Applied Sacrifice Task Vector (alpha={alpha:+.2f})")


def cmd_fetch_pgns(force: bool = False, workers: int = 6) -> None:
    """Download and extract all curated attacking-player archives from PGN Mentor."""
    import requests

    PGN_ZIP_DIR.mkdir(parents=True, exist_ok=True)
    PGN_DIR.mkdir(parents=True, exist_ok=True)

    def fetch_one(stem: str) -> tuple[str, str]:
        zp = PGN_ZIP_DIR / f"{stem}.zip"
        pgn_path = PGN_DIR / f"{stem}.pgn"
        if pgn_path.exists() and not force:
            return stem, f"skip ({pgn_path.stat().st_size:,} B)"
        url = f"https://www.pgnmentor.com/players/{stem}.zip"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (OpenMOR dataset)"}, timeout=60)
        r.raise_for_status()
        zp.write_bytes(r.content)
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            zf.extractall(PGN_DIR)
        return stem, f"ok ({len(r.content):,} B)"

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_one, s): s for s in ATTACKER_ARCHIVES}
        for fut in concurrent.futures.as_completed(futs):
            stem, status = fut.result()
            done += 1
            print(f"  [{done:>2}/{len(ATTACKER_ARCHIVES)}] {stem:<16} {status}")


def filter_aggressive_chunk(records: np.ndarray, keep_draw_frac: float = 0.08) -> np.ndarray:
    """Retain sharp, decisive middlegame Bullet records plus controlled draw/endgame slices.

    Keeping a small slice of draws and endgames prevents the network from forgetting
    endgame conversion, fortress recognition, and defensive drawing technique while
    biasing overall representation capacity toward tactical middlegame play.
    """
    occ = np.ascontiguousarray(records["occ"])
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    piece_counts = pop_lut[occ.view(np.uint8).reshape(-1, 8)].sum(axis=1)

    pcs_bytes = records["pcs"]
    nibbles = np.empty((len(records), 32), dtype=np.uint8)
    nibbles[:, 0::2] = pcs_bytes & 0x0F
    nibbles[:, 1::2] = (pcs_bytes >> 4) & 0x0F

    idx = np.arange(32)[None, :] < piece_counts[:, None]
    pt = nibbles & 0x07
    side = (nibbles >> 3) & 0x01
    val_lut = np.array([1, 3, 3, 5, 9, 0, 0, 0], dtype=np.int16)
    vals = val_lut[pt] * idx.astype(np.int16)
    stm_mat = np.where(side == 0, vals, 0).sum(axis=1)
    opp_mat = np.where(side == 1, vals, 0).sum(axis=1)
    mat_diff = np.abs(stm_mat - opp_mat)
    has_queen = ((pt == 4) & idx).any(axis=1)

    scores = np.abs(records["score"])
    res = records["result"]  # 0=loss, 1=draw, 2=win from STM perspective

    is_middlegame = piece_counts >= 12
    is_endgame = (piece_counts >= 5) & (piece_counts < 12)
    is_sharp = (mat_diff >= 2) | (scores >= 65) | (has_queen & (piece_counts >= 16))
    is_decisive = res != 1

    keep_mg = is_middlegame & (
        (is_decisive & is_sharp)
        | (mat_diff >= 2)
        | (is_decisive & (np.random.rand(len(records)) < 0.35))
        | ((~is_decisive) & is_sharp & (np.random.rand(len(records)) < keep_draw_frac))
    )
    keep_eg = is_endgame & (
        (is_decisive & (np.random.rand(len(records)) < 0.25))
        | ((~is_decisive) & (np.random.rand(len(records)) < 0.04))
    )
    return records[keep_mg | keep_eg]


def cmd_stream_data(target_positions: int, out_path: Path, repo_file: str) -> None:
    """Stream Zstd-compressed BulletFormat shards from Hugging Face and filter on the fly."""
    import requests
    import zstandard as zstd

    out_path.parent.mkdir(parents=True, exist_ok=True)
    shards = [s.strip() for s in repo_file.split(",") if s.strip()]
    print(f"Streaming Bullet records ({len(shards)} shard(s)) -> target {target_positions:,} sharp positions")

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
                        recs = np.frombuffer(buf[:usable], dtype=BULLET_DTYPE)
                        seen_total += len(recs)
                        filt = filter_aggressive_chunk(recs)
                        if len(filt) > 0:
                            need = target_positions - kept_total
                            if len(filt) > need:
                                filt = filt[:need]
                            out_f.write(filt.tobytes())
                            kept_total += len(filt)
                        if seen_total % 500_000 < len(recs):
                            print(f"  seen={seen_total:,} kept={kept_total:,} ({100.0 * kept_total / max(1, seen_total):.1f}%)")
    print(f"Saved {kept_total:,} sharp anchor positions ({out_path.stat().st_size / 1e6:.1f} MB) -> {out_path}")


def pack_board_to_bullet(board, score_cp: int, result_u8: int) -> bytes:
    """Serialize a `python-chess` Board, centipawn score, and outcome into a 32-byte record.

    Maintains the exact BulletFormat coordinate orientation:
      - White-to-move keeps squares as-is; Black-to-move flips ranks via `sq ^ 56`.
      - Piece nibbles follow strictly ascending set-bit order of `occ`.
      - Each king square is stored from its own owner's perspective.
    """
    stm = board.turn
    occ = 0
    pt_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
    for sq in range(64):
        if board.piece_at(sq) is not None:
            rel_sq = sq if stm else (sq ^ 56)
            occ |= 1 << rel_sq

    pcs_bytes = bytearray(16)
    slot = 0
    for rel_sq in range(64):
        if not (occ & (1 << rel_sq)):
            continue
        sq = rel_sq if stm else (rel_sq ^ 56)
        p = board.piece_at(sq)
        side_bit = 0 if (p.color == stm) else 8
        code = (side_bit | pt_map[p.piece_type]) & 0x0F
        if slot % 2 == 0:
            pcs_bytes[slot // 2] |= code
        else:
            pcs_bytes[slot // 2] |= code << 4
        slot += 1

    ksq = board.king(stm)
    opp_ksq = board.king(not stm)
    rel_ksq = ksq if stm else (ksq ^ 56)
    rel_opp = (opp_ksq ^ 56) if stm else opp_ksq
    clamped_score = max(-30000, min(30000, int(score_cp)))
    return struct.pack("<Q16shBBB3s", occ, bytes(pcs_bytes), clamped_score, result_u8, rel_ksq, rel_opp, b"\x00\x00\x00")


def _parse_sf_score(info_line: str) -> int | None:
    """Extract a centipawn score from a raw UCI Stockfish `info` line.

    Maps forced mates to +/-(10000 - min(500, abs(val))) so downstream saturation
    filtering (|cp| < 2500) cleanly skips forced-mate lines.
    """
    toks = info_line.split()
    if "score" not in toks:
        return None
    si = toks.index("score")
    if si + 2 >= len(toks):
        return None
    kind, val_s = toks[si + 1], toks[si + 2]
    try:
        val = int(val_s)
    except ValueError:
        return None
    if kind == "cp":
        return val
    if kind == "mate":
        return (10000 - min(500, abs(val))) if val > 0 else -(10000 - min(500, abs(val)))
    return None


def _encode_fen_to_bullet(fen: str, score_cp: int, result_u8: int) -> bytes:
    """Fast FEN-only BulletFormat packer (avoids `chess.Board` construction overhead).

    Produces byte-identical output to `pack_board_to_bullet`:
      - White-to-move keeps raw square `(rank << 3) | file`; Black-to-move mirrors
        ranks via `sq ^ 56` so both perspectives orient STM at the bottom.
      - Piece nibbles are written in ascending set-bit order of `occ`.
      - Each king square is stored from its own owner's perspective.
    """
    parts = fen.split(" ", 2)
    placement, stm_tok = parts[0], parts[1]
    black_stm = (stm_tok == "b")
    stm_col = 1 if black_stm else 0
    fen_map = {
        "P": (0, 0), "N": (1, 0), "B": (2, 0), "R": (3, 0), "Q": (4, 0), "K": (5, 0),
        "p": (0, 1), "n": (1, 1), "b": (2, 1), "r": (3, 1), "q": (4, 1), "k": (5, 1),
    }

    sq_map = [0] * 64
    occ = 0
    ksq = 0
    opp_ksq = 0
    r, f = 7, 0
    for ch in placement:
        if ch == "/":
            r -= 1
            f = 0
        elif "1" <= ch <= "8":
            f += ord(ch) - 48
        else:
            pt, col = fen_map[ch]
            raw_sq = (r << 3) | f
            rel_sq = (raw_sq ^ 56) if black_stm else raw_sq
            occ |= 1 << rel_sq
            sq_map[rel_sq] = pt | (0 if col == stm_col else 8)
            if pt == 5:
                if col == stm_col:
                    ksq = rel_sq
                else:
                    opp_ksq = rel_sq ^ 56
            f += 1

    pcs_bytes = bytearray(16)
    slot = 0
    bb = occ
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        code = sq_map[sq]
        if (slot & 1) == 0:
            pcs_bytes[slot >> 1] |= code
        else:
            pcs_bytes[slot >> 1] |= code << 4
        slot += 1
        bb ^= lsb

    clamped = max(-30000, min(30000, int(score_cp)))
    return struct.pack("<Q16shBBB3s", occ, bytes(pcs_bytes), clamped, result_u8, ksq, opp_ksq, b"\x00\x00\x00")


def _score_games_worker_raw(args: tuple[list[tuple[int, list[tuple[str, int]]]], int, int]) -> tuple[bytes, np.ndarray]:
    """Raw-pipe Stockfish worker that scores games sequentially to maximize TT reuse.

    Using raw UCI stdin/stdout pipes instead of `python-chess` engine wrappers removes
    per-line regex overhead, and keeping positions grouped by game lets Stockfish's
    transposition table reuse evaluations across consecutive plies.
    """
    import subprocess

    games_slice, depth, hash_mb = args
    buf = bytearray()
    gids: list[int] = []
    proc = subprocess.Popen(
        [str(STOCKFISH)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(f"uci\nsetoption name Threads value 1\nsetoption name Hash value {hash_mb}\nisready\n")
    proc.stdin.flush()
    for ln in proc.stdout:
        if ln.strip() == "readyok":
            break
    try:
        for gid, plist in games_slice:
            for fen, res_u8 in plist:
                proc.stdin.write(f"position fen {fen}\ngo depth {depth}\n")
                proc.stdin.flush()
                last_cp: int | None = None
                for ln in proc.stdout:
                    if ln.startswith("info ") and " score " in ln:
                        sc = _parse_sf_score(ln)
                        if sc is not None:
                            last_cp = sc
                    elif ln.startswith("bestmove "):
                        break
                if last_cp is not None and abs(last_cp) < 2500:
                    buf.extend(_encode_fen_to_bullet(fen, last_cp, res_u8))
                    gids.append(gid)
    finally:
        try:
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
    return bytes(buf), np.asarray(gids, dtype=np.uint32)


def _score_fens_worker(args: tuple[list[tuple[str, int, int]], int]) -> tuple[bytes, np.ndarray]:
    """Multiprocessing worker that rescores a slice of `(fen, result_u8, game_id)` tuples.

    Each worker owns one isolated single-threaded Stockfish process with a 32 MB hash
    table so parallel workers never contend on locks or shared memory. Positions with
    forced mates or extreme saturated evaluations (|cp| >= 2500) are discarded because
    their sigmoid WDL targets flatten near 0 or 1 and carry little calibration signal.
    """
    import chess
    import chess.engine

    items, depth = args
    buf = bytearray()
    gids: list[int] = []
    engine = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH))
    engine.configure({"Threads": 1, "Hash": 32})
    try:
        limit = chess.engine.Limit(depth=depth)
        for fen, res_u8, gid in items:
            b = chess.Board(fen)
            info = engine.analyse(b, limit)
            sc = info["score"].pov(b.turn).score(mate_score=10000)
            if sc is not None and abs(sc) < 2500:
                buf.extend(pack_board_to_bullet(b, sc, res_u8))
                gids.append(gid)
    finally:
        engine.quit()
    return bytes(buf), np.asarray(gids, dtype=np.uint32)


def _header_matches_tokens(player_header: str, tokens: tuple[str, ...]) -> bool:
    """Return True if a PGN player name header matches an identifying token for an attacker.

    Uses `startswith` for comma-formatted tokens (e.g., `stein, l`, `tal, m`, `short, n`)
    so surnames that appear as suffixes of unrelated names (such as `Bernstein, L` or
    `Rubinstein, L`) can never produce false matches. Full-name tokens without a comma
    fall back to substring matching to catch headers like `Torre Repetto Carlos (MEX)`.
    """
    low = player_header.strip().lower()
    for tok in tokens:
        if "," in tok:
            if low.startswith(tok):
                return True
        elif tok in low:
            return True
    return False


def _is_attacker_win(winner_header: str, archive_stem: str) -> bool:
    """Verify the winner of a decisive game belongs to our curated attacking roster.

    Checks the archive owner's tokens first (fast path), then falls back to all other
    rostered attackers so games between two listed legends are always preserved cleanly.
    """
    own = ATTACKER_ARCHIVES.get(archive_stem)
    if own and _header_matches_tokens(winner_header, own):
        return True
    for tokens in ATTACKER_ARCHIVES.values():
        if _header_matches_tokens(winner_header, tokens):
            return True
    return False


def cmd_process_pgns(
    pgn_dir: Path,
    out_path: Path,
    depth: int,
    workers: int,
    max_year: int,
    results_mode: str,
    max_pos_per_game: int,
    min_ply: int,
    seed: int,
    limit_games: int,
) -> None:
    """Merge, deduplicate, filter, extract quiet positions, and rescore player PGNs.

    Game-level filtering:
      - `wins-only` (default): strictly decisive games (`1-0` / `0-1`) won by a player
        in `ATTACKER_ARCHIVES`. Excludes all draws, unfinished games, and games where
        a listed attacker lost to an unlisted opponent. Because every retained position
        is labeled from side-to-move's perspective, each winning game still supplies
        balanced win (STM = winner) and loss (STM = loser) targets for NNUE training.
      - `wins-draws`: winning games plus draws.
      - `all`: all completed games (`1-0`, `0-1`, `1/2-1/2`).

    Sidecar output:
      Writes `<out_path>.games.npy` alongside `<out_path>` so `finetune` can split
      strictly by `game_id` with zero same-game leakage between train and validation.
    """
    import chess.pgn

    if not STOCKFISH.exists():
        raise FileNotFoundError(f"Stockfish binary not found at {STOCKFISH}")

    pgn_files = sorted(pgn_dir.glob("*.pgn"))
    if not pgn_files:
        raise FileNotFoundError(f"No .pgn files found in {pgn_dir}")

    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    seen_sigs: set[bytes] = set()
    tasks: list[tuple[str, int, int]] = []
    per_player_games: Counter[str] = Counter()

    stats = Counter()
    next_gid = 0

    for pgn_path in pgn_files:
        stem = pgn_path.stem
        raw = pgn_path.read_text(encoding="utf-8", errors="replace")
        chunks = re.split(r"(?=\[Event )", raw)
        for ch in chunks:
            if not ch.strip().startswith("[Event "):
                continue
            stats["raw_games"] += 1
            parts = re.split(r"\r?\n\r?\n", ch.strip(), maxsplit=1)
            hdr_txt = parts[0]
            body = parts[1] if len(parts) > 1 else ""
            hdrs: dict[str, str] = {}
            for line in hdr_txt.splitlines():
                m = _PGN_HEADER_RE.match(line.strip())
                if m:
                    hdrs[m.group(1)] = m.group(2)

            res_str = hdrs.get("Result", "*")
            if res_str not in ("1-0", "0-1", "1/2-1/2"):
                stats["skip_unfinished"] += 1
                continue
            if results_mode == "wins-only" and res_str == "1/2-1/2":
                stats["skip_draw"] += 1
                continue

            # Parse calendar year for optional pre-engine cutoff (`max_year > 0`).
            yr_m = re.match(r"(\d{4})", hdrs.get("Date", ""))
            yr = int(yr_m.group(1)) if yr_m else None
            if max_year > 0 and (yr is None or yr > max_year):
                stats["skip_year"] += 1
                continue

            winner_hdr = hdrs.get("White", "") if res_str == "1-0" else hdrs.get("Black", "")
            if results_mode in ("wins-only", "wins-draws") and res_str in ("1-0", "0-1"):
                if not _is_attacker_win(winner_hdr, stem):
                    stats["skip_loss"] += 1
                    continue

            # Deduplicate identical games shared across two attacking players' archives.
            sig_body = re.sub(r"\{[^}]*\}", "", body)
            sig_body = re.sub(r"\s+", " ", sig_body).strip()
            sig = hashlib.blake2b(f"{yr}|{sig_body}".encode("utf-8", "ignore"), digest_size=12).digest()
            if sig in seen_sigs:
                stats["skip_dup"] += 1
                continue
            seen_sigs.add(sig)

            # Parse mainline moves and harvest quiet positions free of immediate tactical noise.
            game = chess.pgn.read_game(io.StringIO(ch))
            if game is None:
                stats["skip_parse"] += 1
                continue
            moves = list(game.mainline_moves())
            if len(moves) < min_ply + 4:
                stats["skip_short"] += 1
                continue

            b = game.board()
            game_fens: list[tuple[str, int]] = []
            for ply, mv in enumerate(moves):
                b.push(mv)
                nxt = moves[ply + 1] if ply + 1 < len(moves) else None
                # Quiet-position filter: skip opening book plies, checks, capture/promo spikes,
                # and trivial tablebase endgames with fewer than 10 pieces.
                quiet_next = nxt is not None and (not b.is_capture(nxt)) and (nxt.promotion is None)
                if ply >= min_ply and quiet_next and not b.is_check() and len(b.piece_map()) >= 10:
                    if res_str == "1-0":
                        res_u8 = 2 if b.turn else 0
                    elif res_str == "0-1":
                        res_u8 = 0 if b.turn else 2
                    else:
                        res_u8 = 1
                    game_fens.append((b.fen(), res_u8))

            if not game_fens:
                stats["skip_empty"] += 1
                continue

            # Optional per-game position cap keeps long maneuvering games from dominating
            # over crisp tactical miniatures during training.
            if max_pos_per_game > 0 and len(game_fens) > max_pos_per_game:
                picks = sorted(rng.choice(len(game_fens), size=max_pos_per_game, replace=False).tolist())
                game_fens = [game_fens[idx] for idx in picks]

            gid = next_gid
            next_gid += 1
            for fen, res_u8 in game_fens:
                tasks.append((fen, res_u8, gid))
            stats["kept_games"] += 1
            per_player_games[stem] += 1

            if limit_games > 0 and stats["kept_games"] >= limit_games:
                break
        if limit_games > 0 and stats["kept_games"] >= limit_games:
            break

    extract_s = time.perf_counter() - t_start
    print(f"=== PGN Extraction Summary ({extract_s:.1f}s) ===")
    print(f"  raw_games={stats['raw_games']:,} | kept_games={stats['kept_games']:,} | positions={len(tasks):,}")
    print(
        f"  skipped: draws={stats['skip_draw']:,}, losses={stats['skip_loss']:,}, "
        f"dups={stats['skip_dup']:,}, year={stats['skip_year']:,}, short/parse={stats['skip_short']+stats['skip_parse']+stats['skip_empty']:,}"
    )
    print(f"  top archives: {', '.join(f'{k}:{v}' for k, v in per_player_games.most_common(10))}")
    if not tasks:
        raise RuntimeError("No positions extracted after filtering.")

    # Shuffle task order so chunk runtimes remain balanced across Stockfish workers.
    perm = rng.permutation(len(tasks))
    shuffled_tasks = [tasks[i] for i in perm]
    del tasks

    # Partition into modest chunks (~1,200 positions) so progress and ETA update smoothly.
    chunk_size = max(200, min(1500, (len(shuffled_tasks) + workers * 8 - 1) // (workers * 8)))
    chunks = [(shuffled_tasks[i : i + chunk_size], depth) for i in range(0, len(shuffled_tasks), chunk_size)]
    print(f"Rescoring {len(shuffled_tasks):,} positions with Stockfish (depth={depth}, workers={workers}, chunks={len(chunks)})...", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    gid_path = game_ids_sidecar(out_path)
    t_sf = time.perf_counter()
    written = 0
    processed = 0
    all_gids: list[np.ndarray] = []

    with out_path.open("wb") as out_f, concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for chunk_idx, (raw_bytes, gids_arr) in enumerate(ex.map(_score_fens_worker, chunks), start=1):
            out_f.write(raw_bytes)
            all_gids.append(gids_arr)
            written += len(gids_arr)
            processed += len(chunks[chunk_idx - 1][0])
            if chunk_idx == 1 or chunk_idx % max(1, len(chunks) // 20) == 0 or chunk_idx == len(chunks):
                elapsed = max(0.001, time.perf_counter() - t_sf)
                rate = processed / elapsed
                eta = (len(shuffled_tasks) - processed) / max(1.0, rate)
                print(
                    f"  [{chunk_idx:>3}/{len(chunks)}] processed={processed:,}/{len(shuffled_tasks):,} "
                    f"kept={written:,} | {rate:,.0f} pos/s | ETA {eta:.0f}s",
                    flush=True,
                )

    gids_full = np.concatenate(all_gids) if all_gids else np.empty(0, dtype=np.uint32)
    np.save(gid_path, gids_full)
    # Verify exact record-count parity between binary records and game-ID sidecar.
    recs_on_disk = out_path.stat().st_size // 32
    assert recs_on_disk == len(gids_full), f"Record mismatch: {recs_on_disk} vs {len(gids_full)}"
    print(f"Saved {written:,} rescored winning-game positions ({out_path.stat().st_size / 1e6:.1f} MB) -> {out_path}")
    print(f"Saved game ID sidecar ({len(gids_full):,} entries, {stats['kept_games']:,} games) -> {gid_path}")


def fit_eval_k(path: Path, sample_limit: int = 200_000) -> float:
    """Fit WDL sigmoid divisor `k` minimizing MSE between `sigmoid(score / k)` and game result.

    Different engines and search depths calibrate centipawn values differently; fitting
    `k` puts every dataset on the same probability scale before blending with `wdl_lambda`.
    """
    recs = np.fromfile(path, dtype=BULLET_DTYPE)
    if len(recs) > sample_limit:
        rng = np.random.default_rng(7)
        recs = recs[rng.choice(len(recs), size=sample_limit, replace=False)]
    sc = recs["score"].astype(np.float64)
    res = recs["result"].astype(np.float64) / 2.0

    best_k = 400.0
    best_mse = float("inf")
    for k in np.linspace(120.0, 700.0, 117):
        p = 1.0 / (1.0 + np.exp(-np.clip(sc / k, -20.0, 20.0)))
        mse = float(np.mean((p - res) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_k = float(k)
    print(f"Calibrated eval_k for {path.name}: k={best_k:.1f} (eval-vs-outcome MSE={best_mse:.6f}, n={len(recs):,})")
    return best_k


def decode_bullet_batch(recs: np.ndarray):
    """Vectorized decode of N BulletFormat records into PyTorch EmbeddingBag tensors."""
    n = len(recs)
    occ_u8 = np.ascontiguousarray(recs["occ"]).view(np.uint8).reshape(n, 8)
    bits = np.unpackbits(occ_u8, axis=1, bitorder="little")
    _, lsb = np.nonzero(bits)
    counts = bits.sum(axis=1, dtype=np.int64)
    offsets = np.zeros(n, dtype=np.int64)
    if n > 1:
        offsets[1:] = np.cumsum(counts[:-1])

    pcs_bytes = recs["pcs"]
    nibbles = np.empty((n, 32), dtype=np.uint8)
    nibbles[:, 0::2] = pcs_bytes & 0x0F
    nibbles[:, 1::2] = (pcs_bytes >> 4) & 0x0F
    mask = np.arange(32, dtype=np.int64)[None, :] < counts[:, None]
    codes = nibbles[mask].astype(np.int64)

    pt = codes & 0x07
    side = (codes >> 3) & 0x01
    lsb = lsb.astype(np.int64)
    # Shared 768 -> 1024 feature transformer:
    #   STM  : [friendly/enemy] * 384 + piece_type * 64 + square
    #   NSTM : flip color (`side ^ 1`) and mirror rank (`square ^ 56`)
    stm_indices = side * 384 + pt * 64 + lsb
    nstm_indices = (side ^ 1) * 384 + pt * 64 + (lsb ^ 56)
    return stm_indices, nstm_indices, offsets


class ASAM:
    """Adaptive Sharpness-Aware Minimization (ASAM) optimizer wrapper.

    Plain SAM perturbs parameters isotropically inside an L2 ball of radius `rho`.
    Because our SCReLU NNUE mixes heterogeneous layers — 786,432 sparse feature
    rows (many small or rarely active), 1,024 feature biases, 2,048 dense output
    weights clamped near +/-2, and a tiny scalar output bias — isotropic noise can
    disproportionately disturb small or sparse weights.

    ASAM fixes this by scaling the neighborhood elementwise by `T_w = diag(|w| + eta)`:
        max_{|| T_w^{-1} eps ||_2 <= rho} L(w + eps)
    Solving the first-order Taylor expansion gives the closed-form ascent step:
        eps* = rho * (T_w^2 * g) / (|| T_w * g ||_2 + 1e-12)

    Each training batch therefore executes two forward/backward passes:
      1. `first_step()`:  save exact weights `w`, step adversarially to `w + eps*`.
      2. `second_step()`: evaluate gradient at the perturbed point `w + eps*`,
                          restore the saved weights `w`, and apply the base optimizer
                          update (AdamW) using the flatness-seeking gradient.
    """

    def __init__(self, params, base_optimizer, rho: float = 0.12, eta: float = 0.01, adaptive: bool = True):
        self.base_optimizer = base_optimizer
        self.rho = float(rho)
        self.eta = float(eta)
        self.adaptive = bool(adaptive)
        self.params = [p for p in params if p.requires_grad]
        self._saved: dict[int, object] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients on all parameters managed by the wrapped optimizer."""
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def _grad_norm(self):
        """Compute the global scaled gradient norm `|| T_w * g ||_2` across all tensors."""
        import torch

        norms = []
        for p in self.params:
            if p.grad is None:
                continue
            scale = (torch.abs(p) + self.eta) if self.adaptive else 1.0
            norms.append((scale * p.grad).norm(p=2))
        if not norms:
            return None
        return torch.norm(torch.stack(norms), p=2)

    def first_step(self) -> None:
        """Snapshot exact weights and move to the worst-case neighbor `w + eps*`."""
        import torch

        with torch.no_grad():
            gnorm = self._grad_norm()
            if gnorm is None:
                return
            scale_factor = self.rho / (gnorm + 1e-12)
            for p in self.params:
                if p.grad is None:
                    continue
                self._saved[id(p)] = p.data.clone()
                if self.adaptive:
                    t_w = torch.abs(p) + self.eta
                    eps = (t_w * t_w) * p.grad * scale_factor
                else:
                    eps = p.grad * scale_factor
                p.add_(eps)
        self.zero_grad()

    def second_step(self) -> None:
        """Restore exact pre-perturbation weights and apply the base optimizer update."""
        import torch

        with torch.no_grad():
            for p in self.params:
                old = self._saved.pop(id(p), None)
                if old is not None:
                    p.data.copy_(old)
        self.base_optimizer.step()


def _load_and_split_spec(spec: str, rng: np.random.Generator, val_frac: float = 0.05):
    """Load `path[@eval_k[@repeat]]` and split cleanly BEFORE repeating.

    Supported `eval_k` values:
      - numeric float (e.g. `400`, `285`): use directly.
      - `auto`: fit the WDL sigmoid temperature directly on the dataset.

    If a companion `.games.npy` file exists, splitting operates on unique game IDs so
    no two positions from the same game ever straddle train and validation. Validation
    records are never duplicated even when `repeat > 1`.
    """
    parts = spec.split("@")
    path = Path(parts[0])
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Training data missing or empty: {path}")

    k_raw = parts[1] if len(parts) >= 2 else "400"
    k_val = fit_eval_k(path) if k_raw.lower() == "auto" else float(k_raw)
    repeat = int(parts[2]) if len(parts) >= 3 else 1
    if repeat < 1:
        raise ValueError(f"repeat must be >= 1, got {repeat} in {spec}")

    recs = np.fromfile(path, dtype=BULLET_DTYPE)
    gid_path = game_ids_sidecar(path)
    if gid_path.exists():
        gids = np.load(gid_path)
        assert len(gids) == len(recs), f"Sidecar mismatch for {path}: {len(gids)} vs {len(recs)}"
        unique_gids = np.unique(gids)
        perm_g = rng.permutation(unique_gids)
        n_val_g = max(1, min(len(unique_gids) // 5, int(round(len(unique_gids) * val_frac))))
        val_gids = set(perm_g[:n_val_g].tolist())
        is_val = np.fromiter((int(g) in val_gids for g in gids), dtype=bool, count=len(gids))
        split_kind = f"game-level ({n_val_g:,}/{len(unique_gids):,} games in val)"
    else:
        n_val = min(30_000, max(1_000, int(round(len(recs) * min(val_frac, 0.03)))))
        perm = rng.permutation(len(recs))
        is_val = np.zeros(len(recs), dtype=bool)
        is_val[perm[:n_val]] = True
        split_kind = f"position-level ({n_val:,} held-out)"

    val_recs = recs[is_val]
    tr_base = recs[~is_val]
    tr_recs = np.concatenate([tr_base] * repeat) if repeat > 1 else tr_base
    val_ks = np.full(len(val_recs), k_val, dtype=np.float32)
    tr_ks = np.full(len(tr_recs), k_val, dtype=np.float32)
    is_style = gid_path.exists()

    print(
        f"  loaded {path.name}: total={len(recs):,} | train={len(tr_base):,} x{repeat} ({len(tr_recs):,}) "
        f"| val={len(val_recs):,} | eval_k={k_val:.1f} | {split_kind}"
    )
    return path.name, tr_recs, tr_ks, val_recs, val_ks, is_style


def verify_decoder_parity(recs: np.ndarray, bw: dict[str, np.ndarray], device) -> None:
    """Assert Python float32 SCReLU forward matches exact quantized int16/int64 inference.

    Runs a 16-record sample through both the PyTorch `EmbeddingBag` model and an
    explicit integer simulation of OpenMOR's C++ evaluator (`src/nnue.cpp`), failing
    fast if `max_abs_err >= 2.0` cp so index, flip, or scaling bugs cannot slip into training.
    """
    import torch
    import torch.nn as nn

    sub = recs[:16]
    si, ni, off = decode_bullet_batch(sub)
    ft_w, ft_b, out_w, out_b = bw["ft_w"], bw["ft_b"], bw["out_w"], bw["out_b"]

    ft = nn.EmbeddingBag(INPUT_SIZE, HIDDEN_SIZE, mode="sum").to(device)
    bias = torch.from_numpy(ft_b.astype(np.float32) / QA).to(device)
    ow = torch.from_numpy(out_w.astype(np.float32) / QB).to(device)
    ob = float(out_b[0]) / (QA * QB)
    with torch.no_grad():
        ft.weight.copy_(torch.from_numpy(ft_w.astype(np.float32) / QA).to(device))
        t_off = torch.from_numpy(off).to(device)
        hs = ft(torch.from_numpy(si).to(device), t_off) + bias
        hn = ft(torch.from_numpy(ni).to(device), t_off) + bias
        a_s = torch.clamp(hs, 0.0, 1.0) ** 2
        a_n = torch.clamp(hn, 0.0, 1.0) ** 2
        fl = (((a_s * ow[:HIDDEN_SIZE]).sum(dim=1) + (a_n * ow[HIDDEN_SIZE:]).sum(dim=1) + ob) * SCALE).cpu().numpy()

    max_err = 0.0
    for r in range(len(sub)):
        s_idx = int(off[r])
        e_idx = int(off[r + 1]) if r + 1 < len(off) else len(si)
        acc_s = ft_b.astype(np.int32).copy()
        acc_n = ft_b.astype(np.int32).copy()
        for k in range(s_idx, e_idx):
            acc_s += ft_w[si[k]]
            acc_n += ft_w[ni[k]]
        as_q = np.clip(acc_s, 0, QA).astype(np.int64) ** 2
        an_q = np.clip(acc_n, 0, QA).astype(np.int64) ** 2
        raw = int((as_q * out_w[:HIDDEN_SIZE]).sum() + (an_q * out_w[HIDDEN_SIZE:]).sum())
        biased = raw + int(out_b[0]) * QA
        i_cp = (biased * SCALE) / (QA * QA * QB)
        max_err = max(max_err, abs(float(fl[r]) - i_cp))
    print(f"Parity check (float32 vs exact int16 SCReLU): max_abs_err={max_err:.3f} cp")
    assert max_err < 2.0, f"SCReLU decoder/model parity error too large: {max_err}"


def cmd_finetune(
    data_specs: list[str],
    base_net: Path,
    out_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    wdl_lambda: float,
    tal_weight: float,
    draw_weight: float,
    anchor_weight: float,
    opt_mode: str,
    rho: float,
    eta: float,
) -> None:
    """Fine-tune a (768 -> 1024) x 2 -> 1 SCReLU NNUE with ASAM/SAM/AdamW and dual validation."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 12)
    print(
        f"Fine-tuning OpenMOR NNUE on device={device} | base={base_net.name} | "
        f"opt={opt_mode} (rho={rho}, eta={eta}) | lr={lr} | anchor={anchor_weight}"
    )

    tr_rec_list, tr_k_list = [], []
    tr_style_flags = []
    val_groups: list[tuple[str, np.ndarray, np.ndarray, bool]] = []

    for spec in data_specs:
        name, tr_r, tr_k, val_r, val_k, is_style = _load_and_split_spec(spec, rng)
        tr_rec_list.append(tr_r)
        tr_k_list.append(tr_k)
        tr_style_flags.append(np.full(len(tr_r), 1 if is_style else 0, dtype=np.uint8))
        val_groups.append((name, val_r, val_k, is_style))

    train_recs = np.concatenate(tr_rec_list)
    train_ks = np.concatenate(tr_k_list)
    train_is_style = np.concatenate(tr_style_flags)
    print(
        f"Total train={len(train_recs):,} "
        f"(style={int(train_is_style.sum()):,}, anchor={int((1 - train_is_style).sum()):,})"
    )

    bw = load_nnue_bin(base_net)
    # Fail fast before training if decoding, mirroring, or quantization scaling drifts.
    verify_decoder_parity(train_recs, bw, device)

    class SCReLUNet(nn.Module):
        """Dual-perspective SCReLU NNUE mirroring OpenMOR's C++ forward pass."""

        def __init__(self):
            super().__init__()
            self.ft = nn.EmbeddingBag(INPUT_SIZE, HIDDEN_SIZE, mode="sum")
            self.ft_bias = nn.Parameter(torch.zeros(HIDDEN_SIZE))
            self.out = nn.Linear(HIDDEN_SIZE * 2, 1)

        def forward(self, stm_idx, stm_off, nstm_idx, nstm_off):
            h_stm = self.ft(stm_idx, stm_off) + self.ft_bias
            h_nstm = self.ft(nstm_idx, nstm_off) + self.ft_bias
            a_stm = torch.clamp(h_stm, 0.0, 1.0) ** 2
            a_nstm = torch.clamp(h_nstm, 0.0, 1.0) ** 2
            return self.out(torch.cat([a_stm, a_nstm], dim=1)).squeeze(-1) * SCALE

    model = SCReLUNet().to(device)
    with torch.no_grad():
        model.ft.weight.copy_(torch.from_numpy(bw["ft_w"].astype(np.float32) / QA))
        model.ft_bias.copy_(torch.from_numpy(bw["ft_b"].astype(np.float32) / QA))
        model.out.weight.copy_(torch.from_numpy(bw["out_w"].astype(np.float32).reshape(1, -1) / QB))
        model.out.bias.copy_(torch.tensor([float(bw["out_b"][0]) / (QA * QB)], dtype=torch.float32))

    # Freeze base parameters as L2 anchors across every layer to prevent forgetting
    # general chess calibration while shifting toward attacking sacrifices.
    base_ft_w = model.ft.weight.detach().clone()
    base_ft_b = model.ft_bias.detach().clone()
    base_out_w = model.out.weight.detach().clone()
    base_out_b = model.out.bias.detach().clone()

    # Use weight_decay=0.0 because L2 regularization anchors explicitly toward the
    # pretrained base network instead of shrinking weights toward zero.
    base_opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sam_opt: ASAM | None = None
    if opt_mode in ("asam", "sam"):
        sam_opt = ASAM(model.parameters(), base_opt, rho=rho, eta=eta, adaptive=(opt_mode == "asam"))

    total_steps = epochs * ((len(train_recs) + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(base_opt, T_max=max(1, total_steps), eta_min=lr * 0.05)

    def eval_group(recs: np.ndarray, ks: np.ndarray) -> float:
        """Compute unweighted WDL MSE on one held-out validation split."""
        model.eval()
        loss_sum = 0.0
        n_total = 0
        with torch.no_grad():
            for vs in range(0, len(recs), batch_size):
                vb = recs[vs : vs + batch_size]
                vk = torch.from_numpy(ks[vs : vs + batch_size]).to(device)
                v_si, v_ni, v_off = decode_bullet_batch(vb)
                v_pred = model(
                    torch.from_numpy(v_si).to(device),
                    torch.from_numpy(v_off).to(device),
                    torch.from_numpy(v_ni).to(device),
                    torch.from_numpy(v_off).to(device),
                )
                v_sc = torch.from_numpy(vb["score"].astype(np.float32)).to(device)
                v_res = torch.from_numpy(vb["result"].astype(np.float32) / 2.0).to(device)
                v_tgt = (1.0 - wdl_lambda) * torch.sigmoid(v_sc / vk) + wdl_lambda * v_res
                err = (torch.sigmoid(v_pred / 400.0) - v_tgt) ** 2
                loss_sum += float(err.sum().item())
                n_total += len(vb)
        return loss_sum / max(1, n_total)

    def compute_batch_loss(t_si, t_ni, t_off, scores, results, batch_k):
        """Evaluate weighted WDL MSE plus base-weight L2 anchoring."""
        eval_wdl = torch.sigmoid(scores / batch_k)
        target = (1.0 - wdl_lambda) * eval_wdl + wdl_lambda * results
        sample_w = torch.where(
            results != 0.5,
            torch.tensor(tal_weight, device=device),
            torch.tensor(draw_weight, device=device),
        )
        pred_cp = model(t_si, t_off, t_ni, t_off)
        pred_wdl = torch.sigmoid(pred_cp / 400.0)
        data_loss = (((pred_wdl - target) ** 2) * sample_w).mean()
        anchor = anchor_weight * (
            F.mse_loss(model.ft.weight, base_ft_w)
            + F.mse_loss(model.ft_bias, base_ft_b)
            + F.mse_loss(model.out.weight, base_out_w)
            + F.mse_loss(model.out.bias, base_out_b)
        )
        return data_loss + anchor

    # Baseline metrics before fine-tuning starts so improvement on each split is clear.
    base_vals = {name: eval_group(vr, vk) for name, vr, vk, _ in val_groups}
    base_anchor = [v for (n, _, _, is_s), v in zip(val_groups, base_vals.values()) if not is_s]
    base_style = [v for (n, _, _, is_s), v in zip(val_groups, base_vals.values()) if is_s]
    if base_anchor and base_style:
        best_score = 0.5 * float(np.mean(base_anchor)) + 0.5 * float(np.mean(base_style))
    else:
        best_score = (float(np.mean(base_anchor)) if base_anchor else 0.0) + (float(np.mean(base_style)) if base_style else 0.0)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    print("Epoch 0 (base) | " + " | ".join(f"{n}:{v:.6f}" for n, v in base_vals.items()) + f" | combo={best_score:.6f}", flush=True)

    for ep in range(epochs):
        t_ep = time.perf_counter()
        model.train()
        perm = rng.permutation(len(train_recs))
        recs_ep = train_recs[perm]
        ks_ep = train_ks[perm]
        running_loss = 0.0
        batches = 0

        for start in range(0, len(recs_ep), batch_size):
            batch = recs_ep[start : start + batch_size]
            batch_k = torch.from_numpy(ks_ep[start : start + batch_size]).to(device)
            stm_i, nstm_i, off = decode_bullet_batch(batch)
            t_si = torch.from_numpy(stm_i).to(device)
            t_ni = torch.from_numpy(nstm_i).to(device)
            t_off = torch.from_numpy(off).to(device)
            scores = torch.from_numpy(batch["score"].astype(np.float32)).to(device)
            results = torch.from_numpy(batch["result"].astype(np.float32) / 2.0).to(device)

            if sam_opt is not None:
                # Pass 1: compute gradient at `w` and perturb adversarially to `w + eps*`.
                sam_opt.zero_grad()
                loss1 = compute_batch_loss(t_si, t_ni, t_off, scores, results, batch_k)
                loss1.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                sam_opt.first_step()

                # Pass 2: compute gradient at `w + eps*`, restore `w`, and step AdamW.
                loss2 = compute_batch_loss(t_si, t_ni, t_off, scores, results, batch_k)
                loss2.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                sam_opt.second_step()
                loss_val = float(loss1.item())
            else:
                base_opt.zero_grad()
                loss = compute_batch_loss(t_si, t_ni, t_off, scores, results, batch_k)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                base_opt.step()
                loss_val = float(loss.item())

            scheduler.step()

            # QAT-like projection: keep output weights inside [-127/QB, +127/QB] so int16
            # export stays overflow-free inside AVX2 `_mm256_mullo_epi16`.
            with torch.no_grad():
                max_w = 127.0 / QB
                model.out.weight.clamp_(-max_w, max_w)

            running_loss += loss_val
            batches += 1

        # Dual validation: print MSE separately for each anchor/style split.
        cur_vals = {}
        anchor_mses, style_mses = [], []
        for name, vr, vk, is_style in val_groups:
            m = eval_group(vr, vk)
            cur_vals[name] = m
            (style_mses if is_style else anchor_mses).append(m)

        # Checkpoint criterion balances both objectives equally when both exist.
        # Preferring a net that improves BOTH general strength and attacking style
        # guards against sacrificing Elo to overfit historical game quirks.
        mean_anchor = float(np.mean(anchor_mses)) if anchor_mses else 0.0
        mean_style = float(np.mean(style_mses)) if style_mses else 0.0
        if anchor_mses and style_mses:
            combo = 0.5 * mean_anchor + 0.5 * mean_style
        else:
            combo = mean_anchor + mean_style

        dt = time.perf_counter() - t_ep
        tag = ""
        if combo < best_score:
            best_score = combo
            best_epoch = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            tag = " *best*"

        val_str = " | ".join(f"{n}:{v:.6f}" for n, v in cur_vals.items())
        print(
            f"Epoch {ep+1}/{epochs} ({dt:.1f}s) | train={running_loss / max(1, batches):.6f} "
            f"| {val_str} | combo={combo:.6f}{tag}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        print(f"Restored best checkpoint from epoch {best_epoch} (combo={best_score:.6f})")

    # Re-quantize float parameters back into integer units and export binary weights.
    with torch.no_grad():
        export_w = {
            "ft_w": model.ft.weight.detach().cpu().numpy() * QA,
            "ft_b": model.ft_bias.detach().cpu().numpy() * QA,
            "out_w": model.out.weight.detach().cpu().numpy().reshape(-1) * QB,
            "out_b": model.out.bias.detach().cpu().numpy() * (QA * QB),
        }
    save_nnue_bin(out_path, export_w)


def main() -> int:
    """Parse CLI subcommands and dispatch to the selected NNUE toolkit workflow."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fp = sub.add_parser("fetch-pgns")
    p_fp.add_argument("--force", action="store_true")
    p_fp.add_argument("--workers", type=int, default=6)

    p_pp = sub.add_parser("process-pgns")
    p_pp.add_argument("--pgn-dir", type=Path, default=PGN_DIR)
    p_pp.add_argument("--out", type=Path, default=TRAIN_DIR / "attackers_wins.bin")
    p_pp.add_argument("--depth", type=int, default=7)
    p_pp.add_argument("--workers", type=int, default=10)
    p_pp.add_argument("--max-year", type=int, default=2005, help="Exclude games after this year (0 = no cutoff).")
    p_pp.add_argument("--results", choices=["wins-only", "wins-draws", "all"], default="wins-only")
    p_pp.add_argument("--max-pos-per-game", type=int, default=0, help="Optional per-game cap (0 = keep all quiet pos).")
    p_pp.add_argument("--min-ply", type=int, default=12)
    p_pp.add_argument("--seed", type=int, default=1337)
    p_pp.add_argument("--limit-games", type=int, default=0)

    p_tv = sub.add_parser("task-vector")
    p_tv.add_argument("--alpha", type=float, default=0.35)
    p_tv.add_argument("--out", type=Path, default=NET_DIR / "openmor_tv.nnue")

    p_sd = sub.add_parser("stream-data")
    p_sd.add_argument("--positions", type=int, default=1_500_000)
    p_sd.add_argument("--repo-file", default="S1/UHO.pdist.iter-10.bullet.bin.zst")
    p_sd.add_argument("--out", type=Path, default=TRAIN_DIR / "aggressive_bullet.bin")

    p_ck = sub.add_parser("calibrate-k")
    p_ck.add_argument("path", type=Path)

    p_ft = sub.add_parser("finetune")
    p_ft.add_argument("--data", type=str, nargs="+", required=True)
    p_ft.add_argument("--base", type=Path, default=BASE_DIR / "feanor.nnue")
    p_ft.add_argument("--out", type=Path, default=NET_DIR / "openmor_tal.nnue")
    p_ft.add_argument("--epochs", type=int, default=4)
    p_ft.add_argument("--batch-size", type=int, default=8192)
    p_ft.add_argument("--lr", type=float, default=2e-4)
    p_ft.add_argument("--wdl-lambda", type=float, default=0.45)
    p_ft.add_argument("--tal-weight", type=float, default=1.25)
    p_ft.add_argument("--draw-weight", type=float, default=0.65)
    p_ft.add_argument("--anchor", type=float, default=2e-4)
    p_ft.add_argument("--optimizer", choices=["asam", "sam", "adamw"], default="asam")
    p_ft.add_argument("--rho", type=float, default=0.12)
    p_ft.add_argument("--eta", type=float, default=0.01)

    args = parser.parse_args()
    if args.cmd == "fetch-pgns":
        cmd_fetch_pgns(args.force, args.workers)
    elif args.cmd == "process-pgns":
        cmd_process_pgns(
            args.pgn_dir, args.out, args.depth, args.workers, args.max_year,
            args.results, args.max_pos_per_game, args.min_ply, args.seed, args.limit_games,
        )
    elif args.cmd == "task-vector":
        cmd_task_vector(args.alpha, args.out)
    elif args.cmd == "stream-data":
        cmd_stream_data(args.positions, args.out, args.repo_file)
    elif args.cmd == "calibrate-k":
        fit_eval_k(args.path)
    elif args.cmd == "finetune":
        cmd_finetune(
            args.data, args.base, args.out, args.epochs, args.batch_size, args.lr,
            args.wdl_lambda, args.tal_weight, args.draw_weight, args.anchor,
            args.optimizer, args.rho, args.eta,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
