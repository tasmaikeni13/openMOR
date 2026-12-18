"""
OpenMOR Tal-NNUE Research Toolkit:
  1. `task-vector`: Non-gradient weight-space editing (steering Sacrifice - Middlegame task vector)
  2. `stream-data`: Stream real BulletFormat positions from Hugging Face & filter for aggressive/decisive chess
  3. `tal-pgn`:     Download Mikhail Tal's games PGN & rescore sharp positions with local Stockfish 19
  4. `finetune`:    Fine-tune a 768x2 -> 1024 -> 1 SCReLU NNUE on RTX 3050 CUDA & export quantized openmor_tal.nnue
"""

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

ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "data" / "nets" / "base"
NET_DIR = ROOT / "data" / "nets"
TRAIN_DIR = ROOT / "data" / "train"
STOCKFISH = ROOT / "tools" / "stockfish" / "stockfish" / "stockfish-windows-x86-64-universal.exe"

INPUT_SIZE = 768
HIDDEN_SIZE = 1024
QA = 255
QB = 64
SCALE = 400
EXPECTED_BYTES = (INPUT_SIZE * HIDDEN_SIZE + HIDDEN_SIZE + HIDDEN_SIZE * 2 + 1) * 2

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
    path.parent.mkdir(parents=True, exist_ok=True)
    ft_w = np.clip(np.rint(weights["ft_w"]), -32767, 32767).astype("<i2")
    ft_b = np.clip(np.rint(weights["ft_b"]), -32767, 32767).astype("<i2")
    # Clamp output weights to [-127, 127] to keep int16 SIMD mullo_epi16 * 255 overflow-free
    out_w = np.clip(np.rint(weights["out_w"]), -127, 127).astype("<i2")
    out_b = np.clip(np.rint(weights["out_b"]), -32767, 32767).astype("<i2")
    with path.open("wb") as f:
        f.write(ft_w.tobytes())
        f.write(ft_b.tobytes())
        f.write(out_w.tobytes())
        f.write(out_b.tobytes())
    print(f"Saved quantized NNUE ({path.stat().st_size} bytes) -> {path}")


def cmd_task_vector(alpha: float, out_path: Path) -> None:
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
    """Keep decisive, imbalanced, queen-present, sharp middlegame positions."""
    occ = np.ascontiguousarray(records["occ"])
    # Fast popcount in uint64 via view as uint8 LUT
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    piece_counts = pop_lut[occ.view(np.uint8).reshape(-1, 8)].sum(axis=1)

    # Extract packed 4-bit pieces (2 nibbles per byte in pcs[16])
    pcs_bytes = records["pcs"]
    lo = pcs_bytes & 0x0F
    hi = (pcs_bytes >> 4) & 0x0F
    nibbles = np.empty((len(records), 32), dtype=np.uint8)
    nibbles[:, 0::2] = lo
    nibbles[:, 1::2] = hi

    # Mask valid nibbles up to piece_counts[i]
    idx = np.arange(32)[None, :] < piece_counts[:, None]
    pt = nibbles & 0x07
    side = (nibbles >> 3) & 0x01  # 0 = stm, 1 = opp
    val_lut = np.array([1, 3, 3, 5, 9, 0, 0, 0], dtype=np.int16)
    vals = val_lut[pt] * idx.astype(np.int16)
    stm_mat = np.where(side == 0, vals, 0).sum(axis=1)
    opp_mat = np.where(side == 1, vals, 0).sum(axis=1)
    mat_diff = np.abs(stm_mat - opp_mat)
    has_queen = ((pt == 4) & idx).any(axis=1)

    scores = np.abs(records["score"])
    res = records["result"]  # 0=loss, 1=draw, 2=win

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
    keep = keep_mg | keep_eg
    return records[keep]


def cmd_stream_data(target_positions: int, out_path: Path, repo_file: str) -> None:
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
                        if seen_total % (500_000) < len(recs):
                            print(f"  seen={seen_total:,} kept={kept_total:,} ({100.0*kept_total/max(1,seen_total):.1f}%)")
    print(f"Done streaming! Saved {kept_total:,} real aggressive positions ({out_path.stat().st_size/1e6:.1f} MB) -> {out_path}")


def pack_board_to_bullet(board, score_cp: int, result_u8: int) -> bytes:
    """Convert python-chess Board to 32-byte Bullet ChessBoard format."""
    stm = board.turn
    occ = 0
    pcs_list = []
    pt_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
    for sq in range(64):
        p = board.piece_at(sq)
        if p is None:
            continue
        rel_sq = sq if stm else (sq ^ 56)
        occ |= 1 << rel_sq
    # Pack pieces in ascending bit order of rel_sq
    for rel_sq in range(64):
        if not (occ & (1 << rel_sq)):
            continue
        sq = rel_sq if stm else (rel_sq ^ 56)
        p = board.piece_at(sq)
        side_bit = 0 if (p.color == stm) else 8
        pcs_list.append((rel_sq, side_bit | pt_map[p.piece_type]))

    pcs_bytes = bytearray(16)
    for i, (_, code) in enumerate(pcs_list):
        if i % 2 == 0:
            pcs_bytes[i // 2] |= code & 0x0F
        else:
            pcs_bytes[i // 2] |= (code & 0x0F) << 4

    ksq = board.king(stm)
    opp_ksq = board.king(not stm)
    rel_ksq = ksq if stm else (ksq ^ 56)
    rel_opp = (opp_ksq ^ 56) if stm else opp_ksq
    clamped_score = max(-30000, min(30000, int(score_cp)))
    return struct.pack("<Q16shBBB3s", occ, bytes(pcs_bytes), clamped_score, result_u8, rel_ksq, rel_opp, b"\x00\x00\x00")


def _score_fens_worker(args: tuple[list[tuple[str, int]], int]) -> list[bytes]:
    import chess
    import chess.engine

    fens_res, depth = args
    out: list[bytes] = []
    engine = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH))
    engine.configure({"Threads": 1, "Hash": 32})
    try:
        for fen, res_u8 in fens_res:
            b = chess.Board(fen)
            info = engine.analyse(b, chess.engine.Limit(depth=depth))
            sc = info["score"].pov(b.turn).score(mate_score=10000)
            if sc is not None and abs(sc) < 2500:
                out.append(pack_board_to_bullet(b, sc, res_u8))
    finally:
        engine.quit()
    return out


def cmd_tal_pgn(max_games: int, depth: int, workers: int, out_path: Path, pgn_file: Path | None = None) -> None:
    import chess.pgn
    import requests

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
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
            if res_str == "1/2-1/2" and rng.random() > 0.12:
                continue
            moves = list(g.mainline_moves())
            b = g.board()
            for ply, m in enumerate(moves):
                b.push(m)
                nxt = moves[ply + 1] if ply + 1 < len(moves) else None
                quiet_next = nxt is not None and (not b.is_capture(nxt)) and (nxt.promotion is None)
                if ply >= 12 and quiet_next and not b.is_check() and len(b.piece_map()) >= 10:
                    if res_str == "1-0":
                        res_u8 = 2 if b.turn else 0
                    elif res_str == "0-1":
                        res_u8 = 0 if b.turn else 2
                    else:
                        res_u8 = 1
                    tasks.append((b.fen(), res_u8))

    print(f"Rescoring {len(tasks):,} Mikhail Tal positions with Stockfish 19 (depth={depth}, workers={workers})...")
    chunk_size = max(1, (len(tasks) + workers - 1) // workers)
    chunks = [(tasks[i : i + chunk_size], depth) for i in range(0, len(tasks), chunk_size)]

    written = 0
    with out_path.open("wb") as out_f, ProcessPoolExecutor(max_workers=workers) as ex:
        for res_bytes in ex.map(_score_fens_worker, chunks):
            for rec in res_bytes:
                out_f.write(rec)
                written += 1
    print(f"Saved {written:,} Stockfish-rescored Tal positions -> {out_path}")


def decode_bullet_batch(recs: np.ndarray):
    """Vectorized conversion of N BulletFormat records into (stm_feats, nstm_feats, offsets)."""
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
    import os
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 12)
    print(f"Fine-tuning OpenMOR NNUE on device={device} (threads={torch.get_num_threads()}, base={base_net.name})")

    # Load all training records; support path[@eval_k[@repeat]] specs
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

    # Load base quantized weights into PyTorch float model
    bw = load_nnue_bin(base_net)

    class SCReLUNet(nn.Module):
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
            cat = torch.cat([a_stm, a_nstm], dim=1)
            return self.out(cat).squeeze(-1) * SCALE

    model = SCReLUNet().to(device)
    with torch.no_grad():
        model.ft.weight.copy_(torch.from_numpy(bw["ft_w"].astype(np.float32) / QA))
        model.ft_bias.copy_(torch.from_numpy(bw["ft_b"].astype(np.float32) / QA))
        model.out.weight.copy_(torch.from_numpy(bw["out_w"].astype(np.float32).reshape(1, -1) / QB))
        model.out.bias.copy_(torch.tensor([float(bw["out_b"][0]) / (QA * QB)], dtype=torch.float32))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    # Shuffle once before splitting 3% held-out validation set
    shuf = rng.permutation(len(all_recs))
    all_recs = all_recs[shuf]
    all_ks = all_ks[shuf]
    val_n = min(40_000, max(1_000, len(all_recs) // 30))
    val_recs, val_ks = all_recs[:val_n], all_ks[:val_n]
    train_recs, train_ks = all_recs[val_n:], all_ks[val_n:]
    print(f"Split: train={len(train_recs):,} | val={len(val_recs):,}")

    base_ft_w = model.ft.weight.detach().clone()
    base_out_w = model.out.weight.detach().clone()

    total_steps = epochs * ((len(train_recs) + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=lr * 0.05)

    for ep in range(epochs):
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

            t_stm_i = torch.from_numpy(stm_i).to(device)
            t_nstm_i = torch.from_numpy(nstm_i).to(device)
            t_off = torch.from_numpy(off).to(device)

            scores = torch.from_numpy(batch["score"].astype(np.float32)).to(device)
            results = torch.from_numpy(batch["result"].astype(np.float32) / 2.0).to(device)

            # Tal Win-Seeking Target + Sample Weighting:
            # 1) Calibrated per-dataset eval_wdl (avoids scale drift)
            # 2) Amplify gradient on decisive games vs passive draws
            eval_wdl = torch.sigmoid(scores / batch_k)
            target = (1.0 - wdl_lambda) * eval_wdl + wdl_lambda * results
            sample_w = torch.where(results != 0.5, torch.tensor(tal_weight, device=device), torch.tensor(0.65, device=device))

            pred_cp = model(t_stm_i, t_off, t_nstm_i, t_off)
            pred_wdl = torch.sigmoid(pred_cp / 400.0)

            loss_vec = (pred_wdl - target) ** 2
            anchor = 2e-4 * (
                F.mse_loss(model.ft.weight, base_ft_w) + F.mse_loss(model.out.weight, base_out_w)
            )
            loss = (loss_vec * sample_w).mean() + anchor

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            # Keep output weights within safe int16 range [-127/QB, +127/QB] during QAT-like projection
            with torch.no_grad():
                max_w = 127.0 / QB
                model.out.weight.clamp_(-max_w, max_w)

            running_loss += float(loss.item())
            batches += 1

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

    # Export quantized int16 weights
    with torch.no_grad():
        export_w = {
            "ft_w": model.ft.weight.detach().cpu().numpy() * QA,
            "ft_b": model.ft_bias.detach().cpu().numpy() * QA,
            "out_w": model.out.weight.detach().cpu().numpy().reshape(-1) * QB,
            "out_b": model.out.bias.detach().cpu().numpy() * (QA * QB),
        }
    save_nnue_bin(out_path, export_w)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tv = sub.add_parser("task-vector")
    p_tv.add_argument("--alpha", type=float, default=0.35)
    p_tv.add_argument("--out", type=Path, default=NET_DIR / "openmor_tv.nnue")

    p_sd = sub.add_parser("stream-data")
    p_sd.add_argument("--positions", type=int, default=2_000_000)
    p_sd.add_argument("--repo-file", default="S1/UHO.pdist.iter-10.bullet.bin.zst")
    p_sd.add_argument("--out", type=Path, default=TRAIN_DIR / "aggressive_bullet.bin")

    p_tp = sub.add_parser("tal-pgn")
    p_tp.add_argument("--pgn", type=Path, default=None)
    p_tp.add_argument("--max-games", type=int, default=200)
    p_tp.add_argument("--depth", type=int, default=8)
    p_tp.add_argument("--workers", type=int, default=8)
    p_tp.add_argument("--out", type=Path, default=TRAIN_DIR / "tal_rescored.bin")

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


if __name__ == "__main__":
    sys.exit(main())
