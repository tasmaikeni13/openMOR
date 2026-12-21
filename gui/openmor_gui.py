"""Standalone local study and play GUI server for the OpenMOR UCI chess engine.

Bridges a browser-based chessboard (`gui/index.html`) to the native OpenMOR C++
executable over the Universal Chess Interface (UCI) protocol:
  - Keeps one persistent OpenMOR subprocess alive with line-buffered pipes so the
    transposition table and NNUE weights stay warm across moves and positions.
  - Parses UCI `info` and `bestmove` streams on a dedicated background reader thread
    and broadcasts live analysis snapshots via Server-Sent Events (SSE).
  - Replays full move history (`position startpos|fen ... moves ...`) so three-fold
    repetition and fifty-move rules remain exact during both play and analysis.
  - Supports real-time chess clocks with increments (`go wtime btime winc binc`),
    fixed movetime mode, single-move hints, draw-offer checks, automated game review
    (centipawn loss & mistake/blunder classification), PGN export, and loading games
    from any downloaded historical attacking-player archive under `data/train/pgn/`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import random
import re
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import chess
import chess.pgn

# Resolve project paths relative to this script so execution works from any cwd.
ROOT = Path(__file__).resolve().parent.parent
GUI_DIR = Path(__file__).resolve().parent
ENGINE_EXE = ROOT / "build" / ("openmor.exe" if os.name == "nt" else "openmor")
MASTER_PGN_DIR = ROOT / "data" / "train" / "pgn"
TAL_FALLBACK_PGN = ROOT / "data" / "train" / "tal_all.pgn"

# Standard integer material values in pawn units (used for captured-piece net advantage).
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

# Initial starting counts per side for calculating captured pieces directly from any FEN.
STARTING_PIECE_COUNTS = {
    chess.PAWN: 8,
    chess.KNIGHT: 2,
    chess.BISHOP: 2,
    chess.ROOK: 2,
    chess.QUEEN: 1,
}

# All configurable UCI options forwarded from the browser settings panel.
UCI_OPTION_KEYS = (
    "Threads",
    "Hash",
    "MultiPV",
    "TalMode",
    "UseNNUE",
    "Contempt",
    "SharpTiebreak",
    "DarkForestMax",
)

# Friendly display names for downloaded attacking-player PGN archives.
PLAYER_LABELS = {
    "Alekhine": "Alexander Alekhine",
    "Anand": "Viswanathan Anand",
    "Anderssen": "Adolf Anderssen",
    "Blackburne": "Joseph Blackburne",
    "Boleslavsky": "Isaac Boleslavsky",
    "Bronstein": "David Bronstein",
    "Chigorin": "Mikhail Chigorin",
    "DeLaBourdonnais": "Louis de La Bourdonnais",
    "Fischer": "Bobby Fischer",
    "Geller": "Efim Geller",
    "Grischuk": "Alexander Grischuk",
    "Ivanchuk": "Vassily Ivanchuk",
    "Kasparov": "Garry Kasparov",
    "Keres": "Paul Keres",
    "Kotov": "Alexander Kotov",
    "Larsen": "Bent Larsen",
    "Ljubojevic": "Ljubomir Ljubojevic",
    "Mamedyarov": "Shakhriyar Mamedyarov",
    "Marshall": "Frank Marshall",
    "McDonnell": "Alexander McDonnell",
    "Morozevich": "Alexander Morozevich",
    "Morphy": "Paul Morphy",
    "Nunn": "John Nunn",
    "Pillsbury": "Harry Pillsbury",
    "PolgarJ": "Judit Polgar",
    "Polugaevsky": "Lev Polugaevsky",
    "Radjabov": "Teimour Radjabov",
    "Shirov": "Alexei Shirov",
    "Short": "Nigel Short",
    "Spassky": "Boris Spassky",
    "Spielmann": "Rudolf Spielmann",
    "Stein": "Leonid Stein",
    "Tal": "Mikhail Tal",
    "Timman": "Jan Timman",
    "Topalov": "Veselin Topalov",
    "TorreRepetto": "Carlos Torre Repetto",
    "Zukertort": "Johannes Zukertort",
}


def replay_position(start_fen: str | None, moves_uci: list[str] | None) -> chess.Board:
    """Reconstruct a `chess.Board` with full move history for repetition/50-move accuracy."""
    fen = start_fen or chess.STARTING_FEN
    board = chess.Board(fen)
    for raw in moves_uci or []:
        try:
            mv = chess.Move.from_uci(raw)
        except ValueError:
            break
        if mv not in board.legal_moves:
            break
        board.push(mv)
    return board


def format_pv_san(fen: str, uci_moves: list[str], limit: int = 12) -> list[dict]:
    """Convert coordinate UCI PV moves into SAN tokens annotated with move numbers."""
    board = chess.Board(fen)
    tokens: list[dict] = []
    for raw in uci_moves[:limit]:
        try:
            mv = chess.Move.from_uci(raw)
            if mv not in board.legal_moves:
                break
            # Read SAN, move number, and side-to-move BEFORE pushing the move.
            san = board.san(mv)
            tokens.append(
                {
                    "uci": raw,
                    "san": san,
                    "move_num": board.fullmove_number,
                    "white": board.turn == chess.WHITE,
                }
            )
            board.push(mv)
        except Exception:
            break
    return tokens


def format_eval_text(white_cp: int | None, white_mate: int | None) -> str:
    """Format a White-perspective score as `+0.3`, `-1.4`, `0.0`, `#3`, or `-#3`."""
    if white_mate is not None:
        return f"#{white_mate}" if white_mate > 0 else f"-#{abs(white_mate)}"
    if white_cp is None:
        return "0.0"
    val = white_cp / 100.0
    if abs(val) < 0.05:
        return "0.0"
    return f"{val:+.1f}"


def score_to_win_prob(white_cp: int | None, white_mate: int | None) -> float:
    """Map a White-perspective evaluation to expected win probability in [0.0, 1.0].

    Uses the standard logistic curve (`1 / (1 + exp(-0.00368208 * cp))`) used by
    modern chess UIs to measure meaningful move accuracy independent of extreme
    centipawn inflation in already-winning positions.
    """
    import math

    if white_mate is not None:
        return 1.0 if white_mate > 0 else 0.0
    if white_cp is None:
        return 0.5
    return 1.0 / (1.0 + math.exp(-0.00368208 * max(-4000, min(4000, white_cp))))


def captured_pieces_summary(board: chess.Board) -> tuple[dict[str, list[str]], int]:
    """Compute captured pieces per side and White-minus-Black material balance.

    Returns `(captured, material_diff)` where:
      - `captured["w"]`: list of Black piece letters captured by White (e.g. `["Q", "P"]`).
      - `captured["b"]`: list of White piece letters captured by Black.
      - `material_diff`: White material minus Black material in pawn units.
    Note: handles promotions gracefully by clamping missing counts at 0.
    """
    order = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN)
    symbols = {
        chess.QUEEN: "Q",
        chess.ROOK: "R",
        chess.BISHOP: "B",
        chess.KNIGHT: "N",
        chess.PAWN: "P",
    }
    captured_by_w: list[str] = []
    captured_by_b: list[str] = []
    w_mat = 0
    b_mat = 0

    for pt in order:
        w_cnt = len(board.pieces(pt, chess.WHITE))
        b_cnt = len(board.pieces(pt, chess.BLACK))
        w_mat += w_cnt * PIECE_VALUES[pt]
        b_mat += b_cnt * PIECE_VALUES[pt]
        missing_b = max(0, STARTING_PIECE_COUNTS[pt] - b_cnt)
        missing_w = max(0, STARTING_PIECE_COUNTS[pt] - w_cnt)
        captured_by_w.extend([symbols[pt]] * missing_b)
        captured_by_b.extend([symbols[pt]] * missing_w)

    return {"w": captured_by_w, "b": captured_by_b}, (w_mat - b_mat)


class _SseClient:
    """Coalescing per-client SSE mailbox that never drops slow consumers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._latest_state: dict | None = None
        self._latest_progress: dict | None = None

    def push(self, payload: dict) -> None:
        ptype = payload.get("type")
        with self._lock:
            if ptype == "review_progress":
                self._latest_progress = payload
            else:
                self._latest_state = payload
            self._event.set()

    def pop_all(self, timeout: float = 15.0) -> list[dict]:
        if not self._event.wait(timeout=timeout):
            return []
        out: list[dict] = []
        with self._lock:
            self._event.clear()
            if self._latest_progress is not None:
                out.append(self._latest_progress)
                self._latest_progress = None
            if self._latest_state is not None:
                out.append(self._latest_state)
                self._latest_state = None
        return out


class OpenMorUci:
    """Thread-safe UCI controller managing a persistent OpenMOR subprocess.

    Locking discipline:
      - `_cmd_lock` serializes multi-step outbound command sequences (`start_analysis`,
        `play_engine_move`, `hint`, `review_game`, `new_game`).
      - `_state_lock` protects `_snapshot`, `_listeners`, and `_searching`.
      - Strict acquisition order is `_cmd_lock` -> `_state_lock` (never reversed),
        because the background `_read_loop` thread never acquires `_cmd_lock`.
    """

    def __init__(self, exe_path: Path):
        if not exe_path.exists():
            raise FileNotFoundError(f"OpenMOR executable not found at {exe_path}")
        self.exe_path = exe_path
        self.proc = subprocess.Popen(
            [str(exe_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=str(ROOT),
        )
        self._cmd_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._ready_ev = threading.Event()
        self._bestmove_ev = threading.Event()
        self._review_cancel = threading.Event()
        self._listeners: list[_SseClient] = []

        self._current_options = {
            "Threads": max(1, min(4, (os.cpu_count() or 4) // 2)),
            "Hash": 128,
            "MultiPV": 1,
            "TalMode": True,
            "UseNNUE": True,
            "Contempt": 34,
            "SharpTiebreak": 22,
            "DarkForestMax": 34,
        }
        self._searching = False
        self._accept_info = False
        self._search_gen = 0
        self._analysis_fen = chess.STARTING_FEN
        self._analysis_turn = chess.WHITE
        self._snapshot = {
            "fen": chess.STARTING_FEN,
            "enabled": False,
            "running": False,
            "depth": 0,
            "seldepth": 0,
            "nodes": 0,
            "nps": 0,
            "hashfull": 0,
            "lines": {},
            "bestmove": "",
            "ponder": "",
            "last_bestmove": "",
            "last_ponder": "",
        }

        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        self._send("uci")
        self._wait_ready()
        for k, v in self._current_options.items():
            self._send_option(k, v)
        self._wait_ready()

    def _send(self, cmd: str) -> bool:
        if self.proc.stdin is None or self.proc.poll() is not None:
            return False
        try:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            return False

    def _send_option(self, name: str, val) -> None:
        sval = ("true" if val else "false") if isinstance(val, bool) else str(val)
        self._send(f"setoption name {name} value {sval}")

    def _wait_ready(self) -> None:
        if self.proc.poll() is not None:
            return
        self._ready_ev.clear()
        if self._send("isready"):
            self._ready_ev.wait(timeout=5.0)

    def _apply_options_locked(self, options: dict | None, skip_keys: tuple[str, ...] = ()) -> None:
        """Forward only modified UCI options to avoid unnecessary TT or thread resets."""
        if not options:
            return
        changed = False
        for k in UCI_OPTION_KEYS:
            if k in skip_keys or k not in options:
                continue
            val = options[k]
            if self._current_options.get(k) != val:
                self._current_options[k] = val
                self._send_option(k, val)
                changed = True
        if changed:
            self._wait_ready()

    def _build_position_cmd(self, start_fen: str | None, moves_uci: list[str] | None) -> str:
        """Format a UCI `position` command preserving move history for repetition detection."""
        sf = start_fen or chess.STARTING_FEN
        prefix = "position startpos" if sf == chess.STARTING_FEN else f"position fen {sf}"
        if moves_uci:
            return f"{prefix} moves {' '.join(moves_uci)}"
        return prefix

    def _stop_search_locked(self) -> None:
        with self._state_lock:
            self._search_gen += 1
            self._accept_info = False
            was_searching = self._searching
            if was_searching:
                self._bestmove_ev.clear()
        if was_searching and self.proc.poll() is None:
            if self._send("stop"):
                self._bestmove_ev.wait(timeout=2.0)
        with self._state_lock:
            self._searching = False
        self._wait_ready()

    def _broadcast(self, payload: dict) -> None:
        """Push an event frame to all SSE subscribers, coalescing bursts safely."""
        with self._state_lock:
            targets = list(self._listeners)
        for client in targets:
            client.push(payload)

    def subscribe(self) -> tuple[_SseClient, dict]:
        """Register an SSE client mailbox and return it plus a deep-copied snapshot."""
        client = _SseClient()
        with self._state_lock:
            self._listeners.append(client)
            snap = json.loads(json.dumps(self._snapshot))
        return client, snap

    def unsubscribe(self, client: _SseClient) -> None:
        with self._state_lock:
            if client in self._listeners:
                self._listeners.remove(client)

    def _read_loop(self) -> None:
        """Background stdout reader routing `readyok`, `bestmove`, and `info` replies."""
        assert self.proc.stdout is not None
        try:
            for raw_line in self.proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                if line == "readyok":
                    self._ready_ev.set()
                    continue
                if line.startswith("bestmove "):
                    parts = line.split()
                    bm = parts[1] if len(parts) > 1 else ""
                    pm = parts[3] if len(parts) > 3 and parts[2] == "ponder" else ""
                    with self._state_lock:
                        self._searching = False
                        self._accept_info = False
                        self._snapshot["running"] = False
                        self._snapshot["last_bestmove"] = bm
                        self._snapshot["last_ponder"] = pm
                        snap = json.loads(json.dumps(self._snapshot))
                    self._bestmove_ev.set()
                    self._broadcast({"type": "state", "data": snap})
                    continue
                if line.startswith("info "):
                    self._parse_info_line(line)
        finally:
            with self._state_lock:
                self._searching = False
                self._accept_info = False
                self._snapshot["running"] = False
            self._ready_ev.set()
            self._bestmove_ev.set()

    def _parse_info_line(self, line: str) -> None:
        """Parse one UCI `info` line via token scanning and normalize scores to White POV."""
        with self._state_lock:
            if not self._accept_info:
                return
            gen = self._search_gen
            fen = self._analysis_fen
            turn = self._analysis_turn

        toks = line.split()
        i = 1
        depth = None
        seldepth = 0
        multipv = 1
        score_cp = None
        score_mate = None
        nodes = None
        nps = None
        hashfull = 0
        pv: list[str] = []

        try:
            while i < len(toks):
                t = toks[i]
                if t == "depth" and i + 1 < len(toks):
                    depth = int(toks[i + 1])
                    i += 2
                elif t == "seldepth" and i + 1 < len(toks):
                    seldepth = int(toks[i + 1])
                    i += 2
                elif t == "multipv" and i + 1 < len(toks):
                    multipv = int(toks[i + 1])
                    i += 2
                elif t == "score" and i + 2 < len(toks):
                    kind = toks[i + 1]
                    val = int(toks[i + 2])
                    if kind == "cp":
                        score_cp = val
                    elif kind == "mate":
                        score_mate = val
                    i += 3
                elif t == "nodes" and i + 1 < len(toks):
                    nodes = int(toks[i + 1])
                    i += 2
                elif t == "nps" and i + 1 < len(toks):
                    nps = int(toks[i + 1])
                    i += 2
                elif t == "hashfull" and i + 1 < len(toks):
                    hashfull = int(toks[i + 1])
                    i += 2
                elif t == "pv":
                    pv = toks[i + 1 :]
                    break
                else:
                    i += 1
        except ValueError:
            return

        if depth is None or (score_cp is None and score_mate is None):
            return

        sign = 1 if turn == chess.WHITE else -1
        white_cp = score_cp * sign if score_cp is not None else None
        white_mate = score_mate * sign if score_mate is not None else None
        san_tokens = format_pv_san(fen, pv, limit=12)

        entry = {
            "multipv": multipv,
            "depth": depth,
            "seldepth": seldepth,
            "white_cp": white_cp,
            "white_mate": white_mate,
            "score_text": format_eval_text(white_cp, white_mate),
            "pv": san_tokens,
            "best_uci": pv[0] if pv else "",
        }

        with self._state_lock:
            if not self._accept_info or self._search_gen != gen:
                return
            if depth < int(self._snapshot.get("depth", 0)) and multipv == 1:
                self._snapshot["lines"] = {}
            self._snapshot["lines"][str(multipv)] = entry
            if multipv == 1:
                self._snapshot["depth"] = depth
                self._snapshot["seldepth"] = seldepth
                self._snapshot["bestmove"] = pv[0] if pv else ""
                self._snapshot["ponder"] = pv[1] if len(pv) > 1 else ""
            if nodes is not None:
                self._snapshot["nodes"] = nodes
            if nps is not None:
                self._snapshot["nps"] = nps
            self._snapshot["hashfull"] = hashfull
            snap = json.loads(json.dumps(self._snapshot))

        self._broadcast({"type": "state", "data": snap})

    def new_game(self) -> None:
        """Clear transposition table and worker heuristics before starting a fresh game."""
        self._review_cancel.set()
        with self._cmd_lock:
            self._stop_search_locked()
            self._send("ucinewgame")
            self._wait_ready()

    def stop(self) -> None:
        """Halt any active search or in-progress game review cleanly."""
        self._review_cancel.set()
        with self._cmd_lock:
            self._stop_search_locked()

    def start_analysis(
        self,
        fen: str,
        enabled: bool,
        options: dict | None = None,
        start_fen: str | None = None,
        moves: list[str] | None = None,
    ) -> dict:
        """Stop prior work, update changed options, and start infinite analysis if requested."""
        self._review_cancel.set()
        with self._cmd_lock:
            self._stop_search_locked()
            self._apply_options_locked(options)

            b = replay_position(start_fen, moves) if (start_fen or moves is not None) else chess.Board(fen)
            active_fen = b.fen()
            is_over = b.is_game_over(claim_draw=False)
            should_run = bool(enabled and not is_over)
            with self._state_lock:
                self._search_gen += 1
                self._analysis_fen = active_fen
                self._analysis_turn = b.turn
                self._accept_info = should_run
                self._searching = should_run
                self._snapshot["fen"] = active_fen
                self._snapshot["enabled"] = bool(enabled)
                self._snapshot["running"] = should_run
                self._snapshot["depth"] = 0
                self._snapshot["seldepth"] = 0
                self._snapshot["nodes"] = 0
                self._snapshot["nps"] = 0
                self._snapshot["lines"] = {}
                self._snapshot["bestmove"] = ""
                self._snapshot["ponder"] = ""
                snap = json.loads(json.dumps(self._snapshot))

            self._broadcast({"type": "state", "data": snap})

            if should_run:
                pos_cmd = self._build_position_cmd(start_fen, moves) if (start_fen or moves is not None) else f"position fen {active_fen}"
                if not (self._send(pos_cmd) and self._send("go infinite")):
                    with self._state_lock:
                        self._accept_info = False
                        self._searching = False
                        self._snapshot["running"] = False
                        snap = json.loads(json.dumps(self._snapshot))
                    self._broadcast({"type": "state", "data": snap})
            return snap

    def play_engine_move(
        self,
        fen: str,
        mode: str = "movetime",
        movetime_ms: int = 800,
        wtime_ms: int | None = None,
        btime_ms: int | None = None,
        winc_ms: int = 0,
        binc_ms: int = 0,
        options: dict | None = None,
        start_fen: str | None = None,
        moves: list[str] | None = None,
    ) -> dict:
        """Run a single-PV engine search using either fixed movetime or UCI clocks."""
        self._review_cancel.set()
        with self._cmd_lock:
            self._stop_search_locked()
            prev_mpv = self._current_options.get("MultiPV", 1)
            self._apply_options_locked(options, skip_keys=("MultiPV",))
            if prev_mpv != 1:
                self._send_option("MultiPV", 1)
                self._wait_ready()

            b = replay_position(start_fen, moves) if (start_fen or moves is not None) else chess.Board(fen)
            active_fen = b.fen()

            with self._state_lock:
                self._search_gen += 1
                self._analysis_fen = active_fen
                self._analysis_turn = b.turn
                self._snapshot["fen"] = active_fen
                self._snapshot["running"] = True
                self._snapshot["lines"] = {}
                self._snapshot["bestmove"] = ""
                self._snapshot["last_bestmove"] = ""
                self._snapshot["last_ponder"] = ""
                self._accept_info = True
                self._searching = True
                self._bestmove_ev.clear()

            pos_cmd = self._build_position_cmd(start_fen, moves) if (start_fen or moves is not None) else f"position fen {active_fen}"
            t0 = time.perf_counter()
            if mode == "clock" and wtime_ms is not None and btime_ms is not None:
                wt = max(50, int(wtime_ms))
                bt = max(50, int(btime_ms))
                wi = max(0, int(winc_ms))
                bi = max(0, int(binc_ms))
                go_cmd = f"go wtime {wt} btime {bt} winc {wi} binc {bi}"
                wait_s = max(6.0, max(wt, bt) / 1000.0 + 3.0)
            else:
                mt = max(100, int(movetime_ms))
                go_cmd = f"go movetime {mt}"
                wait_s = max(5.0, mt / 1000.0 + 3.0)

            finished = False
            if self._send(pos_cmd) and self._send(go_cmd):
                finished = self._bestmove_ev.wait(timeout=wait_s)
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            if not finished:
                self._stop_search_locked()
            else:
                with self._state_lock:
                    self._accept_info = False
                    self._searching = False

            if prev_mpv != 1:
                self._send_option("MultiPV", prev_mpv)
                self._wait_ready()

            with self._state_lock:
                bm = self._snapshot.get("last_bestmove", "")
                pm = self._snapshot.get("last_ponder", "")
                l1 = self._snapshot.get("lines", {}).get("1", {})
                return {
                    "uci": bm,
                    "ponder": pm,
                    "eval_text": l1.get("score_text", ""),
                    "white_cp": l1.get("white_cp"),
                    "white_mate": l1.get("white_mate"),
                    "depth": l1.get("depth", 0),
                    "elapsed_ms": elapsed_ms,
                    "nodes": self._snapshot.get("nodes", 0),
                    "nps": self._snapshot.get("nps", 0),
                }

    def review_game(self, start_fen: str, moves_uci: list[str], movetime_ms: int = 120) -> dict:
        """Analyze every position in a game sequentially and classify inaccuracies/mistakes/blunders.

        Evaluation loss is measured in both centipawns and Lichess-style win-probability
        drop so blunders in already-decided positions do not skew accuracy unfairly.
        Progress updates are pushed over SSE so the browser displays a live progress bar.
        """
        self._review_cancel.clear()
        mt = max(60, min(1000, int(movetime_ms)))
        board = chess.Board(start_fen or chess.STARTING_FEN)
        total_positions = len(moves_uci) + 1
        evals: list[dict] = []

        with self._cmd_lock:
            self._stop_search_locked()
            prev_mpv = self._current_options.get("MultiPV", 1)
            if prev_mpv != 1:
                self._send_option("MultiPV", 1)
                self._wait_ready()

            try:
                for idx in range(total_positions):
                    if self._review_cancel.is_set():
                        return {"cancelled": True, "positions": evals}
                    cur_fen = board.fen()
                    if board.is_game_over(claim_draw=False):
                        outcome = board.outcome(claim_draw=False)
                        wm = None
                        wcp = 0
                        if outcome and outcome.winner is not None:
                            # Use +/-10000 centipawns rather than mate=0 so win-probability
                            # conversion distinguishes White victory (1.0) from Black (0.0).
                            wcp = 10000 if outcome.winner == chess.WHITE else -10000
                        evals.append(
                            {
                                "fen": cur_fen,
                                "white_cp": wcp,
                                "white_mate": wm,
                                "score_text": outcome.result() if outcome else "0.0",
                                "best_uci": "",
                                "depth": 0,
                            }
                        )
                    else:
                        with self._state_lock:
                            self._search_gen += 1
                            self._analysis_fen = cur_fen
                            self._analysis_turn = board.turn
                            self._snapshot["lines"] = {}
                            self._snapshot["last_bestmove"] = ""
                            self._accept_info = True
                            self._searching = True
                            self._bestmove_ev.clear()
                        finished = False
                        if self._send(f"position fen {cur_fen}") and self._send(f"go movetime {mt}"):
                            finished = self._bestmove_ev.wait(timeout=max(4.0, mt / 1000.0 + 2.5))
                        if not finished:
                            self._stop_search_locked()
                        else:
                            with self._state_lock:
                                self._accept_info = False
                                self._searching = False
                        with self._state_lock:
                            l1 = self._snapshot.get("lines", {}).get("1", {})
                            bm = self._snapshot.get("last_bestmove", "")
                        evals.append(
                            {
                                "fen": cur_fen,
                                "white_cp": l1.get("white_cp"),
                                "white_mate": l1.get("white_mate"),
                                "score_text": l1.get("score_text", "0.0"),
                                "best_uci": bm,
                                "depth": l1.get("depth", 0),
                            }
                        )

                    self._broadcast(
                        {
                            "type": "review_progress",
                            "done": idx + 1,
                            "total": total_positions,
                        }
                    )
                    if idx < len(moves_uci):
                        mv = chess.Move.from_uci(moves_uci[idx])
                        if mv in board.legal_moves:
                            board.push(mv)
            finally:
                if prev_mpv != 1:
                    self._send_option("MultiPV", prev_mpv)
                    self._wait_ready()

        # Score each played move by comparing before-move and after-move evaluations.
        move_reports: list[dict] = []
        side_losses = {"w": [], "b": []}
        counts = {
            "w": {"inaccuracy": 0, "mistake": 0, "blunder": 0},
            "b": {"inaccuracy": 0, "mistake": 0, "blunder": 0},
        }
        tmp = chess.Board(start_fen or chess.STARTING_FEN)
        for i, uci in enumerate(moves_uci):
            mover = "w" if tmp.turn == chess.WHITE else "b"
            sign = 1 if mover == "w" else -1
            before = evals[i]
            after = evals[i + 1]
            p_before = score_to_win_prob(before["white_cp"], before["white_mate"])
            p_after = score_to_win_prob(after["white_cp"], after["white_mate"])
            # Win-probability loss from mover's perspective (>= 0).
            wp_drop = max(0.0, (p_before - p_after) * sign)

            cp_b = before["white_cp"] if before["white_cp"] is not None else (1200 if (before["white_mate"] or 0) > 0 else -1200)
            cp_a = after["white_cp"] if after["white_cp"] is not None else (1200 if (after["white_mate"] or 0) > 0 else -1200)
            cp_loss = max(0, (cp_b - cp_a) * sign)
            # Cap single-move loss contribution at 1000 cp so one mate oversight doesn't distort ACPL.
            side_losses[mover].append(min(1000, cp_loss))

            best_uci = before["best_uci"]
            label = ""
            if uci == best_uci:
                label = "best"
            elif wp_drop >= 0.20:
                label = "blunder"
                counts[mover]["blunder"] += 1
            elif wp_drop >= 0.10:
                label = "mistake"
                counts[mover]["mistake"] += 1
            elif wp_drop >= 0.05:
                label = "inaccuracy"
                counts[mover]["inaccuracy"] += 1

            move_reports.append(
                {
                    "ply": i,
                    "eval_text": after["score_text"],
                    "white_cp": after["white_cp"],
                    "white_mate": after["white_mate"],
                    "best_uci": best_uci,
                    "cp_loss": cp_loss,
                    "wp_drop": round(wp_drop, 4),
                    "label": label,
                }
            )
            tmp.push(chess.Move.from_uci(uci))

        def summarize(side: str) -> dict:
            losses = side_losses[side]
            acpl = round(sum(losses) / len(losses), 1) if losses else 0.0
            # Approximate accuracy curve mapping ACPL 0 -> ~100%, 50 -> ~80%, 100 -> ~65%.
            import math

            acc = round(max(0.0, min(100.0, 103.1668 * math.exp(-0.004354 * acpl) - 3.1669)), 1) if losses else 100.0
            return {
                "acpl": acpl,
                "accuracy": acc,
                "inaccuracies": counts[side]["inaccuracy"],
                "mistakes": counts[side]["mistake"],
                "blunders": counts[side]["blunder"],
            }

        return {
            "cancelled": False,
            "start_eval": evals[0],
            "moves": move_reports,
            "summary": {"w": summarize("w"), "b": summarize("b")},
        }

    def shutdown(self) -> None:
        self._review_cancel.set()
        try:
            self._send("quit")
            self.proc.wait(timeout=2.0)
        except Exception:
            self.proc.kill()


def board_summary(start_fen: str | None, moves_uci: list[str] | None = None, fen: str | None = None) -> dict:
    """Compute legal moves, check status, captured pieces, draw claims, and outcome."""
    if start_fen is not None or moves_uci is not None:
        board = replay_position(start_fen, moves_uci)
    else:
        board = chess.Board(fen or chess.STARTING_FEN)

    legal: dict[str, list[dict]] = {}
    for mv in board.legal_moves:
        fsq = chess.square_name(mv.from_square)
        tsq = chess.square_name(mv.to_square)
        legal.setdefault(fsq, []).append(
            {
                "to": tsq,
                "uci": mv.uci(),
                "promo": mv.promotion is not None,
                "capture": board.is_capture(mv),
            }
        )

    outcome = board.outcome(claim_draw=False)
    captured, mat_diff = captured_pieces_summary(board)
    can_threefold = board.can_claim_threefold_repetition()
    can_fifty = board.can_claim_fifty_moves()
    return {
        "fen": board.fen(),
        "turn": "w" if board.turn == chess.WHITE else "b",
        "in_check": board.is_check(),
        "king_sq": chess.square_name(board.king(board.turn)) if board.king(board.turn) is not None else "",
        "game_over": outcome is not None,
        "result": outcome.result() if outcome else "*",
        "termination": outcome.termination.name if outcome else "",
        "can_claim_draw": bool(can_threefold or can_fifty),
        "draw_reason": "THREEFOLD_REPETITION" if can_threefold else ("FIFTY_MOVES" if can_fifty else ""),
        "halfmove_clock": board.halfmove_clock,
        "fullmove_number": board.fullmove_number,
        "captured": captured,
        "material_diff": mat_diff,
        "legal": legal,
    }


def parse_input_pgn_or_fen(text: str) -> dict:
    """Parse pasted FEN or PGN text into start FEN, headers, and per-ply records."""
    raw = text.strip()
    if not raw:
        raise ValueError("Empty PGN/FEN input.")
    if "\n" not in raw and "/" in raw and "[" not in raw:
        b = chess.Board(raw)
        return {"start_fen": b.fen(), "moves": [], "headers": {}}

    game = chess.pgn.read_game(io.StringIO(raw))
    if game is None:
        raise ValueError("Could not parse PGN or FEN.")
    b = game.board()
    start_fen = b.fen()
    moves = []
    for mv in game.mainline_moves():
        san = b.san(mv)
        uci = mv.uci()
        move_num = b.fullmove_number
        white = b.turn == chess.WHITE
        b.push(mv)
        moves.append({"uci": uci, "san": san, "fen": b.fen(), "move_num": move_num, "white": white})
    return {"start_fen": start_fen, "moves": moves, "headers": dict(game.headers)}


def export_game_pgn(
    start_fen: str,
    moves_uci: list[str],
    headers: dict | None = None,
    result: str = "*",
) -> str:
    """Export the active board history as a clean standard PGN string."""
    game = chess.pgn.Game()
    hdrs = headers or {}
    game.headers["Event"] = str(hdrs.get("Event", "OpenMOR Local Game"))
    game.headers["Site"] = str(hdrs.get("Site", "Local"))
    game.headers["Date"] = str(hdrs.get("Date", time.strftime("%Y.%m.%d")))
    game.headers["White"] = str(hdrs.get("White", "White"))
    game.headers["Black"] = str(hdrs.get("Black", "Black"))
    game.headers["Result"] = result if result in ("1-0", "0-1", "1/2-1/2", "*") else "*"
    if "TimeControl" in hdrs and hdrs["TimeControl"]:
        game.headers["TimeControl"] = str(hdrs["TimeControl"])

    sf = start_fen or chess.STARTING_FEN
    if sf != chess.STARTING_FEN:
        game.setup(chess.Board(sf))

    node = game
    b = chess.Board(sf)
    for raw in moves_uci:
        mv = chess.Move.from_uci(raw)
        if mv not in b.legal_moves:
            break
        node = node.add_variation(mv)
        b.push(mv)

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return game.accept(exporter)


def list_master_players() -> list[dict]:
    """List downloaded attacking-master PGN archives available in `data/train/pgn/`."""
    items: list[dict] = []
    if MASTER_PGN_DIR.exists():
        for p in sorted(MASTER_PGN_DIR.glob("*.pgn")):
            items.append(
                {
                    "id": p.stem,
                    "name": PLAYER_LABELS.get(p.stem, p.stem),
                }
            )
    return items


def load_random_master_game(player_id: str | None = None) -> dict:
    """Pick a random decisive historical game from a chosen player archive (or any master)."""
    if MASTER_PGN_DIR.exists():
        pgn_files = sorted(MASTER_PGN_DIR.glob("*.pgn"))
        if player_id and player_id != "random":
            target = MASTER_PGN_DIR / f"{Path(player_id).name}.pgn"
            if not target.exists():
                raise FileNotFoundError(f"Archive not found for player: {player_id}")
            chosen = target
        elif pgn_files:
            chosen = random.choice(pgn_files)
        else:
            chosen = TAL_FALLBACK_PGN
    else:
        chosen = TAL_FALLBACK_PGN

    if not chosen.exists():
        raise FileNotFoundError("No historical master PGN archives found locally.")

    text = chosen.read_text(encoding="utf-8", errors="replace")
    chunks = [c for c in re.split(r"(?=\[Event )", text) if c.strip().startswith("[Event ")]
    decisive = [c for c in chunks if '[Result "1-0"]' in c or '[Result "0-1"]' in c]
    sample = random.choice(decisive or chunks[:50])
    parsed = parse_input_pgn_or_fen(sample)
    parsed["archive"] = PLAYER_LABELS.get(chosen.stem, chosen.stem)
    return parsed


def make_handler(engine: OpenMorUci):
    """Build an HTTP request handler bound to the shared `OpenMorUci` controller."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, obj: dict, status: int = 200) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                html = (GUI_DIR / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if parsed.path.startswith("/pieces/") and parsed.path.endswith(".svg"):
                name = Path(parsed.path).name
                svg_path = GUI_DIR / "pieces" / name
                if svg_path.exists():
                    svg = svg_path.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/svg+xml")
                    self.send_header("Content-Length", str(len(svg)))
                    self.send_header("Cache-Control", "max-age=86400")
                    self.end_headers()
                    self.wfile.write(svg)
                    return

            if parsed.path == "/api/players":
                self._send_json({"players": list_master_players()})
                return

            if parsed.path == "/api/tal_game":
                try:
                    self._send_json(load_random_master_game("Tal"))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                return

            if parsed.path == "/api/master_game":
                try:
                    qs = parse_qs(parsed.query)
                    pid = qs.get("player", ["random"])[0]
                    self._send_json(load_random_master_game(pid))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                return

            if parsed.path == "/api/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                client, snap = engine.subscribe()
                try:
                    self.wfile.write(f"data: {json.dumps({'type': 'state', 'data': snap})}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        msgs = client.pop_all(timeout=15.0)
                        if not msgs:
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                            continue
                        for msg in msgs:
                            self.wfile.write(f"data: {json.dumps(msg)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                except Exception:
                    pass
                finally:
                    engine.unsubscribe(client)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/api/state":
                    if "start_fen" in body or "moves" in body:
                        self._send_json(board_summary(body.get("start_fen"), body.get("moves")))
                    else:
                        self._send_json(board_summary(None, None, body.get("fen", chess.STARTING_FEN)))
                    return

                if parsed.path == "/api/move":
                    if "start_fen" in body or "moves" in body:
                        b = replay_position(body.get("start_fen"), body.get("moves"))
                    else:
                        b = chess.Board(body["fen"])
                    mv = chess.Move.from_uci(body["uci"])
                    if mv not in b.legal_moves:
                        self._send_json({"error": f"Illegal move: {body['uci']}"}, 400)
                        return
                    san = b.san(mv)
                    is_cap = b.is_capture(mv)
                    is_castle = b.is_castling(mv)
                    is_promo = mv.promotion is not None
                    move_num = b.fullmove_number
                    white = b.turn == chess.WHITE
                    b.push(mv)
                    sf = body.get("start_fen") if "start_fen" in body else None
                    new_moves = list(body.get("moves", [])) + [mv.uci()] if "moves" in body else None
                    out = board_summary(sf, new_moves, b.fen() if new_moves is None else None)
                    out.update(
                        {
                            "san": san,
                            "uci": mv.uci(),
                            "move_num": move_num,
                            "white": white,
                            "is_capture": is_cap,
                            "is_castle": is_castle,
                            "is_promo": is_promo,
                        }
                    )
                    self._send_json(out)
                    return

                if parsed.path == "/api/analyze":
                    snap = engine.start_analysis(
                        body.get("fen", chess.STARTING_FEN),
                        bool(body.get("enabled", True)),
                        body.get("options"),
                        body.get("start_fen"),
                        body.get("moves"),
                    )
                    self._send_json(snap)
                    return

                if parsed.path == "/api/engine_move":
                    res = engine.play_engine_move(
                        body.get("fen", chess.STARTING_FEN),
                        mode=body.get("mode", "movetime"),
                        movetime_ms=int(body.get("movetime_ms", 800)),
                        wtime_ms=body.get("wtime_ms"),
                        btime_ms=body.get("btime_ms"),
                        winc_ms=int(body.get("winc_ms", 0)),
                        binc_ms=int(body.get("binc_ms", 0)),
                        options=body.get("options"),
                        start_fen=body.get("start_fen"),
                        moves=body.get("moves"),
                    )
                    self._send_json(res)
                    return

                if parsed.path == "/api/hint":
                    res = engine.play_engine_move(
                        body.get("fen", chess.STARTING_FEN),
                        mode="movetime",
                        movetime_ms=int(body.get("movetime_ms", 500)),
                        options=body.get("options"),
                        start_fen=body.get("start_fen"),
                        moves=body.get("moves"),
                    )
                    self._send_json(res)
                    return

                if parsed.path == "/api/draw_offer":
                    b = replay_position(body.get("start_fen"), body.get("moves"))
                    if b.can_claim_threefold_repetition() or b.can_claim_fifty_moves() or b.is_insufficient_material():
                        self._send_json({"accepted": True, "reason": "Claimable rule draw"})
                        return
                    ev = engine.play_engine_move(
                        b.fen(),
                        mode="movetime",
                        movetime_ms=250,
                        options=body.get("options"),
                        start_fen=body.get("start_fen"),
                        moves=body.get("moves"),
                    )
                    wcp = ev.get("white_cp")
                    eng_side_sign = 1 if b.turn == chess.WHITE else -1
                    eng_cp = wcp * eng_side_sign if wcp is not None else 0
                    # Accept if position looks drawn after move 25 or engine feels worse.
                    accepted = (eng_cp <= -25) or (b.fullmove_number >= 25 and abs(eng_cp) <= 10)
                    reason = "OpenMOR accepts the draw." if accepted else "OpenMOR declines and plays on!"
                    self._send_json({"accepted": accepted, "reason": reason, "eval_text": ev.get("eval_text", "")})
                    return

                if parsed.path == "/api/review_game":
                    res = engine.review_game(
                        body.get("start_fen", chess.STARTING_FEN),
                        body.get("moves", []),
                        int(body.get("movetime_ms", 120)),
                    )
                    self._send_json(res)
                    return

                if parsed.path == "/api/new_game":
                    engine.new_game()
                    self._send_json({"ok": True})
                    return

                if parsed.path == "/api/stop":
                    engine.stop()
                    self._send_json({"ok": True})
                    return

                if parsed.path == "/api/parse_pgn":
                    self._send_json(parse_input_pgn_or_fen(body.get("text", "")))
                    return

                if parsed.path == "/api/export_pgn":
                    pgn = export_game_pgn(
                        body.get("start_fen", chess.STARTING_FEN),
                        body.get("moves", []),
                        body.get("headers"),
                        body.get("result", "*"),
                    )
                    self._send_json({"pgn": pgn})
                    return

                self.send_error(HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)

    return Handler


def find_free_port(preferred: int = 8765) -> int:
    """Return `preferred` when available, otherwise allocate an unused ephemeral port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def open_app_window(url: str) -> None:
    """Open the GUI in a frameless Edge app window when present, else the default browser."""
    edge_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for p in edge_candidates:
        if Path(p).exists():
            subprocess.Popen([p, f"--app={url}", "--window-size=1320,880"])
            return
    webbrowser.open(url)


def main() -> int:
    """Parse CLI arguments, launch OpenMOR and the local HTTP server, and clean up on exit."""
    parser = argparse.ArgumentParser(description="OpenMOR Study & Play GUI")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    port = find_free_port(args.port)
    engine = OpenMorUci(ENGINE_EXE)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(engine))
    url = f"http://127.0.0.1:{port}/"
    print(f"OpenMOR Study & Play GUI running at {url} (engine={ENGINE_EXE.name})")

    if not args.no_browser:
        threading.Timer(0.4, lambda: open_app_window(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
