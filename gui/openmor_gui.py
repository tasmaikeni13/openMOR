"""Standalone local study and play GUI server for the OpenMOR UCI chess engine.

This module bridges a browser-based chessboard (`gui/index.html`) to the native
OpenMOR C++ executable over the Universal Chess Interface (UCI) protocol:
  - Spawns and manages one persistent OpenMOR subprocess with line-buffered I/O.
  - Parses UCI `info` and `bestmove` lines on a dedicated background reader thread.
  - Normalizes scores to White's perspective and formats PV lines into SAN tokens.
  - Broadcasts live analysis snapshots to connected browsers via Server-Sent Events (SSE).
  - Serves static assets and JSON REST endpoints for move validation, analysis control,
    timed play-vs-engine moves, PGN/FEN loading, and random Tal game selection.
  - Picks a free localhost port and opens a frameless Edge app window when available.
"""

from __future__ import annotations

import argparse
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
from urllib.parse import urlparse

import chess
import chess.pgn

# Resolve paths relative to this file so the server works regardless of the caller's cwd.
ROOT = Path(__file__).resolve().parent.parent
GUI_DIR = Path(__file__).resolve().parent
# Platform-appropriate binary name built under `build/`.
ENGINE_EXE = ROOT / "build" / ("openmor.exe" if os.name == "nt" else "openmor")
# Optional local PGN collection used by the "Load Tal Game" button.
TAL_PGN = ROOT / "data" / "train" / "tal_all.pgn"


def format_pv_san(fen: str, uci_moves: list[str], limit: int = 12) -> list[dict]:
    """Convert UCI PV move strings into SAN + move-number tokens from `fen`.

    Engines emit principal variations (PVs) as coordinate UCI strings like
    `e2e4`. This walks a throwaway `python-chess` board from `fen` so each move
    can be rendered in human-readable SAN alongside its fullmove number and side
    to move, stopping cleanly if a PV tail is truncated or illegal.
    """
    board = chess.Board(fen)
    tokens: list[dict] = []
    # Cap displayed depth so the PV panel stays compact and fast to serialize.
    for raw in uci_moves[:limit]:
        try:
            mv = chess.Move.from_uci(raw)
            # Guard against stale or malformed moves from an interrupted search.
            if mv not in board.legal_moves:
                break
            # Compute SAN, move number, and side BEFORE pushing (push flips turn
            # and increments fullmove_number after Black's reply).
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
    """Format a White-perspective evaluation as `+0.2`, `-1.5`, `#3`, or `-#3`.

    Forced mates take precedence over centipawn scores. Near-zero centipawn
    values are clamped to `0.0` so the UI never displays a confusing `-0.0`.
    """
    if white_mate is not None:
        return f"#{white_mate}" if white_mate > 0 else f"-#{abs(white_mate)}"
    if white_cp is None:
        return "0.0"
    val = white_cp / 100.0
    # Anything strictly inside (-5 cp, +5 cp) rounds to 0.0 at one decimal place.
    if abs(val) < 0.05:
        return "0.0"
    return f"{val:+.1f}"


class OpenMorUci:
    """Thread-safe UCI controller managing a persistent OpenMOR subprocess.

    Keeping one engine process alive avoids reload overhead and preserves its
    transposition table and NNUE state across positions.

    Concurrency model:
      - `_cmd_lock`: serializes outbound command sequences (`start_analysis`,
        `play_engine_move`) so concurrent HTTP threads cannot interleave
        `stop`, `setoption`, `position`, and `go` commands.
      - `_state_lock`: guards `_snapshot`, `_listeners`, and `_searching`
        between the background `_read_loop` thread and HTTP/SSE threads.
        Lock order is strictly `_cmd_lock` -> `_state_lock` (never reversed),
        because `_read_loop` never acquires `_cmd_lock`.
      - `_ready_ev` / `_bestmove_ev`: `threading.Event` barriers set by
        `_read_loop` when the engine replies with `readyok` or `bestmove`.
      - `_accept_info`: gates whether incoming `info` lines update `_snapshot`,
        filtering out late lines emitted between `stop` and `bestmove`.
    """

    def __init__(self, exe_path: Path):
        """Spawn the OpenMOR executable, start the reader thread, and run the UCI handshake."""
        if not exe_path.exists():
            raise FileNotFoundError(f"OpenMOR executable not found at {exe_path}")
        self.exe_path = exe_path
        # Run with line-buffered text pipes (`bufsize=1`) so UCI lines flush
        # immediately. Merge stderr into stdout so a full stderr pipe buffer can
        # never deadlock the engine, and set `cwd=ROOT` so relative engine asset
        # paths (e.g. NNUE weights) resolve against the repository root.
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
        # One bounded Queue per connected SSE client (`/api/stream`).
        self._listeners: list[queue.Queue] = []

        # Default UCI options pushed on startup and tracked to skip redundant `setoption` calls.
        self._current_options = {
            # Use half the logical CPU count capped at 4 so Lazy SMP stays responsive on desktop.
            "Threads": max(1, min(4, (os.cpu_count() or 4) // 2)),
            "Hash": 128,
            "MultiPV": 1,
            "TalMode": True,
            "Contempt": 34,
            "SharpTiebreak": 22,
            "DarkForestMax": 34,
        }
        self._searching = False
        self._accept_info = False
        # Tracked separately from `_snapshot` so `_parse_info_line` knows which side's
        # perspective UCI scores are reported from while building each entry.
        self._analysis_fen = chess.STARTING_FEN
        self._analysis_turn = chess.WHITE
        # Latest engine state pushed to new SSE subscribers and updated on every info/bestmove.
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
            "last_bestmove": "",
        }

        # Daemon thread ensures the process can exit even if stdout closes unexpectedly.
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        # Standard UCI startup handshake: enter UCI mode, confirm readiness, apply
        # initial option defaults, and wait for the engine to reallocate/initialize.
        self._send("uci")
        self._wait_ready()
        for k, v in self._current_options.items():
            self._send_option(k, v)
        self._wait_ready()

    def _send(self, cmd: str) -> None:
        """Write one newline-terminated UCI command to the engine's stdin and flush."""
        if self.proc.stdin is None:
            return
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _send_option(self, name: str, val) -> None:
        """Format and send a UCI `setoption` command, normalizing Python bools to lowercase."""
        # UCI check options expect literal "true"/"false", not Python's "True"/"False".
        if isinstance(val, bool):
            sval = "true" if val else "false"
        else:
            sval = str(val)
        self._send(f"setoption name {name} value {sval}")

    def _wait_ready(self) -> None:
        """Send `isready` and block until `readyok` arrives (bounded to avoid hanging HTTP threads)."""
        self._ready_ev.clear()
        self._send("isready")
        self._ready_ev.wait(timeout=5.0)

    def _stop_search_locked(self) -> None:
        """Halt any active search and synchronize the engine before issuing new commands.

        Caller must hold `_cmd_lock`. Clearing `_accept_info` first ensures late
        `info` lines already buffered in stdout do not mutate the upcoming state.
        """
        self._accept_info = False
        if self._searching:
            self._bestmove_ev.clear()
            self._send("stop")
            self._bestmove_ev.wait(timeout=2.0)
            self._searching = False
        # Confirm the engine finished tearing down the previous search before returning.
        self._wait_ready()

    def _broadcast(self, payload: dict) -> None:
        """Push a state event to every SSE subscriber without blocking the reader thread.

        Slow or disconnected clients whose queues fill up are evicted so a stalled
        browser tab cannot stall engine I/O or accumulate unbounded memory.
        """
        dead = []
        # Copy the listener list under lock so `put_nowait` runs without holding `_state_lock`.
        with self._state_lock:
            targets = list(self._listeners)
        for q in targets:
            try:
                q.put_nowait(payload)
            except queue.Full:
                dead.append(q)
        if dead:
            with self._state_lock:
                for q in dead:
                    if q in self._listeners:
                        self._listeners.remove(q)

    def subscribe(self) -> tuple[queue.Queue, dict]:
        """Register a new SSE listener queue and atomically capture the initial snapshot."""
        q: queue.Queue = queue.Queue(maxsize=64)
        with self._state_lock:
            self._listeners.append(q)
            # Round-trip through JSON to produce an isolated deep copy of nested dicts/lists.
            snap = json.loads(json.dumps(self._snapshot))
        return q, snap

    def unsubscribe(self, q: queue.Queue) -> None:
        """Remove an SSE listener queue when its HTTP stream closes."""
        with self._state_lock:
            if q in self._listeners:
                self._listeners.remove(q)

    def _read_loop(self) -> None:
        """Continuously read UCI output lines from stdout on the background thread.

        Routes synchronization replies (`readyok`, `bestmove`) to waiting events
        and forwards active search `info` lines to `_parse_info_line`.
        """
        assert self.proc.stdout is not None
        # Iteration blocks per line and terminates automatically on subprocess EOF.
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
                with self._state_lock:
                    self._searching = False
                    self._snapshot["running"] = False
                    self._snapshot["last_bestmove"] = bm
                    snap = json.loads(json.dumps(self._snapshot))
                # Signal waiters after `_snapshot` reflects the final bestmove.
                self._bestmove_ev.set()
                self._broadcast({"type": "state", "data": snap})
                continue
            # Ignore stray/stale `info` lines emitted when no search is being accepted.
            if line.startswith("info ") and self._accept_info:
                self._parse_info_line(line)

    def _parse_info_line(self, line: str) -> None:
        """Parse a UCI `info` line via token scanning and aggregate MultiPV state.

        This uses a linear whitespace-token loop over `line.split()` (rather than
        regular expressions) so optional fields can appear in any order and the
        trailing `pv` token cleanly consumes all remaining moves to end-of-line.
        """
        toks = line.split()
        # Start at index 1 to skip the leading "info" keyword.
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

        # Walk key-value tokens; skip unknown UCI keywords (e.g. `currmove`, `time`, `tbhits`).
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
                # In UCI syntax `pv` extends to the end of the line.
                pv = toks[i + 1 :]
                break
            else:
                i += 1

        # Ignore progress-only info lines (e.g. currmove/hashfull updates without a score).
        if depth is None or (score_cp is None and score_mate is None):
            return

        # Convert side-to-move UCI score into White perspective like Lichess
        # (positive favors White, negative favors Black, e.g. Black mate-in-3 -> -#3).
        sign = 1 if self._analysis_turn == chess.WHITE else -1
        white_cp = score_cp * sign if score_cp is not None else None
        white_mate = score_mate * sign if score_mate is not None else None
        san_tokens = format_pv_san(self._analysis_fen, pv, limit=12)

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
            # Re-check `_accept_info` under lock to close the stop-vs-parse race window.
            if not self._accept_info:
                return
            # If a fresh lower-depth PV #1 arrives, discard deeper lines from the previous run.
            if depth < int(self._snapshot.get("depth", 0)) and multipv == 1:
                self._snapshot["lines"] = {}
            # Key by string MultiPV index ("1", "2", ...) to match JSON object keys in JS.
            self._snapshot["lines"][str(multipv)] = entry
            # Promote search headline metrics from the primary line (MultiPV 1).
            if multipv == 1:
                self._snapshot["depth"] = depth
                self._snapshot["seldepth"] = seldepth
                self._snapshot["bestmove"] = pv[0] if pv else ""
            if nodes is not None:
                self._snapshot["nodes"] = nodes
            if nps is not None:
                self._snapshot["nps"] = nps
            self._snapshot["hashfull"] = hashfull
            snap = json.loads(json.dumps(self._snapshot))

        self._broadcast({"type": "state", "data": snap})

    def start_analysis(self, fen: str, enabled: bool, options: dict | None = None) -> dict:
        """Stop any prior search, apply changed UCI options, and start `go infinite` if enabled."""
        with self._cmd_lock:
            self._stop_search_locked()

            # Send only options whose values changed so hash/threads are not needlessly reset.
            if options:
                for k in ("Threads", "Hash", "MultiPV", "TalMode", "Contempt", "SharpTiebreak", "DarkForestMax"):
                    if k in options and self._current_options.get(k) != options[k]:
                        self._current_options[k] = options[k]
                        self._send_option(k, options[k])
                self._wait_ready()

            b = chess.Board(fen)
            self._analysis_fen = fen
            self._analysis_turn = b.turn
            # Reset snapshot metrics and broadcast immediately so the UI clears stale PVs right away.
            with self._state_lock:
                self._snapshot["fen"] = fen
                self._snapshot["enabled"] = bool(enabled)
                # Never launch a search on terminal positions (checkmate, stalemate, draw).
                self._snapshot["running"] = bool(enabled and not b.is_game_over())
                self._snapshot["depth"] = 0
                self._snapshot["seldepth"] = 0
                self._snapshot["nodes"] = 0
                self._snapshot["nps"] = 0
                self._snapshot["lines"] = {}
                self._snapshot["bestmove"] = ""
                snap = json.loads(json.dumps(self._snapshot))

            self._broadcast({"type": "state", "data": snap})

            if enabled and not b.is_game_over():
                self._accept_info = True
                self._searching = True
                self._send(f"position fen {fen}")
                self._send("go infinite")
            return snap

    def play_engine_move(self, fen: str, movetime_ms: int = 800, options: dict | None = None) -> dict:
        """Run a timed single-PV search and return the engine's chosen UCI move and eval.

        Temporarily overrides `MultiPV` to 1 so 100% of search time focuses on the
        strongest move, then restores the user's previous `MultiPV` setting.
        """
        with self._cmd_lock:
            self._stop_search_locked()
            prev_mpv = self._current_options.get("MultiPV", 1)
            # Apply playing options (excluding MultiPV, which is forced to 1 below).
            if options:
                for k in ("Threads", "Hash", "TalMode", "Contempt", "SharpTiebreak", "DarkForestMax"):
                    if k in options and self._current_options.get(k) != options[k]:
                        self._current_options[k] = options[k]
                        self._send_option(k, options[k])
            if prev_mpv != 1:
                self._send_option("MultiPV", 1)
            self._wait_ready()

            b = chess.Board(fen)
            self._analysis_fen = fen
            self._analysis_turn = b.turn
            with self._state_lock:
                self._snapshot["fen"] = fen
                self._snapshot["running"] = True
                self._snapshot["lines"] = {}
                self._snapshot["bestmove"] = ""
                self._snapshot["last_bestmove"] = ""

            self._accept_info = True
            self._searching = True
            self._bestmove_ev.clear()
            self._send(f"position fen {fen}")
            # Enforce a 100 ms floor and allow extra timeout slack for engine shutdown overhead.
            self._send(f"go movetime {max(100, int(movetime_ms))}")
            self._bestmove_ev.wait(timeout=max(5.0, movetime_ms / 1000.0 + 3.0))
            self._accept_info = False
            self._searching = False

            # Restore the user's analysis MultiPV setting without altering `_current_options["MultiPV"]`.
            if prev_mpv != 1:
                self._send_option("MultiPV", prev_mpv)
                self._wait_ready()

            with self._state_lock:
                bm = self._snapshot.get("last_bestmove", "")
                l1 = self._snapshot.get("lines", {}).get("1", {})
                return {"uci": bm, "eval_text": l1.get("score_text", ""), "depth": l1.get("depth", 0)}

    def shutdown(self) -> None:
        """Ask OpenMOR to exit gracefully via `quit`, falling back to force-kill on timeout."""
        try:
            self._send("quit")
            self.proc.wait(timeout=2.0)
        except Exception:
            self.proc.kill()


def board_summary(fen: str) -> dict:
    """Compute legal moves, check status, and game outcome from a FEN.

    Groups legal moves by origin square (`from_sq -> list[dict]`) so the browser
    can perform O(1) lookup for legal-destination dots, capture rings, and
    promotion dialogs without duplicating chess rule logic in JavaScript.
    """
    board = chess.Board(fen)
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
    # `outcome()` covers checkmate, stalemate, insufficient material, 50-move, and repetition rules.
    outcome = board.outcome()
    return {
        "fen": board.fen(),
        "turn": "w" if board.turn == chess.WHITE else "b",
        "in_check": board.is_check(),
        "king_sq": chess.square_name(board.king(board.turn)) if board.king(board.turn) is not None else "",
        "game_over": outcome is not None,
        "result": outcome.result() if outcome else "*",
        "termination": outcome.termination.name if outcome else "",
        "legal": legal,
    }


def parse_input_pgn_or_fen(text: str) -> dict:
    """Parse either a raw FEN line or a PGN game into mainline move records.

    Stores the resulting FEN after every move so clicking any ply in the move
    list can jump immediately without replaying the game from scratch.
    """
    raw = text.strip()
    if not raw:
        raise ValueError("Empty PGN/FEN input.")
    # Treat a single line containing rank slashes and no PGN header brackets as a raw FEN.
    if "\n" not in raw and "/" in raw and "[" not in raw:
        b = chess.Board(raw)
        return {"start_fen": b.fen(), "moves": [], "headers": {}}

    import io

    game = chess.pgn.read_game(io.StringIO(raw))
    if game is None:
        raise ValueError("Could not parse PGN or FEN.")
    b = game.board()
    start_fen = b.fen()
    moves = []
    # Walk only the PGN mainline (ignoring side variations and comments).
    for mv in game.mainline_moves():
        # Capture SAN, move number, and side before pushing (same reason as `format_pv_san`).
        san = b.san(mv)
        uci = mv.uci()
        move_num = b.fullmove_number
        white = b.turn == chess.WHITE
        b.push(mv)
        moves.append({"uci": uci, "san": san, "fen": b.fen(), "move_num": move_num, "white": white})
    return {"start_fen": start_fen, "moves": moves, "headers": dict(game.headers)}


def load_random_tal_game() -> dict:
    """Pick a decisive Mikhail Tal tournament game from `data/train/tal_all.pgn`."""
    if not TAL_PGN.exists():
        raise FileNotFoundError("data/train/tal_all.pgn is not present locally.")
    text = TAL_PGN.read_text(encoding="utf-8", errors="replace")
    # Positive lookahead splits right before each `[Event ` tag while keeping the tag intact.
    chunks = re.split(r"(?=\[Event )", text)
    # Prefer decisive (non-drawn) games featuring "Tal," in the PGN headers.
    decisive = [c for c in chunks if ('[Result "1-0"]' in c or '[Result "0-1"]' in c) and "Tal," in c]
    sample = random.choice(decisive or chunks[:50])
    return parse_input_pgn_or_fen(sample)


def make_handler(engine: OpenMorUci):
    """Build a request handler class bound to the shared `OpenMorUci` instance.

    HTTP endpoints:
      GET  `/`                 - Serve `gui/index.html`.
      GET  `/pieces/<name>.svg`- Serve piece SVGs from `gui/pieces/` (cached 24h).
      GET  `/api/tal_game`     - Return a random decisive Tal game as parsed JSON.
      GET  `/api/stream`       - Server-Sent Events (SSE) stream of engine snapshots.
      POST `/api/state`        - Validate a FEN and return legal moves/check/outcome.
      POST `/api/move`         - Validate and apply one UCI move; return updated summary.
      POST `/api/analyze`      - Start/stop infinite analysis with optional UCI options.
      POST `/api/engine_move`  - Run a timed single-PV search and return the best move.
      POST `/api/parse_pgn`    - Parse pasted FEN or PGN text into mainline move records.
    """

    class Handler(BaseHTTPRequestHandler):
        """Per-request HTTP handler executed on worker threads of `ThreadingHTTPServer`."""

        def log_message(self, fmt, *args):
            """Suppress default per-request stderr access logs to keep the console clean."""
            return

        def _send_json(self, obj: dict, status: int = 200) -> None:
            """Serialize `obj` as UTF-8 JSON with `no-store` caching disabled."""
            data = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            """Read `Content-Length` bytes from the request body and decode them as JSON."""
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            """Serve static GUI files, random Tal games, and the SSE analysis stream."""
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
                # Strip directory components with `.name` to prevent path traversal outside `gui/pieces/`.
                name = Path(parsed.path).name
                svg_path = GUI_DIR / "pieces" / name
                if svg_path.exists():
                    svg = svg_path.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/svg+xml")
                    self.send_header("Content-Length", str(len(svg)))
                    # Piece artwork is static, so allow 24-hour browser caching.
                    self.send_header("Cache-Control", "max-age=86400")
                    self.end_headers()
                    self.wfile.write(svg)
                    return

            if parsed.path == "/api/tal_game":
                try:
                    self._send_json(load_random_tal_game())
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                return

            if parsed.path == "/api/stream":
                # Keep one HTTP response open and push `data: <json>\n\n` SSE frames.
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q, snap = engine.subscribe()
                try:
                    # Send the current snapshot immediately so reconnecting clients sync right away.
                    self.wfile.write(f"data: {json.dumps({'type': 'state', 'data': snap})}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=15.0)
                            self.wfile.write(f"data: {json.dumps(msg)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            # Emit an SSE comment heartbeat to keep the socket alive and detect disconnects.
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                except Exception:
                    # Client disconnected or socket closed; exit cleanly into `finally`.
                    pass
                finally:
                    engine.unsubscribe(q)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            """Dispatch JSON POST endpoints for board state, moves, analysis, and PGN parsing."""
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/api/state":
                    self._send_json(board_summary(body.get("fen", chess.STARTING_FEN)))
                    return
                if parsed.path == "/api/move":
                    # Re-validate move legality server-side so the UI can never reach an illegal FEN.
                    b = chess.Board(body["fen"])
                    mv = chess.Move.from_uci(body["uci"])
                    if mv not in b.legal_moves:
                        self._send_json({"error": f"Illegal move: {body['uci']}"}, 400)
                        return
                    san = b.san(mv)
                    move_num = b.fullmove_number
                    white = b.turn == chess.WHITE
                    b.push(mv)
                    out = board_summary(b.fen())
                    out.update({"san": san, "uci": mv.uci(), "move_num": move_num, "white": white})
                    self._send_json(out)
                    return
                if parsed.path == "/api/analyze":
                    snap = engine.start_analysis(
                        body.get("fen", chess.STARTING_FEN),
                        bool(body.get("enabled", True)),
                        body.get("options"),
                    )
                    self._send_json(snap)
                    return
                if parsed.path == "/api/engine_move":
                    res = engine.play_engine_move(
                        body["fen"],
                        int(body.get("movetime_ms", 800)),
                        body.get("options"),
                    )
                    self._send_json(res)
                    return
                if parsed.path == "/api/parse_pgn":
                    self._send_json(parse_input_pgn_or_fen(body.get("text", "")))
                    return
                self.send_error(HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)

    return Handler


def find_free_port(preferred: int = 8765) -> int:
    """Return `preferred` if nothing accepts connections on it, else an OS-assigned free port."""
    # `connect_ex` returns non-zero when no listener is bound on 127.0.0.1:preferred.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    # Binding port 0 lets the OS pick an unused ephemeral port; close immediately before HTTP bind
    # (note: a narrow race window exists between probing/releasing and `ThreadingHTTPServer` bind).
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def open_app_window(url: str) -> None:
    """Launch `url` in a chromeless Microsoft Edge app window, falling back to the default browser."""
    edge_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for p in edge_candidates:
        if Path(p).exists():
            # `--app=` hides tabs/address bar so the local web UI feels like a native desktop tool.
            subprocess.Popen([p, f"--app={url}", "--window-size=1280,820"])
            return
    webbrowser.open(url)


def main() -> int:
    """Parse CLI flags, start OpenMOR and the HTTP server on localhost, and shut down cleanly."""
    parser = argparse.ArgumentParser(description="OpenMOR Study & Play GUI")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    port = find_free_port(args.port)
    engine = OpenMorUci(ENGINE_EXE)
    # Bind strictly to loopback (127.0.0.1) so the local engine server is not exposed on the LAN.
    # `ThreadingHTTPServer` lets long-lived `/api/stream` SSE connections run alongside POST calls.
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(engine))
    url = f"http://127.0.0.1:{port}/"
    print(f"OpenMOR Study GUI running at {url} (engine={ENGINE_EXE.name})")

    # Wait briefly so `serve_forever()` is accepting sockets before the browser requests `/`.
    if not args.no_browser:
        threading.Timer(0.4, lambda: open_app_window(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # Always close the listening socket and terminate the persistent OpenMOR subprocess.
        server.server_close()
        engine.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
