"""Standalone local study and play GUI server for the OpenMOR UCI chess engine."""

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

ROOT = Path(__file__).resolve().parent.parent
GUI_DIR = Path(__file__).resolve().parent
ENGINE_EXE = ROOT / "build" / ("openmor.exe" if os.name == "nt" else "openmor")
TAL_PGN = ROOT / "data" / "train" / "tal_all.pgn"


def format_pv_san(fen: str, uci_moves: list[str], limit: int = 12) -> list[dict]:
    """Convert UCI PV move strings into SAN + move-number tokens from `fen`."""
    board = chess.Board(fen)
    tokens: list[dict] = []
    for raw in uci_moves[:limit]:
        try:
            mv = chess.Move.from_uci(raw)
            if mv not in board.legal_moves:
                break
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
    """Format White-perspective evaluation as +0.2 / -1.5 / #3."""
    if white_mate is not None:
        return f"#{white_mate}" if white_mate > 0 else f"-#{abs(white_mate)}"
    if white_cp is None:
        return "0.0"
    val = white_cp / 100.0
    if abs(val) < 0.05:
        return "0.0"
    return f"{val:+.1f}"


class OpenMorUci:
    """Thread-safe UCI controller managing a persistent OpenMOR subprocess."""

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
        self._listeners: list[queue.Queue] = []

        self._current_options = {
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
            "last_bestmove": "",
        }

        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        # Handshake + push initial defaults
        self._send("uci")
        self._wait_ready()
        for k, v in self._current_options.items():
            self._send_option(k, v)
        self._wait_ready()

    def _send(self, cmd: str) -> None:
        if self.proc.stdin is None:
            return
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _send_option(self, name: str, val) -> None:
        if isinstance(val, bool):
            sval = "true" if val else "false"
        else:
            sval = str(val)
        self._send(f"setoption name {name} value {sval}")

    def _wait_ready(self) -> None:
        self._ready_ev.clear()
        self._send("isready")
        self._ready_ev.wait(timeout=5.0)

    def _stop_search_locked(self) -> None:
        self._accept_info = False
        if self._searching:
            self._bestmove_ev.clear()
            self._send("stop")
            self._bestmove_ev.wait(timeout=2.0)
            self._searching = False
        self._wait_ready()

    def _broadcast(self, payload: dict) -> None:
        dead = []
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
        q: queue.Queue = queue.Queue(maxsize=64)
        with self._state_lock:
            self._listeners.append(q)
            snap = json.loads(json.dumps(self._snapshot))
        return q, snap

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._state_lock:
            if q in self._listeners:
                self._listeners.remove(q)

    def _read_loop(self) -> None:
        assert self.proc.stdout is not None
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
                self._bestmove_ev.set()
                self._broadcast({"type": "state", "data": snap})
                continue
            if line.startswith("info ") and self._accept_info:
                self._parse_info_line(line)

    def _parse_info_line(self, line: str) -> None:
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

        if depth is None or (score_cp is None and score_mate is None):
            return

        # Convert side-to-move UCI score into White perspective like Lichess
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
            if not self._accept_info:
                return
            if depth < int(self._snapshot.get("depth", 0)) and multipv == 1:
                self._snapshot["lines"] = {}
            self._snapshot["lines"][str(multipv)] = entry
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
        with self._cmd_lock:
            self._stop_search_locked()

            if options:
                for k in ("Threads", "Hash", "MultiPV", "TalMode", "Contempt", "SharpTiebreak", "DarkForestMax"):
                    if k in options and self._current_options.get(k) != options[k]:
                        self._current_options[k] = options[k]
                        self._send_option(k, options[k])
                self._wait_ready()

            b = chess.Board(fen)
            self._analysis_fen = fen
            self._analysis_turn = b.turn
            with self._state_lock:
                self._snapshot["fen"] = fen
                self._snapshot["enabled"] = bool(enabled)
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
        with self._cmd_lock:
            self._stop_search_locked()
            prev_mpv = self._current_options.get("MultiPV", 1)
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
            self._send(f"go movetime {max(100, int(movetime_ms))}")
            self._bestmove_ev.wait(timeout=max(5.0, movetime_ms / 1000.0 + 3.0))
            self._accept_info = False
            self._searching = False

            if prev_mpv != 1:
                self._send_option("MultiPV", prev_mpv)
                self._wait_ready()

            with self._state_lock:
                bm = self._snapshot.get("last_bestmove", "")
                l1 = self._snapshot.get("lines", {}).get("1", {})
                return {"uci": bm, "eval_text": l1.get("score_text", ""), "depth": l1.get("depth", 0)}

    def shutdown(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=2.0)
        except Exception:
            self.proc.kill()


def board_summary(fen: str) -> dict:
    """Compute legal moves, check status, and material balance from a FEN."""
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
    """Parse either a raw FEN line or a PGN game into mainline move records."""
    raw = text.strip()
    if not raw:
        raise ValueError("Empty PGN/FEN input.")
    # Try FEN first when single line without PGN headers/moves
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
    for mv in game.mainline_moves():
        san = b.san(mv)
        uci = mv.uci()
        move_num = b.fullmove_number
        white = b.turn == chess.WHITE
        b.push(mv)
        moves.append({"uci": uci, "san": san, "fen": b.fen(), "move_num": move_num, "white": white})
    return {"start_fen": start_fen, "moves": moves, "headers": dict(game.headers)}


def load_random_tal_game() -> dict:
    """Pick a decisive Mikhail Tal tournament game from data/train/tal_all.pgn."""
    if not TAL_PGN.exists():
        raise FileNotFoundError("data/train/tal_all.pgn is not present locally.")
    text = TAL_PGN.read_text(encoding="utf-8", errors="replace")
    chunks = re.split(r"(?=\[Event )", text)
    decisive = [c for c in chunks if ('[Result "1-0"]' in c or '[Result "0-1"]' in c) and "Tal," in c]
    sample = random.choice(decisive or chunks[:50])
    return parse_input_pgn_or_fen(sample)


def make_handler(engine: OpenMorUci):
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

            if parsed.path == "/api/tal_game":
                try:
                    self._send_json(load_random_tal_game())
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)
                return

            if parsed.path == "/api/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q, snap = engine.subscribe()
                try:
                    self.wfile.write(f"data: {json.dumps({'type': 'state', 'data': snap})}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=15.0)
                            self.wfile.write(f"data: {json.dumps(msg)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                except Exception:
                    pass
                finally:
                    engine.unsubscribe(q)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/api/state":
                    self._send_json(board_summary(body.get("fen", chess.STARTING_FEN)))
                    return
                if parsed.path == "/api/move":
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
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def open_app_window(url: str) -> None:
    edge_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for p in edge_candidates:
        if Path(p).exists():
            subprocess.Popen([p, f"--app={url}", "--window-size=1280,820"])
            return
    webbrowser.open(url)


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenMOR Study & Play GUI")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    port = find_free_port(args.port)
    engine = OpenMorUci(ENGINE_EXE)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(engine))
    url = f"http://127.0.0.1:{port}/"
    print(f"OpenMOR Study GUI running at {url} (engine={ENGINE_EXE.name})")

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
