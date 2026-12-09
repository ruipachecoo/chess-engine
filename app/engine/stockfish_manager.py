from __future__ import annotations

import io
import platform
import queue
import re
import subprocess
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import chess
import requests
from PySide6.QtCore import QThread, Signal

from app.config import ENGINES_DIR


@dataclass
class EngineInfo:
    engine_id: str
    name: str
    version: str
    path: Path
    source: str = "local"


@dataclass
class PVLine:
    multipv: int
    depth: int
    score_cp: int | None
    mate: int | None
    nodes: int
    nps: int
    pv_uci: list[str]
    pv_san: list[str]

    @property
    def best_uci(self) -> str | None:
        return self.pv_uci[0] if self.pv_uci else None

    @property
    def best_san(self) -> str | None:
        return self.pv_san[0] if self.pv_san else None

    def format_score(self) -> str:
        if self.mate is not None:
            return f"#{self.mate}" if self.mate > 0 else f"-#{abs(self.mate)}"
        if self.score_cp is not None:
            val = self.score_cp / 100.0
            return f"{val:+.2f}" if abs(val) < 10 else f"{val:+.1f}"
        return "0.00"


@dataclass
class AnalysisResult:
    fen: str
    engine_name: str
    lines: list[PVLine] = field(default_factory=list)
    piece_square: int | None = None
    piece_line: PVLine | None = None
    is_final: bool = False


STOCKFISH_CATALOG = [
    {"id": "sf_18", "name": "Stockfish 18", "tag": "sf_18", "version": "18"},
    {"id": "sf_17.1", "name": "Stockfish 17.1", "tag": "sf_17.1", "version": "17.1"},
    {"id": "sf_17", "name": "Stockfish 17", "tag": "sf_17", "version": "17"},
    {"id": "sf_16.1", "name": "Stockfish 16.1", "tag": "sf_16.1", "version": "16.1"},
    {"id": "sf_16", "name": "Stockfish 16", "tag": "sf_16", "version": "16"},
]


def _pick_best_windows_asset(assets: list[dict]) -> dict | None:
    by_name = {a["name"].lower(): a for a in assets}
    arch = platform.machine().lower()
    if "arm" in arch or "aarch64" in arch:
        preferences = [
            "stockfish-windows-arm64-universal.zip",
            "stockfish-windows-armv8-dotprod.zip",
            "stockfish-windows-armv8.zip",
        ]
    else:
        preferences = [
            "stockfish-windows-x86-64-avx2.zip",
            "stockfish-windows-x86-64-universal.zip",
            "stockfish-windows-x86-64-sse41-popcnt.zip",
            "stockfish-windows-x86-64-modern.zip",
            "stockfish-windows-x86-64.zip",
        ]
    for pref in preferences:
        if pref in by_name:
            return by_name[pref]
    for name, asset in by_name.items():
        if "windows" in name and name.endswith(".zip"):
            return asset
    return None


def download_stockfish_release(
    release_tag: str,
    progress_cb: Callable[[str, int], None] | None = None,
) -> Path:
    if progress_cb:
        progress_cb(f"Querying release {release_tag} on GitHub...", 5)

    api_url = f"https://api.github.com/repos/official-stockfish/Stockfish/releases/tags/{release_tag}"
    resp = requests.get(
        api_url,
        headers={"User-Agent": "ChessEngine/1.0"},
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()
    asset = _pick_best_windows_asset(data.get("assets", []))
    if not asset:
        raise RuntimeError(f"No Windows binary found for {release_tag}")

    dl_url = asset["browser_download_url"]
    total_size = int(asset.get("size") or 0)
    if progress_cb:
        progress_cb(f"Downloading {asset['name']}...", 15)

    dl = requests.get(dl_url, stream=True, timeout=60, headers={"User-Agent": "ChessEngine/1.0"})
    dl.raise_for_status()
    buf = io.BytesIO()
    downloaded = 0
    for chunk in dl.iter_content(chunk_size=131072):
        if not chunk:
            continue
        buf.write(chunk)
        downloaded += len(chunk)
        if progress_cb and total_size > 0:
            pct = 15 + int(70 * min(1.0, downloaded / total_size))
            progress_cb(f"Downloading {asset['name']} ({downloaded // 1024 // 1024} MB)...", pct)

    if progress_cb:
        progress_cb("Extracting Stockfish...", 88)

    target_dir = ENGINES_DIR / release_tag
    target_dir.mkdir(parents=True, exist_ok=True)
    buf.seek(0)
    extracted_exe: Path | None = None
    with zipfile.ZipFile(buf) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            filename = Path(member.filename).name
            if not filename.lower().endswith((".exe", ".nnue")):
                continue
            out_path = target_dir / filename
            with zf.open(member) as src, open(out_path, "wb") as dst:
                dst.write(src.read())
            if filename.lower().endswith(".exe") and "stockfish" in filename.lower():
                extracted_exe = out_path

    if extracted_exe is None or not extracted_exe.exists():
        raise RuntimeError(f"Stockfish executable not found in {asset['name']}")

    if progress_cb:
        progress_cb("Completed!", 100)
    return extracted_exe


def _parse_version_from_path(path: Path) -> str:
    joined = f"{path.parent.name} {path.stem}"
    m = re.search(r"(\d+(?:\.\d+)?)", joined)
    return m.group(1) if m else "custom"


def discover_engines(custom_entries: list[dict[str, str]] | None = None) -> list[EngineInfo]:
    engines: list[EngineInfo] = []
    seen_paths: set[str] = set()

    if ENGINES_DIR.exists():
        for exe in sorted(ENGINES_DIR.rglob("*.exe"), reverse=True):
            resolved = str(exe.resolve()).lower()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            ver = _parse_version_from_path(exe)
            parent = exe.parent.name
            if parent.startswith("sf_"):
                ver_label = parent.replace("sf_", "")
                display = f"Stockfish {ver_label}"
                eid = parent
            else:
                display = f"Stockfish {ver}" if "stockfish" in exe.stem.lower() else exe.stem
                eid = exe.stem.lower()
            engines.append(
                EngineInfo(
                    engine_id=eid,
                    name=display,
                    version=ver,
                    path=exe,
                    source="local",
                )
            )

    for entry in custom_entries or []:
        p = Path(entry.get("path", ""))
        if not p.exists():
            continue
        resolved = str(p.resolve()).lower()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        engines.append(
            EngineInfo(
                engine_id=entry.get("id") or p.stem.lower(),
                name=entry.get("name") or p.stem,
                version=_parse_version_from_path(p),
                path=p,
                source="custom",
            )
        )

    def sort_key(info: EngineInfo) -> tuple[int, list[int], str]:
        nums = [int(x) for x in re.findall(r"\d+", info.version)]
        return (0 if info.source == "local" else 1, [-n for n in nums], info.name)

    engines.sort(key=sort_key)
    return engines


class StockfishDownloadWorker(QThread):
    progress = Signal(str, int)
    finished_ok = Signal(str, str)
    failed = Signal(str)

    def __init__(self, release_tag: str, parent=None):
        super().__init__(parent)
        self.release_tag = release_tag

    def run(self) -> None:
        try:
            exe = download_stockfish_release(
                self.release_tag,
                progress_cb=lambda msg, pct: self.progress.emit(msg, pct),
            )
            self.finished_ok.emit(self.release_tag, str(exe))
        except Exception as exc:
            self.failed.emit(str(exc))


@dataclass
class _SearchRequest:
    fen: str
    depth: int
    multipv: int
    threads: int
    hash_mb: int
    piece_square: int | None = None
    searchmoves: list[str] = field(default_factory=list)
    enabled: bool = True


class StockfishWorker(QThread):
    analysis_updated = Signal(object)
    engine_ready = Signal(str)
    engine_error = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._req_queue: queue.Queue[_SearchRequest | None] = queue.Queue()
        self._engine_path: Path | None = None
        self._engine_display_name: str = "Stockfish"
        self._proc: subprocess.Popen[str] | None = None
        self._stop_requested = threading.Event()
        self._cancel_search = threading.Event()
        self._last_threads = -1
        self._last_hash = -1
        self._last_multipv = -1

    def set_engine(self, info: EngineInfo | None) -> None:
        with self._lock:
            new_path = info.path if info else None
            new_name = info.name if info else "Stockfish"
            if new_path == self._engine_path and new_name == self._engine_display_name:
                return
            self._engine_path = new_path
            self._engine_display_name = new_name
            self._last_threads = -1
            self._last_hash = -1
            self._last_multipv = -1
        self._cancel_search.set()
        self._terminate_proc()

    def request_analysis(
        self,
        fen: str,
        depth: int = 20,
        multipv: int = 2,
        threads: int = 4,
        hash_mb: int = 128,
        piece_square: int | None = None,
        enabled: bool = True,
    ) -> None:
        searchmoves: list[str] = []
        if piece_square is not None and enabled:
            try:
                board = chess.Board(fen)
                piece = board.piece_at(piece_square)
                if piece is not None and piece.color == board.turn:
                    searchmoves = [
                        m.uci()
                        for m in board.legal_moves
                        if m.from_square == piece_square
                    ]
            except Exception:
                searchmoves = []

        req = _SearchRequest(
            fen=fen,
            depth=max(1, min(40, depth)),
            multipv=max(1, min(5, multipv)),
            threads=max(1, min(32, threads)),
            hash_mb=max(16, min(2048, hash_mb)),
            piece_square=piece_square if searchmoves else None,
            searchmoves=searchmoves,
            enabled=enabled,
        )
        while True:
            try:
                self._req_queue.get_nowait()
            except queue.Empty:
                break
        self._cancel_search.set()
        self._send_stop_command()
        self._req_queue.put(req)

    def stop_worker(self) -> None:
        self._stop_requested.set()
        self._cancel_search.set()
        proc = self._proc
        if proc and proc.poll() is None and proc.stdin:
            try:
                proc.stdin.write("stop\nquit\n")
                proc.stdin.flush()
            except Exception:
                pass
        self._req_queue.put(None)

    def _send_stop_command(self) -> None:
        proc = self._proc
        if proc and proc.poll() is None and proc.stdin:
            try:
                proc.stdin.write("stop\n")
                proc.stdin.flush()
            except Exception:
                pass

    def _terminate_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    if proc.stdin:
                        try:
                            proc.stdin.write("quit\n")
                            proc.stdin.flush()
                        except Exception:
                            pass
                    proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _ensure_proc(self) -> subprocess.Popen[str] | None:
        with self._lock:
            engine_path = self._engine_path
            engine_name = self._engine_display_name

        if engine_path is None or not engine_path.exists():
            return None

        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [str(engine_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            cwd=str(engine_path.parent),
            creationflags=creation_flags,
        )
        self._proc = proc
        assert proc.stdin and proc.stdout
        proc.stdin.write("uci\n")
        proc.stdin.flush()

        reported_name = engine_name
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            if line.startswith("id name "):
                reported_name = line[8:].strip()
            elif line == "uciok":
                break

        proc.stdin.write("isready\n")
        proc.stdin.flush()
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line or line.strip() == "readyok":
                break

        self.engine_ready.emit(reported_name)
        return proc

    def _configure_options(self, proc: subprocess.Popen[str], req: _SearchRequest) -> None:
        assert proc.stdin and proc.stdout
        changed = False
        if req.threads != self._last_threads:
            proc.stdin.write(f"setoption name Threads value {req.threads}\n")
            self._last_threads = req.threads
            changed = True
        if req.hash_mb != self._last_hash:
            proc.stdin.write(f"setoption name Hash value {req.hash_mb}\n")
            self._last_hash = req.hash_mb
            changed = True
        if req.multipv != self._last_multipv:
            proc.stdin.write(f"setoption name MultiPV value {req.multipv}\n")
            self._last_multipv = req.multipv
            changed = True
        if changed:
            proc.stdin.write("isready\n")
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                if not line or line.strip() == "readyok":
                    break

    @staticmethod
    def _parse_info_line(line: str, board: chess.Board) -> PVLine | None:
        if " pv " not in line or " score " not in line:
            return None
        tokens = line.split()
        depth = 0
        multipv = 1
        score_cp: int | None = None
        mate: int | None = None
        nodes = 0
        nps = 0
        pv_uci: list[str] = []

        i = 0
        n = len(tokens)
        while i < n:
            tok = tokens[i]
            if tok == "depth" and i + 1 < n:
                depth = int(tokens[i + 1])
                i += 2
            elif tok == "multipv" and i + 1 < n:
                multipv = int(tokens[i + 1])
                i += 2
            elif tok == "nodes" and i + 1 < n:
                nodes = int(tokens[i + 1])
                i += 2
            elif tok == "nps" and i + 1 < n:
                nps = int(tokens[i + 1])
                i += 2
            elif tok == "score" and i + 2 < n:
                kind = tokens[i + 1]
                val = int(tokens[i + 2])
                sign = 1 if board.turn == chess.WHITE else -1
                if kind == "cp":
                    score_cp = val * sign
                    mate = None
                elif kind == "mate":
                    mate = val * sign
                    score_cp = None
                i += 3
            elif tok == "pv":
                pv_uci = tokens[i + 1 :]
                break
            else:
                i += 1

        if not pv_uci:
            return None

        tmp_board = board.copy(stack=False)
        pv_san: list[str] = []
        for uci in pv_uci[:12]:
            try:
                move = chess.Move.from_uci(uci)
                if move in tmp_board.legal_moves:
                    pv_san.append(tmp_board.san(move))
                    tmp_board.push(move)
                else:
                    break
            except Exception:
                break

        return PVLine(
            multipv=multipv,
            depth=depth,
            score_cp=score_cp,
            mate=mate,
            nodes=nodes,
            nps=nps,
            pv_uci=pv_uci,
            pv_san=pv_san,
        )

    def _run_search(
        self,
        proc: subprocess.Popen[str],
        board: chess.Board,
        fen: str,
        depth: int,
        multipv: int,
        searchmoves: list[str] | None = None,
        emit_updates: bool = True,
        existing_result: AnalysisResult | None = None,
    ) -> dict[int, PVLine]:
        assert proc.stdin and proc.stdout
        if multipv != self._last_multipv:
            proc.stdin.write(f"setoption name MultiPV value {multipv}\n")
            self._last_multipv = multipv
            proc.stdin.write("isready\n")
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                if not line or line.strip() == "readyok":
                    break

        proc.stdin.write(f"position fen {fen}\n")
        cmd = f"go depth {depth}"
        if searchmoves:
            cmd += " searchmoves " + " ".join(searchmoves)
        proc.stdin.write(cmd + "\n")
        proc.stdin.flush()

        lines_by_pv: dict[int, PVLine] = {}
        last_emit = 0.0
        engine_name = self._engine_display_name

        while True:
            raw = proc.stdout.readline()
            if not raw:
                break
            line = raw.strip()
            if line.startswith("bestmove"):
                break
            if self._cancel_search.is_set() or self._stop_requested.is_set():
                continue
            if line.startswith("info ") and " pv " in line:
                if " upperbound" in line or " lowerbound" in line:
                    continue
                parsed = self._parse_info_line(line, board)
                if parsed is not None:
                    lines_by_pv[parsed.multipv] = parsed
                    now = time.monotonic()
                    if emit_updates and (now - last_emit >= 0.08 or parsed.depth <= 6):
                        last_emit = now
                        ordered = [lines_by_pv[k] for k in sorted(lines_by_pv)]
                        res = AnalysisResult(
                            fen=fen,
                            engine_name=engine_name,
                            lines=ordered,
                            piece_square=existing_result.piece_square if existing_result else None,
                            piece_line=existing_result.piece_line if existing_result else None,
                            is_final=False,
                        )
                        self.analysis_updated.emit(res)

        return lines_by_pv

    def run(self) -> None:
        while not self._stop_requested.is_set():
            req = self._req_queue.get()
            if req is None or self._stop_requested.is_set():
                break

            if not req.enabled:
                self.analysis_updated.emit(
                    AnalysisResult(fen=req.fen, engine_name=self._engine_display_name, lines=[], is_final=True)
                )
                continue

            self._cancel_search.clear()
            try:
                board = chess.Board(req.fen)
            except Exception:
                continue

            if board.is_game_over() or not any(board.legal_moves):
                self.analysis_updated.emit(
                    AnalysisResult(fen=req.fen, engine_name=self._engine_display_name, lines=[], is_final=True)
                )
                continue

            try:
                proc = self._ensure_proc()
                if proc is None:
                    self.engine_error.emit("No Stockfish executable selected.")
                    continue

                self._configure_options(proc, req)
                lines_by_pv = self._run_search(
                    proc,
                    board,
                    req.fen,
                    depth=req.depth,
                    multipv=req.multipv,
                    emit_updates=True,
                )
                if self._cancel_search.is_set() or self._stop_requested.is_set():
                    continue

                ordered = [lines_by_pv[k] for k in sorted(lines_by_pv)]
                piece_line: PVLine | None = None
                if req.piece_square is not None and req.searchmoves:
                    best_overall = ordered[0].best_uci if ordered else None
                    if best_overall and best_overall in req.searchmoves:
                        piece_line = ordered[0]
                    else:
                        p_dict = self._run_search(
                            proc,
                            board,
                            req.fen,
                            depth=min(req.depth, 16),
                            multipv=1,
                            searchmoves=req.searchmoves,
                            emit_updates=False,
                        )
                        if not self._cancel_search.is_set() and 1 in p_dict:
                            piece_line = p_dict[1]

                if not self._cancel_search.is_set() and not self._stop_requested.is_set():
                    self.analysis_updated.emit(
                        AnalysisResult(
                            fen=req.fen,
                            engine_name=engine_name if False else self._engine_display_name,
                            lines=ordered,
                            piece_square=req.piece_square,
                            piece_line=piece_line,
                            is_final=True,
                        )
                    )
            except Exception as exc:
                self._terminate_proc()
                if not self._stop_requested.is_set() and not self._cancel_search.is_set():
                    self.engine_error.emit(f"Stockfish error: {exc}")

        self._terminate_proc()
