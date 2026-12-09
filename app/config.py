from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
ENGINES_DIR = BASE_DIR / "engines"
CONFIG_PATH = BASE_DIR / "config.json"

ASSETS_DIR.mkdir(parents=True, exist_ok=True)
ENGINES_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_ACCENT_COLOR = "#B91C1C"

BOARD_THEMES = {
    "Dark Slate": ("#CBD5E1", "#475569"),
    "ChessEngine": ("#F0D9B5", "#B58863"),
    "Chess.com Green": ("#EEEED2", "#769656"),
    "Lichess Blue": ("#DEE3E6", "#8CA2AD"),
}


@dataclass
class AppConfig:
    stockfish_enabled: bool = True
    selected_engine_id: str = ""
    custom_engines: list[dict[str, str]] = field(default_factory=list)
    engine_threads: int = 4
    engine_hash_mb: int = 128
    engine_depth: int = 20
    engine_multipv: int = 2
    board_theme: str = "Dark Slate"
    accent_color: str = DEFAULT_ACCENT_COLOR
    always_on_top: bool = False
    live_track_interval_ms: int = 220
    auto_orient: bool = True
    auto_detect_position_jump: bool = True
    analyze_selected_piece: bool = True

    @classmethod
    def load(cls) -> "AppConfig":
        if not CONFIG_PATH.exists():
            return cls()
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            valid_fields = {f for f in cls.__dataclass_fields__}
            filtered = {k: v for k, v in data.items() if k in valid_fields}
            return cls(**filtered)
        except Exception:
            return cls()

    def save(self) -> None:
        CONFIG_PATH.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
