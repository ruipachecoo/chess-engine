from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from app.config import BOARD_THEMES, DEFAULT_ACCENT_COLOR, AppConfig
from app.engine.stockfish_manager import (
    STOCKFISH_CATALOG,
    StockfishDownloadWorker,
    discover_engines,
)
from app.ui.theme import build_stylesheet, normalize_accent_color


class SideToMoveDialog(QDialog):
    def __init__(self, accent_color: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Side to Move")
        self.setMinimumWidth(390)
        self.side_to_move: bool | None = None
        self.setStyleSheet(build_stylesheet(accent_color))

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(14)

        prompt = QLabel("Which side is to move?")
        root.addWidget(prompt)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        white_btn = QPushButton("White to move")
        white_btn.setProperty("class", "PrimaryBtn")
        white_btn.clicked.connect(lambda: self._choose_side(True))
        black_btn = QPushButton("Black to move")
        black_btn.setProperty("class", "PrimaryBtn")
        black_btn.clicked.connect(lambda: self._choose_side(False))
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setProperty("class", "SecondaryBtn")
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(white_btn, 1)
        buttons.addWidget(black_btn, 1)
        buttons.addWidget(cancel_btn)
        root.addLayout(buttons)

    def _choose_side(self, white_to_move: bool) -> None:
        self.side_to_move = white_to_move
        self.accept()


class SettingsDialog(QDialog):
    engines_changed = Signal()

    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings & Stockfish Versions")
        self.setMinimumWidth(480)
        self.config = config
        self._selected_accent = normalize_accent_color(config.accent_color)
        self._dl_worker: StockfishDownloadWorker | None = None
        self.setStyleSheet(build_stylesheet(self._selected_accent))

        root = QVBoxLayout(self)
        root.setSpacing(12)

        sf_group = QGroupBox("Stockfish Versions")
        sf_layout = QVBoxLayout(sf_group)

        self.installed_label = QLabel()
        self.installed_label.setWordWrap(True)
        sf_layout.addWidget(self.installed_label)

        dl_row = QHBoxLayout()
        self.catalog_combo = QComboBox()
        for item in STOCKFISH_CATALOG:
            self.catalog_combo.addItem(item["name"], item["tag"])
        self.dl_btn = QPushButton("Download Version")
        self.dl_btn.setProperty("class", "PrimaryBtn")
        self.dl_btn.clicked.connect(self._start_download)
        self.add_custom_btn = QPushButton("Add .exe...")
        self.add_custom_btn.setProperty("class", "SecondaryBtn")
        self.add_custom_btn.clicked.connect(self._add_custom_engine)
        dl_row.addWidget(self.catalog_combo, 1)
        dl_row.addWidget(self.dl_btn)
        dl_row.addWidget(self.add_custom_btn)
        sf_layout.addLayout(dl_row)

        self.dl_status = QLabel("")
        self.dl_status.setStyleSheet("color: #94A3B8; font-size: 11px;")
        self.dl_progress = QProgressBar()
        self.dl_progress.setRange(0, 100)
        self.dl_progress.setVisible(False)
        sf_layout.addWidget(self.dl_status)
        sf_layout.addWidget(self.dl_progress)
        root.addWidget(sf_group)

        eng_group = QGroupBox("Stockfish Analysis")
        eng_form = QFormLayout(eng_group)

        self.depth_spin = QSpinBox()
        self.depth_spin.setRange(8, 35)
        self.depth_spin.setValue(config.engine_depth)

        self.multipv_spin = QSpinBox()
        self.multipv_spin.setRange(1, 3)
        self.multipv_spin.setValue(config.engine_multipv)

        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, 32)
        self.threads_spin.setValue(config.engine_threads)

        self.hash_spin = QSpinBox()
        self.hash_spin.setRange(16, 2048)
        self.hash_spin.setSingleStep(32)
        self.hash_spin.setValue(config.engine_hash_mb)

        self.piece_best_chk = QCheckBox("Show best move for the selected piece")
        self.piece_best_chk.setChecked(config.analyze_selected_piece)

        eng_form.addRow("Depth:", self.depth_spin)
        eng_form.addRow("Lines (Multi-PV):", self.multipv_spin)
        eng_form.addRow("CPU Threads:", self.threads_spin)
        eng_form.addRow("Hash (MB):", self.hash_spin)
        eng_form.addRow("", self.piece_best_chk)
        root.addWidget(eng_group)

        ui_group = QGroupBox("Scanner & Dark Theme Appearance")
        ui_form = QFormLayout(ui_group)

        color_row = QHBoxLayout()
        self.color_preview = QLabel()
        self.color_preview.setFixedSize(28, 24)
        self.color_hex_label = QLabel(self._selected_accent.upper())
        self.color_hex_label.setStyleSheet("font-family: Consolas, monospace; font-weight: 700;")
        self.pick_color_btn = QPushButton("Choose Color...")
        self.pick_color_btn.setProperty("class", "PrimaryBtn")
        self.pick_color_btn.clicked.connect(self._pick_accent_color)
        self.reset_color_btn = QPushButton("Default Color")
        self.reset_color_btn.setProperty("class", "SecondaryBtn")
        self.reset_color_btn.clicked.connect(self._reset_accent_color)
        color_row.addWidget(self.color_preview)
        color_row.addWidget(self.color_hex_label)
        color_row.addStretch(1)
        color_row.addWidget(self.pick_color_btn)
        color_row.addWidget(self.reset_color_btn)

        self.theme_combo = QComboBox()
        for t in BOARD_THEMES:
            self.theme_combo.addItem(t)
        self.theme_combo.setCurrentText(config.board_theme)

        self.poll_spin = QSpinBox()
        self.poll_spin.setRange(120, 1000)
        self.poll_spin.setSingleStep(50)
        self.poll_spin.setSuffix(" ms")
        self.poll_spin.setValue(config.live_track_interval_ms)

        self.auto_orient_chk = QCheckBox("Auto-detect board orientation (White / Black)")
        self.auto_orient_chk.setChecked(config.auto_orient)

        self.auto_jump_chk = QCheckBox("Auto-rescan when video/puzzle switches position")
        self.auto_jump_chk.setChecked(config.auto_detect_position_jump)

        ui_form.addRow("Accent Color:", color_row)
        ui_form.addRow("Board Theme:", self.theme_combo)
        ui_form.addRow("Live Sync Interval:", self.poll_spin)
        ui_form.addRow("", self.auto_orient_chk)
        ui_form.addRow("", self.auto_jump_chk)
        root.addWidget(ui_group)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setProperty("class", "SecondaryBtn")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Save")
        save_btn.setProperty("class", "PrimaryBtn")
        save_btn.clicked.connect(self._save_and_accept)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(save_btn)
        root.addLayout(btn_row)

        self._update_color_preview()
        self._refresh_installed_label()

    def _update_color_preview(self) -> None:
        self.color_preview.setStyleSheet(
            f"background-color: {self._selected_accent}; border: 1px solid #94A3B8; border-radius: 4px;"
        )
        self.color_hex_label.setText(self._selected_accent.upper())
        self.setStyleSheet(build_stylesheet(self._selected_accent))

    def _pick_accent_color(self) -> None:
        chosen = QColorDialog.getColor(QColor(self._selected_accent), self, "Choose Accent Color")
        if chosen.isValid():
            self._selected_accent = chosen.name()
            self._update_color_preview()

    def _reset_accent_color(self) -> None:
        self._selected_accent = DEFAULT_ACCENT_COLOR
        self._update_color_preview()

    def _refresh_installed_label(self) -> None:
        engines = discover_engines(self.config.custom_engines)
        if not engines:
            self.installed_label.setText("<b>Installed:</b> No engine executable found.")
        else:
            names = ", ".join(e.name for e in engines)
            self.installed_label.setText(f"<b>Installed ({len(engines)}):</b> {names}")

    def _start_download(self) -> None:
        tag = self.catalog_combo.currentData()
        if not tag or (self._dl_worker and self._dl_worker.isRunning()):
            return
        self.dl_btn.setEnabled(False)
        self.dl_progress.setVisible(True)
        self.dl_progress.setValue(0)
        self.dl_status.setText("Starting download...")

        self._dl_worker = StockfishDownloadWorker(tag, self)
        self._dl_worker.progress.connect(self._on_dl_progress)
        self._dl_worker.finished_ok.connect(self._on_dl_done)
        self._dl_worker.failed.connect(self._on_dl_error)
        self._dl_worker.start()

    def _on_dl_progress(self, msg: str, pct: int) -> None:
        self.dl_status.setText(msg)
        self.dl_progress.setValue(pct)

    def _on_dl_done(self, tag: str, exe_path: str) -> None:
        self.dl_btn.setEnabled(True)
        self.dl_progress.setValue(100)
        self.dl_status.setText(f"Installed successfully: {Path(exe_path).name}")
        self.config.selected_engine_id = tag
        self._refresh_installed_label()
        self.engines_changed.emit()

    def _on_dl_error(self, err: str) -> None:
        self.dl_btn.setEnabled(True)
        self.dl_progress.setVisible(False)
        self.dl_status.setText(f"Download error: {err}")
        QMessageBox.warning(self, "Download Error", f"Could not download Stockfish:\n{err}")

    def _add_custom_engine(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select UCI Executable (Stockfish)",
            "",
            "Executables (*.exe);;All files (*.*)",
        )
        if not file_path:
            return
        p = Path(file_path)
        entry = {
            "id": f"custom_{p.stem.lower()}",
            "name": p.stem,
            "path": str(p),
        }
        if all(e.get("path") != str(p) for e in self.config.custom_engines):
            self.config.custom_engines.append(entry)
        self.config.selected_engine_id = entry["id"]
        self._refresh_installed_label()
        self.engines_changed.emit()

    def _save_and_accept(self) -> None:
        self.config.engine_depth = self.depth_spin.value()
        self.config.engine_multipv = self.multipv_spin.value()
        self.config.engine_threads = self.threads_spin.value()
        self.config.engine_hash_mb = self.hash_spin.value()
        self.config.analyze_selected_piece = self.piece_best_chk.isChecked()
        self.config.accent_color = self._selected_accent
        self.config.board_theme = self.theme_combo.currentText()
        self.config.live_track_interval_ms = self.poll_spin.value()
        self.config.auto_orient = self.auto_orient_chk.isChecked()
        self.config.auto_detect_position_jump = self.auto_jump_chk.isChecked()
        self.config.save()
        self.accept()
