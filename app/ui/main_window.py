from __future__ import annotations

import webbrowser
from urllib.parse import quote

import chess
import chess.pgn
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.config import AppConfig
from app.engine.stockfish_manager import (
    AnalysisResult,
    EngineInfo,
    PVLine,
    StockfishWorker,
    discover_engines,
)
from app.ui.board_widget import ChessBoardWidget
from app.ui.dialogs import SettingsDialog, SideToMoveDialog
from app.ui.eval_bar import EvalBar
from app.ui.pieces import piece_cache
from app.ui.scan_overlay import ScreenAreaOverlay
from app.ui.theme import build_stylesheet, normalize_accent_color
from app.vision.board_detector import (
    BoardDetection,
    capture_region,
    capture_virtual_screen,
    detect_board,
    refine_board_in_region,
)
from app.vision.live_tracker import LiveBoardTracker
from app.vision.piece_classifier import PieceClassifier

PIECE_NAMES = {
    chess.PAWN: "Pawn",
    chess.KNIGHT: "Knight",
    chess.BISHOP: "Bishop",
    chess.ROOK: "Rook",
    chess.QUEEN: "Queen",
    chess.KING: "King",
}


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Chess Engine")
        self.resize(560, 860)
        self.setMinimumSize(460, 720)

        self.config = AppConfig.load()
        self.config.accent_color = normalize_accent_color(self.config.accent_color)
        self.classifier = PieceClassifier()

        self._root_board = chess.Board()
        self._moves: list[chess.Move] = []
        self._view_idx = 0
        self._white_on_bottom = True
        self._last_detection: BoardDetection | None = None
        self._overlay: ScreenAreaOverlay | None = None
        self._scan_in_progress = False

        self._engines: list[EngineInfo] = []
        self.stockfish_worker = StockfishWorker(self)
        self.stockfish_worker.analysis_updated.connect(self._on_analysis_updated)
        self.stockfish_worker.engine_ready.connect(self._on_engine_ready)
        self.stockfish_worker.engine_error.connect(self._on_engine_error)
        self.stockfish_worker.start()

        self.live_tracker = LiveBoardTracker(self.classifier, self)
        self.live_tracker.move_detected.connect(self._on_live_move_detected)
        self.live_tracker.position_jumped.connect(self._on_live_position_jumped)
        self.live_tracker.start()

        self._build_ui()
        self._apply_theme_colors()
        self._refresh_engine_list()
        self._apply_always_on_top(self.config.always_on_top)
        self._sync_ui_to_board(reanalyze=True)

        if not self.classifier.loaded:
            self.status_chip.setText("Warning: piece classifier model not loaded.")

    def _apply_theme_colors(self) -> None:
        accent = normalize_accent_color(self.config.accent_color)
        self.setStyleSheet(build_stylesheet(accent))
        self.board_widget.set_theme(self.config.board_theme)
        self.board_widget.set_accent_color(accent)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        header = QWidget()
        header.setObjectName("TopHeader")
        header.setFixedHeight(50)
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(12, 6, 12, 6)
        h_lay.setSpacing(8)

        logo_lbl = QLabel()
        logo_lbl.setPixmap(piece_cache.get_pixmap("N", 26))
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        title_lbl = QLabel("Chess Engine")
        title_lbl.setObjectName("AppTitle")
        sub_lbl = QLabel("Scanner + Multi-Version Stockfish")
        sub_lbl.setObjectName("AppSubtitle")
        title_box.addWidget(title_lbl)
        title_box.addWidget(sub_lbl)

        self.pin_btn = QPushButton("Pin")
        self.pin_btn.setObjectName("PinBtn")
        self.pin_btn.setCheckable(True)
        self.pin_btn.setChecked(self.config.always_on_top)
        self.pin_btn.setToolTip("Keep window always on top")
        self.pin_btn.toggled.connect(self._on_pin_toggled)

        self.live_btn = QPushButton("Live Sync")
        self.live_btn.setObjectName("LiveTrackBtn")
        self.live_btn.setCheckable(True)
        self.live_btn.setEnabled(False)
        self.live_btn.setToolTip("Continuously scan the detected area and move pieces automatically")
        self.live_btn.toggled.connect(self._on_live_toggled)

        scan_box = QHBoxLayout()
        scan_box.setSpacing(0)
        self.scan_btn = QPushButton("Scan")
        self.scan_btn.setObjectName("ScanMainBtn")
        self.scan_btn.setToolTip("Automatically detect chessboard on screen")
        self.scan_btn.clicked.connect(self._scan_auto)

        self.scan_drop_btn = QPushButton("v")
        self.scan_drop_btn.setObjectName("ScanDropBtn")
        self.scan_drop_btn.setFixedWidth(28)
        scan_menu = QMenu(self)
        act_auto = QAction("Auto (Detect on screen)", self)
        act_auto.triggered.connect(self._scan_auto)
        act_area = QAction("Select area manually...", self)
        act_area.triggered.connect(self._scan_select_area)
        scan_menu.addAction(act_auto)
        scan_menu.addAction(act_area)
        self.scan_drop_btn.setMenu(scan_menu)
        self.scan_drop_btn.clicked.connect(
            lambda: scan_menu.exec(self.scan_drop_btn.mapToGlobal(self.scan_drop_btn.rect().bottomLeft()))
        )

        scan_box.addWidget(self.scan_btn)
        scan_box.addWidget(self.scan_drop_btn)

        h_lay.addWidget(logo_lbl)
        h_lay.addLayout(title_box)
        h_lay.addStretch(1)
        h_lay.addWidget(self.pin_btn)
        h_lay.addWidget(self.live_btn)
        h_lay.addLayout(scan_box)
        main_layout.addWidget(header)

        toolbar = QWidget()
        toolbar.setObjectName("ToolbarStrip")
        t_lay = QHBoxLayout(toolbar)
        t_lay.setContentsMargins(10, 5, 10, 5)
        t_lay.setSpacing(4)

        self.turn_btn = QToolButton()
        self.turn_btn.setProperty("class", "ToolAction")
        self.turn_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.turn_btn.setToolTip("Toggle side to move (White / Black)")
        self.turn_btn.clicked.connect(self._toggle_turn)

        self.edit_btn = QToolButton()
        self.edit_btn.setProperty("class", "ToolAction")
        self.edit_btn.setCheckable(True)
        self.edit_btn.setText("Edit")
        self.edit_btn.setToolTip("Set up any custom chessboard position")
        self.edit_btn.toggled.connect(self._on_editor_toggled)

        self.flip_btn = QToolButton()
        self.flip_btn.setProperty("class", "ToolAction")
        self.flip_btn.setText("Flip")
        self.flip_btn.setToolTip("Flip board orientation")
        self.flip_btn.clicked.connect(self._flip_board)

        self.reset_btn = QToolButton()
        self.reset_btn.setProperty("class", "ToolAction")
        self.reset_btn.setText("Reset")
        self.reset_btn.setToolTip("Reset to standard starting position")
        self.reset_btn.clicked.connect(self._reset_start_position)

        self.copy_fen_btn = QToolButton()
        self.copy_fen_btn.setProperty("class", "ToolAction")
        self.copy_fen_btn.setText("Copy FEN")
        self.copy_fen_btn.setToolTip("Copy current FEN")
        self.copy_fen_btn.clicked.connect(self._copy_fen)

        self.settings_btn = QToolButton()
        self.settings_btn.setProperty("class", "ToolAction")
        self.settings_btn.setText("Settings")
        self.settings_btn.setToolTip("Manage Stockfish versions, colors, and settings")
        self.settings_btn.clicked.connect(self._open_settings)

        t_lay.addWidget(self.turn_btn)
        t_lay.addWidget(self.edit_btn)
        t_lay.addWidget(self.flip_btn)
        t_lay.addWidget(self.reset_btn)
        t_lay.addWidget(self.copy_fen_btn)
        t_lay.addStretch(1)
        t_lay.addWidget(self.settings_btn)
        main_layout.addWidget(toolbar)

        sub_strip = QWidget()
        sub_strip.setObjectName("SubInfoStrip")
        s_lay = QHBoxLayout(sub_strip)
        s_lay.setContentsMargins(10, 3, 10, 3)
        s_lay.setSpacing(8)

        chesscom_btn = QPushButton("Chess.com")
        chesscom_btn.setProperty("class", "LinkBtn")
        chesscom_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        chesscom_btn.clicked.connect(self._open_in_chesscom)

        lichess_btn = QPushButton("Lichess")
        lichess_btn.setProperty("class", "LinkBtn")
        lichess_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        lichess_btn.clicked.connect(self._open_in_lichess)

        self.status_chip = QLabel("Ready to scan or set up position")
        self.status_chip.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 600;")

        s_lay.addWidget(chesscom_btn)
        s_lay.addWidget(lichess_btn)
        s_lay.addStretch(1)
        s_lay.addWidget(self.status_chip)
        main_layout.addWidget(sub_strip)

        body = QWidget()
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(10, 8, 10, 10)
        body_lay.setSpacing(8)

        board_row = QHBoxLayout()
        board_row.setSpacing(8)

        self.eval_bar = EvalBar()
        self.board_widget = ChessBoardWidget()
        self.board_widget.move_played.connect(self._on_user_move_played)
        self.board_widget.square_selected.connect(self._on_square_selected)
        self.board_widget.board_edited.connect(self._on_board_edited)

        self.editor_palette = self._build_editor_palette()
        self.editor_palette.setVisible(False)

        board_row.addWidget(self.eval_bar)
        board_row.addWidget(self.board_widget, 1)
        board_row.addWidget(self.editor_palette)
        body_lay.addLayout(board_row, 1)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)
        self.btn_first = QPushButton("|<")
        self.btn_prev = QPushButton("<")
        self.btn_next = QPushButton(">")
        self.btn_last = QPushButton(">|")
        for b in (self.btn_first, self.btn_prev, self.btn_next, self.btn_last):
            b.setProperty("class", "NavBtn")
            b.setFixedHeight(30)
            nav_row.addWidget(b, 1)
        self.btn_first.clicked.connect(lambda: self._go_to_ply(0))
        self.btn_prev.clicked.connect(lambda: self._go_to_ply(self._view_idx - 1))
        self.btn_next.clicked.connect(lambda: self._go_to_ply(self._view_idx + 1))
        self.btn_last.clicked.connect(lambda: self._go_to_ply(len(self._moves)))
        body_lay.addLayout(nav_row)

        eng_panel = QFrame()
        eng_panel.setObjectName("EnginePanel")
        ep_lay = QVBoxLayout(eng_panel)
        ep_lay.setContentsMargins(10, 8, 10, 8)
        ep_lay.setSpacing(6)

        eng_top = QHBoxLayout()
        eng_top.setSpacing(8)

        self.sf_toggle = QCheckBox("Stockfish")
        self.sf_toggle.setChecked(self.config.stockfish_enabled)
        self.sf_toggle.setStyleSheet("font-weight: 700; color: #F8FAFC;")
        self.sf_toggle.toggled.connect(self._on_stockfish_toggled)

        self.eval_badge = QLabel("0.00")
        self.eval_badge.setObjectName("EvalBadge")
        self.eval_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.eval_badge.setMinimumWidth(54)

        self.engine_combo = QComboBox()
        self.engine_combo.setMinimumWidth(145)
        self.engine_combo.currentIndexChanged.connect(self._on_engine_version_changed)

        self.depth_label = QLabel("Depth 0")
        self.depth_label.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: 600;")

        self.manage_sf_btn = QToolButton()
        self.manage_sf_btn.setText("+")
        self.manage_sf_btn.setToolTip("Download another Stockfish version or add .exe")
        self.manage_sf_btn.clicked.connect(self._open_settings)

        eng_top.addWidget(self.sf_toggle)
        eng_top.addWidget(self.eval_badge)
        eng_top.addWidget(self.engine_combo, 1)
        eng_top.addWidget(self.manage_sf_btn)
        eng_top.addWidget(self.depth_label)
        ep_lay.addLayout(eng_top)

        self.best_move_label = QLabel("Enable Stockfish to view the best move.")
        self.best_move_label.setObjectName("BestMoveBanner")
        self.best_move_label.setWordWrap(True)
        ep_lay.addWidget(self.best_move_label)

        self.piece_best_label = QLabel("")
        self.piece_best_label.setObjectName("PieceBestBanner")
        self.piece_best_label.setWordWrap(True)
        self.piece_best_label.setVisible(False)
        ep_lay.addWidget(self.piece_best_label)

        self.pv_label = QLabel("")
        self.pv_label.setWordWrap(True)
        self.pv_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.pv_label.setStyleSheet("color: #CBD5E1; font-family: Consolas, monospace; font-size: 12px;")
        ep_lay.addWidget(self.pv_label)

        self.moves_label = QLabel("Moves: -")
        self.moves_label.setWordWrap(True)
        self.moves_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.moves_label.setStyleSheet("color: #94A3B8; font-size: 12px;")
        ep_lay.addWidget(self.moves_label)

        fen_row = QHBoxLayout()
        fen_row.setSpacing(6)
        fen_lbl = QLabel("FEN:")
        fen_lbl.setStyleSheet("font-weight: 700; color: #94A3B8; font-size: 11px;")
        self.fen_edit = QLineEdit()
        self.fen_edit.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        self.set_fen_btn = QPushButton("Set FEN")
        self.set_fen_btn.setProperty("class", "SecondaryBtn")
        self.set_fen_btn.clicked.connect(self._apply_fen_input)
        self.copy_pgn_btn = QPushButton("PGN")
        self.copy_pgn_btn.setProperty("class", "SecondaryBtn")
        self.copy_pgn_btn.setToolTip("Copy PGN of the current sequence")
        self.copy_pgn_btn.clicked.connect(self._copy_pgn)
        fen_row.addWidget(fen_lbl)
        fen_row.addWidget(self.fen_edit, 1)
        fen_row.addWidget(self.set_fen_btn)
        fen_row.addWidget(self.copy_pgn_btn)
        ep_lay.addLayout(fen_row)

        body_lay.addWidget(eng_panel)
        main_layout.addWidget(body, 1)

    def _build_editor_palette(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("EditorPalette")
        panel.setFixedWidth(138)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        hdr = QLabel("Board Editor")
        hdr.setStyleSheet("font-weight: 700; font-size: 12px; color: #F8FAFC;")
        hdr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(hdr)

        grid = QGridLayout()
        grid.setSpacing(4)
        self._palette_group = QButtonGroup(self)
        self._palette_group.setExclusive(True)

        pieces_order = [
            ("K", "k"),
            ("Q", "q"),
            ("R", "r"),
            ("B", "b"),
            ("N", "n"),
            ("P", "p"),
        ]
        for row_idx, (w_sym, b_sym) in enumerate(pieces_order):
            for col_idx, sym in enumerate((w_sym, b_sym)):
                btn = QToolButton()
                btn.setProperty("class", "PaletteBtn")
                btn.setCheckable(True)
                btn.setFixedSize(48, 42)
                btn.setIcon(piece_cache.get_pixmap(sym, 34))
                btn.setIconSize(QSize(34, 34))
                btn.clicked.connect(lambda _=False, s=sym: self.board_widget.set_editor_brush(s))
                self._palette_group.addButton(btn)
                grid.addWidget(btn, row_idx, col_idx)
                if sym == "P":
                    btn.setChecked(True)
                    self.board_widget.set_editor_brush("P")

        lay.addLayout(grid)

        erase_btn = QToolButton()
        erase_btn.setProperty("class", "PaletteBtn")
        erase_btn.setCheckable(True)
        erase_btn.setText("Erase Square")
        erase_btn.setFixedHeight(30)
        erase_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        erase_btn.clicked.connect(lambda: self.board_widget.set_editor_brush("."))
        self._palette_group.addButton(erase_btn)
        lay.addWidget(erase_btn)

        clear_btn = QPushButton("Clear Board")
        clear_btn.setProperty("class", "SecondaryBtn")
        clear_btn.clicked.connect(self._clear_board)
        start_btn = QPushButton("Starting Pos")
        start_btn.setProperty("class", "SecondaryBtn")
        start_btn.clicked.connect(self._reset_start_position)
        lay.addWidget(clear_btn)
        lay.addWidget(start_btn)

        cast_lbl = QLabel("Castling:")
        cast_lbl.setStyleSheet("font-weight: 700; font-size: 11px; color: #94A3B8; margin-top: 4px;")
        lay.addWidget(cast_lbl)
        c_grid = QGridLayout()
        c_grid.setSpacing(2)
        self.chk_wk = QCheckBox("W O-O")
        self.chk_wq = QCheckBox("W O-O-O")
        self.chk_bk = QCheckBox("B O-O")
        self.chk_bq = QCheckBox("B O-O-O")
        for idx, chk in enumerate((self.chk_wk, self.chk_wq, self.chk_bk, self.chk_bq)):
            chk.setStyleSheet("font-size: 11px;")
            chk.toggled.connect(self._on_castling_changed)
            c_grid.addWidget(chk, idx // 2, idx % 2)
        lay.addLayout(c_grid)

        done_btn = QPushButton("Done")
        done_btn.setProperty("class", "PrimaryBtn")
        done_btn.clicked.connect(lambda: self.edit_btn.setChecked(False))
        lay.addWidget(done_btn)
        lay.addStretch(1)
        return panel

    def _current_board(self) -> chess.Board:
        b = self._root_board.copy(stack=False)
        for m in self._moves[: self._view_idx]:
            if m in b.legal_moves:
                b.push(m)
            else:
                break
        return b

    def _sync_ui_to_board(self, reanalyze: bool = True) -> None:
        board = self._current_board()
        last_move = self._moves[self._view_idx - 1] if self._view_idx > 0 else None
        self.board_widget.set_white_on_bottom(self._white_on_bottom)
        self.board_widget.set_board(board, last_move=last_move)
        self.eval_bar.set_flipped(not self._white_on_bottom)

        if board.turn == chess.WHITE:
            self.turn_btn.setIcon(QIcon(piece_cache.get_pixmap("K", 20)))
            self.turn_btn.setText("White")
        else:
            self.turn_btn.setIcon(QIcon(piece_cache.get_pixmap("k", 20)))
            self.turn_btn.setText("Black")

        self.fen_edit.setText(board.fen())
        for chk, flag in (
            (self.chk_wk, chess.BB_H1),
            (self.chk_wq, chess.BB_A1),
            (self.chk_bk, chess.BB_H8),
            (self.chk_bq, chess.BB_A8),
        ):
            chk.blockSignals(True)
            chk.setChecked(bool(board.castling_rights & flag))
            chk.blockSignals(False)

        self.btn_first.setEnabled(self._view_idx > 0)
        self.btn_prev.setEnabled(self._view_idx > 0)
        self.btn_next.setEnabled(self._view_idx < len(self._moves))
        self.btn_last.setEnabled(self._view_idx < len(self._moves))

        self._update_moves_label()
        self.live_tracker.update_board_state(board, self._white_on_bottom)

        if reanalyze:
            self._trigger_analysis(board)

    def _update_moves_label(self) -> None:
        if not self._moves:
            self.moves_label.setText("Moves: -")
            return
        tmp = self._root_board.copy(stack=False)
        parts: list[str] = []
        for idx, m in enumerate(self._moves):
            if m not in tmp.legal_moves:
                break
            san = tmp.san(m)
            move_num = tmp.fullmove_number
            prefix = f"{move_num}." if tmp.turn == chess.WHITE else (f"{move_num}..." if idx == 0 else "")
            token = f"{prefix} {san}".strip()
            if idx + 1 == self._view_idx:
                token = f"<b>[{token}]</b>"
            parts.append(token)
            tmp.push(m)
        self.moves_label.setText("Moves: " + " ".join(parts))

    def _set_new_position(self, board: chess.Board, white_on_bottom: bool | None = None) -> None:
        self._root_board = board.copy(stack=False)
        self._moves = []
        self._view_idx = 0
        if white_on_bottom is not None:
            self._white_on_bottom = white_on_bottom
        self.board_widget.clear_arrows()
        self._sync_ui_to_board(reanalyze=True)

    def _on_pin_toggled(self, checked: bool) -> None:
        self.config.always_on_top = checked
        self.config.save()
        self._apply_always_on_top(checked)

    def _apply_always_on_top(self, on_top: bool) -> None:
        flags = self.windowFlags()
        if on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        else:
            flags &= ~Qt.WindowType.WindowStaysOnTopHint
        was_visible = self.isVisible()
        flags |= Qt.WindowType.WindowCloseButtonHint
        self.setWindowFlags(flags)
        if was_visible:
            self.show()

    def _toggle_turn(self) -> None:
        if self._view_idx < len(self._moves):
            b = self._current_board()
            b.turn = not b.turn
            self._set_new_position(b)
        else:
            b = self._current_board()
            b.turn = not b.turn
            if self._moves:
                self._root_board = b
                self._moves = []
                self._view_idx = 0
            else:
                self._root_board.turn = b.turn
            self._sync_ui_to_board(reanalyze=True)

    def _flip_board(self) -> None:
        self._white_on_bottom = not self._white_on_bottom
        self._sync_ui_to_board(reanalyze=False)

    def _reset_start_position(self) -> None:
        self._pause_live_for_manual("Starting position (manual mode)")
        self._set_new_position(chess.Board())

    def _clear_board(self) -> None:
        b = chess.Board(None)
        b.turn = self._current_board().turn
        self._set_new_position(b)

    def _on_editor_toggled(self, checked: bool) -> None:
        if checked:
            self._pause_live_for_manual("Board editor mode")
            curr = self._current_board()
            self._root_board = curr
            self._moves = []
            self._view_idx = 0
            self.piece_best_label.setVisible(False)
            self.board_widget.clear_arrows()
        self.editor_palette.setVisible(checked)
        self.board_widget.set_editor_mode(checked)
        self._sync_ui_to_board(reanalyze=not checked)

    def _on_board_edited(self, edited_board: chess.Board) -> None:
        b = edited_board.copy(stack=False)
        b.turn = self._root_board.turn
        b.set_castling_fen(self._current_castling_fen())
        self._root_board = b
        self._moves = []
        self._view_idx = 0
        self._sync_ui_to_board(reanalyze=False)

    def _current_castling_fen(self) -> str:
        s = ""
        if self.chk_wk.isChecked():
            s += "K"
        if self.chk_wq.isChecked():
            s += "Q"
        if self.chk_bk.isChecked():
            s += "k"
        if self.chk_bq.isChecked():
            s += "q"
        return s or "-"

    def _on_castling_changed(self) -> None:
        b = self._current_board()
        b.set_castling_fen(self._current_castling_fen())
        self._root_board = b
        self._moves = []
        self._view_idx = 0
        self._sync_ui_to_board(reanalyze=True)

    def _on_user_move_played(self, move: chess.Move) -> None:
        if self.live_btn.isChecked():
            self._pause_live_for_manual("Manual mode (you moved a piece)")
        if self._view_idx < len(self._moves):
            self._moves = self._moves[: self._view_idx]
        self._moves.append(move)
        self._view_idx = len(self._moves)
        self.piece_best_label.setVisible(False)
        self._sync_ui_to_board(reanalyze=True)

    def _on_square_selected(self, sq: int | None) -> None:
        if not self.config.stockfish_enabled or not self.config.analyze_selected_piece:
            self.piece_best_label.setVisible(False)
            return
        if sq is None:
            self.piece_best_label.setVisible(False)
        self._trigger_analysis(self._current_board())

    def _go_to_ply(self, idx: int) -> None:
        idx = max(0, min(len(self._moves), idx))
        if idx == self._view_idx:
            return
        self._view_idx = idx
        self.board_widget.set_board(self._current_board(), clear_selection=True)
        self._sync_ui_to_board(reanalyze=True)

    def _apply_fen_input(self) -> None:
        fen_str = self.fen_edit.text().strip()
        try:
            b = chess.Board(fen_str)
        except Exception as exc:
            QMessageBox.warning(self, "Invalid FEN", f"The provided FEN is invalid:\n{exc}")
            return
        self._pause_live_for_manual("FEN applied manually")
        self._set_new_position(b)

    def _copy_fen(self) -> None:
        QApplication.clipboard().setText(self._current_board().fen())
        self.status_chip.setText("FEN copied to clipboard.")

    def _copy_pgn(self) -> None:
        game = chess.pgn.Game()
        if self._root_board.fen() != chess.STARTING_FEN:
            game.setup(self._root_board)
        node = game
        tmp = self._root_board.copy(stack=False)
        for m in self._moves:
            if m in tmp.legal_moves:
                node = node.add_variation(m)
                tmp.push(m)
        QApplication.clipboard().setText(str(game))
        self.status_chip.setText("PGN copied to clipboard.")

    def _open_in_lichess(self) -> None:
        fen = self._current_board().fen().replace(" ", "_")
        webbrowser.open(f"https://lichess.org/analysis/{fen}")

    def _open_in_chesscom(self) -> None:
        fen = quote(self._current_board().fen(), safe="")
        webbrowser.open(f"https://www.chess.com/analysis?fen={fen}")

    def _own_physical_rect(self) -> tuple[int, int, int, int]:
        geo = self.frameGeometry()
        dpr = self.devicePixelRatioF()
        return (
            int(round(geo.x() * dpr)),
            int(round(geo.y() * dpr)),
            int(round(geo.width() * dpr)),
            int(round(geo.height() * dpr)),
        )

    def _scan_auto(self) -> None:
        if self._scan_in_progress:
            return
        if not self.classifier.loaded:
            QMessageBox.warning(self, "Model Missing", "Piece recognition model not found.")
            return

        self._scan_in_progress = True
        self.scan_btn.setText("Scanning...")
        self.status_chip.setText("Searching for chessboard on screen...")
        QApplication.processEvents()

        try:
            screen_bgr, ox, oy = capture_virtual_screen(exclude_rect=self._own_physical_rect())
            det = detect_board(screen_bgr, exclude_rect=self._own_physical_rect(), screen_origin=(ox, oy))
            if det is None:
                self.status_chip.setText("No board detected. Try 'Select area'.")
                QMessageBox.information(
                    self,
                    "Board Not Found",
                    "Could not automatically detect a chessboard on the screen.\n"
                    "Make sure the board (YouTube, Chess.com, or Lichess) is visible "
                    "or use 'Scan v -> Select area manually'.",
                )
                return

            abs_x = ox + det.x
            abs_y = oy + det.y
            det_abs = BoardDetection(
                x=abs_x,
                y=abs_y,
                width=det.width,
                height=det.height,
                confidence=det.confidence,
                light_color=det.light_color,
                dark_color=det.dark_color,
            )
            board_crop = screen_bgr[det.y : det.y + det.height, det.x : det.x + det.width]
            self._apply_scanned_board(det_abs, board_crop)
        finally:
            self._scan_in_progress = False
            self.scan_btn.setText("Scan")

    def _scan_select_area(self) -> None:
        if not self.classifier.loaded:
            QMessageBox.warning(self, "Model Missing", "Piece recognition model not found.")
            return
        self._overlay = ScreenAreaOverlay(accent_color=self.config.accent_color)
        self._overlay.area_selected.connect(self._on_area_selected)
        self._overlay.cancelled.connect(lambda: self.status_chip.setText("Area selection cancelled."))
        self._overlay.show()

    def _on_area_selected(self, x: int, y: int, w: int, h: int) -> None:
        QTimer.singleShot(120, lambda: self._process_selected_area(x, y, w, h))

    def _process_selected_area(self, x: int, y: int, w: int, h: int) -> None:
        try:
            region_bgr = capture_region(x, y, w, h)
            det = refine_board_in_region(region_bgr)
            if det is None:
                self.status_chip.setText("Could not align 8x8 grid in selected area.")
                return
            det_abs = BoardDetection(
                x=x + det.x,
                y=y + det.y,
                width=det.width,
                height=det.height,
                confidence=det.confidence,
                light_color=det.light_color,
                dark_color=det.dark_color,
            )
            board_crop = region_bgr[det.y : det.y + det.height, det.x : det.x + det.width]
            self._apply_scanned_board(det_abs, board_crop)
        except Exception as exc:
            self.status_chip.setText(f"Capture error: {exc}")

    def _ask_side_to_move(self) -> bool | None:
        dialog = SideToMoveDialog(self.config.accent_color, self)
        dialog.exec()
        return dialog.side_to_move

    def _apply_scanned_board(self, det: BoardDetection, board_crop) -> None:
        if self.edit_btn.isChecked():
            self.edit_btn.setChecked(False)

        orient = "auto" if self.config.auto_orient else ("white" if self._white_on_bottom else "black")
        board, w_bottom, _ = self.classifier.predict_board(board_crop, orientation=orient)

        was_live = self.live_btn.isChecked()
        if was_live:
            self.live_tracker.set_paused(True)

        turn = self._ask_side_to_move()
        if turn is None:
            if was_live:
                self.live_tracker.set_paused(False)
            self.status_chip.setText("Scan cancelled; previous position was kept.")
            return

        board.turn = turn
        self._last_detection = det
        self._set_new_position(board, white_on_bottom=w_bottom)

        self.live_tracker.configure(
            rect=det.rect,
            board=board,
            white_on_bottom=w_bottom,
            poll_ms=self.config.live_track_interval_ms,
            auto_jump=self.config.auto_detect_position_jump,
            baseline_bgr=board_crop,
        )
        self.live_btn.setEnabled(True)
        if not self.live_btn.isChecked():
            self.live_btn.setChecked(True)
        else:
            self.live_tracker.set_paused(False)
        self.status_chip.setText(
            f"Board captured ({det.width}x{det.height} px) - Live Sync ON"
        )

    def _on_live_toggled(self, checked: bool) -> None:
        if checked and self._last_detection is None:
            self.live_btn.setChecked(False)
            return
        self.live_tracker.set_paused(not checked)
        if checked and self._last_detection is not None:
            self.live_tracker.configure(
                rect=self._last_detection.rect,
                board=self._current_board(),
                white_on_bottom=self._white_on_bottom,
                poll_ms=self.config.live_track_interval_ms,
                auto_jump=self.config.auto_detect_position_jump,
            )
            self.status_chip.setText(
                f"Live Sync ON ({self._last_detection.width}x{self._last_detection.height} px)"
            )
        else:
            self.status_chip.setText("Sync paused - you can move pieces manually")

    def _pause_live_for_manual(self, reason: str) -> None:
        if self.live_btn.isChecked():
            self.live_btn.blockSignals(True)
            self.live_btn.setChecked(False)
            self.live_btn.blockSignals(False)
            self.live_tracker.set_paused(True)
        self.status_chip.setText(reason)

    def _on_live_move_detected(self, move: chess.Move, turn_corrected: bool) -> None:
        if not self.live_btn.isChecked():
            return
        curr = self._current_board()
        if turn_corrected:
            curr.turn = not curr.turn
            if self._view_idx == 0 and not self._moves:
                self._root_board.turn = curr.turn
            else:
                self._root_board = curr.copy(stack=False)
                self._moves = []
                self._view_idx = 0

        if move in curr.legal_moves:
            if self._view_idx < len(self._moves):
                self._moves = self._moves[: self._view_idx]
            self._moves.append(move)
            self._view_idx = len(self._moves)
            san = curr.san(move)
            self.status_chip.setText(f"Live Sync: detected move {san}")
            self._sync_ui_to_board(reanalyze=True)

    def _on_live_position_jumped(self, fen: str, white_on_bottom: bool) -> None:
        if not self.live_btn.isChecked():
            return
        self.live_tracker.set_paused(True)
        try:
            b = chess.Board(fen)
        except ValueError as exc:
            self.live_btn.setChecked(False)
            self.status_chip.setText(f"Live Sync paused: invalid detected position ({exc})")
            return

        turn = self._ask_side_to_move()
        if turn is None:
            self.live_btn.setChecked(False)
            self.status_chip.setText("Live Sync paused; side to move was not selected.")
            return

        b.turn = turn
        self._set_new_position(b, white_on_bottom=white_on_bottom)
        self.live_tracker.set_paused(False)
        self.status_chip.setText("Live Sync: new position detected on screen")

    def _refresh_engine_list(self) -> None:
        self._engines = discover_engines(self.config.custom_engines)
        self.engine_combo.blockSignals(True)
        self.engine_combo.clear()

        if not self._engines:
            self.engine_combo.addItem("No Stockfish found", "")
            self.engine_combo.blockSignals(False)
            self.stockfish_worker.set_engine(None)
            return

        selected_idx = 0
        for idx, eng in enumerate(self._engines):
            self.engine_combo.addItem(eng.name, eng.engine_id)
            if eng.engine_id == self.config.selected_engine_id:
                selected_idx = idx

        self.engine_combo.setCurrentIndex(selected_idx)
        self.engine_combo.blockSignals(False)
        chosen = self._engines[selected_idx]
        self.config.selected_engine_id = chosen.engine_id
        self.stockfish_worker.set_engine(chosen)

    def _on_engine_version_changed(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._engines):
            return
        chosen = self._engines[idx]
        self.config.selected_engine_id = chosen.engine_id
        self.config.save()
        self.stockfish_worker.set_engine(chosen)
        self._trigger_analysis(self._current_board())

    def _on_stockfish_toggled(self, checked: bool) -> None:
        self.config.stockfish_enabled = checked
        self.config.save()
        if not checked:
            self.eval_bar.set_enabled(False)
            self.board_widget.clear_arrows()
            self.eval_badge.setText("OFF")
            self.eval_badge.setStyleSheet(
                "background-color: #334155; color: #E2E8F0; border-radius: 4px; padding: 3px 9px; font-weight: 700;"
            )
            self.best_move_label.setText("Stockfish disabled. Enable it to analyze and see the best move.")
            self.piece_best_label.setVisible(False)
            self.pv_label.setText("")
            self.depth_label.setText("Disabled")
        self._trigger_analysis(self._current_board())

    def _trigger_analysis(self, board: chess.Board) -> None:
        if not self.config.stockfish_enabled or self._editor_mode_active():
            self.stockfish_worker.request_analysis(board.fen(), enabled=False)
            return

        sel_sq = self.board_widget.selected_square() if self.config.analyze_selected_piece else None
        self.stockfish_worker.request_analysis(
            fen=board.fen(),
            depth=self.config.engine_depth,
            multipv=self.config.engine_multipv,
            threads=self.config.engine_threads,
            hash_mb=self.config.engine_hash_mb,
            piece_square=sel_sq,
            enabled=True,
        )

    def _editor_mode_active(self) -> bool:
        return self.edit_btn.isChecked()

    def _on_engine_ready(self, name: str) -> None:
        pass

    def _on_engine_error(self, err: str) -> None:
        self.best_move_label.setText(err)

    def _on_analysis_updated(self, result: AnalysisResult) -> None:
        if not self.config.stockfish_enabled or self._editor_mode_active():
            return
        curr_board = self._current_board()
        if result.fen != curr_board.fen():
            return

        if not result.lines:
            self.board_widget.clear_arrows()
            if curr_board.is_checkmate():
                self.eval_badge.setText("MATE")
                self.best_move_label.setText("Checkmate!")
            elif curr_board.is_stalemate():
                self.eval_badge.setText("0.00")
                self.best_move_label.setText("Stalemate.")
            else:
                self.eval_badge.setText("-")
            self.pv_label.setText("")
            return

        top = result.lines[0]
        score_text = top.format_score()
        self.eval_badge.setText(score_text)
        self.eval_bar.set_eval(top.score_cp, top.mate)

        is_white_adv = (top.mate is not None and top.mate > 0) or (top.score_cp is not None and top.score_cp >= 0)
        bg_hex = "#16A34A" if is_white_adv else "#334155"
        self.eval_badge.setStyleSheet(
            f"background-color: {bg_hex}; color: #FFFFFF; border-radius: 4px; padding: 3px 9px; font-weight: 700;"
        )

        nps_k = f" - {top.nps // 1000}k n/s" if top.nps >= 1000 else ""
        self.depth_label.setText(f"Depth {top.depth}{nps_k}")

        arrows: list[tuple[int, int]] = []
        for line in result.lines:
            if line.best_uci:
                try:
                    m = chess.Move.from_uci(line.best_uci)
                    arrows.append((m.from_square, m.to_square))
                except Exception:
                    pass

        piece_arrow: tuple[int, int] | None = None
        if result.piece_line and result.piece_line.best_uci:
            try:
                pm = chess.Move.from_uci(result.piece_line.best_uci)
                piece_arrow = (pm.from_square, pm.to_square)
                p_obj = curr_board.piece_at(pm.from_square)
                p_name = PIECE_NAMES.get(p_obj.piece_type, "Piece") if p_obj else "Piece"
                san_p = result.piece_line.best_san or pm.uci()
                self.piece_best_label.setText(
                    f"Best move for {p_name} ({chess.square_name(pm.from_square)}): "
                    f"{chess.square_name(pm.from_square)} -> {chess.square_name(pm.to_square)} "
                    f"({san_p} - {result.piece_line.format_score()})"
                )
                self.piece_best_label.setVisible(True)
            except Exception:
                self.piece_best_label.setVisible(False)
        else:
            self.piece_best_label.setVisible(False)

        self.board_widget.set_engine_arrows(arrows, piece_move=piece_arrow)

        if top.best_uci:
            bm = chess.Move.from_uci(top.best_uci)
            moved_piece = curr_board.piece_at(bm.from_square)
            p_name = PIECE_NAMES.get(moved_piece.piece_type, "Piece") if moved_piece else "Piece"
            side_name = "White" if curr_board.turn == chess.WHITE else "Black"
            san_str = top.best_san or top.best_uci
            self.best_move_label.setText(
                f"Best move ({side_name}): {p_name} {chess.square_name(bm.from_square)} -> "
                f"{chess.square_name(bm.to_square)}  [{san_str}]"
            )

        pv_texts: list[str] = []
        for line in result.lines:
            pv_str = self._format_pv(curr_board, line)
            pv_texts.append(f"[{line.format_score()}] {pv_str}")
        self.pv_label.setText("\n".join(pv_texts))

    @staticmethod
    def _format_pv(board: chess.Board, line: PVLine) -> str:
        move_no = board.fullmove_number
        turn = board.turn
        out: list[str] = []
        for idx, san in enumerate(line.pv_san[:10]):
            if turn == chess.WHITE:
                out.append(f"{move_no}. {san}")
                turn = chess.BLACK
            else:
                if idx == 0:
                    out.append(f"{move_no}... {san}")
                else:
                    out.append(san)
                turn = chess.WHITE
                move_no += 1
        return " ".join(out)

    def _open_settings(self) -> None:
        dlg = SettingsDialog(self.config, self)
        dlg.engines_changed.connect(self._refresh_engine_list)
        if dlg.exec():
            self._apply_theme_colors()
            self._refresh_engine_list()
            self._trigger_analysis(self._current_board())

    def closeEvent(self, event) -> None:
        self.live_tracker.stop_tracking()
        self.live_tracker.wait(1000)
        self.stockfish_worker.stop_worker()
        self.stockfish_worker.wait(1500)
        super().closeEvent(event)
