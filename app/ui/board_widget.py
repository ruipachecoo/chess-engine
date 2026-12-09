from __future__ import annotations

import math

import chess
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from app.config import BOARD_THEMES, DEFAULT_ACCENT_COLOR
from app.ui.pieces import piece_cache


class PromotionDialog(QDialog):
    def __init__(self, is_white: bool, accent_color: str = DEFAULT_ACCENT_COLOR, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Promotion")
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.chosen_piece: int = chess.QUEEN

        c = QColor(accent_color)
        if not c.isValid():
            c = QColor(DEFAULT_ACCENT_COLOR)
        accent_hex = c.name()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        self.setStyleSheet(
            f"QDialog {{ background: #111827; border: 2px solid {accent_hex}; border-radius: 8px; }}"
        )

        for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
            sym = chess.Piece(pt, chess.WHITE if is_white else chess.BLACK).symbol()
            btn = QPushButton()
            btn.setFixedSize(56, 56)
            btn.setIcon(piece_cache.get_pixmap(sym, 46))
            btn.setIconSize(QSize(46, 46))
            btn.setStyleSheet(
                "QPushButton { background: #1E293B; border-radius: 6px; border: 1px solid #334155; }"
                f"QPushButton:hover {{ background: #334155; border: 2px solid {accent_hex}; }}"
            )
            btn.clicked.connect(lambda _=False, p_type=pt: self._pick(p_type))
            layout.addWidget(btn)

    def _pick(self, piece_type: int) -> None:
        self.chosen_piece = piece_type
        self.accept()


class ChessBoardWidget(QWidget):
    move_played = Signal(object)
    square_selected = Signal(object)
    board_edited = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

        self._board = chess.Board()
        self._white_on_bottom = True
        self._theme_name = "Dark Slate"
        self._accent_color = QColor(DEFAULT_ACCENT_COLOR)
        self._editor_mode = False
        self._editor_brush: str = "P"

        self._selected_sq: int | None = None
        self._dragging_sq: int | None = None
        self._drag_pos: QPointF | None = None
        self._last_move: chess.Move | None = None

        self._engine_arrows: list[tuple[int, int, QColor, float]] = []
        self._piece_arrow: tuple[int, int] | None = None

    def set_theme(self, theme_name: str) -> None:
        if theme_name in BOARD_THEMES:
            self._theme_name = theme_name
            self.update()

    def set_accent_color(self, color_hex: str) -> None:
        c = QColor(color_hex)
        if c.isValid():
            self._accent_color = c
            if self._engine_arrows:
                moves = [(f, t) for f, t, _, _ in self._engine_arrows]
                self.set_engine_arrows(moves, self._piece_arrow)
            else:
                self.update()

    def set_board(
        self,
        board: chess.Board,
        last_move: chess.Move | None = None,
        clear_selection: bool = False,
    ) -> None:
        self._board = board.copy(stack=False)
        self._last_move = last_move
        if clear_selection:
            self._selected_sq = None
            self.square_selected.emit(None)
        self.update()

    def set_white_on_bottom(self, white_on_bottom: bool) -> None:
        self._white_on_bottom = white_on_bottom
        self.update()

    def set_editor_mode(self, enabled: bool) -> None:
        self._editor_mode = enabled
        self._selected_sq = None
        self._dragging_sq = None
        self.square_selected.emit(None)
        self.update()

    def set_editor_brush(self, symbol: str) -> None:
        self._editor_brush = symbol

    def set_engine_arrows(
        self,
        moves: list[tuple[int, int]],
        piece_move: tuple[int, int] | None = None,
    ) -> None:
        primary_col = QColor(self._accent_color)
        primary_col.setAlpha(200)
        arrows: list[tuple[int, int, QColor, float]] = []
        palette = [
            (primary_col, 0.21),
            (QColor(20, 184, 166, 135), 0.14),
            (QColor(148, 163, 184, 110), 0.11),
        ]
        for idx, (f_sq, t_sq) in enumerate(moves[:3]):
            col, width = palette[idx]
            arrows.append((f_sq, t_sq, col, width))
        self._engine_arrows = arrows
        self._piece_arrow = piece_move
        self.update()

    def clear_arrows(self) -> None:
        self._engine_arrows = []
        self._piece_arrow = None
        self.update()

    def selected_square(self) -> int | None:
        return self._selected_sq

    def _board_rect(self) -> QRectF:
        side = float(min(self.width(), self.height()))
        ox = (self.width() - side) / 2.0
        oy = (self.height() - side) / 2.0
        return QRectF(ox, oy, side, side)

    def _sq_rect(self, sq: int, board_rect: QRectF) -> QRectF:
        sq_sz = board_rect.width() / 8.0
        f = chess.square_file(sq)
        r = chess.square_rank(sq)
        if self._white_on_bottom:
            col = f
            row = 7 - r
        else:
            col = 7 - f
            row = r
        return QRectF(
            board_rect.left() + col * sq_sz,
            board_rect.top() + row * sq_sz,
            sq_sz,
            sq_sz,
        )

    def _pos_to_sq(self, pos: QPointF) -> int | None:
        br = self._board_rect()
        if not br.contains(pos):
            return None
        sq_sz = br.width() / 8.0
        col = int((pos.x() - br.left()) / sq_sz)
        row = int((pos.y() - br.top()) / sq_sz)
        if not (0 <= col <= 7 and 0 <= row <= 7):
            return None
        if self._white_on_bottom:
            return chess.square(col, 7 - row)
        return chess.square(7 - col, row)

    def _try_play_move(self, from_sq: int, to_sq: int) -> bool:
        if from_sq == to_sq:
            return False
        candidates = [
            m
            for m in self._board.legal_moves
            if m.from_square == from_sq and m.to_square == to_sq
        ]
        if not candidates:
            return False

        chosen = candidates[0]
        if len(candidates) > 1 or chosen.promotion is not None:
            dlg = PromotionDialog(
                self._board.turn == chess.WHITE,
                accent_color=self._accent_color.name(),
                parent=self,
            )
            if dlg.exec() == QDialog.DialogCode.Accepted:
                chosen = chess.Move(from_sq, to_sq, promotion=dlg.chosen_piece)
            else:
                return False

        self._selected_sq = None
        self.square_selected.emit(None)
        self.move_played.emit(chosen)
        return True

    def _apply_editor_at(self, sq: int, erase_only: bool = False) -> None:
        new_board = self._board.copy(stack=False)
        if erase_only or self._editor_brush == ".":
            new_board.remove_piece_at(sq)
        else:
            piece = chess.Piece.from_symbol(self._editor_brush)
            existing = new_board.piece_at(sq)
            if existing == piece and not erase_only:
                new_board.remove_piece_at(sq)
            else:
                new_board.set_piece_at(sq, piece)
        self._board = new_board
        self.board_edited.emit(new_board)
        self.update()

    def mousePressEvent(self, event) -> None:
        sq = self._pos_to_sq(event.position())
        if sq is None:
            return

        if self._editor_mode:
            if event.button() == Qt.MouseButton.RightButton:
                self._apply_editor_at(sq, erase_only=True)
            elif event.button() == Qt.MouseButton.LeftButton:
                self._apply_editor_at(sq, erase_only=False)
            return

        if event.button() == Qt.MouseButton.RightButton:
            self._selected_sq = None
            self.square_selected.emit(None)
            self.update()
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        if self._selected_sq is not None and self._selected_sq != sq:
            if self._try_play_move(self._selected_sq, sq):
                return

        piece = self._board.piece_at(sq)
        if piece is not None and piece.color == self._board.turn:
            if self._selected_sq == sq:
                self._dragging_sq = sq
                self._drag_pos = event.position()
            else:
                self._selected_sq = sq
                self._dragging_sq = sq
                self._drag_pos = event.position()
                self.square_selected.emit(sq)
                self.update()
        else:
            self._selected_sq = None
            self.square_selected.emit(None)
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._editor_mode and (event.buttons() & Qt.MouseButton.RightButton):
            sq = self._pos_to_sq(event.position())
            if sq is not None:
                self._apply_editor_at(sq, erase_only=True)
            return
        if self._dragging_sq is not None:
            self._drag_pos = event.position()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._editor_mode or event.button() != Qt.MouseButton.LeftButton:
            return
        if self._dragging_sq is not None:
            src_sq = self._dragging_sq
            dst_sq = self._pos_to_sq(event.position())
            self._dragging_sq = None
            self._drag_pos = None
            if dst_sq is not None and dst_sq != src_sq:
                if self._try_play_move(src_sq, dst_sq):
                    return
            self.update()

    def _draw_arrow(
        self,
        p: QPainter,
        board_rect: QRectF,
        from_sq: int,
        to_sq: int,
        color: QColor,
        width_ratio: float,
    ) -> None:
        sq_sz = board_rect.width() / 8.0
        r1 = self._sq_rect(from_sq, board_rect)
        r2 = self._sq_rect(to_sq, board_rect)
        start = r1.center()
        end = r2.center()

        dx = end.x() - start.x()
        dy = end.y() - start.y()
        length = math.hypot(dx, dy)
        if length < 1.0:
            return
        ux, uy = dx / length, dy / length
        px_v, py_v = -uy, ux

        shaft_w = sq_sz * width_ratio
        head_len = sq_sz * (width_ratio * 2.1)
        head_w = sq_sz * (width_ratio * 1.95)

        shaft_start = QPointF(start.x() + ux * (sq_sz * 0.14), start.y() + uy * (sq_sz * 0.14))
        shaft_end = QPointF(end.x() - ux * (head_len * 0.85), end.y() - uy * (head_len * 0.85))
        tip = QPointF(end.x() - ux * (sq_sz * 0.06), end.y() - uy * (sq_sz * 0.06))

        p.save()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)

        hw = shaft_w / 2.0
        shaft_poly = QPolygonF(
            [
                QPointF(shaft_start.x() + px_v * hw, shaft_start.y() + py_v * hw),
                QPointF(shaft_end.x() + px_v * hw, shaft_end.y() + py_v * hw),
                QPointF(shaft_end.x() - px_v * hw, shaft_end.y() - py_v * hw),
                QPointF(shaft_start.x() - px_v * hw, shaft_start.y() - py_v * hw),
            ]
        )
        p.drawPolygon(shaft_poly)

        head_base = QPointF(tip.x() - ux * head_len, tip.y() - uy * head_len)
        head_poly = QPolygonF(
            [
                tip,
                QPointF(head_base.x() + px_v * head_w, head_base.y() + py_v * head_w),
                QPointF(head_base.x() - px_v * head_w, head_base.y() - py_v * head_w),
            ]
        )
        p.drawPolygon(head_poly)
        p.restore()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        br = self._board_rect()
        sq_sz = br.width() / 8.0
        light_hex, dark_hex = BOARD_THEMES.get(self._theme_name, BOARD_THEMES["Dark Slate"])
        light_col = QColor(light_hex)
        dark_col = QColor(dark_hex)
        dpr = self.devicePixelRatioF()

        for r in range(8):
            for c in range(8):
                is_light = (r + c) % 2 == 0
                rect = QRectF(br.left() + c * sq_sz, br.top() + r * sq_sz, sq_sz, sq_sz)
                p.fillRect(rect, light_col if is_light else dark_col)

        if self._last_move is not None:
            hl = QColor(246, 246, 105, 130)
            p.fillRect(self._sq_rect(self._last_move.from_square, br), hl)
            p.fillRect(self._sq_rect(self._last_move.to_square, br), hl)

        if self._selected_sq is not None and not self._editor_mode:
            sel_col = QColor(self._accent_color)
            sel_col.setAlpha(110)
            p.fillRect(self._sq_rect(self._selected_sq, br), sel_col)

        if self._board.is_check():
            king_sq = self._board.king(self._board.turn)
            if king_sq is not None:
                kr = self._sq_rect(king_sq, br)
                grad = QRadialGradient(kr.center(), sq_sz * 0.52)
                grad.setColorAt(0.0, QColor(239, 68, 68, 220))
                grad.setColorAt(0.7, QColor(220, 38, 38, 120))
                grad.setColorAt(1.0, QColor(220, 38, 38, 0))
                p.fillRect(kr, QBrush(grad))

        coord_font = QFont("Segoe UI", max(7, int(sq_sz * 0.16)), QFont.Weight.Bold)
        p.setFont(coord_font)
        for i in range(8):
            rank_label = str(8 - i) if self._white_on_bottom else str(i + 1)
            is_light_left = (i % 2) == 0
            p.setPen(dark_col if is_light_left else light_col)
            r_rect = QRectF(br.left() + 3, br.top() + i * sq_sz + 2, sq_sz * 0.3, sq_sz * 0.3)
            p.drawText(r_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, rank_label)

            file_label = "abcdefgh"[i] if self._white_on_bottom else "hgfedcba"[i]
            is_light_bot = ((7 + i) % 2) == 0
            p.setPen(dark_col if is_light_bot else light_col)
            f_rect = QRectF(
                br.left() + (i + 1) * sq_sz - sq_sz * 0.3 - 3,
                br.top() + 8 * sq_sz - sq_sz * 0.3 - 1,
                sq_sz * 0.3,
                sq_sz * 0.3,
            )
            p.drawText(f_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, file_label)

        piece_px = max(16, int(round(sq_sz * 0.90)))
        for sq in chess.SQUARES:
            if sq == self._dragging_sq and self._drag_pos is not None:
                continue
            piece = self._board.piece_at(sq)
            if piece is None:
                continue
            rect = self._sq_rect(sq, br)
            pm = piece_cache.get_pixmap(piece.symbol(), piece_px, dpr)
            pad = (sq_sz - piece_px) / 2.0
            p.drawPixmap(QPointF(rect.left() + pad, rect.top() + pad), pm)

        if self._selected_sq is not None and not self._editor_mode:
            targets = {m.to_square for m in self._board.legal_moves if m.from_square == self._selected_sq}
            for t_sq in targets:
                tr = self._sq_rect(t_sq, br)
                if self._board.piece_at(t_sq) is not None:
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.setPen(QPen(QColor(15, 23, 42, 110), max(2.5, sq_sz * 0.08)))
                    p.drawEllipse(tr.center(), sq_sz * 0.42, sq_sz * 0.42)
                else:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(15, 23, 42, 95))
                    p.drawEllipse(tr.center(), sq_sz * 0.14, sq_sz * 0.14)

        if not self._editor_mode:
            for f_sq, t_sq, col, w_ratio in reversed(self._engine_arrows):
                self._draw_arrow(p, br, f_sq, t_sq, col, w_ratio)
            if self._piece_arrow is not None:
                pf, pt = self._piece_arrow
                if not self._engine_arrows or (pf, pt) != (self._engine_arrows[0][0], self._engine_arrows[0][1]):
                    self._draw_arrow(p, br, pf, pt, QColor(245, 158, 11, 210), 0.18)

        if self._dragging_sq is not None and self._drag_pos is not None:
            piece = self._board.piece_at(self._dragging_sq)
            if piece is not None:
                pm = piece_cache.get_pixmap(piece.symbol(), int(piece_px * 1.08), dpr)
                p.drawPixmap(
                    QPointF(self._drag_pos.x() - piece_px * 0.54, self._drag_pos.y() - piece_px * 0.54),
                    pm,
                )

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#334155"), 1))
        p.drawRect(br)
        p.end()
