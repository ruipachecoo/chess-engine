from __future__ import annotations

import math

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QWidget


class EvalBar(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedWidth(26)
        self._white_ratio = 0.5
        self._label = "0.0"
        self._flipped = False
        self._enabled = True

    def set_flipped(self, flipped: bool) -> None:
        self._flipped = flipped
        self.update()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        if not enabled:
            self._white_ratio = 0.5
            self._label = "--"
        self.update()

    def set_eval(self, score_cp: int | None, mate: int | None) -> None:
        self._enabled = True
        if mate is not None:
            self._white_ratio = 1.0 if mate > 0 else 0.0
            self._label = f"#{abs(mate)}"
        elif score_cp is not None:
            pawns = score_cp / 100.0
            self._white_ratio = 1.0 / (1.0 + math.exp(-0.65 * pawns))
            self._white_ratio = max(0.04, min(0.96, self._white_ratio))
            if abs(pawns) >= 10:
                self._label = f"{pawns:+.0f}"
            else:
                self._label = f"{pawns:+.1f}"
        else:
            self._white_ratio = 0.5
            self._label = "0.0"
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = self.width()
        h = self.height()

        if not self._enabled:
            p.fillRect(0, 0, w, h, QColor("#1E293B"))
            p.setPen(QColor("#334155"))
            p.drawRect(0, 0, w - 1, h - 1)
            return

        p.fillRect(0, 0, w, h, QColor("#1F2937"))

        white_h = h * self._white_ratio
        if not self._flipped:
            p.fillRect(QRectF(0, h - white_h, w, white_h), QColor("#F8FAFC"))
        else:
            p.fillRect(QRectF(0, 0, w, white_h), QColor("#F8FAFC"))

        p.setPen(QColor("#475569"))
        p.drawRect(0, 0, w - 1, h - 1)

        font = QFont("Segoe UI", 7, QFont.Weight.Bold)
        p.setFont(font)
        white_winning = self._white_ratio >= 0.5
        if white_winning:
            p.setPen(QColor("#0F172A"))
            y_pos = h - 16 if not self._flipped else 2
        else:
            p.setPen(QColor("#F8FAFC"))
            y_pos = 2 if not self._flipped else h - 16
        p.drawText(QRectF(0, y_pos, w, 14), Qt.AlignmentFlag.AlignCenter, self._label)
        p.end()
