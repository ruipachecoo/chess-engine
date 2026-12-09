from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

from app.config import DEFAULT_ACCENT_COLOR


class ScreenAreaOverlay(QWidget):
    area_selected = Signal(int, int, int, int)
    cancelled = Signal()

    def __init__(self, accent_color: str = DEFAULT_ACCENT_COLOR, parent=None) -> None:
        super().__init__(parent)
        self._accent = QColor(accent_color)
        if not self._accent.isValid():
            self._accent = QColor(DEFAULT_ACCENT_COLOR)

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)

        virt_rect = QRect()
        for scr in QGuiApplication.screens():
            virt_rect = virt_rect.united(scr.geometry())
        self.setGeometry(virt_rect)
        self._origin: QPoint | None = None
        self._current: QPoint | None = None

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            self.cancelled.emit()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            self.close()
            self.cancelled.emit()

    def mouseMoveEvent(self, event) -> None:
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._origin and self._current:
            rect = QRect(self._origin, self._current).normalized()
            self.close()
            if rect.width() >= 60 and rect.height() >= 60:
                g_tl = self.mapToGlobal(rect.topLeft())
                g_br = self.mapToGlobal(rect.bottomRight())
                dpr = self.devicePixelRatioF()
                px_x = int(round(g_tl.x() * dpr))
                px_y = int(round(g_tl.y() * dpr))
                px_w = int(round((g_br.x() - g_tl.x() + 1) * dpr))
                px_h = int(round((g_br.y() - g_tl.y() + 1) * dpr))
                self.area_selected.emit(px_x, px_y, px_w, px_h)
            else:
                self.cancelled.emit()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(11, 15, 25, 130))

        primary_geo = QGuiApplication.primaryScreen().geometry()
        local_top = self.mapFromGlobal(primary_geo.topLeft())
        banner = QRect(local_top.x() + (primary_geo.width() - 460) // 2, local_top.y() + 24, 460, 42)
        p.setBrush(QColor(17, 24, 39, 235))
        p.setPen(QPen(self._accent, 2))
        p.drawRoundedRect(banner, 8, 8)
        p.setPen(QColor("#F8FAFC"))
        p.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        p.drawText(banner, Qt.AlignmentFlag.AlignCenter, "Drag around the chessboard on screen (ESC to cancel)")

        if self._origin and self._current:
            sel = QRect(self._origin, self._current).normalized()
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            p.fillRect(sel, Qt.GlobalColor.transparent)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            p.setPen(QPen(self._accent, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(sel)

            dim_text = f"{sel.width()} x {sel.height()} px"
            p.fillRect(sel.left(), max(0, sel.top() - 24), 110, 22, self._accent)
            p.setPen(QColor("#FFFFFF"))
            p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            p.drawText(QRect(sel.left(), max(0, sel.top() - 24), 110, 22), Qt.AlignmentFlag.AlignCenter, dim_text)

        p.end()
