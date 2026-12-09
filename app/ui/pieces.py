from __future__ import annotations

import chess.svg
from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer


class PiecePixmapCache:
    def __init__(self) -> None:
        self._renderers: dict[str, QSvgRenderer] = {}
        self._cache: dict[tuple[str, int], QPixmap] = {}
        for symbol, svg_str in chess.svg.PIECES.items():
            full_svg = (
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45">'
                f"{svg_str}"
                "</svg>"
            )
            self._renderers[symbol] = QSvgRenderer(QByteArray(full_svg.encode("utf-8")))

    def get_pixmap(self, symbol: str, size_px: int, dpr: float = 1.0) -> QPixmap:
        px = max(16, int(round(size_px * dpr)))
        key = (symbol, px)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        pm = QPixmap(px, px)
        pm.fill(Qt.GlobalColor.transparent)
        renderer = self._renderers.get(symbol)
        if renderer is not None:
            painter = QPainter(pm)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            renderer.render(painter)
            painter.end()
        pm.setDevicePixelRatio(dpr)
        if len(self._cache) > 512:
            self._cache.clear()
        self._cache[key] = pm
        return pm


piece_cache = PiecePixmapCache()
