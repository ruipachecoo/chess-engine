from __future__ import annotations

from PySide6.QtGui import QColor

from app.config import DEFAULT_ACCENT_COLOR


def normalize_accent_color(color_hex: str) -> str:
    c = QColor(color_hex)
    if not c.isValid():
        return DEFAULT_ACCENT_COLOR
    return c.name()


def build_stylesheet(accent_hex: str = DEFAULT_ACCENT_COLOR) -> str:
    c = QColor(normalize_accent_color(accent_hex))
    accent = c.name()
    accent_hover = c.lighter(120).name()
    accent_pressed = c.darker(125).name()
    accent_border = c.lighter(140).name()
    lum = (0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()) / 255.0
    accent_fg = "#FFFFFF" if lum < 0.62 else "#0F172A"
    sub_fg = "rgba(255, 255, 255, 0.80)" if lum < 0.62 else "rgba(15, 23, 42, 0.78)"
    accent_soft = f"rgba({c.red()}, {c.green()}, {c.blue()}, 46)"
    accent_mid = f"rgba({c.red()}, {c.green()}, {c.blue()}, 90)"

    return f"""
QMainWindow, QDialog {{
    background-color: #0B0F19;
    color: #F1F5F9;
    font-family: "Segoe UI", "Inter", Arial, sans-serif;
    font-size: 13px;
}}

QLabel {{
    color: #E2E8F0;
}}

QCheckBox {{
    color: #E2E8F0;
    spacing: 6px;
}}

QGroupBox {{
    background-color: #111827;
    border: 1px solid #1F2937;
    border-radius: 6px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
    font-weight: 700;
    color: #F8FAFC;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: {accent_border};
}}

#TopHeader {{
    background-color: {accent};
    color: {accent_fg};
    border-bottom: 1px solid {accent_pressed};
}}

#AppTitle {{
    color: {accent_fg};
    font-size: 15px;
    font-weight: 700;
}}

#AppSubtitle {{
    color: {sub_fg};
    font-size: 11px;
    font-weight: 500;
}}

#ScanMainBtn {{
    background-color: #0F172A;
    color: #FFFFFF;
    border: 1px solid rgba(255, 255, 255, 0.30);
    border-right: none;
    border-top-left-radius: 5px;
    border-bottom-left-radius: 5px;
    padding: 6px 14px;
    font-weight: 700;
    font-size: 13px;
}}
#ScanMainBtn:hover {{
    background-color: #1E293B;
}}
#ScanMainBtn:pressed {{
    background-color: #020617;
}}

#ScanDropBtn {{
    background-color: #0F172A;
    color: #FFFFFF;
    border: 1px solid rgba(255, 255, 255, 0.30);
    border-left: 1px solid rgba(255, 255, 255, 0.22);
    border-top-right-radius: 5px;
    border-bottom-right-radius: 5px;
    padding: 6px 8px;
    font-weight: 700;
}}
#ScanDropBtn:hover {{
    background-color: #1E293B;
}}

#LiveTrackBtn {{
    background-color: rgba(15, 23, 42, 0.45);
    color: #F8FAFC;
    border: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 5px;
    padding: 5px 10px;
    font-weight: 600;
    font-size: 12px;
}}
#LiveTrackBtn:hover {{
    background-color: rgba(15, 23, 42, 0.70);
}}
#LiveTrackBtn:checked {{
    background-color: #16A34A;
    color: #FFFFFF;
    border-color: #22C55E;
}}

#PinBtn {{
    background-color: rgba(15, 23, 42, 0.45);
    color: #F8FAFC;
    border: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 5px;
    padding: 5px 9px;
    font-size: 12px;
    font-weight: 600;
}}
#PinBtn:hover {{
    background-color: rgba(15, 23, 42, 0.70);
}}
#PinBtn:checked {{
    background-color: #F59E0B;
    color: #0F172A;
    border-color: #FBBF24;
}}

#ToolbarStrip {{
    background-color: #111827;
    border-bottom: 1px solid #1F2937;
}}

QToolButton.ToolAction {{
    background-color: transparent;
    color: #E2E8F0;
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 4px 8px;
    font-weight: 600;
    font-size: 12px;
}}
QToolButton.ToolAction:hover {{
    background-color: {accent_soft};
    border-color: {accent};
}}
QToolButton.ToolAction:checked {{
    background-color: {accent_mid};
    color: #FFFFFF;
    border-color: {accent_border};
}}

#SubInfoStrip {{
    background-color: #0E1422;
    border-bottom: 1px solid #1F2937;
}}

QPushButton.LinkBtn {{
    background: transparent;
    border: none;
    color: {accent_border};
    font-size: 12px;
    font-weight: 600;
    padding: 2px 5px;
    text-align: left;
}}
QPushButton.LinkBtn:hover {{
    text-decoration: underline;
    color: #FFFFFF;
}}

QPushButton.NavBtn {{
    background-color: #111827;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 5px 10px;
    font-weight: 700;
}}
QPushButton.NavBtn:hover {{
    background-color: {accent_soft};
    border-color: {accent};
}}
QPushButton.NavBtn:disabled {{
    color: #475569;
    background-color: #0F172A;
    border-color: #1E293B;
}}

#EnginePanel {{
    background-color: #111827;
    border: 1px solid #1F2937;
    border-radius: 6px;
}}

#EvalBadge {{
    background-color: #16A34A;
    color: #FFFFFF;
    border-radius: 4px;
    padding: 3px 9px;
    font-weight: 700;
    font-size: 13px;
}}

#BestMoveBanner {{
    background-color: {accent_soft};
    border: 1px solid {accent};
    border-radius: 5px;
    padding: 6px 10px;
    color: #F8FAFC;
    font-weight: 600;
}}

#PieceBestBanner {{
    background-color: rgba(245, 158, 11, 0.16);
    border: 1px solid #D97706;
    border-radius: 5px;
    padding: 5px 10px;
    color: #FDE68A;
    font-weight: 600;
}}

QLineEdit, QPlainTextEdit, QComboBox, QSpinBox {{
    background-color: #0F172A;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 4px 7px;
    color: #F8FAFC;
}}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus {{
    border-color: {accent};
}}
QComboBox QAbstractItemView {{
    background-color: #111827;
    color: #F8FAFC;
    selection-background-color: {accent};
    selection-color: {accent_fg};
    border: 1px solid #334155;
}}

QPushButton.PrimaryBtn {{
    background-color: {accent};
    color: {accent_fg};
    border: none;
    border-radius: 4px;
    padding: 5px 12px;
    font-weight: 600;
}}
QPushButton.PrimaryBtn:hover {{
    background-color: {accent_hover};
}}
QPushButton.PrimaryBtn:pressed {{
    background-color: {accent_pressed};
}}

QPushButton.SecondaryBtn {{
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 5px 10px;
    font-weight: 600;
}}
QPushButton.SecondaryBtn:hover {{
    background-color: #334155;
}}

QToolButton {{
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 3px 6px;
}}
QToolButton:hover {{
    background-color: #334155;
}}

#EditorPalette {{
    background-color: #111827;
    border: 1px solid #1F2937;
    border-radius: 6px;
}}

QToolButton.PaletteBtn {{
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 3px;
    color: #F8FAFC;
}}
QToolButton.PaletteBtn:hover {{
    background-color: {accent_soft};
    border-color: {accent_border};
}}
QToolButton.PaletteBtn:checked {{
    background-color: {accent_mid};
    border: 2px solid {accent_border};
}}

QMenu {{
    background-color: #111827;
    color: #F8FAFC;
    border: 1px solid #334155;
}}
QMenu::item:selected {{
    background-color: {accent};
    color: {accent_fg};
}}

QProgressBar {{
    background-color: #0F172A;
    border: 1px solid #334155;
    border-radius: 4px;
    text-align: center;
    color: #F8FAFC;
}}
QProgressBar::chunk {{
    background-color: {accent};
}}
"""
