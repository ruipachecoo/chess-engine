from __future__ import annotations

import os
import sys
from pathlib import Path

import chess
import chess.svg
import cv2
import numpy as np
import pytest
from PySide6.QtCore import QByteArray, QEventLoop, Qt, QTimer
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QDialog, QPushButton

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import DEFAULT_ACCENT_COLOR, AppConfig
from app.engine.stockfish_manager import AnalysisResult, StockfishWorker, discover_engines
from app.ui.dialogs import SettingsDialog, SideToMoveDialog
from app.ui.main_window import MainWindow
from app.ui.theme import build_stylesheet
from app.vision.board_detector import BoardDetection, detect_board, extract_squares, refine_board_in_region
from app.vision.live_tracker import _prepare_square_patches, match_move_from_diff
from app.vision.piece_classifier import PieceClassifier


@pytest.fixture(scope="session")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication(sys.argv)
    return app


def _render_synthetic_board(
    board: chess.Board,
    board_px: int = 480,
    light_bgr=(210, 238, 238),
    dark_bgr=(86, 150, 118),
    white_on_bottom: bool = True,
    last_move: chess.Move | None = None,
) -> np.ndarray:
    sq_px = board_px // 8
    real_px = sq_px * 8
    img = np.zeros((real_px, real_px, 3), dtype=np.uint8)

    renderers: dict[str, QSvgRenderer] = {}
    for sym, svg_body in chess.svg.PIECES.items():
        full = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45">{svg_body}</svg>'
        renderers[sym] = QSvgRenderer(QByteArray(full.encode("utf-8")))

    for r in range(8):
        for c in range(8):
            is_light = (r + c) % 2 == 0
            col = np.array(light_bgr if is_light else dark_bgr, dtype=np.float32)

            file_idx = c if white_on_bottom else 7 - c
            rank_idx = (7 - r) if white_on_bottom else r
            sq = chess.square(file_idx, rank_idx)

            if last_move and sq in (last_move.from_square, last_move.to_square):
                col = col * 0.6 + np.array([50, 215, 235], dtype=np.float32) * 0.4

            y0, y1 = r * sq_px, (r + 1) * sq_px
            x0, x1 = c * sq_px, (c + 1) * sq_px
            img[y0:y1, x0:x1] = col.astype(np.uint8)

            piece = board.piece_at(sq)
            if piece is not None:
                qimg = QImage(sq_px, sq_px, QImage.Format.Format_ARGB32)
                qimg.fill(Qt.GlobalColor.transparent)
                p = QPainter(qimg)
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                renderers[piece.symbol()].render(p)
                p.end()
                arr = np.frombuffer(qimg.constBits(), dtype=np.uint8).reshape((sq_px, sq_px, 4))
                alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
                rgb = arr[:, :, :3].astype(np.float32)
                patch = img[y0:y1, x0:x1].astype(np.float32)
                img[y0:y1, x0:x1] = np.clip(patch * (1.0 - alpha) + rgb * alpha, 0, 255).astype(np.uint8)

    return img


def test_auto_detect_youtube_composite_and_exclude_self(qapp):
    clf = PieceClassifier()
    assert clf.loaded

    fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
    target_board = chess.Board(fen)
    board_img = _render_synthetic_board(target_board, board_px=520, white_on_bottom=True)

    screen = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    screen[0:60, :] = (32, 32, 38)
    for i in range(5):
        y0 = 90 + i * 160
        cv2.rectangle(screen, (1380, y0), (1860, y0 + 130), (50, 55, 65), -1)
        cv2.putText(screen, f"Chess Video {i}", (1400, y0 + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)

    cv2.rectangle(screen, (80, 90), (1320, 820), (12, 12, 12), -1)
    bx, by = 260, 150
    bh, bw = board_img.shape[:2]
    screen[by : by + bh, bx : bx + bw] = board_img

    own_board = _render_synthetic_board(chess.Board(), board_px=400)
    screen[120:520, 1360:1760] = own_board
    exclude_rect = (1350, 100, 440, 500)

    det = detect_board(screen, exclude_rect=exclude_rect)
    assert det is not None
    assert abs(det.x - bx) <= 6
    assert abs(det.y - by) <= 6
    assert abs(det.width - bw) <= 8
    assert abs(det.height - bh) <= 8

    crop = screen[det.y : det.y + det.height, det.x : det.x + det.width]
    pred_board, w_bottom, _ = clf.predict_board(crop, orientation="auto")
    assert w_bottom is True
    assert pred_board.board_fen() == target_board.board_fen()


def test_select_area_refine_black_on_bottom(qapp):
    clf = PieceClassifier()
    board = chess.Board("rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2")
    board_img = _render_synthetic_board(
        board,
        board_px=400,
        light_bgr=(230, 227, 222),
        dark_bgr=(173, 162, 140),
        white_on_bottom=False,
    )
    padded = np.full((480, 500, 3), 240, dtype=np.uint8)
    padded[40:440, 50:450] = board_img

    det = refine_board_in_region(padded)
    assert det is not None
    crop = padded[det.y : det.y + det.height, det.x : det.x + det.width]
    pred_board, w_bottom, _ = clf.predict_board(crop, orientation="auto")
    assert w_bottom is False
    assert pred_board.board_fen() == board.board_fen()


def test_live_tracker_move_matching_normal_castle_promotion_and_turn_fix(qapp):
    clf = PieceClassifier()

    b1 = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1")
    img1 = _render_synthetic_board(b1, board_px=400)
    b1_after = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    mv_e5 = chess.Move.from_uci("e7e5")
    b1_after.push(mv_e5)
    img2 = _render_synthetic_board(b1_after, board_px=400, last_move=mv_e5)

    det_move, flipped = match_move_from_diff(
        b1,
        _prepare_square_patches(img1),
        _prepare_square_patches(img2),
        extract_squares(img2),
        True,
        clf,
    )
    assert det_move == mv_e5
    assert flipped is True

    b_castle = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    img_c1 = _render_synthetic_board(b_castle, board_px=400)
    mv_oo = chess.Move.from_uci("e1g1")
    b_castle_after = b_castle.copy()
    b_castle_after.push(mv_oo)
    img_c2 = _render_synthetic_board(b_castle_after, board_px=400, last_move=mv_oo)

    det_oo, flipped_oo = match_move_from_diff(
        b_castle,
        _prepare_square_patches(img_c1),
        _prepare_square_patches(img_c2),
        extract_squares(img_c2),
        True,
        clf,
    )
    assert det_oo == mv_oo
    assert flipped_oo is False

    b_promo = chess.Board("8/4P1k1/8/8/8/8/8/4K3 w - - 0 1")
    img_p1 = _render_synthetic_board(b_promo, board_px=400)
    mv_promo = chess.Move.from_uci("e7e8n")
    b_promo_after = b_promo.copy()
    b_promo_after.push(mv_promo)
    img_p2 = _render_synthetic_board(b_promo_after, board_px=400)

    det_promo, _ = match_move_from_diff(
        b_promo,
        _prepare_square_patches(img_p1),
        _prepare_square_patches(img_p2),
        extract_squares(img_p2),
        True,
        clf,
    )
    assert det_promo == mv_promo


def test_stockfish_versions_and_piece_specific_analysis(qapp):
    engines = discover_engines()
    assert len(engines) >= 2, f"Expected >=2 Stockfish binaries, got {engines}"

    worker = StockfishWorker()
    results: list[AnalysisResult] = []
    loop = QEventLoop()

    def on_res(res: AnalysisResult):
        results.append(res)
        if res.is_final:
            loop.quit()

    worker.analysis_updated.connect(on_res)
    worker.start()

    try:
        for eng in engines[:2]:
            results.clear()
            worker.set_engine(eng)
            worker.request_analysis(
                fen=chess.STARTING_FEN,
                depth=10,
                multipv=2,
                threads=2,
                hash_mb=32,
                piece_square=chess.G1,
                enabled=True,
            )
            QTimer.singleShot(8000, loop.quit)
            loop.exec()

            finals = [r for r in results if r.is_final]
            assert finals, f"No final result from {eng.name}"
            final = finals[-1]
            assert len(final.lines) >= 1
            assert final.lines[0].best_uci is not None
            assert final.piece_line is not None
            assert final.piece_line.best_uci in ("g1f3", "g1h3")
    finally:
        worker.stop_worker()
        worker.wait(2000)


def test_dark_theme_and_custom_accent_color(qapp):
    css_default = build_stylesheet(DEFAULT_ACCENT_COLOR)
    assert "#0B0F19" in css_default
    assert DEFAULT_ACCENT_COLOR.lower() in css_default.lower()
    assert "#1E1B58" not in css_default

    css_custom = build_stylesheet("#10B981")
    assert "#10b981" in css_custom.lower()
    assert DEFAULT_ACCENT_COLOR.lower() not in css_custom.lower()

    cfg = AppConfig()
    assert cfg.accent_color.lower() == DEFAULT_ACCENT_COLOR.lower()
    dlg = SettingsDialog(cfg)
    dlg._selected_accent = "#0EA5E9"
    dlg._update_color_preview()
    assert dlg.color_hex_label.text() == "#0EA5E9"
    dlg.close()


@pytest.mark.parametrize(
    ("button_text", "expected_turn"),
    [
        ("White to move", chess.WHITE),
        ("Black to move", chess.BLACK),
        ("Cancel", None),
    ],
)
def test_side_to_move_dialog_choice(qapp, button_text, expected_turn):
    dialog = SideToMoveDialog("#10B981")
    button = next(btn for btn in dialog.findChildren(QPushButton) if btn.text() == button_text)

    button.click()

    assert dialog.side_to_move == expected_turn
    expected_result = QDialog.DialogCode.Accepted if expected_turn is not None else QDialog.DialogCode.Rejected
    assert dialog.result() == expected_result


def test_main_window_lifecycle(qapp):
    win = MainWindow()
    win.show()
    qapp.processEvents()

    mate_fen = "2R5/4bppk/1p1p3Q/5R1P/4P3/5P2/r4q1P/7K b - - 0 1"
    win.fen_edit.setText(mate_fen)
    win._apply_fen_input()
    assert win._current_board().board_fen() == "2R5/4bppk/1p1p3Q/5R1P/4P3/5P2/r4q1P/7K"

    win.edit_btn.setChecked(True)
    qapp.processEvents()
    assert win.editor_palette.isVisible()
    win.edit_btn.setChecked(False)
    qapp.processEvents()
    assert not win.editor_palette.isVisible()

    win._reset_start_position()
    win._on_user_move_played(chess.Move.from_uci("e2e4"))
    assert len(win._moves) == 1
    assert win._current_board().turn == chess.BLACK

    win._go_to_ply(0)
    assert win._current_board().turn == chess.WHITE
    win._go_to_ply(1)
    assert win._current_board().turn == chess.BLACK

    win.close()
    qapp.processEvents()


def test_manual_scan_keeps_live_sync_off_and_live_jump_preserves_turn(qapp, monkeypatch):
    win = MainWindow()
    monkeypatch.setattr(win, "_ask_side_to_move", lambda: chess.BLACK)
    monkeypatch.setattr(
        win.classifier,
        "predict_board",
        lambda *args, **kwargs: (chess.Board(), True, np.zeros((8, 8))),
    )

    try:
        detection = BoardDetection(0, 0, 400, 400, 1.0)
        win._apply_scanned_board(detection, np.zeros((400, 400, 3), dtype=np.uint8))

        assert win._current_board().turn == chess.BLACK
        assert win.live_tracker._board.turn == chess.BLACK
        assert not win.live_btn.isChecked()
        assert win.live_tracker._paused

        win.live_btn.setChecked(True)
        jumped_position = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        win._on_live_position_jumped(jumped_position.fen(), True)

        assert win._current_board().turn == chess.BLACK
        assert win.live_tracker._board.turn == chess.BLACK
        assert win.live_btn.isChecked()
        assert not win.live_tracker._paused

        win._apply_scanned_board(detection, np.zeros((400, 400, 3), dtype=np.uint8))
        assert not win.live_btn.isChecked()
        assert win.live_tracker._paused
    finally:
        win.close()
        qapp.processEvents()
