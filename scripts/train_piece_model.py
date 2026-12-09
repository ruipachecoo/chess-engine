from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import chess.svg
import cv2
import numpy as np
import requests
from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.vision.piece_classifier import CLASSES, MODEL_PATH, extract_square_features

SVG_CACHE = ROOT / "scripts" / ".svg_cache"
PIECE_SETS = [
    "cburnett",
    "merida",
    "alpha",
    "california",
    "maestro",
    "staunty",
    "cardinal",
    "tatiana",
]
PIECE_CODES = {
    "P": "wP",
    "N": "wN",
    "B": "wB",
    "R": "wR",
    "Q": "wQ",
    "K": "wK",
    "p": "bP",
    "n": "bN",
    "b": "bB",
    "r": "bR",
    "q": "bQ",
    "k": "bK",
}

BOARD_THEMES_BGR = [
    ((181, 217, 240), (99, 136, 181)),
    ((210, 238, 238), (86, 150, 118)),
    ((230, 227, 222), (173, 162, 140)),
    ((204, 219, 232), (105, 135, 168)),
    ((213, 228, 240), (96, 120, 144)),
    ((220, 220, 220), (130, 130, 130)),
    ((228, 221, 218), (149, 118, 154)),
    ((225, 213, 203), (105, 73, 184)),
    ((225, 203, 179), (80, 122, 160)),
    ((225, 225, 205), (90, 95, 85)),
    ((200, 200, 200), (65, 65, 65)),
    ((190, 210, 225), (70, 90, 115)),
]

HIGHLIGHTS_BGR = [
    ((60, 225, 246), 0.45),
    ((50, 205, 185), 0.40),
    ((80, 200, 120), 0.38),
    ((230, 160, 80), 0.35),
]


def download_piece_sets() -> dict[str, dict[str, QSvgRenderer]]:
    SVG_CACHE.mkdir(parents=True, exist_ok=True)
    renderers: dict[str, dict[str, QSvgRenderer]] = {}

    builtin: dict[str, QSvgRenderer] = {}
    for sym, svg_body in chess.svg.PIECES.items():
        full = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45">{svg_body}</svg>'
        builtin[sym] = QSvgRenderer(QByteArray(full.encode("utf-8")))
    renderers["builtin_cburnett"] = builtin

    for pset in PIECE_SETS:
        set_dir = SVG_CACHE / pset
        set_dir.mkdir(parents=True, exist_ok=True)
        set_renderers: dict[str, QSvgRenderer] = {}
        ok = True
        for sym, code in PIECE_CODES.items():
            svg_file = set_dir / f"{code}.svg"
            if not svg_file.exists():
                url = f"https://raw.githubusercontent.com/lichess-org/lila/master/public/piece/{pset}/{code}.svg"
                try:
                    r = requests.get(url, timeout=8)
                    if r.status_code == 200 and "<svg" in r.text:
                        svg_file.write_text(r.text, encoding="utf-8")
                except Exception:
                    pass
            if svg_file.exists():
                rend = QSvgRenderer(str(svg_file))
                if rend.isValid():
                    set_renderers[sym] = rend
                else:
                    ok = False
                    break
            else:
                ok = False
                break
        if ok and len(set_renderers) == 12:
            renderers[pset] = set_renderers

    print(f"Loaded {len(renderers)} SVG piece sets: {list(renderers.keys())}")
    return renderers


def render_svg_rgba(renderer: QSvgRenderer, size: int) -> np.ndarray:
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(p)
    p.end()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((size, size, 4)).copy()
    return arr


def augment_square(
    bgra_piece: np.ndarray | None,
    sq_size: int,
    rng: random.Random,
    is_king: bool = False,
) -> np.ndarray:
    light_c, dark_c = rng.choice(BOARD_THEMES_BGR)
    base_col = np.array(light_c if rng.random() < 0.5 else dark_c, dtype=np.float32)
    base_col = np.clip(base_col + np.array([rng.uniform(-12, 12) for _ in range(3)]), 20, 245)

    canvas = np.zeros((sq_size, sq_size, 3), dtype=np.float32)
    canvas[:, :] = base_col

    if rng.random() < 0.25:
        noise = rng.uniform(3, 8)
        grain = np.random.normal(0, noise, (sq_size, sq_size, 1)).astype(np.float32)
        canvas = np.clip(canvas + grain, 0, 255)

    if rng.random() < 0.16:
        hl_col, alpha = rng.choice(HIGHLIGHTS_BGR)
        canvas = canvas * (1.0 - alpha) + np.array(hl_col, dtype=np.float32) * alpha

    if is_king and rng.random() < 0.22:
        yy, xx = np.ogrid[:sq_size, :sq_size]
        dist = np.sqrt((xx - sq_size / 2) ** 2 + (yy - sq_size / 2) ** 2) / (sq_size * 0.5)
        glow = np.clip(1.0 - dist, 0.0, 1.0)[..., None] * 0.65
        canvas = canvas * (1.0 - glow) + np.array([40, 40, 235], dtype=np.float32) * glow

    if rng.random() < 0.45:
        other_col = np.array(dark_c if tuple(light_c) == tuple(base_col.astype(int)) else light_c, dtype=np.float32)
        if rng.random() < 0.5:
            canvas[:1, :] = other_col
        if rng.random() < 0.5:
            canvas[:, :1] = other_col

    if rng.random() < 0.20:
        u8 = canvas.astype(np.uint8)
        ch = rng.choice("abcdefgh12345678")
        txt_col = tuple(int(v) for v in (dark_c if np.mean(base_col) > 150 else light_c))
        cv2.putText(
            u8,
            ch,
            (max(1, sq_size // 18), sq_size - max(2, sq_size // 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.28, sq_size / 140.0),
            txt_col,
            1,
            cv2.LINE_AA,
        )
        canvas = u8.astype(np.float32)

    if bgra_piece is not None:
        scale_f = rng.uniform(0.84, 1.04)
        p_sz = max(16, int(round(sq_size * scale_f)))
        resized = cv2.resize(bgra_piece, (p_sz, p_sz), interpolation=cv2.INTER_AREA)

        if rng.random() < 0.25:
            k = np.ones((2, 2), np.uint8)
            if rng.random() < 0.5:
                resized[:, :, 3] = cv2.dilate(resized[:, :, 3], k, iterations=1)
            else:
                resized[:, :, 3] = cv2.erode(resized[:, :, 3], k, iterations=1)

        dx = rng.randint(-max(1, sq_size // 16), max(1, sq_size // 16))
        dy = rng.randint(-max(1, sq_size // 16), max(1, sq_size // 16))
        ox = (sq_size - p_sz) // 2 + dx
        oy = (sq_size - p_sz) // 2 + dy

        src_x0 = max(0, -ox)
        src_y0 = max(0, -oy)
        dst_x0 = max(0, ox)
        dst_y0 = max(0, oy)
        copy_w = min(p_sz - src_x0, sq_size - dst_x0)
        copy_h = min(p_sz - src_y0, sq_size - dst_y0)
        if copy_w > 0 and copy_h > 0:
            patch = resized[src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w]
            alpha = (patch[:, :, 3:4].astype(np.float32)) / 255.0
            rgb = patch[:, :, :3].astype(np.float32)
            canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = (
                canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] * (1.0 - alpha) + rgb * alpha
            )

    if rng.random() < 0.14:
        overlay = canvas.copy()
        ar_col = rng.choice([(80, 175, 235), (60, 190, 90), (60, 90, 235)])
        pt1 = (rng.randint(0, sq_size // 2), rng.randint(0, sq_size - 1))
        pt2 = (rng.randint(sq_size // 2, sq_size - 1), rng.randint(0, sq_size - 1))
        cv2.line(overlay, pt1, pt2, ar_col, max(2, sq_size // 7), cv2.LINE_AA)
        a_alpha = rng.uniform(0.28, 0.50)
        canvas = canvas * (1.0 - a_alpha) + overlay * a_alpha

    out = np.clip(canvas, 0, 255).astype(np.uint8)

    if rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 0.85))
    if rng.random() < 0.55:
        q = rng.randint(40, 92)
        _, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    return out


def main() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication(sys.argv)

    renderers = download_piece_sets()
    rendered_sets: list[dict[str, np.ndarray]] = []
    for name, rmap in renderers.items():
        rendered_sets.append({sym: render_svg_rgba(r, 96) for sym, r in rmap.items()})

    rng = random.Random(42)
    np.random.seed(42)

    samples_per_piece_class = 2000
    samples_empty = 4500

    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    print("Generating synthetic multi-style training dataset...")
    sizes = [28, 36, 44, 52, 64, 80, 96]

    for cls_idx, cls_sym in enumerate(CLASSES):
        n_samples = samples_empty if cls_sym == "." else samples_per_piece_class
        for i in range(n_samples):
            sq_sz = rng.choice(sizes)
            if cls_sym == ".":
                sq_img = augment_square(None, sq_sz, rng, is_king=False)
            else:
                pset = rng.choice(rendered_sets)
                sq_img = augment_square(
                    pset[cls_sym],
                    sq_sz,
                    rng,
                    is_king=(cls_sym in ("K", "k")),
                )
            feats = extract_square_features(sq_img)
            X_list.append(feats)
            y_list.append(cls_idx)

    X = np.vstack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    print(f"Dataset shape: {X.shape}, classes: {len(CLASSES)}")

    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.12, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_val_s = scaler.transform(X_val)

    clf = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        alpha=1e-3,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=45,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=6,
        verbose=True,
        random_state=42,
    )
    clf.fit(X_tr_s, y_tr)

    val_acc = clf.score(X_val_s, y_val)
    print(f"Validation accuracy: {val_acc * 100:.2f}%")

    save_dict: dict[str, np.ndarray] = {
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "n_layers": np.array(len(clf.coefs_), dtype=np.int32),
    }
    for idx, (W, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        save_dict[f"W{idx}"] = W.astype(np.float32)
        save_dict[f"b{idx}"] = b.astype(np.float32)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MODEL_PATH, **save_dict)
    size_kb = MODEL_PATH.stat().st_size / 1024.0
    print(f"Saved piece classifier to {MODEL_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
