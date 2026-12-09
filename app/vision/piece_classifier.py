from __future__ import annotations

from pathlib import Path

import chess
import cv2
import numpy as np

from app.config import ASSETS_DIR

CLASSES = [".", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
MODEL_PATH = ASSETS_DIR / "piece_clf.npz"


def _compute_hog(img_f32: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(img_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_f32, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) * (180.0 / np.pi)) % 180.0
    bin_idx = np.clip((ang / 22.5).astype(np.int32), 0, 7)

    mag_cells = mag.reshape(4, 12, 4, 12).transpose(0, 2, 1, 3).reshape(4, 4, 144)
    bin_cells = bin_idx.reshape(4, 12, 4, 12).transpose(0, 2, 1, 3).reshape(4, 4, 144)

    cell_hist = np.zeros((4, 4, 8), dtype=np.float32)
    for b in range(8):
        cell_hist[:, :, b] = np.sum(np.where(bin_cells == b, mag_cells, 0.0), axis=2)

    blocks = []
    for r in range(3):
        for c in range(3):
            blk = cell_hist[r : r + 2, c : c + 2, :].ravel()
            norm = float(np.sqrt(np.sum(blk * blk) + 1e-4))
            blocks.append(blk / norm)
    return np.concatenate(blocks)


def extract_square_features(square_bgr: np.ndarray) -> np.ndarray:
    if square_bgr.shape[0] != 48 or square_bgr.shape[1] != 48:
        interp = cv2.INTER_AREA if square_bgr.shape[0] > 48 else cv2.INTER_LINEAR
        sq = cv2.resize(square_bgr, (48, 48), interpolation=interp)
    else:
        sq = square_bgr

    top_ring = sq[1:4, 6:42].reshape(-1, 3)
    right_ring = sq[6:42, 44:47].reshape(-1, 3)
    left_top_ring = sq[4:30, 1:4].reshape(-1, 3)
    border_px = np.vstack([top_ring, right_ring, left_top_ring]).astype(np.float32)
    bg_bgr = np.median(border_px, axis=0)
    bg_lum = float(np.dot(bg_bgr, [0.114, 0.587, 0.299]))

    sq_f = sq.astype(np.float32)
    fg_dist = np.linalg.norm(sq_f - bg_bgr, axis=2)
    gray = cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY).astype(np.float32)

    inner_fg = fg_dist[5:43, 5:43]
    inner_gray = gray[5:43, 5:43]
    mask = inner_fg > 22.0
    fg_count = int(np.sum(mask))
    total_inner = float(inner_fg.size)

    ratio_22 = fg_count / total_inner
    ratio_45 = float(np.sum(inner_fg > 45.0)) / total_inner
    ratio_75 = float(np.sum(inner_fg > 75.0)) / total_inner

    if fg_count >= 12:
        fg_lums = inner_gray[mask]
        p10, p25, p50, p75, p90 = [float(v) / 255.0 for v in np.percentile(fg_lums, [10, 25, 50, 75, 90])]
        mean_diff = float(np.mean(fg_lums) - bg_lum) / 255.0
        frac_bright = float(np.mean(fg_lums > 170.0))
        frac_dark = float(np.mean(fg_lums < 85.0))
    else:
        b = bg_lum / 255.0
        p10 = p25 = p50 = p75 = p90 = b
        mean_diff = 0.0
        frac_bright = 0.0
        frac_dark = 0.0

    center_fg = float(np.mean(fg_dist[12:36, 12:36])) / 255.0
    edge_fg = float(np.mean(fg_dist[2:6, 8:40])) / 255.0

    color_stats = np.array(
        [
            bg_lum / 255.0,
            ratio_22,
            ratio_45,
            ratio_75,
            p10,
            p25,
            p50,
            p75,
            p90,
            mean_diff,
            frac_bright,
            frac_dark,
            center_fg,
            edge_fg,
        ],
        dtype=np.float32,
    )

    hog_gray = _compute_hog(gray)
    hog_fg = _compute_hog(np.clip(fg_dist * 1.8, 0.0, 255.0))

    fg_inner40 = np.clip(fg_dist[4:44, 4:44] / 120.0, 0.0, 1.0)
    fg_10x10 = cv2.resize(fg_inner40, (10, 10), interpolation=cv2.INTER_AREA).ravel()

    v_prof = np.mean(fg_10x10.reshape(10, 10), axis=1)
    h_prof = np.mean(fg_10x10.reshape(10, 10), axis=0)
    asym = float(np.mean(np.abs(fg_inner40 - np.fliplr(fg_inner40)))) / (float(np.mean(fg_inner40)) + 1e-3)

    return np.concatenate(
        [
            color_stats,
            hog_gray.astype(np.float32),
            hog_fg.astype(np.float32),
            fg_10x10.astype(np.float32),
            v_prof.astype(np.float32),
            h_prof.astype(np.float32),
            np.array([asym], dtype=np.float32),
        ]
    )


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


class PieceClassifier:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self.loaded = False
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        if model_path.exists():
            self.load(model_path)

    def load(self, path: Path) -> None:
        data = np.load(path)
        self.mean = data["scaler_mean"].astype(np.float32)
        self.scale = data["scaler_scale"].astype(np.float32)
        n_layers = int(data["n_layers"])
        self.weights = [data[f"W{i}"].astype(np.float32) for i in range(n_layers)]
        self.biases = [data[f"b{i}"].astype(np.float32) for i in range(n_layers)]
        self.loaded = True

    def predict_probs(self, squares: list[np.ndarray]) -> np.ndarray:
        if not self.loaded or self.mean is None or self.scale is None:
            raise RuntimeError("Piece recognition model not found. Run the training script.")
        feats = np.vstack([extract_square_features(sq) for sq in squares]).astype(np.float32)
        x = (feats - self.mean) / np.where(self.scale > 1e-6, self.scale, 1.0)
        for idx, (W, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ W + b
            if idx < len(self.weights) - 1:
                x = _relu(x)
        return _softmax(x)

    def predict_single(self, square_bgr: np.ndarray) -> tuple[str, float]:
        probs = self.predict_probs([square_bgr])[0]
        idx = int(np.argmax(probs))
        return CLASSES[idx], float(probs[idx])

    @staticmethod
    def _estimate_white_on_bottom(grid_probs: np.ndarray) -> bool:
        idx_P = CLASS_TO_IDX["P"]
        idx_p = CLASS_TO_IDX["p"]
        white_indices = [CLASS_TO_IDX[c] for c in ("P", "N", "B", "R", "Q", "K")]
        black_indices = [CLASS_TO_IDX[c] for c in ("p", "n", "b", "r", "q", "k")]

        score_white_bottom = 0.0
        for r in range(8):
            row_probs = grid_probs[r]
            w_mass = float(np.sum(row_probs[:, white_indices]))
            b_mass = float(np.sum(row_probs[:, black_indices]))
            row_weight = (r - 3.5) / 3.5
            score_white_bottom += row_weight * (w_mass - b_mass)

            if r in (5, 6):
                score_white_bottom += 0.6 * float(np.sum(row_probs[:, idx_P]))
                score_white_bottom -= 0.6 * float(np.sum(row_probs[:, idx_p]))
            elif r in (1, 2):
                score_white_bottom -= 0.6 * float(np.sum(row_probs[:, idx_P]))
                score_white_bottom += 0.6 * float(np.sum(row_probs[:, idx_p]))

        return score_white_bottom >= 0.0

    def predict_board(
        self,
        board_bgr: np.ndarray,
        orientation: str = "auto",
    ) -> tuple[chess.Board, bool, np.ndarray]:
        from app.vision.board_detector import extract_squares

        grid = extract_squares(board_bgr)
        flat_squares = [grid[r][c] for r in range(8) for c in range(8)]
        probs = self.predict_probs(flat_squares).reshape(8, 8, len(CLASSES))

        if orientation == "white":
            white_on_bottom = True
        elif orientation == "black":
            white_on_bottom = False
        else:
            white_on_bottom = self._estimate_white_on_bottom(probs)

        labels = [[""] * 8 for _ in range(8)]
        confs = np.zeros((8, 8), dtype=np.float32)

        for r in range(8):
            for c in range(8):
                sq_probs = probs[r, c].copy()
                if r == 0 or r == 7:
                    sq_probs[CLASS_TO_IDX["P"]] = 0.0
                    sq_probs[CLASS_TO_IDX["p"]] = 0.0
                best_idx = int(np.argmax(sq_probs))
                labels[r][c] = CLASSES[best_idx]
                confs[r, c] = float(sq_probs[best_idx])

        for king_sym in ("K", "k"):
            king_idx = CLASS_TO_IDX[king_sym]
            positions = [
                (r, c, probs[r, c, king_idx])
                for r in range(8)
                for c in range(8)
                if labels[r][c] == king_sym
            ]
            if len(positions) > 1:
                positions.sort(key=lambda item: item[2], reverse=True)
                for r, c, _ in positions[1:]:
                    alt_probs = probs[r, c].copy()
                    alt_probs[king_idx] = 0.0
                    if r == 0 or r == 7:
                        alt_probs[CLASS_TO_IDX["P"]] = 0.0
                        alt_probs[CLASS_TO_IDX["p"]] = 0.0
                    alt_idx = int(np.argmax(alt_probs))
                    labels[r][c] = CLASSES[alt_idx]
                    confs[r, c] = float(alt_probs[alt_idx])

        board = chess.Board(None)
        for r in range(8):
            for c in range(8):
                sym = labels[r][c]
                if sym == ".":
                    continue
                if white_on_bottom:
                    file_idx = c
                    rank_idx = 7 - r
                else:
                    file_idx = 7 - c
                    rank_idx = r
                sq = chess.square(file_idx, rank_idx)
                board.set_piece_at(sq, chess.Piece.from_symbol(sym))

        castling_fen = ""
        if board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE):
            if board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
                castling_fen += "K"
            if board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
                castling_fen += "Q"
        if board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK):
            if board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
                castling_fen += "k"
            if board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
                castling_fen += "q"
        board.set_castling_fen(castling_fen or "-")
        board.turn = chess.WHITE

        return board, white_on_bottom, confs
