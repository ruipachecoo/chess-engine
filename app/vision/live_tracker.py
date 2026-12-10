from __future__ import annotations

import threading
import time

import chess
import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from app.vision.board_detector import capture_region, extract_squares
from app.vision.piece_classifier import CLASSES, PieceClassifier


def _board_square_to_rc(sq: int, white_on_bottom: bool) -> tuple[int, int]:
    file_idx = chess.square_file(sq)
    rank_idx = chess.square_rank(sq)
    if white_on_bottom:
        return 7 - rank_idx, file_idx
    return rank_idx, 7 - file_idx


def _expected_changed_squares(board: chess.Board, move: chess.Move) -> set[int]:
    changed = {move.from_square, move.to_square}
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if chess.square_file(move.to_square) == 6:
            changed.add(chess.square(7, rank))
            changed.add(chess.square(5, rank))
        elif chess.square_file(move.to_square) == 2:
            changed.add(chess.square(0, rank))
            changed.add(chess.square(3, rank))
    elif board.is_en_passant(move):
        ep_rank = chess.square_rank(move.from_square)
        ep_file = chess.square_file(move.to_square)
        changed.add(chess.square(ep_file, ep_rank))
    return changed


def _prepare_square_patches(board_bgr: np.ndarray) -> list[np.ndarray]:
    grid = extract_squares(board_bgr)
    patches: list[np.ndarray] = []
    for r in range(8):
        for c in range(8):
            sq = grid[r][c]
            h, w = sq.shape[:2]
            m_y = max(1, int(h * 0.12))
            m_x = max(1, int(w * 0.12))
            inner = sq[m_y : h - m_y, m_x : w - m_x]
            if inner.size == 0:
                inner = sq
            small = cv2.resize(inner, (28, 28), interpolation=cv2.INTER_AREA)
            patches.append(small.astype(np.float32))
    return patches


def match_move_from_diff(
    board: chess.Board,
    prev_patches: list[np.ndarray],
    curr_patches: list[np.ndarray],
    curr_grid: list[list[np.ndarray]],
    white_on_bottom: bool,
    classifier: PieceClassifier,
) -> tuple[chess.Move | None, bool]:
    diffs = np.zeros(64, dtype=np.float32)
    for sq in range(64):
        r, c = _board_square_to_rc(sq, white_on_bottom)
        idx = r * 8 + c
        diffs[sq] = float(np.mean(np.abs(curr_patches[idx] - prev_patches[idx])))

    max_diff = float(np.max(diffs))
    if max_diff < 10.0:
        return None, False

    thresh = max(10.0, min(22.0, max_diff * 0.36))
    changed_count = int(np.sum(diffs > thresh))
    if changed_count < 2 or changed_count > 10:
        return None, False

    def score_candidate_board(cand_board: chess.Board) -> tuple[chess.Move | None, float]:
        legal = list(cand_board.legal_moves)
        if not legal:
            return None, -1e9

        best_move: chess.Move | None = None
        best_score = -1e9
        promo_groups: dict[tuple[int, int], list[chess.Move]] = {}

        for m in legal:
            pair = (m.from_square, m.to_square)
            if m.promotion is not None:
                promo_groups.setdefault(pair, []).append(m)
                continue

            exp = _expected_changed_squares(cand_board, m)
            exp_vals = [float(diffs[s]) for s in exp]
            if min(exp_vals) < thresh * 0.65:
                continue

            exp_sum = sum(exp_vals)
            other_sum = float(np.sum(diffs)) - exp_sum
            score = (exp_sum / len(exp)) - 0.65 * (other_sum / max(1, changed_count - len(exp) + 1))

            fr, fc = _board_square_to_rc(m.from_square, white_on_bottom)
            tr, tc = _board_square_to_rc(m.to_square, white_on_bottom)
            from_lbl, from_conf = classifier.predict_single(curr_grid[fr][fc])
            to_lbl, to_conf = classifier.predict_single(curr_grid[tr][tc])

            if from_lbl == ".":
                score += 12.0 * from_conf
            else:
                score -= 10.0 * from_conf

            moved_piece = cand_board.piece_at(m.from_square)
            if moved_piece is not None:
                if to_lbl == moved_piece.symbol():
                    score += 14.0 * to_conf
                elif to_lbl == ".":
                    score -= 15.0 * to_conf

            if score > best_score:
                best_score = score
                best_move = m

        for pair, moves in promo_groups.items():
            from_sq, to_sq = pair
            exp = {from_sq, to_sq}
            exp_vals = [float(diffs[s]) for s in exp]
            if min(exp_vals) < thresh * 0.65:
                continue
            exp_sum = sum(exp_vals)
            other_sum = float(np.sum(diffs)) - exp_sum
            base_score = (exp_sum / 2.0) - 0.65 * (other_sum / max(1, changed_count - 1))

            fr, fc = _board_square_to_rc(from_sq, white_on_bottom)
            tr, tc = _board_square_to_rc(to_sq, white_on_bottom)
            from_lbl, from_conf = classifier.predict_single(curr_grid[fr][fc])
            probs = classifier.predict_probs([curr_grid[tr][tc]])[0]
            if from_lbl == ".":
                base_score += 12.0 * from_conf

            for m in moves:
                assert m.promotion is not None
                promo_sym = chess.Piece(m.promotion, cand_board.turn).symbol()
                p_prob = float(probs[CLASSES.index(promo_sym)])
                sc = base_score + 14.0 * p_prob
                if sc > best_score:
                    best_score = sc
                    best_move = m

        return best_move, best_score

    move_same, score_same = score_candidate_board(board)

    flipped = board.copy(stack=False)
    flipped.turn = not board.turn
    move_flip, score_flip = score_candidate_board(flipped)

    if move_same is None and move_flip is None:
        return None, False
    if move_flip is not None and (move_same is None or score_flip > score_same + 6.0):
        return move_flip, True
    return move_same, False


class LiveBoardTracker(QThread):
    move_detected = Signal(object, bool)
    position_jumped = Signal(str, bool)
    status_changed = Signal(str)

    def __init__(self, classifier: PieceClassifier, parent=None) -> None:
        super().__init__(parent)
        self.classifier = classifier
        self._lock = threading.Lock()
        self._running = False
        self._paused = False
        self._rect: tuple[int, int, int, int] | None = None
        self._board: chess.Board = chess.Board()
        self._white_on_bottom = True
        self._poll_ms = 220
        self._auto_jump = True
        self._prev_patches: list[np.ndarray] | None = None
        self._pending_patches: list[np.ndarray] | None = None
        self._pending_bgr: np.ndarray | None = None
        self._stable_hits = 0

    def configure(
        self,
        rect: tuple[int, int, int, int],
        board: chess.Board,
        white_on_bottom: bool,
        poll_ms: int = 220,
        auto_jump: bool = True,
        baseline_bgr: np.ndarray | None = None,
    ) -> None:
        with self._lock:
            self._rect = rect
            self._board = board.copy(stack=False)
            self._white_on_bottom = white_on_bottom
            self._poll_ms = max(120, poll_ms)
            self._auto_jump = auto_jump
            self._prev_patches = _prepare_square_patches(baseline_bgr) if baseline_bgr is not None else None
            self._pending_patches = None
            self._pending_bgr = None
            self._stable_hits = 0

    def update_board_state(self, board: chess.Board, white_on_bottom: bool) -> None:
        with self._lock:
            self._board = board.copy(stack=False)
            self._white_on_bottom = white_on_bottom

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused
            if not paused:
                self._prev_patches = None
                self._pending_patches = None
                self._stable_hits = 0

    def stop_tracking(self) -> None:
        with self._lock:
            self._running = False

    def run(self) -> None:
        with self._lock:
            self._running = True

        while True:
            with self._lock:
                if not self._running:
                    break
                paused = self._paused
                rect = self._rect
                poll_ms = self._poll_ms

            if paused or rect is None:
                time.sleep(0.1)
                continue

            try:
                frame_bgr = capture_region(*rect)
                curr_patches = _prepare_square_patches(frame_bgr)
            except Exception:
                time.sleep(poll_ms / 1000.0)
                continue

            with self._lock:
                if not self._running or self._paused:
                    continue
                if self._prev_patches is None:
                    self._prev_patches = curr_patches
                    continue

                base_diff = float(np.mean([np.mean(np.abs(a - b)) for a, b in zip(curr_patches, self._prev_patches)]))
                if base_diff < 1.8:
                    self._pending_patches = None
                    self._pending_bgr = None
                    self._stable_hits = 0
                else:
                    if self._pending_patches is not None:
                        inter = float(
                            np.mean([np.mean(np.abs(a - b)) for a, b in zip(curr_patches, self._pending_patches)])
                        )
                        if inter < 2.2:
                            self._stable_hits += 1
                        else:
                            self._stable_hits = 0
                    self._pending_patches = curr_patches
                    self._pending_bgr = frame_bgr

                    if self._stable_hits >= 1:
                        board_copy = self._board.copy(stack=False)
                        w_bottom = self._white_on_bottom
                        prev_p = self._prev_patches
                        auto_jump = self._auto_jump
                        settled_bgr = self._pending_bgr

                        grid = extract_squares(settled_bgr)
                        move, turn_flipped = match_move_from_diff(
                            board_copy,
                            prev_p,
                            curr_patches,
                            grid,
                            w_bottom,
                            self.classifier,
                        )
                        if move is not None:
                            if turn_flipped:
                                board_copy.turn = not board_copy.turn
                            board_copy.push(move)
                            self._board = board_copy
                            self._prev_patches = curr_patches
                            self._pending_patches = None
                            self._pending_bgr = None
                            self._stable_hits = 0
                            self.move_detected.emit(move, turn_flipped)
                        elif auto_jump:
                            sq_diffs = [
                                float(np.mean(np.abs(curr_patches[i] - prev_p[i]))) for i in range(64)
                            ]
                            changed_sq = sum(1 for d in sq_diffs if d > 14.0)
                            if changed_sq >= 7:
                                try:
                                    new_board, new_w_bottom, _ = self.classifier.predict_board(
                                        settled_bgr,
                                        orientation="auto",
                                    )
                                    self._board = new_board
                                    self._white_on_bottom = new_w_bottom
                                    self._prev_patches = curr_patches
                                    self._pending_patches = None
                                    self._pending_bgr = None
                                    self._stable_hits = 0
                                    self._paused = True
                                    self.position_jumped.emit(new_board.fen(), new_w_bottom)
                                except Exception:
                                    pass

            time.sleep(poll_ms / 1000.0)
