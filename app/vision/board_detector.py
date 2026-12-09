from __future__ import annotations

from dataclasses import dataclass

import cv2
import mss
import numpy as np


@dataclass
class BoardDetection:
    x: int
    y: int
    width: int
    height: int
    confidence: float
    light_color: tuple[int, int, int] = (240, 217, 181)
    dark_color: tuple[int, int, int] = (181, 136, 99)

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)


def capture_virtual_screen(
    exclude_rect: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, int, int]:
    with mss.mss() as sct:
        mon = sct.monitors[0]
        raw = sct.grab(mon)
        img = np.asarray(raw, dtype=np.uint8)
        bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        ox = int(mon["left"])
        oy = int(mon["top"])

    if exclude_rect is not None:
        ex, ey, ew, eh = exclude_rect
        rx0 = max(0, ex - ox)
        ry0 = max(0, ey - oy)
        rx1 = min(bgr.shape[1], ex - ox + ew)
        ry1 = min(bgr.shape[0], ey - oy + eh)
        if rx1 > rx0 and ry1 > ry0:
            bgr[ry0:ry1, rx0:rx1] = (128, 128, 128)

    return bgr, ox, oy


def capture_region(x: int, y: int, width: int, height: int) -> np.ndarray:
    with mss.mss() as sct:
        region = {"left": int(x), "top": int(y), "width": int(width), "height": int(height)}
        raw = sct.grab(region)
        img = np.asarray(raw, dtype=np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)


def extract_squares(board_bgr: np.ndarray) -> list[list[np.ndarray]]:
    h, w = board_bgr.shape[:2]
    rows: list[list[np.ndarray]] = []
    for r in range(8):
        y0 = int(round(r * h / 8.0))
        y1 = int(round((r + 1) * h / 8.0))
        row_squares: list[np.ndarray] = []
        for c in range(8):
            x0 = int(round(c * w / 8.0))
            x1 = int(round((c + 1) * w / 8.0))
            row_squares.append(board_bgr[y0:y1, x0:x1])
        rows.append(row_squares)
    return rows


def _color_gradient_maps(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = bgr.astype(np.float32)
    gx_b = np.abs(cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3))
    gy_b = np.abs(cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3))
    gx = np.max(gx_b, axis=2)
    gy = np.max(gy_b, axis=2)
    return gx, gy


def _comb_candidates_1d(
    energy: np.ndarray,
    min_sq: float,
    max_sq: float,
    top_k: int = 8,
) -> list[tuple[float, float, float]]:
    n = len(energy)
    if n < 8 * min_sq:
        return []

    smoothed = cv2.GaussianBlur(energy.reshape(1, -1), (3, 1), 0.8).ravel()
    candidates: list[tuple[float, float, float]] = []

    max_possible_sq = min(max_sq, n / 8.0)
    if max_possible_sq < min_sq:
        return []

    sq_step = 0.5 if max_possible_sq < 60 else 1.0
    sq_vals = np.arange(min_sq, max_possible_sq + 0.01, sq_step)
    if len(sq_vals) == 0 or abs(sq_vals[-1] - max_possible_sq) > 0.1:
        sq_vals = np.append(sq_vals, max_possible_sq)

    for sq in sq_vals:
        board_len = 8.0 * sq
        max_start = n - board_len
        if max_start < 0:
            continue
        starts = np.arange(0, int(np.floor(max_start)) + 1, 1, dtype=np.float32)
        if len(starts) == 0:
            starts = np.array([0.0], dtype=np.float32)

        score = np.zeros_like(starts)
        for k in range(9):
            idx = np.rint(starts + k * sq).astype(np.int32)
            idx = np.clip(idx, 0, n - 1)
            weight = 0.5 if (k == 0 or k == 8) else 1.0
            score += weight * smoothed[idx]

        order = np.argsort(score)[::-1]
        picked_for_sq: list[int] = []
        for idx_pos in order:
            st_val = float(starts[idx_pos])
            if all(abs(st_val - p) > max(6.0, sq * 0.4) for p in picked_for_sq):
                candidates.append((st_val, float(sq), float(score[idx_pos])))
                picked_for_sq.append(int(st_val))
                if len(picked_for_sq) >= 2:
                    break

    if not candidates:
        return []

    candidates.sort(key=lambda item: item[2], reverse=True)
    selected: list[tuple[float, float, float]] = []
    for st, sq, sc in candidates:
        if all(abs(st - s0) > 6 or abs(sq - q0) > 3 for s0, q0, _ in selected):
            selected.append((st, sq, sc))
            if len(selected) >= top_k:
                break
    return selected


def score_board_candidate(
    bgr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
) -> tuple[float, tuple[int, int, int], tuple[int, int, int]]:
    H, W = bgr.shape[:2]
    if x < 0 or y < 0 or x + w > W or y + h > H:
        return 0.0, (240, 217, 181), (181, 136, 99)
    if w < 140 or h < 140:
        return 0.0, (240, 217, 181), (181, 136, 99)
    aspect = w / float(h)
    if aspect < 0.88 or aspect > 1.12:
        return 0.0, (240, 217, 181), (181, 136, 99)

    crop = bgr[y : y + h, x : x + w]
    sq_w = w / 8.0
    sq_h = h / 8.0

    even_cols: list[np.ndarray] = []
    odd_cols: list[np.ndarray] = []

    m_lo_x = max(2, int(round(0.08 * sq_w)))
    m_hi_x = max(m_lo_x + 2, int(round(0.16 * sq_w)))
    m_lo_y = max(2, int(round(0.08 * sq_h)))
    m_hi_y = max(m_lo_y + 2, int(round(0.16 * sq_h)))

    for r in range(8):
        ry0 = int(round(r * sq_h))
        ry1 = int(round((r + 1) * sq_h))
        for c in range(8):
            cx0 = int(round(c * sq_w))
            cx1 = int(round((c + 1) * sq_w))

            patches = [
                crop[ry0 + m_lo_y : ry0 + m_hi_y, cx0 + m_lo_x : cx0 + m_hi_x],
                crop[ry0 + m_lo_y : ry0 + m_hi_y, cx1 - m_hi_x : cx1 - m_lo_x],
                crop[ry1 - m_hi_y : ry1 - m_lo_y, cx0 + m_lo_x : cx0 + m_hi_x],
                crop[ry1 - m_hi_y : ry1 - m_lo_y, cx1 - m_hi_x : cx1 - m_lo_x],
            ]
            valid = [p.reshape(-1, 3) for p in patches if p.size > 0]
            if not valid:
                return 0.0, (240, 217, 181), (181, 136, 99)
            samples = np.vstack(valid)
            med_color = np.median(samples, axis=0)
            if (r + c) % 2 == 0:
                even_cols.append(med_color)
            else:
                odd_cols.append(med_color)

    even_arr = np.asarray(even_cols, dtype=np.float32)
    odd_arr = np.asarray(odd_cols, dtype=np.float32)

    med_even = np.median(even_arr, axis=0)
    med_odd = np.median(odd_arr, axis=0)
    contrast = float(np.linalg.norm(med_even - med_odd))
    if contrast < 14.0:
        return 0.0, (240, 217, 181), (181, 136, 99)

    d_even = np.linalg.norm(even_arr - med_even, axis=1)
    d_odd = np.linalg.norm(odd_arr - med_odd, axis=1)

    d_even_sorted = np.sort(d_even)[:25]
    d_odd_sorted = np.sort(d_odd)[:25]
    spread = float(max(np.mean(d_even_sorted), np.mean(d_odd_sorted)))
    p75_spread = float(max(np.percentile(d_even, 75), np.percentile(d_odd, 75)))

    if p75_spread > contrast * 0.42:
        return 0.0, (240, 217, 181), (181, 136, 99)

    sq_grid = np.zeros((8, 8, 3), dtype=np.float32)
    e_i = 0
    o_i = 0
    for r in range(8):
        for c in range(8):
            if (r + c) % 2 == 0:
                sq_grid[r, c] = even_arr[e_i]
                e_i += 1
            else:
                sq_grid[r, c] = odd_arr[o_i]
                o_i += 1

    match_tol = max(14.0, contrast * 0.46)
    for r_check in (0, 7):
        hits = 0
        for c in range(8):
            target = med_even if (r_check + c) % 2 == 0 else med_odd
            if float(np.linalg.norm(sq_grid[r_check, c] - target)) <= match_tol:
                hits += 1
        if hits < 5:
            return 0.0, (240, 217, 181), (181, 136, 99)

    for c_check in (0, 7):
        hits = 0
        for r in range(8):
            target = med_even if (r + c_check) % 2 == 0 else med_odd
            if float(np.linalg.norm(sq_grid[r, c_check] - target)) <= match_tol:
                hits += 1
        if hits < 5:
            return 0.0, (240, 217, 181), (181, 136, 99)

    gx, gy = _color_gradient_maps(crop)
    v_prof = np.mean(gx, axis=0)
    h_prof = np.mean(gy, axis=1)

    line_score = 0.0
    off_score = 0.0
    for k in range(1, 8):
        vx = int(round(k * sq_w))
        hy = int(round(k * sq_h))
        v_band = v_prof[max(0, vx - 1) : min(w, vx + 2)]
        h_band = h_prof[max(0, hy - 1) : min(h, hy + 2)]
        line_score += float(np.max(v_band)) + float(np.max(h_band))

        off_vx = min(w - 1, max(0, vx + max(3, int(round(sq_w * 0.25)))))
        off_hy = min(h - 1, max(0, hy + max(3, int(round(sq_h * 0.25)))))
        off_score += float(v_prof[off_vx]) + float(h_prof[off_hy])

    line_ratio = line_score / max(1e-3, off_score)
    if line_ratio < 1.35:
        return 0.0, (240, 217, 181), (181, 136, 99)

    consistency_score = max(0.0, 1.0 - (spread / max(1.0, contrast * 0.45)))
    contrast_score = min(1.0, contrast / 80.0)
    edge_score = min(1.0, (line_ratio - 1.0) / 4.0)

    total = 0.50 * consistency_score + 0.30 * edge_score + 0.20 * contrast_score
    lum_even = float(np.dot(med_even, [0.114, 0.587, 0.299]))
    lum_odd = float(np.dot(med_odd, [0.114, 0.587, 0.299]))
    if lum_even >= lum_odd:
        light_col = tuple(int(round(v)) for v in med_even)
        dark_col = tuple(int(round(v)) for v in med_odd)
    else:
        light_col = tuple(int(round(v)) for v in med_odd)
        dark_col = tuple(int(round(v)) for v in med_even)

    return float(total), light_col, dark_col


def _refine_box_edges(bgr: np.ndarray, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    H, W = bgr.shape[:2]
    pad = 8
    rx0 = max(0, x - pad)
    ry0 = max(0, y - pad)
    rx1 = min(W, x + w + pad)
    ry1 = min(H, y + h + pad)
    roi = bgr[ry0:ry1, rx0:rx1]
    gx, gy = _color_gradient_maps(roi)

    inner_y0 = max(0, (y - ry0) + int(h * 0.05))
    inner_y1 = min(roi.shape[0], (y - ry0) + int(h * 0.95))
    inner_x0 = max(0, (x - rx0) + int(w * 0.05))
    inner_x1 = min(roi.shape[1], (x - rx0) + int(w * 0.95))

    v_prof = np.mean(gx[inner_y0:inner_y1, :], axis=0)
    h_prof = np.mean(gy[:, inner_x0:inner_x1], axis=1)

    best_x = x
    best_w = w
    best_vx_score = -1.0
    local_x0 = x - rx0
    for dx in range(-8, 9):
        for dw in range(-8, 12):
            cand_w = w + dw
            if cand_w < 140:
                continue
            cand_x = local_x0 + dx
            if cand_x < 0 or cand_x + cand_w > roi.shape[1]:
                continue
            sc = 0.0
            for k in range(1, 8):
                idx = min(roi.shape[1] - 1, int(round(cand_x + k * cand_w / 8.0)))
                sc += float(v_prof[idx])
            if sc > best_vx_score:
                best_vx_score = sc
                best_x = rx0 + cand_x
                best_w = cand_w

    best_y = y
    best_h = h
    best_hy_score = -1.0
    local_y0 = y - ry0
    for dy in range(-8, 9):
        for dh in range(-8, 12):
            cand_h = h + dh
            if cand_h < 140:
                continue
            cand_y = local_y0 + dy
            if cand_y < 0 or cand_y + cand_h > roi.shape[0]:
                continue
            sc = 0.0
            for k in range(1, 8):
                idx = min(roi.shape[0] - 1, int(round(cand_y + k * cand_h / 8.0)))
                sc += float(h_prof[idx])
            if sc > best_hy_score:
                best_hy_score = sc
                best_y = ry0 + cand_y
                best_h = cand_h

    return best_x, best_y, best_w, best_h


def _search_roi_for_board(
    full_bgr: np.ndarray,
    roi_x: int,
    roi_y: int,
    roi_w: int,
    roi_h: int,
) -> BoardDetection | None:
    H, W = full_bgr.shape[:2]
    roi_x = max(0, roi_x)
    roi_y = max(0, roi_y)
    roi_w = min(W - roi_x, roi_w)
    roi_h = min(H - roi_y, roi_h)
    if roi_w < 140 or roi_h < 140:
        return None

    roi = full_bgr[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w]
    scale = 1.0
    if max(roi_w, roi_h) > 640:
        scale = 640.0 / max(roi_w, roi_h)
        work = cv2.resize(roi, (int(roi_w * scale), int(roi_h * scale)), interpolation=cv2.INTER_AREA)
    else:
        work = roi

    gx, gy = _color_gradient_maps(work)
    col_e = np.mean(gx, axis=0)
    row_e = np.mean(gy, axis=1)

    min_sq = max(16.0 * scale, 12.0)
    max_sq = min(work.shape[0], work.shape[1]) / 7.8

    x_cands = _comb_candidates_1d(col_e, min_sq, max_sq, top_k=10)
    y_cands = _comb_candidates_1d(row_e, min_sq, max_sq, top_k=10)

    paired_hypotheses: list[tuple[float, float, float, float]] = []
    for xs, x_sq, _ in x_cands:
        for ys, y_sq, _ in y_cands:
            if abs(x_sq - y_sq) <= max(4.0, 0.12 * max(x_sq, y_sq)):
                paired_hypotheses.append((xs, ys, x_sq, y_sq))

    w_work = work.shape[1]
    h_work = work.shape[0]
    for ys, y_sq, _ in y_cands[:8]:
        ry0 = max(0, int(round(ys)))
        ry1 = min(h_work, int(round(ys + 8.0 * y_sq)))
        if ry1 - ry0 < 40 or 7.3 * y_sq > w_work:
            continue
        sub_col = np.mean(gx[ry0:ry1, :], axis=0)
        hi_x_sq = min(w_work / 8.0, y_sq * 1.08)
        lo_x_sq = max(min_sq, y_sq * 0.90)
        if lo_x_sq > hi_x_sq:
            lo_x_sq = hi_x_sq * 0.95
        x_match = _comb_candidates_1d(sub_col, lo_x_sq, hi_x_sq, top_k=2)
        for xs, x_sq, _ in x_match:
            paired_hypotheses.append((xs, ys, x_sq, y_sq))
        if 7.4 * y_sq <= w_work <= 8.4 * y_sq:
            paired_hypotheses.append((0.0, ys, w_work / 8.0, y_sq))

    for xs, x_sq, _ in x_cands[:8]:
        rx0 = max(0, int(round(xs)))
        rx1 = min(w_work, int(round(xs + 8.0 * x_sq)))
        if rx1 - rx0 < 40 or 7.3 * x_sq > h_work:
            continue
        sub_row = np.mean(gy[:, rx0:rx1], axis=1)
        hi_y_sq = min(h_work / 8.0, x_sq * 1.08)
        lo_y_sq = max(min_sq, x_sq * 0.90)
        if lo_y_sq > hi_y_sq:
            lo_y_sq = hi_y_sq * 0.95
        y_match = _comb_candidates_1d(sub_row, lo_y_sq, hi_y_sq, top_k=2)
        for ys, y_sq, _ in y_match:
            paired_hypotheses.append((xs, ys, x_sq, y_sq))

    best_det: BoardDetection | None = None
    best_score = 0.0
    tested_boxes: set[tuple[int, int, int, int]] = set()

    for xs, ys, x_sq, y_sq in paired_hypotheses:
        if abs(x_sq - y_sq) > max(4.0, 0.12 * max(x_sq, y_sq)):
            continue
        fx = roi_x + int(round(xs / scale))
        fy = roi_y + int(round(ys / scale))
        fw = int(round(8.0 * x_sq / scale))
        fh = int(round(8.0 * y_sq / scale))

        fx = max(0, min(W - 140, fx))
        fy = max(0, min(H - 140, fy))
        fw = min(W - fx, fw)
        fh = min(H - fy, fh)
        if fw < 140 or fh < 140:
            continue

        key = (fx // 3, fy // 3, fw // 3, fh // 3)
        if key in tested_boxes:
            continue
        tested_boxes.add(key)

        rx, ry, rw, rh = _refine_box_edges(full_bgr, fx, fy, fw, fh)
        sc, light_c, dark_c = score_board_candidate(full_bgr, rx, ry, rw, rh)
        size_bonus = min(0.08, (rw / 1200.0) * 0.08)
        adj = sc + size_bonus if sc > 0.35 else sc
        if sc > 0.35 and adj > best_score:
            best_score = adj
            best_det = BoardDetection(
                x=rx,
                y=ry,
                width=rw,
                height=rh,
                confidence=min(1.0, sc),
                light_color=light_c,
                dark_color=dark_c,
            )

    return best_det


def detect_board(
    screen_bgr: np.ndarray,
    exclude_rect: tuple[int, int, int, int] | None = None,
    screen_origin: tuple[int, int] = (0, 0),
) -> BoardDetection | None:
    img = screen_bgr.copy()
    ox, oy = screen_origin
    if exclude_rect is not None:
        ex, ey, ew, eh = exclude_rect
        rx0 = max(0, ex - ox)
        ry0 = max(0, ey - oy)
        rx1 = min(img.shape[1], ex - ox + ew)
        ry1 = min(img.shape[0], ey - oy + eh)
        if rx1 > rx0 and ry1 > ry0:
            img[ry0:ry1, rx0:rx1] = (128, 128, 128)

    H, W = img.shape[:2]
    if H < 140 or W < 140:
        return None

    scale = min(1.0, 960.0 / max(W, H))
    if scale < 1.0:
        small = cv2.resize(img, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = img

    gx, gy = _color_gradient_maps(small)

    gx_norm = np.clip(gx, 0, 255).astype(np.uint8)
    gy_norm = np.clip(gy, 0, 255).astype(np.uint8)
    _, vx_bin = cv2.threshold(gx_norm, 12, 255, cv2.THRESH_BINARY)
    _, hy_bin = cv2.threshold(gy_norm, 12, 255, cv2.THRESH_BINARY)

    k_len = max(12, int(round(22 * scale)))
    v_lines = cv2.morphologyEx(vx_bin, cv2.MORPH_OPEN, np.ones((k_len, 1), np.uint8))
    h_lines = cv2.morphologyEx(hy_bin, cv2.MORPH_OPEN, np.ones((1, k_len), np.uint8))

    bridge = max(24, int(round(90 * scale)))
    v_blob = cv2.dilate(v_lines, np.ones((5, bridge), np.uint8))
    h_blob = cv2.dilate(h_lines, np.ones((bridge, 5), np.uint8))
    grid_mask = cv2.bitwise_and(v_blob, h_blob)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(grid_mask)
    rois: list[tuple[int, int, int, int]] = []
    min_blob = int(round(130 * scale))

    for idx in range(1, num_labels):
        bx, by, bw, bh, area = stats[idx]
        if bw < min_blob or bh < min_blob:
            continue
        pad = int(round(40 / scale))
        fx = max(0, int(round(bx / scale)) - pad)
        fy = max(0, int(round(by / scale)) - pad)
        fw = min(W - fx, int(round(bw / scale)) + 2 * pad)
        fh = min(H - fy, int(round(bh / scale)) + 2 * pad)
        rois.append((fx, fy, fw, fh))

    if not rois or max(W, H) <= 1280:
        rois.append((0, 0, W, H))

    best: BoardDetection | None = None
    for rx, ry, rw, rh in rois:
        det = _search_roi_for_board(img, rx, ry, rw, rh)
        if det is not None and (best is None or det.confidence > best.confidence):
            best = det

    return best


def refine_board_in_region(region_bgr: np.ndarray) -> BoardDetection | None:
    h, w = region_bgr.shape[:2]
    if h < 80 or w < 80:
        return None

    det = _search_roi_for_board(region_bgr, 0, 0, w, h)
    if det is not None:
        return det

    side = min(w, h)
    fx = (w - side) // 2
    fy = (h - side) // 2
    rx, ry, rw, rh = _refine_box_edges(region_bgr, fx, fy, side, side)
    sc, light_c, dark_c = score_board_candidate(region_bgr, rx, ry, rw, rh)
    if sc > 0.2:
        return BoardDetection(rx, ry, rw, rh, sc, light_c, dark_c)
    return BoardDetection(fx, fy, side, side, 0.25)
