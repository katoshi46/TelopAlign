"""Pure-CPU CV screen-text frame aligner (CVAligner) and rough-ASS ROI locator."""

from __future__ import annotations

import bisect
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .models import (
    FADE_STEP_MS,
    AlignEngineName,
    AlignFlag,
    AlignResult,
    BaseAligner,
    PointNorm,
    RoiNorm,
    quantize_fade_ms,
)

_EPS = 1e-6


def _round_to_cs_ms(ms: float) -> int:
    """Round milliseconds half-up to the nearest 10ms (ASS centisecond)."""
    if ms <= 0.0:
        return 0
    return int(math.floor(ms / 10.0 + 0.5)) * 10


def _frame_midpoint_ms(
    idx: int,
    pts: list[int],
    frame_dt: float,
    *,
    global_start_frame: int = 0,
    is_end: bool = False,
) -> int:
    """Aegisub left-closed right-open frame-midpoint rule rounded to 10ms centiseconds."""
    n = len(pts)
    if n == 0:
        return 0
    dt = frame_dt if frame_dt > 0.0 else 41.67

    if not is_end:
        if idx <= 0:
            if global_start_frame <= 0 and pts[0] <= 0:
                return 0
            return _round_to_cs_ms(max(0.0, float(pts[0]) - dt / 2.0))
        clamped = min(idx, n - 1)
        return _round_to_cs_ms((float(pts[clamped - 1]) + float(pts[clamped])) / 2.0)

    # is_end == True (exclusive right boundary after inclusive last visible frame)
    if idx < 0:
        return 0
    if idx + 1 < n:
        return _round_to_cs_ms((float(pts[idx]) + float(pts[idx + 1])) / 2.0)
    return _round_to_cs_ms(float(pts[-1]) + dt / 2.0)


def _to_gray_f32(frame: np.ndarray) -> np.ndarray:
    """Convert BGR/RGB/grayscale image to float32 2D luminance."""
    arr = np.asarray(frame)
    if arr.ndim == 3:
        if arr.shape[2] == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 4:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            gray = arr[:, :, 0]
    else:
        gray = arr
    return gray.astype(np.float32, copy=False)


def _prepare_gray_frames(
    roi_frames: list[Any],
    max_pixels: int = 65_536,
) -> list[np.ndarray]:
    """Convert ROI frames to float32 grayscale, downscaling oversized ROIs for speed."""
    gray_frames = [_to_gray_f32(f) for f in roi_frames]
    if not gray_frames:
        return gray_frames
    h, w = gray_frames[0].shape[:2]
    if h * w > max_pixels:
        scale = math.sqrt(float(max_pixels) / float(h * w))
        new_w = max(16, int(round(w * scale)))
        new_h = max(16, int(round(h * scale)))
        gray_frames = [
            cv2.resize(g, (new_w, new_h), interpolation=cv2.INTER_AREA)
            for g in gray_frames
        ]
    return gray_frames


def _sobel_gradients(gray_frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Sobel (gx, gy, mag) stacks of shape ``(N, H, W)`` float32."""
    n = len(gray_frames)
    h, w = gray_frames[0].shape
    gx = np.empty((n, h, w), dtype=np.float32)
    gy = np.empty((n, h, w), dtype=np.float32)
    for i, g in enumerate(gray_frames):
        gx[i] = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy[i] = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    return gx, gy, mag


def _sample_indices(indices: list[int], max_count: int) -> list[int]:
    if len(indices) <= max_count:
        return list(indices)
    lin = np.linspace(0, len(indices) - 1, max_count)
    chosen = sorted({indices[int(round(v))] for v in lin})
    return chosen


def _nearest_index(pts_ms_list: list[int], target_ms: float) -> int:
    pos = bisect.bisect_left(pts_ms_list, target_ms)
    if pos <= 0:
        return 0
    if pos >= len(pts_ms_list):
        return len(pts_ms_list) - 1
    if abs(target_ms - pts_ms_list[pos - 1]) <= abs(pts_ms_list[pos] - target_ms):
        return pos - 1
    return pos


def _estimate_static_bg(
    gx: np.ndarray,
    gy: np.ndarray,
    mag: np.ndarray,
    bg_indices: list[int],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Estimate persistent static background gradient and scalar static consistency in [0, 1]."""
    h, w = gx.shape[1], gx.shape[2]
    if not bg_indices:
        return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32), 0.0

    sample = _sample_indices(bg_indices, 15)
    bg_gx = np.median(gx[sample], axis=0).astype(np.float32)
    bg_gy = np.median(gy[sample], axis=0).astype(np.float32)

    if len(sample) >= 3:
        bg_mag = np.hypot(bg_gx, bg_gy)
        mean_mag = np.mean(mag[sample], axis=0)
        # Pixel-wise temporal consistency: ~1 on static edges, ~0 on moving edges
        cons = bg_mag / (mean_mag + 1e-3)
        w_static = np.clip((cons - 0.35) / 0.35, 0.0, 1.0)
        bg_gx = bg_gx * w_static
        bg_gy = bg_gy * w_static
        active = mean_mag > 12.0
        if np.any(active):
            static_score = float(np.median(cons[active]))
        else:
            # Smooth/uniform background is trivially static
            static_score = 1.0
    else:
        static_score = 0.5

    return bg_gx, bg_gy, static_score


def _project_curve_with_bg(
    gx: np.ndarray,
    gy: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    bg_gx: np.ndarray,
    bg_gy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project ``(gx - bg_gx, gy - bg_gy)`` onto pure foreground gradient ``(dx, dy)``."""
    d_mag = np.hypot(dx, dy)
    denom = float(np.sum(dx * dx + dy * dy))

    n = gx.shape[0]
    if denom < 1e-3:
        return np.ones(n, dtype=np.float32), np.ones(n, dtype=np.float32)

    # Stroke mask for directional cosine correlation (rejects random moving-bg spikes)
    peak_d = float(np.max(d_mag))
    mask = d_mag >= max(8.0, 0.20 * peak_d)
    if not np.any(mask):
        mask = np.ones_like(d_mag, dtype=bool)

    dx_m = dx[mask]
    dy_m = dy[mask]
    d_mask_norm = float(np.sqrt(np.sum(dx_m * dx_m + dy_m * dy_m))) + _EPS

    alpha = np.empty(n, dtype=np.float32)
    corr = np.empty(n, dtype=np.float32)
    for t in range(n):
        rx = gx[t] - bg_gx
        ry = gy[t] - bg_gy
        dot_all = float(np.sum(rx * dx + ry * dy))
        alpha[t] = dot_all / denom

        rx_m = rx[mask]
        ry_m = ry[mask]
        dot_m = float(np.sum(rx_m * dx_m + ry_m * dy_m))
        r_mask_norm = float(np.sqrt(np.sum(rx_m * rx_m + ry_m * ry_m))) + _EPS
        corr[t] = dot_m / (r_mask_norm * d_mask_norm)

    return alpha, corr


def _project_curve(
    gx: np.ndarray,
    gy: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    bg_gx: np.ndarray,
    bg_gy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(alpha_grad, edge_corr)`` for every frame against ``(tx - bg_gx, ty - bg_gy)``."""
    return _project_curve_with_bg(gx, gy, tx - bg_gx, ty - bg_gy, bg_gx, bg_gy)


def _median_gray(gray_frames: list[np.ndarray], indices: list[int]) -> np.ndarray:
    sample = _sample_indices(indices, 15)
    return np.median(np.stack([gray_frames[i] for i in sample], axis=0), axis=0).astype(np.float32)


def _scene_distance(
    g1: np.ndarray,
    g2: np.ndarray,
    gx1: np.ndarray,
    gy1: np.ndarray,
    gx2: np.ndarray,
    gy2: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return ``(p25_luma_diff, med_luma_diff, grad_ncc)`` between two scene estimates."""
    if mask is not None and int(np.sum(mask)) >= 16:
        diff = np.abs(g1[mask] - g2[mask])
        x1, y1 = gx1[mask], gy1[mask]
        x2, y2 = gx2[mask], gy2[mask]
    else:
        diff = np.abs(g1 - g2).ravel()
        x1, y1 = gx1.ravel(), gy1.ravel()
        x2, y2 = gx2.ravel(), gy2.ravel()

    p25 = float(np.percentile(diff, 25))
    med = float(np.median(diff))
    n1 = float(np.sqrt(np.sum(x1 * x1 + y1 * y1)))
    n2 = float(np.sqrt(np.sum(x2 * x2 + y2 * y2)))
    if n1 > 20.0 and n2 > 20.0:
        ncc = float(np.sum(x1 * x2 + y1 * y2)) / (n1 * n2 + _EPS)
    else:
        ncc = 1.0
    return p25, med, ncc


def _fit_ramp_line(
    pts_ms_list: list[int],
    alpha: np.ndarray,
    ramp_indices: list[int],
) -> tuple[float, float, float]:
    """Fit ``alpha(t_ms) = m * t_ms + b`` via least squares; return ``(m, b, r)``."""
    t_vals = np.asarray([pts_ms_list[i] for i in ramp_indices], dtype=np.float64)
    a_vals = np.asarray([float(alpha[i]) for i in ramp_indices], dtype=np.float64)
    t_mean = float(np.mean(t_vals))
    a_mean = float(np.mean(a_vals))
    dt = t_vals - t_mean
    da = a_vals - a_mean
    denom = float(np.sum(dt * dt))
    if denom <= _EPS:
        return 0.0, a_mean, 0.0
    m = float(np.sum(dt * da)) / denom
    b = a_mean - m * t_mean
    a_var = float(np.sum(da * da))
    if a_var <= _EPS:
        r = 0.0
    else:
        r = float(np.sum(dt * da)) / float(np.sqrt(denom * a_var))
    return m, b, r


class CVAligner:
    """Pure-CPU gradient-projection aligner implementing ``BaseAligner``."""

    engine_name: AlignEngineName = "cv"

    def align(
        self,
        roi_frames: list[Any],
        anchor_idx: int,
        pts_ms_list: list[int],
        global_start_frame: int = 0,
    ) -> AlignResult:
        """Compute P0 start/end frames and P1 fade/anomaly flags."""
        n = len(roi_frames)
        if n == 0:
            raise ValueError("roi_frames must not be empty.")
        if len(pts_ms_list) != n:
            raise ValueError(
                f"pts_ms_list length ({len(pts_ms_list)}) must match roi_frames ({n})."
            )

        anchor = max(0, min(int(anchor_idx), n - 1))
        pts = [int(v) for v in pts_ms_list]

        if n == 1:
            t_s = _frame_midpoint_ms(
                0, pts, 41.67, global_start_frame=global_start_frame, is_end=False
            )
            t_e = _frame_midpoint_ms(
                0, pts, 41.67, global_start_frame=global_start_frame, is_end=True
            )
            return AlignResult(
                start_frame=global_start_frame,
                end_frame=global_start_frame,
                start_ms=t_s,
                hold_start_ms=t_s,
                hold_end_ms=t_e,
                end_ms=t_e,
                fade_in_ms=0,
                fade_out_ms=0,
                flags=[],
                alpha_curve=[1.0],
                curve_start_frame=global_start_frame,
                engine_used="cv",
            )

        gray_frames = _prepare_gray_frames(roi_frames)
        gx, gy, mag = _sobel_gradients(gray_frames)

        # Estimate typical frame interval (ms)
        diffs = [pts[i + 1] - pts[i] for i in range(n - 1) if pts[i + 1] > pts[i]]
        frame_dt = float(np.median(diffs)) if diffs else 41.67

        # Guard flat/blank anchor frame
        a_gx = gx[anchor]
        a_gy = gy[anchor]
        a_norm2 = float(np.sum(a_gx * a_gx + a_gy * a_gy))
        if a_norm2 < 10.0:
            t_s = _frame_midpoint_ms(
                anchor, pts, frame_dt, global_start_frame=global_start_frame, is_end=False
            )
            t_e = _frame_midpoint_ms(
                anchor, pts, frame_dt, global_start_frame=global_start_frame, is_end=True
            )
            return AlignResult(
                start_frame=global_start_frame + anchor,
                end_frame=global_start_frame + anchor,
                start_ms=t_s,
                hold_start_ms=t_s,
                hold_end_ms=t_e,
                end_ms=t_e,
                fade_in_ms=0,
                fade_out_ms=0,
                flags=[],
                alpha_curve=[1.0 if i == anchor else 0.0 for i in range(n)],
                curve_start_frame=global_start_frame,
                engine_used="cv",
            )

        # ---- Step 1: 2-pass temporal-median text template extraction ----
        tx, ty, plateau_indices = self._build_template(gx, gy, anchor, a_norm2)
        t_norm2 = float(np.sum(tx * tx + ty * ty))
        if t_norm2 < 10.0:
            tx, ty = a_gx.copy(), a_gy.copy()
            t_norm2 = a_norm2
            plateau_indices = [anchor]

        # Raw projection onto template to locate outside background segments
        p_raw = np.empty(n, dtype=np.float32)
        for t in range(n):
            p_raw[t] = float(np.sum(gx[t] * tx + gy[t] * ty)) / (t_norm2 + _EPS)

        plateau_val = float(np.median(p_raw[plateau_indices]))
        if plateau_val < 0.2:
            plateau_val = 1.0

        # ---- Step 2: Local left/right background estimation (loose-ROI & scene-cut aware) ----
        bg_left_idx = self._find_outside_indices(
            gx, gy, tx, ty, t_norm2, p_raw, plateau_indices, anchor, plateau_val, side="left"
        )
        bg_right_idx = self._find_outside_indices(
            gx, gy, tx, ty, t_norm2, p_raw, plateau_indices, anchor, plateau_val, side="right"
        )

        # Cross-side check: if one side cleanly dropped to outside background (<0.35) while
        # the other side still matches the visible text (>0.70), drop the bogus high-p_raw side.
        med_p_l = float(np.median(p_raw[bg_left_idx])) if bg_left_idx else None
        med_p_r = float(np.median(p_raw[bg_right_idx])) if bg_right_idx else None
        if med_p_l is not None and med_p_r is not None:
            if med_p_l < 0.35 * plateau_val and med_p_r > 0.70 * plateau_val:
                bg_right_idx = []
            elif med_p_r < 0.35 * plateau_val and med_p_l > 0.70 * plateau_val:
                bg_left_idx = []

        bg_l_gx, bg_l_gy, static_l = _estimate_static_bg(gx, gy, mag, bg_left_idx)
        bg_r_gx, bg_r_gy, static_r = _estimate_static_bg(gx, gy, mag, bg_right_idx)

        # Detect if a background scene cut happened between left & right outside segments
        scene_cut_detected = False
        bg_l_gray = _median_gray(gray_frames, bg_left_idx) if bg_left_idx else None
        bg_r_gray = _median_gray(gray_frames, bg_right_idx) if bg_right_idx else None
        plateau_gray = _median_gray(gray_frames, plateau_indices)

        if bg_l_gray is not None and bg_r_gray is not None:
            p25_lr, med_lr, ncc_lr = _scene_distance(
                bg_l_gray, bg_r_gray, bg_l_gx, bg_l_gy, bg_r_gx, bg_r_gy
            )
            bg_l_e = float(np.sum(bg_l_gx * bg_l_gx + bg_l_gy * bg_l_gy))
            bg_r_e = float(np.sum(bg_r_gx * bg_r_gx + bg_r_gy * bg_r_gy))
            # A real scene cut shifts the whole background (p25 >= 10), whereas a same-scene
            # text swap leaves background pixels intact (p25 ~ 0, med ~ 0).
            if (p25_lr >= 10.0 and med_lr >= 18.0) or (
                p25_lr >= 6.0 and ncc_lr < 0.30 and max(bg_l_e, bg_r_e) > 0.05 * t_norm2
            ):
                scene_cut_detected = True

        if scene_cut_detected and bg_l_gray is not None and bg_r_gray is not None:
            # Identify which side shares anchor's scene to extract pure background-free text strokes
            _, med_lp, _ = _scene_distance(plateau_gray, bg_l_gray, tx, ty, bg_l_gx, bg_l_gy)
            _, med_rp, _ = _scene_distance(plateau_gray, bg_r_gray, tx, ty, bg_r_gx, bg_r_gy)

            if min(med_lp, med_rp) <= 28.0:
                if med_lp <= med_rp:
                    chosen_bg_p = float(np.median(p_raw[bg_left_idx])) if bg_left_idx else 1.0
                    t_pure_x = tx - bg_l_gx
                    t_pure_y = ty - bg_l_gy
                    pure_norm2 = float(np.sum(t_pure_x * t_pure_x + t_pure_y * t_pure_y))
                    if chosen_bg_p >= 0.88 * plateau_val or pure_norm2 < 0.10 * t_norm2:
                        scene_cut_detected = False
                    elif pure_norm2 > 10.0:
                        # Re-locate true right outside frames using pure text (in case Shot A
                        # static edges made initial bg_right_idx land inside Shot B + Text!)
                        p_pure = np.empty(n, dtype=np.float32)
                        for t in range(n):
                            p_pure[t] = float(
                                np.sum(gx[t] * t_pure_x + gy[t] * t_pure_y)
                            ) / (pure_norm2 + _EPS)
                        p_pure_val = max(0.5, float(np.median(p_pure[plateau_indices])))
                        new_bg_r = self._find_outside_indices(
                            gx, gy, t_pure_x, t_pure_y, pure_norm2, p_pure,
                            plateau_indices, anchor, p_pure_val, side="right", use_diff_cue=False
                        )
                        if new_bg_r:
                            bg_right_idx = new_bg_r
                            bg_r_gx, bg_r_gy, static_r = _estimate_static_bg(gx, gy, mag, bg_right_idx)
                            bg_r_gray = _median_gray(gray_frames, bg_right_idx)
                else:
                    chosen_bg_p = float(np.median(p_raw[bg_right_idx])) if bg_right_idx else 1.0
                    t_pure_x = tx - bg_r_gx
                    t_pure_y = ty - bg_r_gy
                    pure_norm2 = float(np.sum(t_pure_x * t_pure_x + t_pure_y * t_pure_y))
                    if chosen_bg_p >= 0.88 * plateau_val or pure_norm2 < 0.10 * t_norm2:
                        scene_cut_detected = False
                    elif pure_norm2 > 10.0:
                        p_pure = np.empty(n, dtype=np.float32)
                        for t in range(n):
                            p_pure[t] = float(
                                np.sum(gx[t] * t_pure_x + gy[t] * t_pure_y)
                            ) / (pure_norm2 + _EPS)
                        p_pure_val = max(0.5, float(np.median(p_pure[plateau_indices])))
                        new_bg_l = self._find_outside_indices(
                            gx, gy, t_pure_x, t_pure_y, pure_norm2, p_pure,
                            plateau_indices, anchor, p_pure_val, side="left", use_diff_cue=False
                        )
                        if new_bg_l:
                            bg_left_idx = new_bg_l
                            bg_l_gx, bg_l_gy, static_l = _estimate_static_bg(gx, gy, mag, bg_left_idx)
                            bg_l_gray = _median_gray(gray_frames, bg_left_idx)

                if scene_cut_detected:
                    # Project every frame against pure text template using per-frame matching scene bg
                    pure_mag = np.hypot(t_pure_x, t_pure_y)
                    peak_p = float(np.max(pure_mag))
                    text_mask = (pure_mag >= max(10.0, 0.20 * peak_p)).astype(np.uint8)
                    text_dilated = cv2.dilate(
                        text_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                    ) > 0
                    non_text = ~text_dilated
                    use_nt = int(np.sum(non_text)) >= 16

                    alpha_l_pure, corr_l_pure = _project_curve_with_bg(
                        gx, gy, t_pure_x, t_pure_y, bg_l_gx, bg_l_gy
                    )
                    alpha_r_pure, corr_r_pure = _project_curve_with_bg(
                        gx, gy, t_pure_x, t_pure_y, bg_r_gx, bg_r_gy
                    )
                    alpha = np.empty(n, dtype=np.float32)
                    corr = np.empty(n, dtype=np.float32)
                    shot_is_left = np.empty(n, dtype=bool)
                    for t in range(n):
                        gf = gray_frames[t]
                        if use_nt:
                            dl = float(np.mean(np.abs(gf[non_text] - bg_l_gray[non_text])))
                            dr = float(np.mean(np.abs(gf[non_text] - bg_r_gray[non_text])))
                        else:
                            dl = float(np.mean(np.abs(gf - bg_l_gray)))
                            dr = float(np.mean(np.abs(gf - bg_r_gray)))
                        if dl <= dr:
                            shot_is_left[t] = True
                            alpha[t] = alpha_l_pure[t]
                            corr[t] = corr_l_pure[t]
                        else:
                            shot_is_left[t] = False
                            alpha[t] = alpha_r_pure[t]
                            corr[t] = corr_r_pure[t]

                    # Per-shot contrast normalization: when background brightness changes abruptly
                    # across a scene cut (e.g. dark Shot A -> bright Shot B), opaque text keeps
                    # high directional correlation (corr >= 0.65) while its gradient contrast amplitude
                    # scales proportionally. Normalize the other shot's amplitude to match 1.0.
                    anchor_shot = bool(shot_is_left[anchor])
                    other_mask = shot_is_left != anchor_shot
                    other_active = np.where(other_mask & (corr >= 0.65) & (alpha >= 0.25))[0]
                    if other_active.size >= 2:
                        other_scale = float(np.percentile(alpha[other_active], 75))
                        if 0.25 <= other_scale <= 3.0 and abs(other_scale - 1.0) > 0.08:
                            alpha[other_mask] = alpha[other_mask] / other_scale

                    # Guard against subtracting visible text from itself (anchor collapse)
                    if float(p_raw[anchor]) >= 0.75 * plateau_val and (
                        float(alpha[anchor]) < 0.35
                        or float(np.median(alpha[plateau_indices])) < 0.35
                    ):
                        scene_cut_detected = False
            else:
                # Neither side matches anchor scene (e.g. 3-shot A->B+text->C): project onto tx
                scene_cut_detected = False

        if not scene_cut_detected:
            # If one side has no outside frames (text extends to boundary), borrow the other
            if not bg_left_idx and bg_right_idx:
                bg_l_gx, bg_l_gy, static_l = bg_r_gx, bg_r_gy, static_r
            elif not bg_right_idx and bg_left_idx:
                bg_r_gx, bg_r_gy, static_r = bg_l_gx, bg_l_gy, static_l

            alpha_l, corr_l = _project_curve(gx, gy, tx, ty, bg_l_gx, bg_l_gy)
            alpha_r, corr_r = _project_curve(gx, gy, tx, ty, bg_r_gx, bg_r_gy)

            alpha = np.empty(n, dtype=np.float32)
            corr = np.empty(n, dtype=np.float32)
            alpha[:anchor] = alpha_l[:anchor]
            corr[:anchor] = corr_l[:anchor]
            alpha[anchor] = 0.5 * (alpha_l[anchor] + alpha_r[anchor])
            corr[anchor] = 0.5 * (corr_l[anchor] + corr_r[anchor])
            alpha[anchor + 1 :] = alpha_r[anchor + 1 :]
            corr[anchor + 1 :] = corr_r[anchor + 1 :]

        # Normalize plateau scale cleanly to 1.0
        p_scale = float(np.median(alpha[plateau_indices]))
        if 0.5 < p_scale < 2.0:
            alpha = alpha / p_scale

        # Estimate noise floor on each side from outside background frames
        sigma_l = self._estimate_noise_sigma(alpha, bg_left_idx)
        sigma_r = self._estimate_noise_sigma(alpha, bg_right_idx)

        # ---- Step 3: P0 start/end detection + P1 fade-in/fade-out ----
        flags: list[AlignFlag] = []

        start_idx, start_ms, hold_start_ms, fade_in_ms, has_fade_in, hold_start_idx = (
            self._detect_left_boundary(
                alpha, corr, pts, anchor, sigma_l, frame_dt, global_start_frame
            )
        )
        if has_fade_in:
            flags.append("FADE_IN")

        end_idx, hold_end_ms, end_ms, fade_out_ms, has_fade_out, hold_end_idx = (
            self._detect_right_boundary(
                alpha, corr, pts, anchor, sigma_r, frame_dt, global_start_frame
            )
        )
        if has_fade_out:
            flags.append("FADE_OUT")

        # Ensure index & timestamp monotonicity
        if end_idx < start_idx:
            start_idx = min(anchor, start_idx)
            end_idx = max(anchor, end_idx)
        hold_start_ms = max(start_ms, hold_start_ms)
        hold_end_ms = max(hold_start_ms, hold_end_ms)
        end_ms = max(hold_end_ms, end_ms)

        # ---- Step 4: P1 translation check -> CROSSFADE check -> bbox/scale check ----
        is_static_bg = (not scene_cut_detected) and (max(static_l, static_r) >= 0.70)
        bg_ref_gx = 0.5 * (bg_l_gx + bg_r_gx) if is_static_bg else np.zeros_like(tx)
        bg_ref_gy = 0.5 * (bg_l_gy + bg_r_gy) if is_static_bg else np.zeros_like(ty)

        translation_detected = self._detect_translation(
            gx=gx,
            gy=gy,
            mag=mag,
            bg_gx=bg_ref_gx,
            bg_gy=bg_ref_gy,
            anchor=anchor,
            start_idx=start_idx,
            end_idx=end_idx,
            is_static_bg=is_static_bg,
        )

        crossfade_detected, refined_start, refined_end = (False, start_idx, end_idx)
        if not translation_detected:
            crossfade_detected, refined_start, refined_end = self._detect_crossfade(
                gx=gx,
                gy=gy,
                mag=mag,
                gray_frames=gray_frames,
                tx=tx,
                ty=ty,
                bg_l_gx=bg_l_gx,
                bg_l_gy=bg_l_gy,
                bg_r_gx=bg_r_gx,
                bg_r_gy=bg_r_gy,
                alpha=alpha,
                pts=pts,
                anchor=anchor,
                start_idx=start_idx,
                end_idx=end_idx,
                hold_start_idx=hold_start_idx,
                hold_end_idx=hold_end_idx,
                plateau_indices=plateau_indices,
                scene_cut_detected=scene_cut_detected,
            )
            if crossfade_detected:
                if refined_start != start_idx:
                    start_idx = refined_start
                    start_ms = _frame_midpoint_ms(
                        start_idx, pts, frame_dt, global_start_frame=global_start_frame, is_end=False
                    )
                    if not has_fade_in:
                        hold_start_ms = start_ms
                    else:
                        fade_in_ms = quantize_fade_ms(
                            max(1, hold_start_ms - start_ms), min_positive=True
                        )
                        hold_start_ms = start_ms + fade_in_ms
                if refined_end != end_idx:
                    end_idx = refined_end
                    end_ms = _frame_midpoint_ms(
                        end_idx, pts, frame_dt, global_start_frame=global_start_frame, is_end=True
                    )
                    if not has_fade_out:
                        hold_end_ms = end_ms
                    else:
                        fade_out_ms = quantize_fade_ms(
                            max(1, end_ms - hold_end_ms), min_positive=True
                        )
                        hold_end_ms = max(start_ms, end_ms - fade_out_ms)
                flags.append("CROSSFADE")

        scale_detected = False
        if not translation_detected and not crossfade_detected:
            scale_detected = self._detect_bbox_scale_shift(
                gx=gx,
                gy=gy,
                bg_gx=bg_ref_gx,
                bg_gy=bg_ref_gy,
                alpha=alpha,
                anchor=anchor,
                start_idx=start_idx,
                end_idx=end_idx,
                is_static_bg=is_static_bg,
            )

        if translation_detected or scale_detected:
            flags.append("MOVE_SCALE")

        # Final monotonicity clamp with 50ms fade step quantization
        end_ms = max(start_ms, end_ms)
        if has_fade_in:
            fade_in_ms = quantize_fade_ms(fade_in_ms, min_positive=True)
            hold_start_ms = min(end_ms, start_ms + fade_in_ms)
        else:
            fade_in_ms = 0
            hold_start_ms = start_ms
        if has_fade_out:
            fade_out_ms = quantize_fade_ms(fade_out_ms, min_positive=True)
            hold_end_ms = max(hold_start_ms, end_ms - fade_out_ms)
        else:
            fade_out_ms = 0
            hold_end_ms = end_ms

        alpha_curve = [round(float(np.clip(v, 0.0, 1.0)), 4) for v in alpha]

        return AlignResult(
            start_frame=global_start_frame + start_idx,
            end_frame=global_start_frame + end_idx,
            start_ms=int(start_ms),
            hold_start_ms=int(hold_start_ms),
            hold_end_ms=int(hold_end_ms),
            end_ms=int(end_ms),
            fade_in_ms=int(fade_in_ms),
            fade_out_ms=int(fade_out_ms),
            flags=flags,
            alpha_curve=alpha_curve,
            curve_start_frame=global_start_frame,
            engine_used="cv",
        )

    @staticmethod
    def _build_template(
        gx: np.ndarray,
        gy: np.ndarray,
        anchor: int,
        a_norm2: float,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """2-pass temporal-median template that cancels moving bg & avoids loose-ROI bg leakage."""
        n = gx.shape[0]
        a_gx = gx[anchor]
        a_gy = gy[anchor]

        # Compute raw projection AND gradient difference energy relative to anchor
        p0 = np.empty(n, dtype=np.float32)
        diff_a = np.empty(n, dtype=np.float32)
        for t in range(n):
            dx_t = gx[t] - a_gx
            dy_t = gy[t] - a_gy
            p0[t] = float(np.sum(gx[t] * a_gx + gy[t] * a_gy)) / (a_norm2 + _EPS)
            diff_a[t] = float(np.sum(dx_t * dx_t + dy_t * dy_t))

        # Estimate local frame-to-frame jitter near anchor to detect static vs moving ROI
        adj_diffs: list[float] = []
        for i in range(max(1, anchor - 3), min(n, anchor + 4)):
            adx = gx[i] - gx[i - 1]
            ady = gy[i] - gy[i - 1]
            adj_diffs.append(float(np.sum(adx * adx + ady * ady)))
        local_adj = float(np.median(adj_diffs)) if adj_diffs else 0.0
        static_local = local_adj < 0.015 * a_norm2
        # Static change stop guard prevents absorbing text-absent frames on loose textured ROIs
        diff_stop = max(12.0 * max(local_adj, 1.0), 0.012 * a_norm2)

        s1_left = anchor
        while s1_left > 0 and (anchor - s1_left) < 15 and p0[s1_left - 1] >= 0.25:
            if static_local and diff_a[s1_left - 1] > diff_stop:
                break
            s1_left -= 1
        s1_right = anchor
        while s1_right < n - 1 and (s1_right - anchor) < 15 and p0[s1_right + 1] >= 0.25:
            if static_local and diff_a[s1_right + 1] > diff_stop:
                break
            s1_right += 1

        s1_indices = _sample_indices(list(range(s1_left, s1_right + 1)), 21)
        if anchor not in s1_indices:
            s1_indices.append(anchor)
            s1_indices.sort()

        tx1 = np.median(gx[s1_indices], axis=0).astype(np.float32)
        ty1 = np.median(gy[s1_indices], axis=0).astype(np.float32)
        t1_norm2 = float(np.sum(tx1 * tx1 + ty1 * ty1))

        # If median washed out almost everything (e.g. fast-moving text), fall back to anchor
        if t1_norm2 < 0.05 * a_norm2:
            return a_gx.copy(), a_gy.copy(), [anchor]

        # Pass 2: project onto cleaned T1 to capture stationary plateau
        p1 = np.empty(n, dtype=np.float32)
        for t in range(n):
            p1[t] = float(np.sum(gx[t] * tx1 + gy[t] * ty1)) / (t1_norm2 + _EPS)

        p1_anchor = max(0.5, float(p1[anchor]))
        lo_thr = 0.72 * p1_anchor
        hi_thr = 1.40 * max(1.0, p1_anchor)

        s2_left = anchor
        while s2_left > 0 and lo_thr <= p1[s2_left - 1] <= hi_thr:
            if static_local and diff_a[s2_left - 1] > diff_stop:
                break
            s2_left -= 1
        s2_right = anchor
        while s2_right < n - 1 and lo_thr <= p1[s2_right + 1] <= hi_thr:
            if static_local and diff_a[s2_right + 1] > diff_stop:
                break
            s2_right += 1

        plateau_all = list(range(s2_left, s2_right + 1))
        s2_sample = _sample_indices(plateau_all, 25)
        if anchor not in s2_sample:
            s2_sample.append(anchor)
            s2_sample.sort()

        tx = np.median(gx[s2_sample], axis=0).astype(np.float32)
        ty = np.median(gy[s2_sample], axis=0).astype(np.float32)
        if float(np.sum(tx * tx + ty * ty)) < 0.05 * a_norm2:
            return tx1, ty1, s1_indices

        return tx, ty, plateau_all

    @staticmethod
    def _find_outside_indices(
        gx: np.ndarray,
        gy: np.ndarray,
        tx: np.ndarray,
        ty: np.ndarray,
        t_norm2: float,
        p_raw: np.ndarray,
        plateau_indices: list[int],
        anchor: int,
        plateau_val: float,
        side: str,
        *,
        use_diff_cue: bool = True,
    ) -> list[int]:
        """Find nearby stable frames outside the text on the left or right of ``anchor``.

        Uses both raw gradient projection drop (compact ROI / moving bg) and template gradient
        difference energy jump (loose ROI over high-contrast static background).
        """
        n, h, w = gx.shape
        if side == "left":
            if anchor <= 0:
                return []
            region_idx = list(range(0, anchor))
            step = -1
            start = anchor - 1
            limit = -1
        else:
            if anchor >= n - 1:
                return []
            region_idx = list(range(anchor + 1, n))
            step = 1
            start = anchor + 1
            limit = n

        region_p = p_raw[region_idx]
        low_floor = float(np.percentile(region_p, 15))
        span = plateau_val - low_floor

        # Cue A: significant drop in raw projection
        if span >= 0.18:
            drop_thr = low_floor + 0.35 * span
            first_drop: int | None = None
            i = start
            while i != limit:
                if p_raw[i] <= drop_thr:
                    first_drop = i
                    break
                i += step

            if first_drop is not None:
                local_slice: list[int] = []
                j = first_drop
                while j != limit and len(local_slice) < 18:
                    local_slice.append(j)
                    j += step
                candidate = local_slice[2:] if len(local_slice) > 3 else local_slice
                local_med = float(np.median(p_raw[candidate]))
                tol = max(0.12, 0.20 * span)
                filtered = [idx for idx in candidate if abs(float(p_raw[idx]) - local_med) <= tol]
                if not filtered:
                    filtered = candidate[: min(5, len(candidate))]
                filtered.sort()
                return filtered

        if not use_diff_cue:
            return []

        # Cue B: template gradient-difference jump (handles loose ROI over high-contrast static bg)
        d_tpl = np.empty(n, dtype=np.float32)
        for t in range(n):
            ddx = gx[t] - tx
            ddy = gy[t] - ty
            d_tpl[t] = float(np.sum(ddx * ddx + ddy * ddy))
        rms_tpl = np.sqrt(d_tpl / float(max(1, h * w)))

        plateau_d = float(np.median(d_tpl[plateau_indices]))
        plateau_rms = float(np.median(rms_tpl[plateau_indices]))
        region_d = d_tpl[region_idx]
        region_rms = rms_tpl[region_idx]

        high_d = float(np.percentile(region_d, 85))
        high_rms = float(np.percentile(region_rms, 85))
        if high_d < max(8.0 * max(plateau_d, 1.0), 0.008 * t_norm2):
            return []
        if high_rms < max(5.0, plateau_rms + 3.5):
            return []

        jump_thr = plateau_d + 0.45 * (high_d - plateau_d)
        first_jump: int | None = None
        i = start
        while i != limit:
            if d_tpl[i] >= jump_thr:
                first_jump = i
                break
            i += step

        if first_jump is None:
            return []

        local_slice = []
        j = first_jump
        while j != limit and len(local_slice) < 18:
            local_slice.append(j)
            j += step
        candidate = local_slice[2:] if len(local_slice) > 3 else local_slice
        local_med_d = float(np.median(d_tpl[candidate]))
        tol_d = max(0.25 * (high_d - plateau_d), 0.25 * local_med_d, 1.0)
        filtered = [idx for idx in candidate if abs(float(d_tpl[idx]) - local_med_d) <= tol_d]
        if not filtered:
            filtered = candidate[: min(5, len(candidate))]
        filtered.sort()
        # Reject Cue B false positives where the visible text is still present (p_raw ~ plateau)
        if float(np.median(p_raw[filtered])) >= 0.92 * plateau_val:
            return []
        return filtered

    @staticmethod
    def _estimate_noise_sigma(alpha: np.ndarray, bg_indices: list[int]) -> float:
        if len(bg_indices) < 3:
            return 0.025
        vals = alpha[bg_indices]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sigma = 1.4826 * mad
        return float(np.clip(sigma, 0.015, 0.10))

    @staticmethod
    def _is_plateau_frame(a_val: float, c_val: float) -> bool:
        return a_val >= 0.82

    @staticmethod
    def _is_dip_bridgeable(a_val: float, c_val: float) -> bool:
        return (a_val >= 0.30 and c_val >= 0.22) or (a_val >= 0.45)

    @classmethod
    def _detect_left_boundary(
        cls,
        alpha: np.ndarray,
        corr: np.ndarray,
        pts: list[int],
        anchor: int,
        sigma: float,
        frame_dt: float,
        global_start_frame: int = 0,
    ) -> tuple[int, int, int, int, bool, int]:
        """Detect left boundary with hysteresis dip bridging and Aegisub midpoint timing."""
        max_bridge = 6
        hold_idx = anchor
        while hold_idx > 0:
            nxt = hold_idx - 1
            if cls._is_plateau_frame(float(alpha[nxt]), float(corr[nxt])):
                hold_idx = nxt
                continue

            # Hysteresis lookahead: bridge brief 1..6 frame partial occlusion if plateau recovers
            bridged_to: int | None = None
            for k in range(1, max_bridge + 1):
                rec = nxt - k
                if rec < 0:
                    break
                # Check if every frame strictly inside the dip still shows text presence
                dip_ok = all(
                    cls._is_dip_bridgeable(float(alpha[j]), float(corr[j]))
                    for j in range(rec + 1, hold_idx)
                )
                if not dip_ok:
                    break
                strong_rec = float(alpha[rec]) >= 0.82 and float(corr[rec]) >= 0.55
                pair_rec = (
                    rec > 0
                    and float(alpha[rec]) >= 0.75
                    and float(corr[rec]) >= 0.55
                    and float(alpha[rec - 1]) >= 0.75
                    and float(corr[rec - 1]) >= 0.55
                )
                if strong_rec or pair_rec:
                    bridged_to = rec
                    break
            if bridged_to is not None:
                hold_idx = bridged_to
            else:
                break

        # If text is already full at frame 0, no transition inside window
        if hold_idx == 0:
            t0 = _frame_midpoint_ms(
                0, pts, frame_dt, global_start_frame=global_start_frame, is_end=False
            )
            return 0, t0, t0, 0, False, 0

        # Walk left from hold_idx - 1 to find where text disappears
        tau_low = max(0.07, min(0.16, 3.0 * sigma))
        trans_start = hold_idx
        low_streak = 0
        for t in range(hold_idx - 1, -1, -1):
            present = (alpha[t] >= tau_low and corr[t] >= 0.12) or (alpha[t] >= 0.35)
            if present:
                trans_start = t
                low_streak = 0
            else:
                low_streak += 1
                if low_streak >= 2:
                    break

        # Collect ramp points in [0.15, 0.85] between trans_start and hold_idx
        ramp_idx = [
            i
            for i in range(trans_start, hold_idx)
            if 0.15 <= alpha[i] <= 0.85 and corr[i] >= 0.15
        ]
        # Fallback for very short 2-frame fade where endpoints sit near 0.10..0.90
        if len(ramp_idx) < 2:
            ramp_wide = [
                i
                for i in range(trans_start, hold_idx)
                if 0.10 <= alpha[i] <= 0.90 and corr[i] >= 0.18
            ]
            if len(ramp_wide) >= 2 and (float(alpha[ramp_wide[-1]]) - float(alpha[ramp_wide[0]])) >= 0.15:
                ramp_idx = ramp_wide

        # Trim any noisy tail far from hold_idx (keep contiguous rising segment approaching hold_idx)
        if len(ramp_idx) >= 2:
            trimmed = [ramp_idx[-1]]
            for k in range(len(ramp_idx) - 2, -1, -1):
                if trimmed[-1] - ramp_idx[k] <= 2:
                    trimmed.append(ramp_idx[k])
                else:
                    break
            ramp_idx = list(reversed(trimmed))

        is_fade = False
        if len(ramp_idx) >= 2 and (hold_idx - ramp_idx[-1]) <= 2:
            m, b, r = _fit_ramp_line(pts, alpha, ramp_idx)
            span_alpha = m * (pts[ramp_idx[-1]] - pts[ramp_idx[0]])
            if m > 0.0 and span_alpha >= 0.12 and float(np.max(alpha[ramp_idx])) >= 0.25:
                if len(ramp_idx) == 2 or r >= 0.65:
                    is_fade = True

        if is_fade:
            m, b, _ = _fit_ramp_line(pts, alpha, ramp_idx)
            t_first = float(pts[ramp_idx[0]])
            t_last = float(pts[ramp_idx[-1]])
            ramp_span = max(frame_dt, t_last - t_first)
            max_extrap = max(3.0 * frame_dt, 0.55 * ramp_span)

            raw_start = -b / m
            raw_hold = (1.0 - b) / m

            win_floor = 0.0 if (global_start_frame <= 0 and pts[0] <= 0) else max(0.0, float(pts[0]) - frame_dt / 2.0)
            t_start = float(np.clip(raw_start, max(win_floor, t_first - max_extrap), t_first))
            t_hold = float(
                np.clip(
                    raw_hold,
                    t_last,
                    min(float(pts[anchor]), t_last + max_extrap),
                )
            )
            hard_cut_start = (
                trans_start > 0
                and float(alpha[trans_start]) >= 0.25
                and float(alpha[trans_start - 1]) < 0.05
            )
            if hard_cut_start:
                hard_cut_start_ms = float(
                    _frame_midpoint_ms(
                        trans_start,
                        pts,
                        frame_dt,
                        global_start_frame=global_start_frame,
                        is_end=False,
                    )
                )
                t_start = max(t_start, hard_cut_start_ms)
            start_ms = _round_to_cs_ms(t_start)
            fade_in_ms = quantize_fade_ms(max(1.0, t_hold - t_start), min_positive=True)
            hold_start_ms = start_ms + fade_in_ms
            start_idx = max(0, min(anchor, _nearest_index(pts, t_start)))
            if hard_cut_start:
                start_idx = max(start_idx, trans_start)
            return start_idx, start_ms, hold_start_ms, fade_in_ms, True, hold_idx

        # Hard cut: snap to first frame >= 0.50 and apply Aegisub frame-midpoint rule
        start_idx = hold_idx
        if hold_idx > 0 and alpha[hold_idx - 1] >= 0.50 and corr[hold_idx - 1] >= 0.25:
            start_idx = hold_idx - 1
        start_ms = _frame_midpoint_ms(
            start_idx, pts, frame_dt, global_start_frame=global_start_frame, is_end=False
        )
        return start_idx, start_ms, start_ms, 0, False, hold_idx

    @classmethod
    def _detect_right_boundary(
        cls,
        alpha: np.ndarray,
        corr: np.ndarray,
        pts: list[int],
        anchor: int,
        sigma: float,
        frame_dt: float,
        global_start_frame: int = 0,
    ) -> tuple[int, int, int, int, bool, int]:
        """Detect right boundary with hysteresis dip bridging and Aegisub exclusive midpoint timing."""
        n = len(alpha)
        max_bridge = 6
        hold_idx = anchor
        while hold_idx < n - 1:
            nxt = hold_idx + 1
            if cls._is_plateau_frame(float(alpha[nxt]), float(corr[nxt])):
                hold_idx = nxt
                continue

            bridged_to: int | None = None
            for k in range(1, max_bridge + 1):
                rec = nxt + k
                if rec >= n:
                    break
                dip_ok = all(
                    cls._is_dip_bridgeable(float(alpha[j]), float(corr[j]))
                    for j in range(hold_idx + 1, rec)
                )
                if not dip_ok:
                    break
                strong_rec = float(alpha[rec]) >= 0.82 and float(corr[rec]) >= 0.55
                pair_rec = (
                    rec + 1 < n
                    and float(alpha[rec]) >= 0.75
                    and float(corr[rec]) >= 0.55
                    and float(alpha[rec + 1]) >= 0.75
                    and float(corr[rec + 1]) >= 0.55
                )
                if strong_rec or pair_rec:
                    bridged_to = rec
                    break
            if bridged_to is not None:
                hold_idx = bridged_to
            else:
                break

        if hold_idx == n - 1:
            t_end = _frame_midpoint_ms(
                n - 1, pts, frame_dt, global_start_frame=global_start_frame, is_end=True
            )
            return n - 1, t_end, t_end, 0, False, n - 1

        tau_low = max(0.07, min(0.16, 3.0 * sigma))
        trans_end = hold_idx
        low_streak = 0
        for t in range(hold_idx + 1, n):
            present = (alpha[t] >= tau_low and corr[t] >= 0.12) or (alpha[t] >= 0.35)
            if present:
                trans_end = t
                low_streak = 0
            else:
                low_streak += 1
                if low_streak >= 2:
                    break

        ramp_idx = [
            i
            for i in range(hold_idx + 1, trans_end + 1)
            if 0.15 <= alpha[i] <= 0.85 and corr[i] >= 0.15
        ]
        if len(ramp_idx) < 2:
            ramp_wide = [
                i
                for i in range(hold_idx + 1, trans_end + 1)
                if 0.10 <= alpha[i] <= 0.90 and corr[i] >= 0.18
            ]
            if len(ramp_wide) >= 2 and (float(alpha[ramp_wide[0]]) - float(alpha[ramp_wide[-1]])) >= 0.15:
                ramp_idx = ramp_wide

        if len(ramp_idx) >= 2:
            trimmed = [ramp_idx[0]]
            for k in range(1, len(ramp_idx)):
                if ramp_idx[k] - trimmed[-1] <= 2:
                    trimmed.append(ramp_idx[k])
                else:
                    break
            ramp_idx = trimmed

        is_fade = False
        if len(ramp_idx) >= 2 and (ramp_idx[0] - hold_idx) <= 2:
            m, b, r = _fit_ramp_line(pts, alpha, ramp_idx)
            drop_alpha = -m * (pts[ramp_idx[-1]] - pts[ramp_idx[0]])
            if m < 0.0 and drop_alpha >= 0.12 and float(np.max(alpha[ramp_idx])) >= 0.25:
                if len(ramp_idx) == 2 or r <= -0.65:
                    is_fade = True

        if is_fade:
            m, b, _ = _fit_ramp_line(pts, alpha, ramp_idx)
            t_first = float(pts[ramp_idx[0]])
            t_last = float(pts[ramp_idx[-1]])
            ramp_span = max(frame_dt, t_last - t_first)
            max_extrap = max(3.0 * frame_dt, 0.55 * ramp_span)

            raw_hold = (1.0 - b) / m
            raw_end = -b / m

            win_ceil = float(pts[n - 1]) + frame_dt / 2.0
            t_hold = float(
                np.clip(
                    raw_hold,
                    max(float(pts[anchor]), t_first - max_extrap),
                    t_first,
                )
            )
            t_end = float(
                np.clip(raw_end, t_last, min(win_ceil, t_last + max_extrap))
            )
            hard_cut_end = (
                trans_end + 1 < n
                and float(alpha[trans_end]) >= 0.25
                and float(alpha[trans_end + 1]) < 0.05
            )
            if hard_cut_end:
                hard_cut_end_ms = float(
                    _frame_midpoint_ms(
                        trans_end,
                        pts,
                        frame_dt,
                        global_start_frame=global_start_frame,
                        is_end=True,
                    )
                )
                t_end = min(t_end, hard_cut_end_ms)
            end_ms = _round_to_cs_ms(t_end)
            fade_out_ms = quantize_fade_ms(max(1.0, t_end - t_hold), min_positive=True)
            hold_end_ms = max(0, end_ms - fade_out_ms)
            end_idx = max(anchor, min(n - 1, _nearest_index(pts, t_end)))
            if hard_cut_end:
                end_idx = min(end_idx, trans_end)
            return end_idx, hold_end_ms, end_ms, fade_out_ms, True, hold_idx

        end_idx = hold_idx
        if hold_idx < n - 1 and alpha[hold_idx + 1] >= 0.50 and corr[hold_idx + 1] >= 0.25:
            end_idx = hold_idx + 1
        end_ms = _frame_midpoint_ms(
            end_idx, pts, frame_dt, global_start_frame=global_start_frame, is_end=True
        )
        return end_idx, end_ms, end_ms, 0, False, hold_idx

    @staticmethod
    def _detect_crossfade(
        *,
        gx: np.ndarray,
        gy: np.ndarray,
        mag: np.ndarray,
        gray_frames: list[np.ndarray],
        tx: np.ndarray,
        ty: np.ndarray,
        bg_l_gx: np.ndarray,
        bg_l_gy: np.ndarray,
        bg_r_gx: np.ndarray,
        bg_r_gy: np.ndarray,
        alpha: np.ndarray,
        pts: list[int],
        anchor: int,
        start_idx: int,
        end_idx: int,
        hold_start_idx: int,
        hold_end_idx: int,
        plateau_indices: list[int],
        scene_cut_detected: bool = False,
    ) -> tuple[bool, int, int]:
        """Detect same-position text swap / crossfade via persistent new edge energy outside anchor mask."""
        n, h, w = gx.shape
        dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        detected = False
        new_start = start_idx
        new_end = end_idx

        def _check_side(side: str) -> tuple[bool, int]:
            if side == "right":
                after_start = end_idx + 1 if end_idx + 1 < n else n
                cand = list(range(after_start, min(n, after_start + 12)))
                trans_range = list(range(hold_end_idx, min(n, end_idx + 2)))
                # Use local plateau adjacent to end_idx when scene cut occurred mid-subtitle
                if scene_cut_detected:
                    loc_idx = list(range(max(anchor, hold_end_idx - 6), hold_end_idx + 1))
                else:
                    loc_idx = _sample_indices(plateau_indices, 11)
                bg_opp_gx, bg_opp_gy = bg_l_gx, bg_l_gy
            else:
                before_end = max(0, start_idx)
                cand = list(range(max(0, before_end - 12), before_end))
                trans_range = list(range(max(0, start_idx - 1), hold_start_idx + 1))
                if scene_cut_detected:
                    loc_idx = list(range(hold_start_idx, min(anchor, hold_start_idx + 6) + 1))
                else:
                    loc_idx = _sample_indices(plateau_indices, 11)
                bg_opp_gx, bg_opp_gy = bg_r_gx, bg_r_gy

            if len(cand) < 2 or not loc_idx:
                return False, (end_idx if side == "right" else start_idx)

            ref_gx = np.median(gx[loc_idx], axis=0).astype(np.float32) if scene_cut_detected else tx
            ref_gy = np.median(gy[loc_idx], axis=0).astype(np.float32) if scene_cut_detected else ty
            ref_mag = np.hypot(ref_gx, ref_gy)
            peak_ref = float(np.max(ref_mag))
            if peak_ref < 10.0:
                return False, (end_idx if side == "right" else start_idx)

            # Use background-subtracted foreground energy when available so loose static-bg ROIs
            # don't inflate e_anchor and dilute real crossfades.
            fg_mag = np.hypot(ref_gx - bg_opp_gx, ref_gy - bg_opp_gy) if not scene_cut_detected else ref_mag
            peak_fg = float(np.max(fg_mag))
            if peak_fg < 10.0:
                fg_mag = ref_mag
                peak_fg = peak_ref

            anchor_mask = (fg_mag >= max(12.0, 0.22 * peak_fg)).astype(np.uint8)
            anchor_dilated = cv2.dilate(anchor_mask, dilate_k) > 0
            outside_mask = ~anchor_dilated
            e_anchor = float(np.sum(fg_mag[anchor_mask > 0]))
            if e_anchor < 50.0 or not np.any(outside_mask):
                return False, (end_idx if side == "right" else start_idx)

            plateau_gray = _median_gray(gray_frames, loc_idx)
            bg_px_mask = (fg_mag < max(8.0, 0.10 * peak_fg)) & outside_mask

            c_gx = np.median(gx[cand], axis=0)
            c_gy = np.median(gy[cand], axis=0)
            c_mag = np.hypot(c_gx, c_gy)

            if len(cand) >= 3:
                c_mean_mag = np.mean(mag[cand], axis=0)
                c_cons = c_mag / (c_mean_mag + 1e-3)
                c_static_w = np.clip((c_cons - 0.45) / 0.35, 0.0, 1.0)
            else:
                c_cons = np.ones_like(c_mag)
                c_static_w = np.ones_like(c_mag)

            # New persistent edge energy strictly outside anchor stroke mask (cancels static bg!)
            new_mag_out = np.maximum(0.0, c_mag * c_static_w - ref_mag - 8.0)
            new_e_out = float(np.sum(new_mag_out[outside_mask]))
            ratio_out = new_e_out / (e_anchor + _EPS)

            # Also check strong reversed/orthogonal edges inside anchor mask
            dot_in = c_gx * ref_gx + c_gy * ref_gy
            rev_mask = (dot_in < -0.25 * c_mag * ref_mag) & (c_mag * c_static_w > 18.0)
            rev_e = float(np.sum((c_mag * c_static_w)[rev_mask]))
            ratio_rev = rev_e / (e_anchor + _EPS)

            if ratio_out < 0.18 and (ratio_out + ratio_rev) < 0.32:
                return False, (end_idx if side == "right" else start_idx)

            strong_new = (new_mag_out > 12.0) & outside_mask
            if np.any(strong_new):
                mean_cons = float(np.mean(c_cons[strong_new]))
                if mean_cons < 0.55:
                    return False, (end_idx if side == "right" else start_idx)
            else:
                return False, (end_idx if side == "right" else start_idx)

            new_dx = (c_gx - ref_gx) * outside_mask.astype(np.float32) * c_static_w
            new_dy = (c_gy - ref_gy) * outside_mask.astype(np.float32) * c_static_w
            new_denom = float(np.sum(new_dx * new_dx + new_dy * new_dy))
            has_overlap = False
            split_idx = end_idx if side == "right" else start_idx

            if new_denom > 50.0 and len(trans_range) >= 2:
                beta_vals: list[tuple[int, float]] = []
                for t in trans_range:
                    b_val = float(
                        np.sum((gx[t] - ref_gx) * new_dx + (gy[t] - ref_gy) * new_dy)
                    ) / new_denom
                    beta_vals.append((t, b_val))
                overlap_frames = [
                    t for t, b_val in beta_vals if 0.12 < alpha[t] < 0.88 and 0.12 < b_val < 0.88
                ]
                if len(overlap_frames) >= 1:
                    has_overlap = True

            cand_gray = _median_gray(gray_frames, cand)
            same_bg = False
            if np.any(bg_px_mask):
                joint_bg = bg_px_mask & (c_mag < max(12.0, 0.15 * peak_ref))
                if int(np.sum(joint_bg)) >= max(16, int(0.05 * h * w)):
                    bg_diff = float(np.median(np.abs(cand_gray[joint_bg] - plateau_gray[joint_bg])))
                    if bg_diff < 22.0:
                        same_bg = True

            if has_overlap or same_bg:
                return True, split_idx
            return False, split_idx

        cf_r, sp_r = _check_side("right")
        if cf_r:
            detected = True
            new_end = sp_r
        cf_l, sp_l = _check_side("left")
        if cf_l:
            detected = True
            new_start = sp_l

        return detected, new_start, new_end

    @staticmethod
    def _detect_translation(
        *,
        gx: np.ndarray,
        gy: np.ndarray,
        mag: np.ndarray,
        bg_gx: np.ndarray,
        bg_gy: np.ndarray,
        anchor: int,
        start_idx: int,
        end_idx: int,
        is_static_bg: bool,
    ) -> bool:
        """Detect coherent translation of anchor text via gradient-magnitude template matching."""
        n, h, w = mag.shape
        if h < 12 or w < 12:
            return False

        anchor_map = (
            np.hypot(gx[anchor] - bg_gx, gy[anchor] - bg_gy)
            if is_static_bg
            else mag[anchor]
        )
        peak_a = float(np.max(anchor_map))
        if peak_a < 15.0:
            return False

        ys, xs = np.where(anchor_map >= max(24.0, 0.35 * peak_a))
        if xs.size < 16:
            return False

        bx1, bx2 = int(xs.min()), int(xs.max()) + 1
        by1, by2 = int(ys.min()), int(ys.max()) + 1
        bw, bh = bx2 - bx1, by2 - by1

        if bw > int(0.88 * w) and w >= 24:
            inset_x = max(4, w // 10)
            bx1 = max(bx1, inset_x)
            bx2 = min(bx2, w - inset_x)
            bw = bx2 - bx1
        if bh > int(0.88 * h) and h >= 20:
            inset_y = max(3, h // 10)
            by1 = max(by1, inset_y)
            by2 = min(by2, h - inset_y)
            bh = by2 - by1

        margin_x = w - bw
        margin_y = h - bh
        if bw < 8 or bh < 6 or (margin_x < 4 and margin_y < 4):
            return False

        core_tpl = anchor_map[by1:by2, bx1:bx2].astype(np.float32)
        if float(np.std(core_tpl)) <= 2.0:
            return False

        search_lo = max(0, start_idx - 12)
        search_hi = min(n - 1, end_idx + 12)
        probe_frames = _sample_indices(list(range(search_lo, search_hi + 1)), 28)
        shifted_hits = 0
        min_shift = max(2.5, 0.03 * min(h, w))

        for t in probe_frames:
            if t == anchor:
                continue
            cur_map = (
                np.hypot(gx[t] - bg_gx, gy[t] - bg_gy)
                if is_static_bg
                else mag[t]
            )
            res = cv2.matchTemplate(cur_map, core_tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val >= 0.65:
                dx = float(max_loc[0] - bx1)
                dy = float(max_loc[1] - by1)
                if float(np.hypot(dx, dy)) >= min_shift:
                    shifted_hits += 1
        return shifted_hits >= 2

    @staticmethod
    def _detect_bbox_scale_shift(
        *,
        gx: np.ndarray,
        gy: np.ndarray,
        bg_gx: np.ndarray,
        bg_gy: np.ndarray,
        alpha: np.ndarray,
        anchor: int,
        start_idx: int,
        end_idx: int,
        is_static_bg: bool,
    ) -> bool:
        """Detect text scaling, typewriter expansion, or centroid drift on static backgrounds."""
        if not is_static_bg:
            return False
        _, h, w = gx.shape
        if h < 12 or w < 12:
            return False

        active_frames = [
            i for i in range(start_idx, end_idx + 1) if alpha[i] >= 0.30
        ]
        if len(active_frames) < 4:
            return False

        anchor_fg = np.hypot(gx[anchor] - bg_gx, gy[anchor] - bg_gy)
        a_peak = float(np.max(anchor_fg))
        if a_peak < 15.0:
            return False

        thr = max(14.0, 0.32 * a_peak)

        def _bbox_and_centroid(f_idx: int) -> tuple[float, float, float, float] | None:
            fg = np.hypot(gx[f_idx] - bg_gx, gy[f_idx] - bg_gy)
            mask = fg >= thr
            if int(np.sum(mask)) < 12:
                return None
            yy, xx = np.where(mask)
            weights = fg[mask]
            w_sum = float(np.sum(weights)) + _EPS
            cx = float(np.sum(xx * weights)) / w_sum
            cy = float(np.sum(yy * weights)) / w_sum
            bw_f = float(xx.max() - xx.min() + 1)
            bh_f = float(yy.max() - yy.min() + 1)
            return cx, cy, bw_f, bh_f

        a_stats = _bbox_and_centroid(anchor)
        if a_stats is None:
            return False
        a_cx, a_cy, a_bw, a_bh = a_stats

        sample_act = _sample_indices(active_frames, 16)
        centroid_shifts = 0
        size_shifts = 0
        for t in sample_act:
            st = _bbox_and_centroid(t)
            if st is None:
                continue
            cx, cy, bw_f, bh_f = st
            dist = float(np.hypot(cx - a_cx, cy - a_cy))
            if dist >= max(4.0, 0.06 * max(w, h)):
                centroid_shifts += 1
            dw = abs(bw_f - a_bw) / max(1.0, a_bw)
            dh = abs(bh_f - a_bh) / max(1.0, a_bh)
            if (dw >= 0.22 and abs(bw_f - a_bw) >= 5.0) or (
                dh >= 0.22 and abs(bh_f - a_bh) >= 5.0
            ):
                size_shifts += 1

        return centroid_shifts >= 2 or size_shifts >= 2


def auto_locate_roi(
    window_frames: list[Any],
    pts_ms_list: list[int],
    rough_start_ms: int,
    rough_end_ms: int,
    pos_hint_norm: PointNorm | None = None,
) -> tuple[RoiNorm | None, int, float]:
    """Locate screen-text ROI within a rough ASS time interval.

    Compares persistent sharp edges across inside-interval frames against outside-interval
    frames, clusters via morphology / connected components with light padding, and weights
    candidates closer to ``pos_hint_norm`` when provided.

    Returns ``(roi_norm, anchor_idx, confidence)`` where ``confidence`` is in ``[0, 1]``.
    """
    n = len(window_frames)
    if n == 0 or len(pts_ms_list) != n:
        return None, 0, 0.0

    r_start = int(min(rough_start_ms, rough_end_ms))
    r_end = int(max(rough_start_ms, rough_end_ms))
    pts = [int(v) for v in pts_ms_list]

    inside_all = [i for i, t in enumerate(pts) if r_start <= t <= r_end]
    if not inside_all:
        mid_idx = _nearest_index(pts, 0.5 * (r_start + r_end))
        inside_all = [mid_idx]
    default_anchor = inside_all[len(inside_all) // 2]

    before_all = [i for i, t in enumerate(pts) if t < r_start]
    after_all = [i for i, t in enumerate(pts) if t > r_end]

    # Sample inside frames across interior quantiles (robust to +/-1s rough timing offset!)
    if len(inside_all) <= 7:
        in_sample = list(inside_all)
    else:
        quantiles = (0.20, 0.35, 0.50, 0.65, 0.80)
        in_sample = sorted(
            {inside_all[int(round(q * (len(inside_all) - 1)))] for q in quantiles}
        )

    # Sample outside frames from the OUTER 60% of each margin so +/-1s offsets don't contaminate outside
    def _outer_margin(indices: list[int], from_start: bool) -> list[int]:
        if not indices:
            return []
        take_n = max(1, int(round(0.60 * len(indices))))
        sliced = indices[:take_n] if from_start else indices[-take_n:]
        return _sample_indices(sliced, 6)

    out_l_sample = _outer_margin(before_all, from_start=True)
    out_r_sample = _outer_margin(after_all, from_start=False)

    # Downscale very large frames for fast localization (normalized coords are scale-invariant)
    first_gray = _to_gray_f32(window_frames[0])
    orig_h, orig_w = first_gray.shape
    scale = min(1.0, 640.0 / float(max(orig_w, 1)))
    work_w = max(16, int(round(orig_w * scale)))
    work_h = max(16, int(round(orig_h * scale)))

    def _get_grad(idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g = _to_gray_f32(window_frames[idx])
        if scale < 0.999:
            g = cv2.resize(g, (work_w, work_h), interpolation=cv2.INTER_AREA)
        gx_f = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy_f = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        return gx_f, gy_f, np.hypot(gx_f, gy_f)

    # Cache computed gradients for sampled indices
    grad_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for idx in set(in_sample) | set(out_l_sample) | set(out_r_sample):
        grad_cache[idx] = _get_grad(idx)

    # Persistent inside sharp edges (median of signed Sobel gradients + temporal consistency)
    in_gx_stack = np.stack([grad_cache[i][0] for i in in_sample], axis=0)
    in_gy_stack = np.stack([grad_cache[i][1] for i in in_sample], axis=0)
    in_mag_stack = np.stack([grad_cache[i][2] for i in in_sample], axis=0)

    in_gx = np.median(in_gx_stack, axis=0)
    in_gy = np.median(in_gy_stack, axis=0)
    in_mag = np.hypot(in_gx, in_gy)
    in_mean_mag = np.mean(in_mag_stack, axis=0)
    in_cons = in_mag / (in_mean_mag + 1e-3)
    persist_w = np.clip((in_cons - 0.30) / 0.45, 0.0, 1.0)

    # Subtract edges already explained by outside-interval reference frames
    def _residual_vs_outside(out_indices: list[int]) -> np.ndarray | None:
        if not out_indices:
            return None
        o_gx = np.median(np.stack([grad_cache[i][0] for i in out_indices], axis=0), axis=0)
        o_gy = np.median(np.stack([grad_cache[i][1] for i in out_indices], axis=0), axis=0)
        # Directional projection of outside gradient onto inside gradient
        proj = (in_gx * o_gx + in_gy * o_gy) / (in_mag + 1e-3)
        return np.clip(in_mag - np.maximum(0.0, proj), 0.0, in_mag)

    diff_l = _residual_vs_outside(out_l_sample)
    diff_r = _residual_vs_outside(out_r_sample)

    if diff_l is not None and diff_r is not None:
        diff_map = 0.5 * (diff_l + diff_r)
    elif diff_l is not None:
        diff_map = diff_l
    elif diff_r is not None:
        diff_map = diff_r
    else:
        diff_map = in_mag

    score_map = diff_map * persist_w

    max_score = float(np.max(score_map))
    if max_score < 14.0:
        return None, default_anchor, 0.0

    # Adaptive threshold for sharp persistent text edges
    nonzero = score_map[score_map > 6.0]
    if nonzero.size < 12:
        return None, default_anchor, 0.0

    p95 = float(np.percentile(nonzero, 95))
    edge_thr = max(14.0, 0.25 * p95)
    binary = (score_map >= edge_thr).astype(np.uint8)

    # Cluster characters / strokes via directional dilation + connected components
    kw = max(9, int(round(0.032 * work_w)))
    kh = max(5, int(round(0.022 * work_h)))
    if kw % 2 == 0:
        kw += 1
    if kh % 2 == 0:
        kh += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    clustered = cv2.dilate(binary, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clustered, connectivity=8)

    min_area = max(20, int(0.0002 * work_w * work_h))
    max_area = int(0.75 * work_w * work_h)

    candidates: list[dict[str, Any]] = []
    for lbl in range(1, num_labels):
        comp_mask = (labels == lbl) & (binary > 0)
        ys, xs = np.where(comp_mask)
        if xs.size < 10:
            continue

        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        bw = x2 - x1
        bh = y2 - y1
        area = bw * bh
        if area < min_area or area > max_area or bw < 6 or bh < 4:
            continue

        # Light padding around tight stroke bounding box
        pad_x = min(max(4, int(round(0.08 * bw))), max(6, int(round(0.025 * work_w))))
        pad_y = min(max(3, int(round(0.14 * bh))), max(5, int(round(0.025 * work_h))))
        px1 = max(0, x1 - pad_x)
        py1 = max(0, y1 - pad_y)
        px2 = min(work_w, x2 + pad_x)
        py2 = min(work_h, y2 + pad_y)

        box_scores = score_map[py1:py2, px1:px2]
        active_vals = score_map[comp_mask]
        edge_sum = float(np.sum(box_scores))
        edge_density = edge_sum / float(max(1, (px2 - px1) * (py2 - py1)))
        mean_active = float(np.mean(active_vals))
        mean_cons = float(np.mean(in_cons[comp_mask]))

        # Spatial compactness / density bonus prefers crisp text blocks over diffuse noise
        base_score = edge_sum * (0.45 + 0.55 * min(1.0, edge_density / 12.0))

        # Normalized box coordinates
        nx1 = px1 / float(work_w)
        ny1 = py1 / float(work_h)
        nx2 = px2 / float(work_w)
        ny2 = py2 / float(work_h)

        pos_weight = 1.0
        if pos_hint_norm is not None:
            hx, hy = float(pos_hint_norm[0]), float(pos_hint_norm[1])
            dx = max(0.0, max(nx1 - hx, hx - nx2))
            dy = max(0.0, max(ny1 - hy, hy - ny2))
            cx = 0.5 * (nx1 + nx2)
            cy = 0.5 * (ny1 + ny2)
            d_eff = float(np.hypot(dx, dy)) + 0.25 * float(np.hypot(cx - hx, cy - hy))
            pos_weight = 0.12 + 0.88 * float(np.exp(-(d_eff * d_eff) / (2.0 * 0.18 * 0.18)))

        candidates.append(
            {
                "box_px": (px1, py1, px2, py2),
                "roi_norm": (nx1, ny1, nx2 - nx1, ny2 - ny1),
                "base_score": base_score,
                "weighted_score": base_score * pos_weight,
                "mean_active": mean_active,
                "mean_cons": mean_cons,
                "edge_density": edge_density,
            }
        )

    if not candidates:
        return None, default_anchor, 0.0

    candidates.sort(key=lambda c: c["weighted_score"], reverse=True)
    best = candidates[0]
    px1, py1, px2, py2 = best["box_px"]

    # Pick optimal anchor_idx inside rough interval where the detected ROI is maximally present
    tpl_gx = in_gx[py1:py2, px1:px2]
    tpl_gy = in_gy[py1:py2, px1:px2]
    tpl_norm2 = float(np.sum(tpl_gx * tpl_gx + tpl_gy * tpl_gy))

    probe_inside = _sample_indices(inside_all, 15)
    in_projs: list[tuple[int, float]] = []
    for idx in probe_inside:
        if idx not in grad_cache:
            grad_cache[idx] = _get_grad(idx)
        fgx, fgy, _ = grad_cache[idx]
        p = float(
            np.sum(fgx[py1:py2, px1:px2] * tpl_gx + fgy[py1:py2, px1:px2] * tpl_gy)
        ) / (tpl_norm2 + _EPS)
        in_projs.append((idx, p))

    max_in_proj = max((p for _, p in in_projs), default=0.0)
    strong_in = [idx for idx, p in in_projs if p >= max(0.35, 0.80 * max_in_proj)]
    anchor_idx = strong_in[len(strong_in) // 2] if strong_in else default_anchor

    # Compute outside projection on chosen ROI to calibrate confidence
    out_indices = out_l_sample + out_r_sample
    if out_indices and tpl_norm2 > 1e-3:
        out_projs = [
            float(
                np.sum(
                    grad_cache[idx][0][py1:py2, px1:px2] * tpl_gx
                    + grad_cache[idx][1][py1:py2, px1:px2] * tpl_gy
                )
            )
            / (tpl_norm2 + _EPS)
            for idx in out_indices
        ]
        # Use lower quartile of outside projections so single-side offset doesn't penalize valid ROI
        out_level = max(0.0, float(np.percentile(out_projs, 25)))
        contrast_conf = float(
            np.clip((max_in_proj - out_level) / max(0.15, max_in_proj), 0.0, 1.0)
        )
    else:
        contrast_conf = 0.45

    strength_conf = float(np.clip((best["mean_active"] - 12.0) / 48.0, 0.0, 1.0))
    consistency_conf = float(np.clip((best["mean_cons"] - 0.25) / 0.60, 0.0, 1.0))

    # Mild penalty if multiple competing candidates exist with no position hint
    uniqueness_conf = 1.0
    if pos_hint_norm is None and len(candidates) >= 2:
        ratio = candidates[1]["weighted_score"] / max(best["weighted_score"], _EPS)
        if ratio > 0.85:
            uniqueness_conf = 0.82

    confidence = float(
        np.clip(
            strength_conf * (0.45 * contrast_conf + 0.55 * consistency_conf) * uniqueness_conf,
            0.0,
            1.0,
        )
    )

    rx, ry, rw, rh = best["roi_norm"]
    rx = float(np.clip(rx, 0.0, 1.0))
    ry = float(np.clip(ry, 0.0, 1.0))
    rw = float(np.clip(rw, 1e-4, 1.0 - rx))
    rh = float(np.clip(rh, 1e-4, 1.0 - ry))

    return (rx, ry, rw, rh), int(anchor_idx), round(confidence, 4)


# ---------------------------------------------------------------------------
# ONNX / Hybrid aligner architecture & factory (DirectML / CPU compatible)
# ---------------------------------------------------------------------------

_DEFAULT_ONNX_PROVIDERS: tuple[str, ...] = (
    "DmlExecutionProvider",
    "CPUExecutionProvider",
)
_ANOMALY_OR_FADE_FLAGS: frozenset[str] = frozenset(
    {"FADE_IN", "FADE_OUT", "MOVE_SCALE", "CROSSFADE", "ROI_CHECK"}
)


class ONNXAligner:
    """Optional lightweight ONNX Runtime aligner (DirectML / CPU, zero CUDA lock-in).

    Gracefully falls back to ``CVAligner`` when ``onnxruntime`` is not installed or
    ``model_path`` is missing/invalid, keeping ``is_model_loaded == False`` and
    marking ``engine_used="cv"``.
    """

    engine_name: AlignEngineName = "onnx"

    def __init__(
        self,
        model_path: str | Path | None = None,
        providers: list[str] | None = None,
    ) -> None:
        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.requested_providers: list[str] = (
            list(providers) if providers is not None else list(_DEFAULT_ONNX_PROVIDERS)
        )
        self.active_providers: list[str] = []
        self._session: Any = None
        self.is_model_loaded: bool = False
        self.load_error: str = ""
        self._fallback = CVAligner()

        if self.model_path is not None:
            self._try_load_session(self.model_path)

    def _try_load_session(self, path: Path) -> None:
        if not path.is_file():
            self.load_error = f"ONNX model file not found: {path}"
            return
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except Exception as exc:
            self.load_error = f"onnxruntime unavailable: {exc}"
            return

        try:
            available = list(ort.get_available_providers())
            selected = [p for p in self.requested_providers if p in available]
            if not selected and "CPUExecutionProvider" in available:
                selected = ["CPUExecutionProvider"]
            if not selected:
                selected = available
            self._session = ort.InferenceSession(str(path), providers=selected)
            self.active_providers = list(
                self._session.get_providers()
                if hasattr(self._session, "get_providers")
                else selected
            )
            self.is_model_loaded = True
            self.load_error = ""
        except Exception as exc:
            self._session = None
            self.active_providers = []
            self.is_model_loaded = False
            self.load_error = f"Failed to load ONNX model: {exc}"

    def _run_session_inference(
        self,
        roi_frames: list[Any],
        anchor_idx: int,
        pts_ms_list: list[int],
        global_start_frame: int,
    ) -> AlignResult:
        """Run a loaded ONNX presence/transition model and decode ``AlignResult``."""
        n = len(roi_frames)
        anchor = max(0, min(int(anchor_idx), n - 1))
        pts = [int(v) for v in pts_ms_list]
        diffs = [pts[i + 1] - pts[i] for i in range(n - 1) if pts[i + 1] > pts[i]]
        frame_dt = float(np.median(diffs)) if diffs else 41.67

        # Lightweight default preprocessing: grayscale normalized stack (1, N, 64, 64)
        resized = [
            cv2.resize(_to_gray_f32(f), (64, 64), interpolation=cv2.INTER_AREA) / 255.0
            for f in roi_frames
        ]
        frames_tensor = np.stack(resized, axis=0)[None, :, :, :].astype(np.float32)
        anchor_tensor = np.asarray([anchor], dtype=np.int64)

        inputs = self._session.get_inputs()
        feed: dict[str, Any] = {inputs[0].name: frames_tensor}
        if len(inputs) >= 2:
            feed[inputs[1].name] = anchor_tensor

        outputs = self._session.run(None, feed)
        probs = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        if probs.size != n:
            raise ValueError(f"Expected {n} frame probabilities, got {probs.size}.")
        probs = np.clip(probs, 0.0, 1.0)

        # Anchor-centered boundary decoding
        start_idx = anchor
        while start_idx > 0 and probs[start_idx - 1] >= 0.5:
            start_idx -= 1
        end_idx = anchor
        while end_idx < n - 1 and probs[end_idx + 1] >= 0.5:
            end_idx += 1

        start_ms = _frame_midpoint_ms(
            start_idx, pts, frame_dt, global_start_frame=global_start_frame, is_end=False
        )
        end_ms = _frame_midpoint_ms(
            end_idx, pts, frame_dt, global_start_frame=global_start_frame, is_end=True
        )
        return AlignResult(
            start_frame=global_start_frame + start_idx,
            end_frame=global_start_frame + end_idx,
            start_ms=int(start_ms),
            hold_start_ms=int(start_ms),
            hold_end_ms=int(end_ms),
            end_ms=int(end_ms),
            fade_in_ms=0,
            fade_out_ms=0,
            flags=[],
            alpha_curve=[round(float(v), 4) for v in probs],
            curve_start_frame=global_start_frame,
            engine_used="onnx",
        )

    def align(
        self,
        roi_frames: list[Any],
        anchor_idx: int,
        pts_ms_list: list[int],
        global_start_frame: int = 0,
    ) -> AlignResult:
        """Align via ONNX model if loaded; otherwise fall back cleanly to ``CVAligner``."""
        if not self.is_model_loaded or self._session is None:
            return self._fallback.align(
                roi_frames, anchor_idx, pts_ms_list, global_start_frame=global_start_frame
            )
        try:
            return self._run_session_inference(
                roi_frames, anchor_idx, pts_ms_list, global_start_frame
            )
        except Exception:
            return self._fallback.align(
                roi_frames, anchor_idx, pts_ms_list, global_start_frame=global_start_frame
            )


class HybridAligner:
    """Two-stage aligner: runs ``CVAligner`` first and refines flagged/ambiguous cases via ``ONNXAligner``."""

    engine_name: AlignEngineName = "hybrid"

    def __init__(
        self,
        model_path: str | Path | None = None,
        providers: list[str] | None = None,
    ) -> None:
        self._cv = CVAligner()
        self._onnx = ONNXAligner(model_path=model_path, providers=providers)

    @property
    def is_model_loaded(self) -> bool:
        return self._onnx.is_model_loaded

    @staticmethod
    def _needs_refinement(cv_result: AlignResult) -> bool:
        if any(flag in _ANOMALY_OR_FADE_FLAGS for flag in cv_result.flags):
            return True
        curve = cv_result.alpha_curve
        if not curve:
            return False
        s_local = cv_result.start_frame - cv_result.curve_start_frame
        e_local = cv_result.end_frame - cv_result.curve_start_frame
        for idx in (s_local - 1, s_local, e_local, e_local + 1):
            if 0 <= idx < len(curve) and 0.25 <= curve[idx] <= 0.75:
                return True
        return False

    def align(
        self,
        roi_frames: list[Any],
        anchor_idx: int,
        pts_ms_list: list[int],
        global_start_frame: int = 0,
    ) -> AlignResult:
        """Run CV first; refine with ONNX only when loaded and CV flags fade/anomaly/low margin."""
        cv_result = self._cv.align(
            roi_frames, anchor_idx, pts_ms_list, global_start_frame=global_start_frame
        )
        if not self._onnx.is_model_loaded or not self._needs_refinement(cv_result):
            return cv_result

        onnx_result = self._onnx.align(
            roi_frames, anchor_idx, pts_ms_list, global_start_frame=global_start_frame
        )
        if onnx_result.engine_used == "onnx":
            onnx_result.engine_used = "hybrid"
            return onnx_result
        return cv_result


def create_aligner(
    engine: AlignEngineName = "cv",
    model_path: str | Path | None = None,
) -> BaseAligner:
    """Factory returning a ``BaseAligner`` instance for ``"cv"``, ``"onnx"``, or ``"hybrid"``."""
    name = str(engine).strip().lower()
    if name == "cv":
        return CVAligner()
    if name == "onnx":
        return ONNXAligner(model_path=model_path)
    if name == "hybrid":
        return HybridAligner(model_path=model_path)
    raise ValueError(
        f"Unknown aligner engine {engine!r}; expected one of 'cv', 'onnx', 'hybrid'."
    )


def align_with_auto_expand(
    reader: Any,
    roi_norm: RoiNorm,
    anchor_pts_ms: int,
    aligner: BaseAligner,
    *,
    window_sec: float = 8.0,
    max_window_sec: float = 120.0,
) -> tuple[AlignResult | None, list[np.ndarray], list[int], int]:
    """Align ROI around ``anchor_pts_ms``, auto-expanding clipped side(s) up to ``max_window_sec``.

    Uses fast luma-only ROI decoding when ``reader`` supports ``decode_roi_luma_window``,
    falling back to ``decode_window`` otherwise. Only the clipped side(s) are decoded when
    expanding so long-duration screen texts (10-55+ s) never truncate at the initial window.
    """
    use_luma = callable(getattr(reader, "decode_roi_luma_window", None))

    def _decode(s_ms: int, e_ms: int) -> tuple[list[np.ndarray], list[int], int]:
        if use_luma:
            return reader.decode_roi_luma_window(s_ms, e_ms, roi_norm)
        return reader.decode_window(s_ms, e_ms, roi_norm=roi_norm)

    pts_index: list[int] = []
    if callable(getattr(reader, "get_video_info", None)):
        try:
            vinfo = reader.get_video_info()
            pts_index = list(getattr(vinfo, "pts_ms_list", []) or [])
        except Exception:
            pts_index = []

    total_frames = len(pts_index)
    anchor_ms = int(anchor_pts_ms)
    half_ms = int(round(max(1.0, float(window_sec)) * 1000.0))
    max_half_ms = int(round(max(float(window_sec), float(max_window_sec)) * 1000.0))

    min_pts_ms = pts_index[0] if pts_index else 0
    max_pts_ms = pts_index[-1] if pts_index else anchor_ms + max_half_ms

    init_start_ms = max(min_pts_ms, anchor_ms - half_ms)
    init_end_ms = min(max_pts_ms, anchor_ms + half_ms)
    frames, pts_list, global_start = _decode(init_start_ms, init_end_ms)
    if not frames or not pts_list:
        return (None, [], [], 0)

    frames = list(frames)
    pts_list = list(pts_list)
    global_start = int(global_start)

    anchor_idx = min(range(len(pts_list)), key=lambda i: abs(pts_list[i] - anchor_ms))
    result = aligner.align(
        frames,
        anchor_idx,
        pts_list,
        global_start_frame=global_start,
    )

    if total_frames > 0 and max_half_ms > half_ms:
        step_schedule_ms = (16_000, 32_000, 64_000)
        left_span_ms = half_ms
        right_span_ms = half_ms
        left_step_idx = 0
        right_step_idx = 0
        left_exhausted = False
        right_exhausted = False
        has_ms_to_frame = callable(getattr(reader, "ms_to_frame", None))

        while True:
            last_loaded = global_start + len(frames) - 1
            need_left = (
                (not left_exhausted)
                and global_start > 0
                and result.start_frame <= global_start + 1
                and left_span_ms < max_half_ms
            )
            need_right = (
                (not right_exhausted)
                and last_loaded < total_frames - 1
                and result.end_frame >= last_loaded - 1
                and right_span_ms < max_half_ms
            )
            if not need_left and not need_right:
                break

            expanded_any = False

            if need_left:
                inc = step_schedule_ms[min(left_step_idx, len(step_schedule_ms) - 1)]
                left_step_idx += 1
                left_span_ms = min(max_half_ms, left_span_ms + inc)
                new_start_ms = max(min_pts_ms, anchor_ms - left_span_ms)
                new_start_idx = bisect.bisect_left(pts_index, new_start_ms)
                if new_start_idx >= global_start:
                    left_exhausted = True
                else:
                    l_frames, l_pts, _ = _decode(
                        pts_index[new_start_idx], pts_index[global_start - 1]
                    )
                    first_existing_pts = pts_list[0]
                    kept_pairs = [
                        (f, p) for f, p in zip(l_frames, l_pts) if p < first_existing_pts
                    ]
                    if kept_pairs:
                        kept_f = [pair[0] for pair in kept_pairs]
                        kept_p = [pair[1] for pair in kept_pairs]
                        frames = kept_f + frames
                        pts_list = kept_p + pts_list
                        if has_ms_to_frame:
                            global_start = int(reader.ms_to_frame(pts_list[0]))
                        else:
                            global_start = max(0, global_start - len(kept_f))
                        expanded_any = True
                    else:
                        left_exhausted = True

            if need_right:
                inc = step_schedule_ms[min(right_step_idx, len(step_schedule_ms) - 1)]
                right_step_idx += 1
                right_span_ms = min(max_half_ms, right_span_ms + inc)
                new_end_ms = min(max_pts_ms, anchor_ms + right_span_ms)
                new_end_idx = min(
                    total_frames - 1,
                    max(0, bisect.bisect_right(pts_index, new_end_ms) - 1),
                )
                if new_end_idx <= last_loaded:
                    right_exhausted = True
                else:
                    r_frames, r_pts, _ = _decode(
                        pts_index[last_loaded + 1], pts_index[new_end_idx]
                    )
                    last_existing_pts = pts_list[-1]
                    kept_pairs = [
                        (f, p) for f, p in zip(r_frames, r_pts) if p > last_existing_pts
                    ]
                    if kept_pairs:
                        frames.extend(pair[0] for pair in kept_pairs)
                        pts_list.extend(pair[1] for pair in kept_pairs)
                        expanded_any = True
                    else:
                        right_exhausted = True

            if not expanded_any:
                break

            anchor_idx = min(range(len(pts_list)), key=lambda i: abs(pts_list[i] - anchor_ms))
            result = aligner.align(
                frames,
                anchor_idx,
                pts_list,
                global_start_frame=global_start,
            )

    return (result, frames, pts_list, global_start)
