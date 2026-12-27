"""End-to-end synthetic-video tests for VideoReader, CVAligner, and auto_locate_roi."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import av
import cv2
import numpy as np
import pytest

from core.aligner import CVAligner, auto_locate_roi
from core.models import BaseAligner, RoiNorm
from core.video_io import VideoReader, _detect_vfr, _map_ycbcr_matrix


# ---------------------------------------------------------------------------
# Helpers for synthesizing ground-truth MP4 test videos via PyAV + OpenCV
# ---------------------------------------------------------------------------

def _write_mp4(
    path: Path,
    frames_bgr: list[np.ndarray],
    *,
    fps: int = 24,
    gop: int = 12,
    colorspace: int | None = None,
    color_range: int | None = None,
) -> Path:
    """Encode BGR frames to an H.264 MP4 file using PyAV."""
    assert frames_bgr, "frames_bgr must be non-empty"
    h, w, _ = frames_bgr[0].shape
    with av.open(str(path), mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=fps)
        cctx = stream.codec_context
        cctx.width = w
        cctx.height = h
        cctx.pix_fmt = "yuv420p"
        cctx.options = {"crf": "18", "preset": "ultrafast", "g": str(gop)}
        if colorspace is not None:
            cctx.colorspace = colorspace
        if color_range is not None:
            cctx.color_range = color_range

        for img in frames_bgr:
            vf = av.VideoFrame.from_ndarray(img, format="bgr24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return path


def _make_static_bg(w: int, h: int) -> np.ndarray:
    """Create a realistic textured static background (gradient + subtle shapes)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    b = (35 + 45 * (xx / w) + 20 * np.sin(yy / 24.0)).clip(0, 255)
    g = (45 + 35 * (yy / h) + 15 * np.cos(xx / 30.0)).clip(0, 255)
    r = (50 + 30 * (xx / w) * (yy / h) + 12 * np.sin((xx + yy) / 35.0)).clip(0, 255)
    bg = np.stack([b, g, r], axis=-1).astype(np.uint8)
    # Add a few static scene lines/shapes outside & partly across ROI
    cv2.rectangle(bg, (20, 20), (140, 90), (90, 100, 110), 2)
    cv2.line(bg, (0, h // 3), (w, h // 3 + 25), (80, 95, 85), 2)
    return bg


def _make_moving_bg_frame(w: int, h: int, frame_idx: int) -> np.ndarray:
    """Create a smoothly panning/animated textured background frame."""
    shift_x = frame_idx * 5.0
    shift_y = frame_idx * 2.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    b = (50 + 40 * np.sin((xx + shift_x) / 28.0) * np.cos((yy + shift_y) / 22.0)).clip(0, 255)
    g = (65 + 40 * np.cos((xx - shift_x * 0.7) / 34.0)).clip(0, 255)
    r = (60 + 35 * np.sin((yy + shift_y * 1.3) / 26.0)).clip(0, 255)
    frame = np.stack([b, g, r], axis=-1).astype(np.uint8)

    # Moving geometric objects crossing behind the screen-text zone
    cx = int((frame_idx * 9) % (w + 80)) - 40
    cy = int(h * 0.65 + 20 * np.sin(frame_idx * 0.15))
    cv2.circle(frame, (cx, cy), 32, (120, 160, 140), -1)
    cv2.circle(frame, (cx, cy), 32, (40, 50, 45), 2)

    rx = int((w - (frame_idx * 7) % (w + 100)))
    cv2.rectangle(frame, (rx, int(h * 0.15)), (rx + 55, int(h * 0.85)), (110, 95, 130), 3)
    return frame


def _render_text_layer(
    w: int,
    h: int,
    text: str,
    org: tuple[int, int],
    *,
    font_scale: float = 1.05,
    thickness: int = 2,
    fill_bgr: tuple[int, int, int] = (250, 250, 255),
    border_bgr: tuple[int, int, int] = (15, 15, 25),
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Render outlined text onto an RGB layer + alpha mask and return tight pixel bbox."""
    layer = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_DUPLEX

    # Outer border
    cv2.putText(layer, text, org, font, font_scale, border_bgr, thickness + 4, cv2.LINE_AA)
    cv2.putText(mask, text, org, font, font_scale, 255, thickness + 4, cv2.LINE_AA)
    # Inner fill
    cv2.putText(layer, text, org, font, font_scale, fill_bgr, thickness, cv2.LINE_AA)
    cv2.putText(mask, text, org, font, font_scale, 255, thickness, cv2.LINE_AA)

    ys, xs = np.where(mask > 10)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return layer, (mask.astype(np.float32) / 255.0), bbox


def _alpha_composite(
    bg: np.ndarray,
    fg: np.ndarray,
    fg_mask: np.ndarray,
    opacity: float,
) -> np.ndarray:
    """Blend ``fg`` onto ``bg`` with ``opacity`` in ``[0, 1]``."""
    if opacity <= 0.0:
        return bg.copy()
    a = np.clip(fg_mask * float(opacity), 0.0, 1.0)[:, :, None]
    out = bg.astype(np.float32) * (1.0 - a) + fg.astype(np.float32) * a
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _bbox_to_roi_norm(
    bbox: tuple[int, int, int, int],
    w: int,
    h: int,
    pad: int = 12,
) -> RoiNorm:
    x1 = max(0, bbox[0] - pad)
    y1 = max(0, bbox[1] - pad)
    x2 = min(w, bbox[2] + pad)
    y2 = min(h, bbox[3] + pad)
    return (x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h)


def _roi_iou(a: RoiNorm, b: RoiNorm) -> float:
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2]) * max(0.0, a[3])
    area_b = max(0.0, b[2]) * max(0.0, b[3])
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def _synthesize_video(
    path: Path,
    total_frames: int,
    w: int,
    h: int,
    frame_fn: Callable[[int], np.ndarray],
    *,
    fps: int = 24,
) -> Path:
    frames = [frame_fn(i) for i in range(total_frames)]
    return _write_mp4(path, frames, fps=fps)


# ---------------------------------------------------------------------------
# 1. VideoReader end-to-end tests
# ---------------------------------------------------------------------------

def test_video_reader_open_index_decode_crop_and_cache(tmp_path: Path) -> None:
    w, h, fps, n_frames = 320, 180, 24, 96
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        # Encode frame index visibly in color & center text so decode accuracy is verifiable
        img = np.full((h, w, 3), (i * 2 % 256, 40, 255 - (i * 2 % 256)), dtype=np.uint8)
        cv2.putText(img, f"F{i:03d}", (90, 105), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        frames.append(img)

    mp4_path = _write_mp4(
        tmp_path / "reader_test.mp4",
        frames,
        fps=fps,
        gop=12,
        colorspace=1,   # BT.709
        color_range=1,  # MPEG / TV
    )

    with VideoReader(mp4_path, max_cache_entries=4) as reader:
        info = reader.get_video_info()
        assert info.width == w
        assert info.height == h
        assert info.frame_count == n_frames
        assert abs(info.fps - 24.0) < 0.2
        assert info.duration_ms >= info.pts_ms_list[-1]
        assert info.is_vfr is False
        assert info.ycbcr_matrix == "TV.709"
        assert len(info.pts_ms_list) == n_frames
        assert info.pts_ms_list == sorted(info.pts_ms_list)

        # frame_to_ms <-> ms_to_frame roundtrip
        for idx in (0, 1, 15, 47, 95):
            ms = reader.frame_to_ms(idx)
            assert reader.ms_to_frame(ms) == idx

        # Single-seek sequential decode_window with ROI crop
        roi: RoiNorm = (0.25, 0.30, 0.50, 0.40)
        start_ms = reader.frame_to_ms(20)
        end_ms = reader.frame_to_ms(45)
        dec_frames, dec_pts, global_start = reader.decode_window(start_ms, end_ms, roi_norm=roi)

        assert global_start == 20
        assert len(dec_frames) == 26
        assert len(dec_pts) == 26
        assert dec_pts[0] == start_ms
        assert dec_pts[-1] == end_ms
        assert dec_frames[0].shape == (int(round(0.40 * h)), int(round(0.50 * w)), 3)
        assert dec_frames[0].dtype == np.uint8

        # Verify pixel content matches frame 20 vs frame 45 (B channel increases monotonically)
        mean_b_20 = float(np.mean(dec_frames[0][:, :, 0]))
        mean_b_45 = float(np.mean(dec_frames[-1][:, :, 0]))
        assert mean_b_45 > mean_b_20 + 25.0

        # Second call hits LRU cache cleanly
        dec_frames_2, dec_pts_2, global_start_2 = reader.decode_window(start_ms, end_ms, roi_norm=roi)
        assert global_start_2 == global_start
        assert dec_pts_2 == dec_pts
        assert len(dec_frames_2) == len(dec_frames)

        # crop_roi returns exact ROI shape and matches decoded window frame
        crop_30 = reader.crop_roi(30, roi)
        assert crop_30.shape == dec_frames[10].shape
        assert np.array_equal(crop_30, dec_frames[10])

        # Verify bounded LRU cache eviction (max_cache_entries=4)
        for k in range(6):
            s = reader.frame_to_ms(k * 10)
            e = reader.frame_to_ms(k * 10 + 5)
            reader.decode_window(s, e, roi_norm=roi)
        assert len(reader._cache) <= 4

        # Verify single-seek guarantee: at most 1 seek per uncached decode_window, 0 on cache hit
        seek_calls = 0
        orig_seek = reader._container.seek

        class _SeekCounterContainer:
            def __init__(self, inner):
                self._inner = inner

            def seek(self, *args, **kwargs):
                nonlocal seek_calls
                seek_calls += 1
                return orig_seek(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        orig_container = reader._container
        reader._container = _SeekCounterContainer(orig_container)  # type: ignore[assignment]
        try:
            reader.decode_window(reader.frame_to_ms(30), reader.frame_to_ms(70), roi_norm=roi)
            assert seek_calls == 1
            # Cached call must perform 0 seeks
            reader.decode_window(reader.frame_to_ms(30), reader.frame_to_ms(70), roi_norm=roi)
            assert seek_calls == 1
        finally:
            reader._container = orig_container

    # Color space mapping & VFR detection sanity checks
    assert _map_ycbcr_matrix(1, 1, 1920, 1080) == "TV.709"
    assert _map_ycbcr_matrix(1, 2, 1920, 1080) == "PC.709"
    assert _map_ycbcr_matrix(5, 1, 720, 480) == "TV.601"
    assert _map_ycbcr_matrix(6, 2, 720, 480) == "PC.601"
    assert _map_ycbcr_matrix(2, 0, 1280, 720) == "TV.709"
    assert _map_ycbcr_matrix(2, 0, 640, 480) == "TV.601"

    cfr_pts = [int(round(i * 1000.0 / 23.976)) for i in range(50)]
    vfr_pts = [0, 42, 83, 125, 250, 292, 333, 500, 542]
    assert _detect_vfr(cfr_pts, 23.976) is False
    assert _detect_vfr(vfr_pts, 24.0) is True


# ---------------------------------------------------------------------------
# 2. Hard-cut screen text on static & moving backgrounds
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("moving_bg", [False, True])
def test_hard_cut_static_and_moving_background(tmp_path: Path, moving_bg: bool) -> None:
    w, h, fps, total = 480, 270, 24, 120
    gt_start, gt_end = 32, 82  # inclusive ground-truth frame range
    anchor_global = 55

    static_bg = _make_static_bg(w, h)
    fg, fg_mask, bbox = _render_text_layer(w, h, "CHAPTER 01", (110, 210), font_scale=1.1)
    roi = _bbox_to_roi_norm(bbox, w, h, pad=14)

    def make_frame(i: int) -> np.ndarray:
        bg = _make_moving_bg_frame(w, h, i) if moving_bg else static_bg
        if gt_start <= i <= gt_end:
            return _alpha_composite(bg, fg, fg_mask, 1.0)
        return bg.copy()

    mp4_path = _synthesize_video(
        tmp_path / f"hardcut_{'moving' if moving_bg else 'static'}.mp4",
        total,
        w,
        h,
        make_frame,
        fps=fps,
    )

    aligner = CVAligner()
    assert isinstance(aligner, BaseAligner)

    with VideoReader(mp4_path) as reader:
        win_start_ms = reader.frame_to_ms(10)
        win_end_ms = reader.frame_to_ms(105)
        roi_frames, pts_ms, global_start = reader.decode_window(win_start_ms, win_end_ms, roi_norm=roi)

    local_anchor = anchor_global - global_start
    res = aligner.align(roi_frames, local_anchor, pts_ms, global_start_frame=global_start)

    assert abs(res.start_frame - gt_start) <= 1, f"start={res.start_frame}, gt={gt_start}"
    assert abs(res.end_frame - gt_end) <= 1, f"end={res.end_frame}, gt={gt_end}"
    # Verify Aegisub exclusive frame-midpoint rule (hard-cut end_ms strictly exceeds pts[end_frame])
    assert res.start_ms % 10 == 0
    assert res.end_ms % 10 == 0
    assert res.start_ms <= pts_ms[res.start_frame - global_start]
    assert res.end_ms > pts_ms[res.end_frame - global_start]
    assert res.hold_start_ms == res.start_ms
    assert res.hold_end_ms == res.end_ms
    assert res.fade_in_ms == 0
    assert res.fade_out_ms == 0
    assert "FADE_IN" not in res.flags
    assert "FADE_OUT" not in res.flags
    assert "CROSSFADE" not in res.flags
    assert "MOVE_SCALE" not in res.flags
    assert res.curve_start_frame == global_start
    assert len(res.alpha_curve) == len(roi_frames)
    assert res.engine_used == "cv"


# ---------------------------------------------------------------------------
# 3. Fade-in + Fade-out screen text
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("moving_bg", [False, True])
def test_fade_in_and_fade_out_detection(tmp_path: Path, moving_bg: bool) -> None:
    w, h, fps, total = 480, 270, 24, 140
    # Fade in: frame 24 (alpha=0) -> frame 36 (alpha=1) => 12 frames = 500ms
    # Hold: frames 36..84
    # Fade out: frame 84 (alpha=1) -> frame 96 (alpha=0) => 12 frames = 500ms
    gt_start = 24
    gt_hold_start = 36
    gt_hold_end = 84
    gt_end = 96
    anchor_global = 60

    static_bg = _make_static_bg(w, h)
    fg, fg_mask, bbox = _render_text_layer(w, h, "EPISODE 05", (115, 195), font_scale=1.15)
    roi = _bbox_to_roi_norm(bbox, w, h, pad=14)

    def opacity_at(i: int) -> float:
        if i <= gt_start or i >= gt_end:
            return 0.0
        if gt_start < i < gt_hold_start:
            return (i - gt_start) / float(gt_hold_start - gt_start)
        if gt_hold_start <= i <= gt_hold_end:
            return 1.0
        return (gt_end - i) / float(gt_end - gt_hold_end)

    def make_frame(i: int) -> np.ndarray:
        bg = _make_moving_bg_frame(w, h, i) if moving_bg else static_bg
        return _alpha_composite(bg, fg, fg_mask, opacity_at(i))

    mp4_path = _synthesize_video(
        tmp_path / f"fade_in_out_{'moving' if moving_bg else 'static'}.mp4",
        total,
        w,
        h,
        make_frame,
        fps=fps,
    )

    with VideoReader(mp4_path) as reader:
        win_start = reader.frame_to_ms(5)
        win_end = reader.frame_to_ms(125)
        roi_frames, pts_ms, global_start = reader.decode_window(win_start, win_end, roi_norm=roi)

    res = CVAligner().align(roi_frames, anchor_global - global_start, pts_ms, global_start_frame=global_start)

    assert "FADE_IN" in res.flags
    assert "FADE_OUT" in res.flags
    assert res.fade_in_ms > 0
    assert res.fade_out_ms > 0
    assert res.fade_in_ms % 50 == 0
    assert res.fade_out_ms % 50 == 0
    assert res.hold_start_ms - res.start_ms == res.fade_in_ms
    assert res.end_ms - res.hold_end_ms == res.fade_out_ms
    # True fade durations are ~500ms each; linear regression should be well within reasonable tolerance
    assert 300 <= res.fade_in_ms <= 700, f"fade_in_ms={res.fade_in_ms}"
    assert 300 <= res.fade_out_ms <= 700, f"fade_out_ms={res.fade_out_ms}"
    assert abs(res.start_frame - gt_start) <= 2, f"start={res.start_frame}, gt={gt_start}"
    assert abs(res.end_frame - gt_end) <= 2, f"end={res.end_frame}, gt={gt_end}"
    assert res.start_ms < res.hold_start_ms <= res.hold_end_ms < res.end_ms


def test_asymmetric_fade_in_hard_cut_out(tmp_path: Path) -> None:
    w, h, fps, total = 480, 270, 24, 110
    static_bg = _make_static_bg(w, h)
    fg, fg_mask, bbox = _render_text_layer(w, h, "PROLOGUE", (125, 195), font_scale=1.1)
    roi = _bbox_to_roi_norm(bbox, w, h, pad=14)

    def opacity_at(i: int) -> float:
        if i <= 20 or i > 75:
            return 0.0
        if i < 30:
            return (i - 20) / 10.0
        return 1.0

    mp4_path = _synthesize_video(
        tmp_path / "asym_fade.mp4",
        total,
        w,
        h,
        lambda i: _alpha_composite(static_bg, fg, fg_mask, opacity_at(i)),
        fps=fps,
    )
    with VideoReader(mp4_path) as reader:
        roi_frames, pts_ms, global_start = reader.decode_window(
            reader.frame_to_ms(0), reader.frame_to_ms(total - 1), roi_norm=roi
        )

    res = CVAligner().align(roi_frames, 50 - global_start, pts_ms, global_start_frame=global_start)
    assert "FADE_IN" in res.flags
    assert "FADE_OUT" not in res.flags
    assert res.fade_in_ms >= 50
    assert res.fade_in_ms % 50 == 0
    assert res.hold_start_ms - res.start_ms == res.fade_in_ms
    assert res.fade_out_ms == 0
    assert res.hold_end_ms == res.end_ms
    assert abs(res.start_frame - 20) <= 2
    assert abs(res.end_frame - 75) <= 1


def test_short_fade_in_uses_50ms_minimum_step(tmp_path: Path) -> None:
    w, h, fps, total = 480, 270, 24, 90
    static_bg = _make_static_bg(w, h)
    fg, fg_mask, bbox = _render_text_layer(w, h, "SHORT", (140, 195), font_scale=1.1)
    roi = _bbox_to_roi_norm(bbox, w, h, pad=14)

    # 3-frame fade in (~125ms): frames 21, 22, 23 linearly ramp up from 0 to 1
    def opacity_at(i: int) -> float:
        if i <= 20 or i > 60:
            return 0.0
        if i < 23:
            return (i - 20) / 3.0
        return 1.0

    mp4_path = _synthesize_video(
        tmp_path / "short_fade.mp4",
        total,
        w,
        h,
        lambda i: _alpha_composite(static_bg, fg, fg_mask, opacity_at(i)),
        fps=fps,
    )
    with VideoReader(mp4_path) as reader:
        roi_frames, pts_ms, global_start = reader.decode_window(
            reader.frame_to_ms(0), reader.frame_to_ms(total - 1), roi_norm=roi
        )

    res = CVAligner().align(roi_frames, 40 - global_start, pts_ms, global_start_frame=global_start)
    assert "FADE_IN" in res.flags
    assert res.fade_in_ms >= 50
    assert res.fade_in_ms % 50 == 0
    assert res.hold_start_ms - res.start_ms == res.fade_in_ms
    assert res.fade_out_ms == 0


# ---------------------------------------------------------------------------
# 4. Crossfade / same-position text swap detection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gradual_crossfade", [True, False])
def test_crossfade_and_same_position_text_swap(tmp_path: Path, gradual_crossfade: bool) -> None:
    w, h, fps, total = 480, 270, 24, 130
    static_bg = _make_static_bg(w, h)

    # Two distinct texts occupying the same ROI
    fg_a, mask_a, bbox_a = _render_text_layer(w, h, "TOKYO 1998", (100, 195), font_scale=1.1)
    fg_b, mask_b, bbox_b = _render_text_layer(w, h, "KYOTO 2024", (105, 195), font_scale=1.1)
    union_bbox = (
        min(bbox_a[0], bbox_b[0]),
        min(bbox_a[1], bbox_b[1]),
        max(bbox_a[2], bbox_b[2]),
        max(bbox_a[3], bbox_b[3]),
    )
    roi = _bbox_to_roi_norm(union_bbox, w, h, pad=14)

    # Text A: 20..52, crossfade/swap to Text B: 53..95 (or crossfade over 50..60)
    def make_frame(i: int) -> np.ndarray:
        if gradual_crossfade:
            if 20 <= i <= 50:
                return _alpha_composite(static_bg, fg_a, mask_a, 1.0)
            if 50 < i < 60:
                u = (i - 50) / 10.0
                # Blend A out and B in simultaneously
                img_a = _alpha_composite(static_bg, fg_a, mask_a, 1.0)
                img_b = _alpha_composite(static_bg, fg_b, mask_b, 1.0)
                return np.clip(
                    np.round(img_a.astype(np.float32) * (1.0 - u) + img_b.astype(np.float32) * u),
                    0,
                    255,
                ).astype(np.uint8)
            if 60 <= i <= 95:
                return _alpha_composite(static_bg, fg_b, mask_b, 1.0)
            return static_bg.copy()
        else:
            if 20 <= i <= 52:
                return _alpha_composite(static_bg, fg_a, mask_a, 1.0)
            if 53 <= i <= 95:
                return _alpha_composite(static_bg, fg_b, mask_b, 1.0)
            return static_bg.copy()

    mp4_path = _synthesize_video(
        tmp_path / f"swap_{'crossfade' if gradual_crossfade else 'hard'}.mp4",
        total,
        w,
        h,
        make_frame,
        fps=fps,
    )

    with VideoReader(mp4_path) as reader:
        roi_frames, pts_ms, global_start = reader.decode_window(
            reader.frame_to_ms(0), reader.frame_to_ms(total - 1), roi_norm=roi
        )

    # Anchor placed in Text A (frame 35)
    res = CVAligner().align(roi_frames, 35 - global_start, pts_ms, global_start_frame=global_start)

    assert "CROSSFADE" in res.flags
    assert abs(res.start_frame - 20) <= 1
    if gradual_crossfade:
        # Cleanly ends by the end of crossfade (~50..60), NOT merging into Text B (95)
        assert 49 <= res.end_frame <= 62, f"end_frame={res.end_frame}"
    else:
        # Clean hard-cut split right at Text A -> Text B boundary (frame 52)
        assert abs(res.end_frame - 52) <= 1, f"end_frame={res.end_frame}"


# ---------------------------------------------------------------------------
# 5. MOVE_SCALE detection
# ---------------------------------------------------------------------------

def test_move_scale_flag_on_sliding_text(tmp_path: Path) -> None:
    w, h, fps, total = 480, 270, 24, 90
    static_bg = _make_static_bg(w, h)
    # Wide ROI covering the whole slide path
    roi: RoiNorm = (0.10, 0.55, 0.80, 0.30)

    def make_frame(i: int) -> np.ndarray:
        if 20 <= i <= 65:
            # Slide right by 1.5 px/frame across the ROI
            x_org = int(80 + (i - 20) * 1.5)
            fg, mask, _ = _render_text_layer(w, h, "SLIDE", (x_org, 195), font_scale=1.0)
            return _alpha_composite(static_bg, fg, mask, 1.0)
        return static_bg.copy()

    mp4_path = _synthesize_video(tmp_path / "move_text.mp4", total, w, h, make_frame, fps=fps)
    with VideoReader(mp4_path) as reader:
        roi_frames, pts_ms, global_start = reader.decode_window(
            reader.frame_to_ms(0), reader.frame_to_ms(total - 1), roi_norm=roi
        )

    res = CVAligner().align(roi_frames, 40 - global_start, pts_ms, global_start_frame=global_start)
    assert "MOVE_SCALE" in res.flags


# ---------------------------------------------------------------------------
# 6. auto_locate_roi tests (rough +/-1s offset, pos_hint_norm, blank/noisy)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("offset_ms", [0, -1000, 1000])
def test_auto_locate_roi_with_rough_offset_and_end_to_end_align(
    tmp_path: Path, offset_ms: int
) -> None:
    w, h, fps = 480, 270, 24
    # 8 seconds = 192 frames; true text on screen from 2.5s (frame 60) to 5.5s (frame 132)
    total = 192
    gt_start, gt_end = 60, 132

    fg, mask, bbox = _render_text_layer(w, h, "SCREEN SIGN", (120, 210), font_scale=1.05)
    gt_roi = _bbox_to_roi_norm(bbox, w, h, pad=8)

    def make_frame(i: int) -> np.ndarray:
        bg = _make_moving_bg_frame(w, h, i)
        if gt_start <= i <= gt_end:
            return _alpha_composite(bg, fg, mask, 1.0)
        return bg

    mp4_path = _synthesize_video(
        tmp_path / f"auto_roi_offset_{offset_ms}.mp4", total, w, h, make_frame, fps=fps
    )

    with VideoReader(mp4_path) as reader:
        true_start_ms = reader.frame_to_ms(gt_start)
        true_end_ms = reader.frame_to_ms(gt_end)
        rough_start_ms = true_start_ms + offset_ms
        rough_end_ms = true_end_ms + offset_ms

        win_start = max(0, rough_start_ms - 2000)
        win_end = min(reader.get_video_info().duration_ms, rough_end_ms + 2000)
        win_frames, win_pts, global_start = reader.decode_window(win_start, win_end, roi_norm=None)

    roi_norm, anchor_idx, conf = auto_locate_roi(
        win_frames, win_pts, rough_start_ms, rough_end_ms, pos_hint_norm=None
    )

    assert roi_norm is not None
    assert conf >= 0.55, f"offset={offset_ms}, conf={conf}"
    iou = _roi_iou(roi_norm, gt_roi)
    assert iou >= 0.50, f"offset={offset_ms}, iou={iou:.3f}, pred={roi_norm}, gt={gt_roi}"

    # Verify full auto_locate_roi -> CVAligner pipeline hits P0 (+/-1 frame)
    rx, ry, rw, rh = roi_norm
    x1, y1 = int(round(rx * w)), int(round(ry * h))
    x2, y2 = int(round((rx + rw) * w)), int(round((ry + rh) * h))
    cropped = [f[y1:y2, x1:x2] for f in win_frames]
    res = CVAligner().align(cropped, anchor_idx, win_pts, global_start_frame=global_start)
    assert abs(res.start_frame - gt_start) <= 1, f"offset={offset_ms}, start={res.start_frame}, gt={gt_start}"
    assert abs(res.end_frame - gt_end) <= 1, f"offset={offset_ms}, end={res.end_frame}, gt={gt_end}"


def test_auto_locate_roi_pos_hint_disambiguates_two_texts(tmp_path: Path) -> None:
    w, h, fps, total = 480, 270, 24, 144
    gt_start, gt_end = 40, 100
    static_bg = _make_static_bg(w, h)

    # Top-left title AND bottom-right sign appearing simultaneously
    fg_top, mask_top, bbox_top = _render_text_layer(w, h, "TOP TITLE", (35, 65), font_scale=0.95)
    fg_bot, mask_bot, bbox_bot = _render_text_layer(w, h, "BOT SIGN", (255, 235), font_scale=0.95)
    roi_top = _bbox_to_roi_norm(bbox_top, w, h, pad=8)
    roi_bot = _bbox_to_roi_norm(bbox_bot, w, h, pad=8)

    def make_frame(i: int) -> np.ndarray:
        frame = static_bg.copy()
        if gt_start <= i <= gt_end:
            frame = _alpha_composite(frame, fg_top, mask_top, 1.0)
            frame = _alpha_composite(frame, fg_bot, mask_bot, 1.0)
        return frame

    mp4_path = _synthesize_video(tmp_path / "two_texts.mp4", total, w, h, make_frame, fps=fps)
    with VideoReader(mp4_path) as reader:
        win_frames, win_pts, _ = reader.decode_window(0, reader.get_video_info().duration_ms)
        rough_s = reader.frame_to_ms(gt_start) - 400
        rough_e = reader.frame_to_ms(gt_end) + 400

    # Hint near top-left
    hint_top = (roi_top[0] + 0.5 * roi_top[2], roi_top[1] + 0.5 * roi_top[3])
    pred_top, _, conf_top = auto_locate_roi(win_frames, win_pts, rough_s, rough_e, pos_hint_norm=hint_top)
    assert pred_top is not None
    assert conf_top >= 0.55
    assert _roi_iou(pred_top, roi_top) >= 0.50

    # Hint near bottom-right
    hint_bot = (roi_bot[0] + 0.5 * roi_bot[2], roi_bot[1] + 0.5 * roi_bot[3])
    pred_bot, _, conf_bot = auto_locate_roi(win_frames, win_pts, rough_s, rough_e, pos_hint_norm=hint_bot)
    assert pred_bot is not None
    assert conf_bot >= 0.55
    assert _roi_iou(pred_bot, roi_bot) >= 0.50


def test_auto_locate_roi_low_confidence_on_blank_and_noisy_videos(tmp_path: Path) -> None:
    w, h, fps, total = 320, 180, 24, 96

    # 1. Blank solid-color video
    blank_mp4 = _synthesize_video(
        tmp_path / "blank.mp4",
        total,
        w,
        h,
        lambda _: np.full((h, w, 3), (40, 45, 50), dtype=np.uint8),
        fps=fps,
    )
    with VideoReader(blank_mp4) as reader:
        frames, pts, _ = reader.decode_window(0, reader.get_video_info().duration_ms)
    roi_b, _, conf_b = auto_locate_roi(frames, pts, 1000, 2500)
    assert roi_b is None or conf_b < 0.45
    assert conf_b < 0.45

    # 2. Random per-frame noisy video (no persistent text)
    rng = np.random.default_rng(42)
    noisy_mp4 = _synthesize_video(
        tmp_path / "noisy.mp4",
        total,
        w,
        h,
        lambda _: rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8),
        fps=fps,
    )
    with VideoReader(noisy_mp4) as reader:
        n_frames, n_pts, _ = reader.decode_window(0, reader.get_video_info().duration_ms)
    _, _, conf_n = auto_locate_roi(n_frames, n_pts, 1000, 2500)
    assert conf_n < 0.45, f"noisy video confidence too high: {conf_n}"


# ---------------------------------------------------------------------------
# 7. Real-world hard-case stress tests (loose ROI, occlusion, scene cut)
# ---------------------------------------------------------------------------

def _make_high_contrast_checker_bg(w: int, h: int, tile: int = 16) -> np.ndarray:
    """High-contrast static checkerboard + architectural grid background."""
    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((xx // tile) + (yy // tile)) % 2).astype(np.uint8)
    bg = np.where(checker[:, :, None] == 1, np.uint8(185), np.uint8(55)).repeat(3, axis=2)
    # Add crisp architectural lines across the whole frame
    for x in range(0, w, 40):
        cv2.line(bg, (x, 0), (x, h - 1), (20, 25, 30), 2)
    for y in range(0, h, 36):
        cv2.line(bg, (0, y), (w - 1, y), (225, 220, 210), 2)
    return bg


def test_loose_roi_over_high_contrast_static_background(tmp_path: Path) -> None:
    """2.5x loose ROI over high-contrast checkerboard must NOT stretch to full window."""
    w, h, fps, total = 480, 270, 24, 140
    gt_start, gt_end = 42, 92
    anchor_global = 66

    checker_bg = _make_high_contrast_checker_bg(w, h, tile=14)
    fg, fg_mask, bbox = _render_text_layer(w, h, "ROOM 204", (165, 150), font_scale=0.85)
    bw = bbox[2] - bbox[0]
    bh = bbox[3] - bbox[1]
    # Expand bbox to ~2.5x width and ~2.5x height so static checkerboard dominates ROI energy
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    lx1 = max(0, int(round(cx - 1.25 * bw)))
    ly1 = max(0, int(round(cy - 1.25 * bh)))
    lx2 = min(w, int(round(cx + 1.25 * bw)))
    ly2 = min(h, int(round(cy + 1.25 * bh)))
    loose_roi: RoiNorm = (lx1 / w, ly1 / h, (lx2 - lx1) / w, (ly2 - ly1) / h)

    mp4_path = _synthesize_video(
        tmp_path / "loose_roi_checker.mp4",
        total,
        w,
        h,
        lambda i: _alpha_composite(checker_bg, fg, fg_mask, 1.0)
        if gt_start <= i <= gt_end
        else checker_bg.copy(),
        fps=fps,
    )

    with VideoReader(mp4_path) as reader:
        roi_frames, pts_ms, global_start = reader.decode_window(
            reader.frame_to_ms(0), reader.frame_to_ms(total - 1), roi_norm=loose_roi
        )

    res = CVAligner().align(
        roi_frames, anchor_global - global_start, pts_ms, global_start_frame=global_start
    )
    assert abs(res.start_frame - gt_start) <= 1, f"start={res.start_frame}, gt={gt_start}"
    assert abs(res.end_frame - gt_end) <= 1, f"end={res.end_frame}, gt={gt_end}"
    assert res.end_ms > pts_ms[res.end_frame - global_start]
    assert res.fade_in_ms == 0
    assert res.fade_out_ms == 0


def test_brief_moving_occlusion_does_not_truncate(tmp_path: Path) -> None:
    """A 4-frame moving bar occluding ~35% of the text must NOT prematurely truncate end_frame."""
    w, h, fps, total = 480, 270, 24, 130
    gt_start, gt_end = 25, 95
    anchor_global = 50

    static_bg = _make_static_bg(w, h)
    fg, fg_mask, bbox = _render_text_layer(w, h, "SIGN BOARD", (110, 195), font_scale=1.05)
    roi = _bbox_to_roi_norm(bbox, w, h, pad=14)
    bw = bbox[2] - bbox[0]

    def make_frame(i: int) -> np.ndarray:
        frame = (
            _alpha_composite(static_bg, fg, fg_mask, 1.0)
            if gt_start <= i <= gt_end
            else static_bg.copy()
        )
        # Brief 4-frame foreground occlusion (frames 70..73) covering ~35% of text width
        if 70 <= i <= 73:
            occ_w = int(0.35 * bw)
            occ_x = bbox[0] + int((i - 70) * 14)
            cv2.rectangle(
                frame,
                (occ_x, bbox[1] - 10),
                (occ_x + occ_w, bbox[3] + 10),
                (35, 30, 45),
                -1,
            )
        return frame

    mp4_path = _synthesize_video(tmp_path / "brief_occlusion.mp4", total, w, h, make_frame, fps=fps)
    with VideoReader(mp4_path) as reader:
        roi_frames, pts_ms, global_start = reader.decode_window(
            reader.frame_to_ms(0), reader.frame_to_ms(total - 1), roi_norm=roi
        )

    res = CVAligner().align(
        roi_frames, anchor_global - global_start, pts_ms, global_start_frame=global_start
    )
    assert abs(res.start_frame - gt_start) <= 1, f"start={res.start_frame}, gt={gt_start}"
    assert abs(res.end_frame - gt_end) <= 1, f"end={res.end_frame}, gt={gt_end}"
    assert res.end_ms > pts_ms[res.end_frame - global_start]


def test_background_scene_cut_while_text_stays_visible(tmp_path: Path) -> None:
    """A full background scene cut (Shot A -> Shot B) mid-subtitle must NOT split/truncate the text."""
    w, h, fps, total = 480, 270, 24, 130
    gt_start, gt_end = 24, 96
    scene_cut_frame = 60
    anchor_global = 42  # Anchor inside Shot A; text continues through Shot B up to frame 96

    # Shot A: warm dark room with horizontal architectural lines
    shot_a = np.full((h, w, 3), (30, 40, 75), dtype=np.uint8)
    for y in range(20, h, 28):
        cv2.line(shot_a, (0, y), (w - 1, y), (60, 85, 130), 2)
    cv2.rectangle(shot_a, (120, 120), (360, 240), (50, 70, 110), 3)

    # Shot B: bright cool outdoor sky with vertical pillars & diagonal stripes
    shot_b = np.full((h, w, 3), (205, 185, 145), dtype=np.uint8)
    for x in range(15, w, 32):
        cv2.line(shot_b, (x, 0), (x, h - 1), (130, 110, 80), 3)
    cv2.line(shot_b, (0, h - 1), (w - 1, 0), (95, 120, 100), 3)

    fg, fg_mask, bbox = _render_text_layer(w, h, "NEXT DAY", (130, 195), font_scale=1.1)
    roi = _bbox_to_roi_norm(bbox, w, h, pad=18)

    def make_frame(i: int) -> np.ndarray:
        bg = shot_a if i < scene_cut_frame else shot_b
        if gt_start <= i <= gt_end:
            return _alpha_composite(bg, fg, fg_mask, 1.0)
        return bg.copy()

    mp4_path = _synthesize_video(tmp_path / "scene_cut_mid_text.mp4", total, w, h, make_frame, fps=fps)
    with VideoReader(mp4_path) as reader:
        roi_frames, pts_ms, global_start = reader.decode_window(
            reader.frame_to_ms(0), reader.frame_to_ms(total - 1), roi_norm=roi
        )

    res = CVAligner().align(
        roi_frames, anchor_global - global_start, pts_ms, global_start_frame=global_start
    )
    assert abs(res.start_frame - gt_start) <= 1, f"start={res.start_frame}, gt={gt_start}"
    assert abs(res.end_frame - gt_end) <= 1, f"end={res.end_frame}, gt={gt_end}"
    assert res.end_ms > pts_ms[res.end_frame - global_start]
    assert "CROSSFADE" not in res.flags


def test_align_with_auto_expand_long_duration(tmp_path: Path) -> None:
    """Long-duration text spanning well beyond initial window must auto-expand on clipped sides."""
    from core.aligner import align_with_auto_expand

    w, h, fps, total = 320, 180, 10, 260  # 26s clip
    gt_start, gt_end = 30, 210  # 18s text (3.0s .. 21.0s)
    anchor_ms = 10_000  # 10.0s (frame 100); initial +/-3s covers [7s..13s], both sides clipped!

    bg = _make_static_bg(w, h)
    fg, fg_mask, bbox = _render_text_layer(w, h, "LONG TITLE", (60, 110), font_scale=0.8)
    roi = _bbox_to_roi_norm(bbox, w, h, pad=12)

    mp4_path = _synthesize_video(
        tmp_path / "long_duration.mp4",
        total,
        w,
        h,
        lambda i: _alpha_composite(bg, fg, fg_mask, 1.0) if gt_start <= i <= gt_end else bg.copy(),
        fps=fps,
    )

    with VideoReader(mp4_path) as reader:
        res, frames, pts_list, global_start = align_with_auto_expand(
            reader,
            roi,
            anchor_ms,
            CVAligner(),
            window_sec=3.0,
            max_window_sec=30.0,
        )

    assert res is not None
    assert frames and pts_list
    assert frames[0].ndim == 2  # fast luma ROI frames used
    assert abs(res.start_frame - gt_start) <= 1, f"start={res.start_frame}, gt={gt_start}"
    assert abs(res.end_frame - gt_end) <= 1, f"end={res.end_frame}, gt={gt_end}"
    assert global_start <= gt_start


def test_still_visible_to_right_edge_with_bg_shift_no_collapse() -> None:
    """Text remaining visible to window edge with a background shift must NOT collapse to 1 frame."""
    w, h = 240, 80
    total = 140
    gt_start = 45
    anchor = 80
    pts_ms = [int(round(i * 1000.0 / 30.0)) for i in range(total)]

    bg_a = np.full((h, w, 3), (45, 55, 65), dtype=np.uint8)
    for x in range(0, w, 24):
        cv2.line(bg_a, (x, 0), (x, h - 1), (80, 95, 110), 1)
    # Shifted background starting at frame 100 while the telop stays 100% visible (p_raw ~0.95+)
    bg_b = np.full((h, w, 3), (50, 60, 70), dtype=np.uint8)
    for y in range(0, h, 18):
        cv2.line(bg_b, (0, y), (w - 1, y), (110, 120, 130), 2)

    # Banner-backed variety-show telop matching real #016 where text edges remain strong (p_raw >= 0.92)
    fg = np.zeros((h, w, 3), dtype=np.uint8)
    fg_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(fg_mask, (24, 18), (216, 64), 255, -1)
    cv2.rectangle(fg, (24, 18), (216, 64), (20, 20, 180), -1)
    cv2.rectangle(fg, (24, 18), (216, 64), (255, 255, 255), 2)
    cv2.putText(fg, "STAY ON", (38, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)

    frames: list[np.ndarray] = []
    for i in range(total):
        bg = bg_a if i < 100 else bg_b
        if i >= gt_start:
            frames.append(_alpha_composite(bg, fg, fg_mask, 1.0))
        else:
            frames.append(bg.copy())

    res = CVAligner().align(frames, anchor, pts_ms, global_start_frame=0)
    assert abs(res.start_frame - gt_start) <= 1, f"start={res.start_frame}, gt={gt_start}"
    assert res.end_frame >= total - 2, f"end={res.end_frame} collapsed! expected near {total - 1}"


def test_fade_out_interrupted_by_hard_cut_no_overshoot() -> None:
    """A fade-out cut short by a hard cut (e.g. 1.0 -> 0.42 then 0.0) must not overshoot past the cut."""
    w, h = 240, 80
    total = 120
    gt_start = 20
    fade_start = 60
    last_visible = 79  # alpha drops linearly from 1.0 at 60 to 0.42 at 79, then hard-cuts to 0.0 at 80
    anchor = 40
    pts_ms = [int(round(i * 1000.0 / 30.0)) for i in range(total)]

    bg_a = np.full((h, w, 3), (90, 95, 105), dtype=np.uint8)
    bg_b = np.full((h, w, 3), (195, 195, 185), dtype=np.uint8)
    fg, fg_mask, _ = _render_text_layer(w, h, "CUT FADE", (25, 55), font_scale=1.0)

    frames: list[np.ndarray] = []
    for i in range(total):
        if i < gt_start:
            frames.append(bg_a.copy())
        elif i < fade_start:
            frames.append(_alpha_composite(bg_a, fg, fg_mask, 1.0))
        elif i <= last_visible:
            frac = (i - fade_start) / float(last_visible - fade_start)
            alpha = 1.0 - 0.58 * frac  # 1.00 -> 0.42
            frames.append(_alpha_composite(bg_a, fg, fg_mask, alpha))
        else:
            frames.append(bg_b.copy())

    res = CVAligner().align(frames, anchor, pts_ms, global_start_frame=0)
    assert abs(res.start_frame - gt_start) <= 1, f"start={res.start_frame}, gt={gt_start}"
    assert res.end_frame <= last_visible, f"end={res.end_frame} overshot hard cut at {last_visible}"
    assert abs(res.end_frame - last_visible) <= 1, f"end={res.end_frame}, expected {last_visible}"
    assert "FADE_OUT" in res.flags


