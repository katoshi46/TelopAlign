"""Unit tests for keyframe indexing, FrameLRUCache, and resident PyAV PreviewFrameBackend."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import av
import numpy as np

from core.frame_cache import (
    FrameLRUCache,
    PreviewFrameBackend,
    YUVFrame,
    extract_yuv420p_frame,
)
from core.video_io import VideoReader


def _make_synthetic_h264(
    path: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 24,
    total_frames: int = 120,
    keyint: int = 40,
    pix_fmt: str = "yuv420p",
) -> Path:
    container = av.open(str(path), mode="w")
    codec = "libx264"
    stream = container.add_stream(codec, rate=fps)
    stream.codec_context.width = width
    stream.codec_context.height = height
    stream.codec_context.pix_fmt = pix_fmt
    stream.codec_context.options = {
        "crf": "18",
        "preset": "ultrafast",
        "g": str(keyint),
        "keyint_min": str(keyint),
        "sc_threshold": "0",
    }

    for f in range(total_frames):
        luma = int(round(20 + (210.0 * f) / max(1, total_frames - 1)))
        frame = np.full((height, width, 3), luma, dtype=np.uint8)
        # Put a distinct frame-dependent vertical stripe so frames differ cleanly
        sx = (f * 3) % max(1, width - 8)
        frame[:, sx : sx + 8, 2] = 240
        vf = av.VideoFrame.from_ndarray(frame, format="bgr24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    return path


def _wait_for_frame(
    backend: PreviewFrameBackend,
    target_idx: int,
    received: list[YUVFrame],
    event: threading.Event,
    timeout: float = 5.0,
) -> YUVFrame:
    hit = backend.request_frame(target_idx)
    if hit is not None:
        return hit
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        remaining = max(0.01, deadline - time.monotonic())
        event.wait(timeout=remaining)
        event.clear()
        for f in reversed(received):
            if f.frame_idx == target_idx:
                return f
        cached = backend.cache.get(target_idx)
        if cached is not None:
            return cached
    raise AssertionError(f"Timed out waiting for decoded frame {target_idx}")


def test_video_reader_extracts_keyframe_indices(tmp_path: Path) -> None:
    vid = _make_synthetic_h264(tmp_path / "kf_sample.mp4", total_frames=120, keyint=40)
    with VideoReader(vid) as reader:
        info = reader.get_video_info()
    assert info.frame_count == 120
    assert 0 in info.keyframe_indices
    assert info.keyframe_indices == sorted(set(info.keyframe_indices))
    assert len(info.keyframe_indices) >= 2
    assert all(0 <= k < info.frame_count for k in info.keyframe_indices)


def test_frame_lru_cache_hits_misses_and_byte_eviction() -> None:
    def _dummy(idx: int) -> YUVFrame:
        # 1024*512 Y + 2*(512*256) UV = 786,432 bytes (~0.75 MB)
        return YUVFrame(
            frame_idx=idx,
            pts_ms=idx * 42,
            width=1024,
            height=512,
            y_plane=np.full((512, 1024), idx, dtype=np.uint8),
            u_plane=np.full((256, 512), 128, dtype=np.uint8),
            v_plane=np.full((256, 512), 128, dtype=np.uint8),
        )

    cache = FrameLRUCache(max_bytes=2 * 1024 * 1024)  # fits 2 frames, evicts on 3rd
    cache.put(_dummy(1))
    cache.put(_dummy(2))
    assert cache.get(1) is not None  # touch 1 so 2 is LRU
    cache.put(_dummy(3))  # must evict 2
    assert cache.contains(2) is False
    assert cache.contains(1) is True
    assert cache.contains(3) is True
    assert cache.get(999) is None
    st = cache.stats()
    assert st["frames"] == 2
    assert st["hits"] == 1
    assert st["misses"] == 1
    assert st["bytes"] <= st["max_bytes"]


def test_preview_backend_same_gop_forward_and_whole_gop_backward_cache(tmp_path: Path) -> None:
    vid = _make_synthetic_h264(tmp_path / "gop_sample.mp4", total_frames=120, keyint=40)
    with VideoReader(vid) as reader:
        info = reader.get_video_info()

    received: list[YUVFrame] = []
    ev = threading.Event()

    def _on_ready(frame: YUVFrame) -> None:
        received.append(frame)
        ev.set()

    backend = PreviewFrameBackend(info, max_bytes=128 * 1024 * 1024, on_frame_ready=_on_ready)
    try:
        # First decode at frame 5 (inside GOP 0)
        f5 = _wait_for_frame(backend, 5, received, ev)
        assert f5.frame_idx == 5
        seeks_after_first = backend.seek_count

        # Forward stepping inside same GOP (15, 25, 35) MUST NOT seek again!
        f15 = _wait_for_frame(backend, 15, received, ev)
        f25 = _wait_for_frame(backend, 25, received, ev)
        f35 = _wait_for_frame(backend, 35, received, ev)
        assert backend.seek_count == seeks_after_first

        # Verify monotonic brightness matches ground-truth synthetic encoding
        assert float(f5.y_plane.mean()) < float(f15.y_plane.mean()) < float(f25.y_plane.mean()) < float(f35.y_plane.mean())

        # Jump across GOP boundary to frame 95 (caches GOP frames 80..95) OR jump to frame 110 (caches 80..110)
        f110 = _wait_for_frame(backend, 110, received, ev)
        assert f110.frame_idx == 110
        seeks_before_back = backend.seek_count

        # Backward stepping inside GOP 2 (100, 90, 80) MUST hit the LRU cache immediately (0 extra seeks!)
        for back_idx in (100, 90, 80):
            hit = backend.request_frame(back_idx, direction_hint=-1)
            assert hit is not None, f"Expected frame {back_idx} to be cached from GOP decode"
            assert hit.frame_idx == back_idx
        assert backend.seek_count == seeks_before_back

        # Allow idle prefetch to populate ahead of last decoded frame without crashing
        time.sleep(0.18)
        assert backend.prefetch_count >= 0
    finally:
        backend.close()


def test_extract_yuv420p_reformats_non_420p_frame() -> None:
    rgb = np.full((64, 96, 3), (40, 120, 200), dtype=np.uint8)
    vf = av.VideoFrame.from_ndarray(rgb, format="bgr24")  # not yuv420p
    yuv = extract_yuv420p_frame(vf, frame_idx=7, pts_ms=292, ycbcr_matrix="TV.709")
    assert yuv.frame_idx == 7
    assert yuv.width == 96 and yuv.height == 64
    assert yuv.y_plane.shape == (64, 96)
    assert yuv.u_plane.shape == (32, 48)
    assert yuv.v_plane.shape == (32, 48)
    assert yuv.y_plane.flags.c_contiguous
    assert yuv.u_plane.flags.c_contiguous
    assert yuv.v_plane.flags.c_contiguous


def test_preview_backend_coalesces_burst_requests(tmp_path: Path) -> None:
    vid = _make_synthetic_h264(tmp_path / "burst_sample.mp4", total_frames=100, keyint=50)
    with VideoReader(vid) as reader:
        info = reader.get_video_info()

    received: list[YUVFrame] = []
    ev = threading.Event()
    backend = PreviewFrameBackend(
        info,
        max_bytes=64 * 1024 * 1024,
        on_frame_ready=lambda f: (received.append(f), ev.set()),
    )
    try:
        for idx in (10, 20, 30, 40, 50, 60, 70):
            backend.request_frame(idx, direction_hint=1)
        f70 = _wait_for_frame(backend, 70, received, ev)
        assert f70.frame_idx == 70
    finally:
        backend.close()


def test_pts_origin_normalization_and_luma_roi_window(tmp_path: Path) -> None:
    """Non-zero stream start PTS must normalize to 0ms across reader & PreviewFrameBackend."""
    import cv2

    vid = tmp_path / "nonzero_start.mp4"
    width, height, fps, total_frames = 320, 180, 30, 60
    container = av.open(str(vid), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.codec_context.width = width
    stream.codec_context.height = height
    stream.codec_context.pix_fmt = "yuv420p"
    stream.codec_context.options = {"crf": "18", "preset": "ultrafast", "g": "20", "sc_threshold": "0"}
    stream.time_base = stream.codec_context.time_base

    # Shift first frame PTS to 1 full frame (+1/30s = 33ms)
    offset_pts = 1
    for f in range(total_frames):
        img = np.full((height, width, 3), (30 + f * 2, 80, 150), dtype=np.uint8)
        cv2.rectangle(img, (40, 60), (200, 120), (240, 240, 240), -1)
        vf = av.VideoFrame.from_ndarray(img, format="bgr24")
        vf.pts = f + offset_pts
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()

    roi = (0.1, 0.25, 0.6, 0.5)
    with VideoReader(vid) as reader:
        info = reader.get_video_info()
        assert info.frame_count == total_frames
        assert info.pts_ms_list[0] == 0
        # Ensure round-trip of VideoInfo preserves pts_origin_ms
        from core.models import VideoInfo

        restored = VideoInfo.from_dict(info.to_dict())
        assert restored.pts_origin_ms == info.pts_origin_ms

        bgr_frames, bgr_pts, bgr_gs = reader.decode_window(0, 500, roi_norm=roi)
        luma_frames, luma_pts, luma_gs = reader.decode_roi_luma_window(0, 500, roi_norm=roi)
        assert bgr_gs == luma_gs == 0
        assert bgr_pts == luma_pts
        assert bgr_pts[0] == 0
        assert len(bgr_frames) == len(luma_frames) > 5
        assert luma_frames[0].ndim == 2
        assert luma_frames[0].dtype == np.uint8
        # Luma plane ROI (TV range) should strongly correlate with BGR->Gray (full range)
        gray_from_bgr = cv2.cvtColor(bgr_frames[0], cv2.COLOR_BGR2GRAY)
        assert luma_frames[0].shape == gray_from_bgr.shape
        corr = float(np.corrcoef(luma_frames[0].ravel(), gray_from_bgr.ravel())[0, 1])
        assert corr > 0.99

        # Ensure crop_roi still returns 3-channel BGR (never collides with luma cache)
        crop = reader.crop_roi(0, roi)
        assert crop.ndim == 3 and crop.shape[2] == 3

    received: list[YUVFrame] = []
    ev = threading.Event()
    backend = PreviewFrameBackend(
        info,
        max_bytes=32 * 1024 * 1024,
        on_frame_ready=lambda f: (received.append(f), ev.set()),
    )
    try:
        f0 = _wait_for_frame(backend, 0, received, ev)
        assert f0.frame_idx == 0
        assert f0.pts_ms == 0
    finally:
        backend.close()

