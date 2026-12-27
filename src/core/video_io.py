"""PyAV-based video reader with packet-header indexing, single-seek decode, and LRU cache."""

from __future__ import annotations

import bisect
import threading
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np

from .models import RoiNorm, VideoInfo

# AVColorSpace values (FFmpeg libavutil/pixfmt.h)
_AVCOL_SPC_RGB = 0
_AVCOL_SPC_BT709 = 1
_AVCOL_SPC_UNSPECIFIED = 2
_AVCOL_SPC_FCC = 4
_AVCOL_SPC_BT470BG = 5  # BT.601 PAL
_AVCOL_SPC_SMPTE170M = 6  # BT.601 NTSC
_AVCOL_SPC_SMPTE240M = 7
_AVCOL_SPC_BT2020_NCL = 9
_AVCOL_SPC_BT2020_CL = 10

# AVColorRange values
_AVCOL_RANGE_UNSPECIFIED = 0
_AVCOL_RANGE_MPEG = 1  # TV / limited
_AVCOL_RANGE_JPEG = 2  # PC / full


def _map_ycbcr_matrix(
    colorspace: int | None,
    color_range: int | None,
    width: int,
    height: int,
) -> str:
    """Map FFmpeg/PyAV color space and range to an ASS ``YCbCr Matrix`` header value."""
    range_prefix = "PC" if color_range == _AVCOL_RANGE_JPEG else "TV"

    if colorspace == _AVCOL_SPC_BT709:
        matrix_suffix = "709"
    elif colorspace in (_AVCOL_SPC_BT470BG, _AVCOL_SPC_SMPTE170M):
        matrix_suffix = "601"
    elif colorspace == _AVCOL_SPC_FCC:
        matrix_suffix = "FCC"
    elif colorspace == _AVCOL_SPC_SMPTE240M:
        matrix_suffix = "240M"
    elif colorspace in (_AVCOL_SPC_BT2020_NCL, _AVCOL_SPC_BT2020_CL):
        matrix_suffix = "709"
    else:
        # Unspecified / RGB fallback by resolution (HD -> 709, SD -> 601)
        matrix_suffix = "709" if (height >= 720 or width >= 1280) else "601"

    return f"{range_prefix}.{matrix_suffix}"


def _roi_norm_to_pixels(
    roi_norm: RoiNorm,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Convert normalized ``(x, y, w, h)`` in ``[0, 1]`` to valid pixel box ``(x1, y1, x2, y2)``."""
    rx, ry, rw, rh = (float(v) for v in roi_norm)
    rx = min(max(rx, 0.0), 1.0)
    ry = min(max(ry, 0.0), 1.0)
    rw = min(max(rw, 0.0), 1.0 - rx)
    rh = min(max(rh, 0.0), 1.0 - ry)

    x1 = int(round(rx * width))
    y1 = int(round(ry * height))
    x2 = int(round((rx + rw) * width))
    y2 = int(round((ry + rh) * height))

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return (x1, y1, x2, y2)


def _detect_vfr(pts_ms_list: list[int], fps: float) -> bool:
    """Detect variable frame rate from sorted presentation timestamps."""
    if len(pts_ms_list) < 4:
        return False
    diffs = np.diff(np.asarray(pts_ms_list, dtype=np.float64))
    positive_diffs = diffs[diffs > 0]
    if positive_diffs.size < 3:
        return False
    expected_dt = 1000.0 / fps if fps > 0 else float(np.median(positive_diffs))
    ref_dt = float(np.median(positive_diffs))
    if ref_dt <= 0:
        return False
    # Allow integer ms rounding jitter (+/- 2-3 ms for 23.976 / 29.97 fps)
    tol = max(4.0, 0.15 * max(ref_dt, expected_dt))
    max_dev = float(np.max(np.abs(positive_diffs - ref_dt)))
    return max_dev > tol


def _estimate_cache_bytes(frames: list[np.ndarray]) -> int:
    return sum(int(f.nbytes) for f in frames)


def _extract_luma_roi(
    frame: av.VideoFrame,
    roi_px: tuple[int, int, int, int],
) -> np.ndarray:
    """Extract a contiguous 2D uint8 grayscale ROI directly from the Y plane when possible."""
    x1, y1, x2, y2 = roi_px
    fmt_name = getattr(getattr(frame, "format", None), "name", "")
    if fmt_name in (
        "yuv420p",
        "yuvj420p",
        "yuv422p",
        "yuv444p",
        "nv12",
        "nv21",
        "gray",
    ):
        plane = frame.planes[0]
        h = int(plane.height)
        stride = int(plane.line_size)
        raw = np.frombuffer(plane, dtype=np.uint8)
        if raw.size >= y2 * stride and stride >= x2 and h >= y2:
            return np.ascontiguousarray(raw[: h * stride].reshape(h, stride)[y1:y2, x1:x2])
    gray = frame.to_ndarray(format="gray")
    return np.ascontiguousarray(gray[y1:y2, x1:x2])


class VideoReader:
    """Thread-safe PyAV video reader with packet-header PTS indexing and single-seek window decode."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_cache_entries: int = 16,
        max_cache_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        self._info: VideoInfo | None = None
        self._container: av.container.InputContainer | None = None
        self._stream: av.video.stream.VideoStream | None = None
        self._time_base: Fraction = Fraction(1, 1000)
        self._pts_origin_ms: int = 0
        self._lock = threading.RLock()

        self._max_cache_entries = max(1, int(max_cache_entries))
        self._max_cache_bytes = max(1024 * 1024, int(max_cache_bytes))
        self._cache: OrderedDict[
            tuple[int, int, tuple[int, int, int, int] | None, str],
            tuple[list[np.ndarray], list[int], int, int],
        ] = OrderedDict()
        self._cache_bytes: int = 0

    def __enter__(self) -> VideoReader:
        if self._info is None and self.path is not None:
            self.open(self.path)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _require_open(self) -> tuple[VideoInfo, av.container.InputContainer, av.video.stream.VideoStream]:
        if self._info is None or self._container is None or self._stream is None:
            if self.path is not None and self._info is None:
                self.open(self.path)
            else:
                raise RuntimeError("VideoReader is not opened. Call open(path) first.")
        assert self._info is not None
        assert self._container is not None
        assert self._stream is not None
        return self._info, self._container, self._stream

    def open(self, path: str | Path) -> VideoInfo:
        """Open video, scan packet headers (fallback to decode if needed), and build PTS index."""
        with self._lock:
            self.close()
            target = Path(path)
            if not target.is_file():
                raise FileNotFoundError(f"Video file not found: {target}")

            container = av.open(str(target))
            try:
                if not container.streams.video:
                    raise ValueError(f"No video stream found in: {target}")
                stream = container.streams.video[0]
                cctx = stream.codec_context
                try:
                    cctx.thread_type = "AUTO"
                except Exception:
                    pass
                time_base = stream.time_base or Fraction(1, 1000)

                width = int(getattr(cctx, "width", 0) or 0)
                height = int(getattr(cctx, "height", 0) or 0)

                fps = self._extract_fps(stream)
                pts_ms_list, keyframe_indices, pts_origin_ms = self._scan_packet_pts(
                    container, stream, time_base
                )

                # Clean fallback to decode scan if packet headers lacked valid PTS
                if not pts_ms_list:
                    (
                        pts_ms_list,
                        keyframe_indices,
                        width,
                        height,
                        pts_origin_ms,
                    ) = self._fallback_decode_pts(
                        container, stream, time_base, fps, width, height
                    )

                # Refresh dimensions from codec context if still missing
                if width <= 0 or height <= 0:
                    width = int(getattr(cctx, "width", 0) or 0)
                    height = int(getattr(cctx, "height", 0) or 0)

                frame_count = len(pts_ms_list)

                # Refine FPS from PTS span if stream header rate was absent
                if (fps <= 0.0) and frame_count >= 2:
                    span_ms = pts_ms_list[-1] - pts_ms_list[0]
                    if span_ms > 0:
                        fps = (frame_count - 1) * 1000.0 / span_ms
                if fps <= 0.0:
                    fps = 23.976

                duration_ms = self._extract_duration_ms(
                    container, stream, time_base, pts_ms_list, fps
                )
                is_vfr = _detect_vfr(pts_ms_list, fps)

                colorspace = getattr(cctx, "colorspace", None)
                color_range = getattr(cctx, "color_range", None)
                ycbcr_matrix = _map_ycbcr_matrix(
                    int(colorspace) if colorspace is not None else None,
                    int(color_range) if color_range is not None else None,
                    width,
                    height,
                )

                info = VideoInfo(
                    path=str(target),
                    width=width,
                    height=height,
                    fps=float(fps),
                    frame_count=frame_count,
                    duration_ms=duration_ms,
                    ycbcr_matrix=ycbcr_matrix,
                    is_vfr=is_vfr,
                    pts_ms_list=pts_ms_list,
                    keyframe_indices=keyframe_indices,
                    pts_origin_ms=pts_origin_ms,
                )
            except Exception:
                container.close()
                raise

            self.path = target
            self._container = container
            self._stream = stream
            self._time_base = time_base
            self._pts_origin_ms = pts_origin_ms
            self._info = info
            return info

    @staticmethod
    def _extract_fps(stream: av.video.stream.VideoStream) -> float:
        for attr in ("average_rate", "guessed_rate", "base_rate"):
            rate = getattr(stream, attr, None)
            if rate is not None:
                try:
                    val = float(rate)
                    if val > 0.0:
                        return val
                except (TypeError, ValueError, ZeroDivisionError):
                    continue
        return 0.0

    @staticmethod
    def _scan_packet_pts(
        container: av.container.InputContainer,
        stream: av.video.stream.VideoStream,
        time_base: Fraction,
    ) -> tuple[list[int], list[int], int]:
        pairs: list[tuple[int, bool]] = []
        missing_pts = 0
        total_packets = 0

        for packet in container.demux(stream):
            if packet.dts is None and packet.pts is None:
                continue
            if getattr(packet, "size", 0) == 0:
                continue
            total_packets += 1
            raw_ts = packet.pts if packet.pts is not None else packet.dts
            if raw_ts is None:
                missing_pts += 1
                continue
            pkt_tb = packet.time_base or time_base
            pts_ms = int(round(float(raw_ts * pkt_tb) * 1000.0))
            pairs.append((pts_ms, bool(packet.is_keyframe)))

        if total_packets > 0 and missing_pts > 0 and len(pairs) < total_packets:
            return [], [], 0
        pairs.sort(key=lambda item: item[0])
        pts_origin_ms = pairs[0][0] if pairs else 0
        pts_ms_list = [p - pts_origin_ms for p, _ in pairs]
        keyframe_indices = [idx for idx, (_, is_kf) in enumerate(pairs) if is_kf]
        return pts_ms_list, keyframe_indices, pts_origin_ms

    @staticmethod
    def _fallback_decode_pts(
        container: av.container.InputContainer,
        stream: av.video.stream.VideoStream,
        time_base: Fraction,
        fps: float,
        width: int,
        height: int,
    ) -> tuple[list[int], list[int], int, int, int]:
        try:
            container.seek(0, backward=True, any_frame=False, stream=stream)
        except av.AVError:
            container.seek(0)

        pairs: list[tuple[int, bool]] = []
        step_ms = 1000.0 / fps if fps > 0 else 1000.0 / 23.976
        idx = 0
        for frame in container.decode(stream):
            if width <= 0:
                width = int(frame.width)
            if height <= 0:
                height = int(frame.height)
            if frame.pts is not None:
                tb = frame.time_base or time_base
                pts_ms = int(round(float(frame.pts * tb) * 1000.0))
            else:
                pts_ms = int(round(idx * step_ms))
            pairs.append((pts_ms, bool(getattr(frame, "key_frame", False))))
            idx += 1

        pairs.sort(key=lambda item: item[0])
        pts_origin_ms = pairs[0][0] if pairs else 0
        pts_ms_list = [p - pts_origin_ms for p, _ in pairs]
        keyframe_indices = [i for i, (_, is_kf) in enumerate(pairs) if is_kf]
        return pts_ms_list, keyframe_indices, width, height, pts_origin_ms

    @staticmethod
    def _extract_duration_ms(
        container: av.container.InputContainer,
        stream: av.video.stream.VideoStream,
        time_base: Fraction,
        pts_ms_list: list[int],
        fps: float,
    ) -> int:
        dur_ms = 0
        if stream.duration is not None and stream.duration > 0:
            dur_ms = int(round(float(stream.duration * time_base) * 1000.0))
        elif container.duration is not None and container.duration > 0:
            dur_ms = int(round(container.duration / 1000.0))

        if pts_ms_list:
            frame_dur = int(round(1000.0 / fps)) if fps > 0 else 42
            est_end = pts_ms_list[-1] + frame_dur
            if dur_ms <= 0:
                dur_ms = est_end
            else:
                dur_ms = max(dur_ms, pts_ms_list[-1])
        return max(0, dur_ms)

    def get_video_info(self) -> VideoInfo:
        """Return metadata and PTS index for the currently opened video."""
        with self._lock:
            info, _, _ = self._require_open()
            return info

    def frame_to_ms(self, frame_idx: int) -> int:
        """Convert global frame index to presentation timestamp in milliseconds."""
        with self._lock:
            info, _, _ = self._require_open()
            if not info.pts_ms_list:
                raise ValueError("Video has no indexed frames.")
            clamped = max(0, min(int(frame_idx), len(info.pts_ms_list) - 1))
            return info.pts_ms_list[clamped]

    def ms_to_frame(self, pts_ms: int) -> int:
        """Convert presentation timestamp (ms) to the nearest global frame index."""
        with self._lock:
            info, _, _ = self._require_open()
            pts = info.pts_ms_list
            if not pts:
                raise ValueError("Video has no indexed frames.")
            target = int(pts_ms)
            pos = bisect.bisect_left(pts, target)
            if pos <= 0:
                return 0
            if pos >= len(pts):
                return len(pts) - 1
            before = pts[pos - 1]
            after = pts[pos]
            if abs(target - before) <= abs(after - target):
                return pos - 1
            return pos

    def _cache_get(
        self,
        key: tuple[int, int, tuple[int, int, int, int] | None, str],
    ) -> tuple[list[np.ndarray], list[int], int] | None:
        entry = self._cache.get(key)
        if entry is None:
            return None
        self._cache.move_to_end(key)
        frames, pts_list, start_frame, _ = entry
        return (list(frames), list(pts_list), start_frame)

    def _cache_put(
        self,
        key: tuple[int, int, tuple[int, int, int, int] | None, str],
        frames: list[np.ndarray],
        pts_list: list[int],
        start_frame: int,
    ) -> None:
        nbytes = _estimate_cache_bytes(frames)
        if nbytes > self._max_cache_bytes:
            return
        if key in self._cache:
            _, _, _, old_bytes = self._cache.pop(key)
            self._cache_bytes -= old_bytes

        self._cache[key] = (list(frames), list(pts_list), start_frame, nbytes)
        self._cache_bytes += nbytes

        while (
            len(self._cache) > self._max_cache_entries
            or self._cache_bytes > self._max_cache_bytes
        ) and self._cache:
            _, (_, _, _, evicted_bytes) = self._cache.popitem(last=False)
            self._cache_bytes -= evicted_bytes

    def _find_frame_in_cache(
        self,
        frame_idx: int,
        roi_px: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        """Check if any cached BGR window already holds ``frame_idx`` (exact ROI or full frame)."""
        x1, y1, x2, y2 = roi_px
        for key in reversed(self._cache):
            c_start, c_end, c_roi, c_mode = key
            if c_mode != "bgr":
                continue
            if c_start <= frame_idx <= c_end:
                frames, _, global_start, _ = self._cache[key]
                local_idx = frame_idx - global_start
                if 0 <= local_idx < len(frames):
                    if c_roi == roi_px:
                        self._cache.move_to_end(key)
                        return frames[local_idx].copy()
                    if c_roi is None:
                        self._cache.move_to_end(key)
                        return frames[local_idx][y1:y2, x1:x2].copy()
        return None

    def _decode_window_impl(
        self,
        start_ms: int,
        end_ms: int,
        roi_norm: RoiNorm | None,
        *,
        luma_only: bool,
    ) -> tuple[list[np.ndarray], list[int], int]:
        """Single backward seek + ONE forward sequential decode pass over ``[start_ms, end_ms]``."""
        with self._lock:
            info, container, stream = self._require_open()
            pts_index = info.pts_ms_list
            if not pts_index:
                return ([], [], 0)

            s_ms = int(start_ms)
            e_ms = max(s_ms, int(end_ms))

            start_idx = bisect.bisect_left(pts_index, s_ms)
            end_idx = bisect.bisect_right(pts_index, e_ms) - 1

            if start_idx >= len(pts_index):
                start_idx = len(pts_index) - 1
            if end_idx < start_idx:
                nearest = self.ms_to_frame((s_ms + e_ms) // 2)
                start_idx = nearest
                end_idx = nearest
            end_idx = min(end_idx, len(pts_index) - 1)

            roi_px = (
                _roi_norm_to_pixels(roi_norm, info.width, info.height)
                if roi_norm is not None
                else None
            )

            mode = "luma" if luma_only else "bgr"
            cache_key = (start_idx, end_idx, roi_px, mode)
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached

            target_start_ms = pts_index[start_idx]
            target_end_ms = pts_index[end_idx]
            min_pts_ms = pts_index[0]
            expected_count = end_idx - start_idx + 1
            tb_float = float(self._time_base)
            step_ms = 1000.0 / info.fps if info.fps > 0 else 42.0
            full_roi = (0, 0, info.width, info.height)

            def _run_decode_pass(
                seek_target_ms: int,
                *,
                allow_early_abort: bool,
            ) -> tuple[list[np.ndarray], list[int], int | None]:
                raw_seek_ms = seek_target_ms + self._pts_origin_ms
                if tb_float > 0:
                    seek_ts = int(raw_seek_ms / 1000.0 / tb_float)
                else:
                    seek_ts = 0
                if stream.start_time is not None and seek_target_ms <= min_pts_ms:
                    seek_ts = min(seek_ts, int(stream.start_time))

                try:
                    container.seek(seek_ts, backward=True, any_frame=False, stream=stream)
                except av.AVError:
                    fallback_ts = int(stream.start_time) if stream.start_time is not None else 0
                    try:
                        container.seek(fallback_ts, backward=True, any_frame=False, stream=stream)
                    except av.AVError:
                        container.seek(0, backward=True, any_frame=False)

                frames_acc: list[np.ndarray] = []
                pts_acc: list[int] = []
                first_ms: int | None = None
                fallback_idx = 0

                # ONE forward sequential decode pass up to target_end_ms
                for frame in container.decode(stream):
                    if frame.pts is not None:
                        tb = frame.time_base or self._time_base
                        f_pts_ms = int(round(float(frame.pts * tb) * 1000.0)) - self._pts_origin_ms
                    else:
                        f_pts_ms = int(round(min_pts_ms + fallback_idx * step_ms))
                    fallback_idx += 1

                    if first_ms is None:
                        first_ms = f_pts_ms
                        if allow_early_abort and first_ms > target_start_ms + 1:
                            return [], [], first_ms

                    if f_pts_ms < target_start_ms - 1:
                        continue
                    if f_pts_ms > target_end_ms + 1 and len(frames_acc) > 0:
                        break

                    if luma_only:
                        arr = _extract_luma_roi(frame, roi_px if roi_px is not None else full_roi)
                    else:
                        bgr = frame.to_ndarray(format="bgr24")
                        if roi_px is not None:
                            x1, y1, x2, y2 = roi_px
                            bgr = bgr[y1:y2, x1:x2].copy()
                        arr = bgr

                    frames_acc.append(arr)
                    pts_acc.append(f_pts_ms)

                    if f_pts_ms >= target_end_ms and len(frames_acc) >= expected_count:
                        break

                return frames_acc, pts_acc, first_ms

            # Single backward seek with generous 500ms preroll; retry once with larger offset if keyframe overshot
            initial_seek_ms = max(min_pts_ms, target_start_ms - 500) if start_idx > 0 else min_pts_ms
            can_retry = initial_seek_ms > min_pts_ms
            frames_out, pts_out, first_decoded_ms = _run_decode_pass(
                initial_seek_ms, allow_early_abort=can_retry
            )

            if can_retry and first_decoded_ms is not None and first_decoded_ms > target_start_ms + 1:
                retry_seek_ms = max(min_pts_ms, target_start_ms - 3000)
                if retry_seek_ms >= initial_seek_ms:
                    retry_seek_ms = min_pts_ms
                can_retry_final = retry_seek_ms > min_pts_ms
                frames_out, pts_out, first_decoded_ms = _run_decode_pass(
                    retry_seek_ms, allow_early_abort=can_retry_final
                )
                if can_retry_final and first_decoded_ms is not None and first_decoded_ms > target_start_ms + 1:
                    frames_out, pts_out, _ = _run_decode_pass(
                        min_pts_ms, allow_early_abort=False
                    )

            global_start_frame = self.ms_to_frame(pts_out[0]) if pts_out else start_idx
            self._cache_put(cache_key, frames_out, pts_out, global_start_frame)
            return (list(frames_out), list(pts_out), global_start_frame)

    def decode_window(
        self,
        start_ms: int,
        end_ms: int,
        roi_norm: RoiNorm | None = None,
    ) -> tuple[list[np.ndarray], list[int], int]:
        """Single backward seek + ONE forward sequential decode pass over ``[start_ms, end_ms]``.

        If ``roi_norm`` is provided, each decoded frame is cropped immediately to BGR ROI.
        Returns ``(frames_bgr, pts_ms_list, global_start_frame)``.
        """
        return self._decode_window_impl(start_ms, end_ms, roi_norm, luma_only=False)

    def decode_roi_luma_window(
        self,
        start_ms: int,
        end_ms: int,
        roi_norm: RoiNorm,
    ) -> tuple[list[np.ndarray], list[int], int]:
        """Decode ``[start_ms, end_ms]`` extracting only the 2D uint8 Y-plane ROI.

        Avoids full-frame YUV->BGR conversion and reduces RAM usage by ~3x for alignment.
        Returns ``(frames_gray, pts_ms_list, global_start_frame)``.
        """
        return self._decode_window_impl(start_ms, end_ms, roi_norm, luma_only=True)

    def crop_roi(self, frame_idx: int, roi_norm: RoiNorm) -> np.ndarray:
        """Extract an original-resolution cropped BGR numpy image for ``frame_idx``."""
        with self._lock:
            info, _, _ = self._require_open()
            if not info.pts_ms_list:
                raise ValueError("Video has no indexed frames.")
            clamped = max(0, min(int(frame_idx), len(info.pts_ms_list) - 1))
            roi_px = _roi_norm_to_pixels(roi_norm, info.width, info.height)

            cached = self._find_frame_in_cache(clamped, roi_px)
            if cached is not None:
                return cached

            target_ms = info.pts_ms_list[clamped]
            frames, _, _ = self.decode_window(target_ms, target_ms, roi_norm=roi_norm)
            if not frames:
                raise RuntimeError(f"Failed to decode frame {clamped} at {target_ms}ms.")
            return frames[0].copy()

    def close(self) -> None:
        """Release underlying container handles and caches."""
        with self._lock:
            if self._container is not None:
                try:
                    self._container.close()
                except Exception:
                    pass
                self._container = None
            self._stream = None
            self._info = None
            self._pts_origin_ms = 0
            self._cache.clear()
            self._cache_bytes = 0
