"""Resident PyAV paused-state preview decoder with byte-bounded YUV420P LRU cache."""

from __future__ import annotations

import bisect
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np

from .models import VideoInfo

_SEQUENTIAL_FORWARD_MAX_GAP = 48
_BACKWARD_GOP_CACHE_SPAN = 220
_IDLE_PREFETCH_WAIT_SEC = 0.05
_IDLE_PREFETCH_FRAMES = 24
_DEFAULT_MAX_BYTES = 400 * 1024 * 1024


@dataclass(slots=True)
class YUVFrame:
    """Contiguous YUV420P planar frame stored in CPU memory for direct GLSL upload."""

    frame_idx: int
    pts_ms: int
    width: int
    height: int
    y_plane: np.ndarray
    u_plane: np.ndarray
    v_plane: np.ndarray
    ycbcr_matrix: str = "TV.709"

    @property
    def nbytes(self) -> int:
        return int(self.y_plane.nbytes + self.u_plane.nbytes + self.v_plane.nbytes)


def _copy_plane_tight(plane: Any) -> np.ndarray:
    """Copy a PyAV plane into a tightly packed C-contiguous uint8 2D array."""
    h = int(plane.height)
    w = int(plane.width)
    stride = int(plane.line_size)
    raw = np.frombuffer(plane, dtype=np.uint8)
    expected = h * stride
    if raw.size < expected:
        usable_h = raw.size // max(1, stride)
        arr = raw[: usable_h * stride].reshape(usable_h, stride)[:, :w].copy()
        if usable_h < h:
            padded = np.zeros((h, w), dtype=np.uint8)
            padded[:usable_h, :] = arr
            return padded
        return arr
    return np.ascontiguousarray(raw[:expected].reshape(h, stride)[:, :w])


def extract_yuv420p_frame(
    av_frame: Any,
    frame_idx: int,
    pts_ms: int,
    ycbcr_matrix: str = "TV.709",
) -> YUVFrame:
    """Convert any decoded PyAV VideoFrame to a tightly packed ``YUVFrame`` (yuv420p)."""
    fmt_name = getattr(getattr(av_frame, "format", None), "name", "")
    matrix = ycbcr_matrix or "TV.709"
    if fmt_name == "yuvj420p":
        if matrix.startswith("TV."):
            matrix = "PC." + matrix[3:]
    elif fmt_name != "yuv420p":
        av_frame = av_frame.reformat(format="yuv420p")

    planes = av_frame.planes
    y_arr = _copy_plane_tight(planes[0])
    u_arr = _copy_plane_tight(planes[1])
    v_arr = _copy_plane_tight(planes[2])
    return YUVFrame(
        frame_idx=int(frame_idx),
        pts_ms=int(pts_ms),
        width=int(av_frame.width),
        height=int(av_frame.height),
        y_plane=y_arr,
        u_plane=u_arr,
        v_plane=v_arr,
        ycbcr_matrix=matrix,
    )


class FrameLRUCache:
    """Thread-safe byte-bounded LRU cache for ``YUVFrame`` objects."""

    def __init__(self, max_bytes: int = _DEFAULT_MAX_BYTES) -> None:
        self._lock = threading.RLock()
        self._max_bytes = max(1 * 1024 * 1024, int(max_bytes))
        self._entries: OrderedDict[int, YUVFrame] = OrderedDict()
        self._current_bytes: int = 0
        self._hits: int = 0
        self._misses: int = 0

    def get(self, frame_idx: int) -> YUVFrame | None:
        key = int(frame_idx)
        with self._lock:
            frame = self._entries.get(key)
            if frame is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return frame

    def put(self, frame: YUVFrame) -> None:
        nbytes = frame.nbytes
        if nbytes <= 0:
            return
        with self._lock:
            if nbytes > self._max_bytes:
                return
            key = int(frame.frame_idx)
            old = self._entries.pop(key, None)
            if old is not None:
                self._current_bytes -= old.nbytes
            self._entries[key] = frame
            self._current_bytes += nbytes
            self._evict_locked()

    def contains(self, frame_idx: int) -> bool:
        with self._lock:
            return int(frame_idx) in self._entries

    def set_max_bytes(self, max_bytes: int) -> None:
        with self._lock:
            self._max_bytes = max(1 * 1024 * 1024, int(max_bytes))
            self._evict_locked()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._current_bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "frames": len(self._entries),
                "bytes": self._current_bytes,
                "max_bytes": self._max_bytes,
                "hits": self._hits,
                "misses": self._misses,
            }

    def _evict_locked(self) -> None:
        while self._current_bytes > self._max_bytes and self._entries:
            _, evicted = self._entries.popitem(last=False)
            self._current_bytes -= evicted.nbytes


class PreviewFrameBackend:
    """Dedicated background PyAV decoder with GOP-aware forward reuse & whole-GOP backward caching."""

    def __init__(
        self,
        video_info: VideoInfo,
        *,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        on_frame_ready: Callable[[YUVFrame], None] | None = None,
    ) -> None:
        self._video_info = video_info
        self._video_path = Path(video_info.path)
        self._pts_ms_list = list(video_info.pts_ms_list)
        self._keyframe_indices = sorted(set(int(k) for k in video_info.keyframe_indices))
        self._ycbcr_matrix = video_info.ycbcr_matrix or "TV.709"
        self._pts_origin_ms = int(getattr(video_info, "pts_origin_ms", 0) or 0)
        self._fps = max(1.0, float(video_info.fps or 23.976))
        self._step_ms = 1000.0 / self._fps
        self._on_frame_ready = on_frame_ready

        self.cache = FrameLRUCache(max_bytes=max_bytes)

        # Instrumentation counters (useful for tests & benchmarks)
        self.seek_count: int = 0
        self.sequential_decode_count: int = 0
        self.prefetch_count: int = 0

        self._cond = threading.Condition()
        self._stop = False
        self._req_id: int = 0
        self._pending_req: tuple[int, int, int] | None = None  # (req_id, frame_idx, dir_hint)
        self._last_target_idx: int | None = None
        self._last_direction: int = 1
        self._completed_req_id: int = 0
        self._prefetched_req_id: int = -1

        self._container: av.container.InputContainer | None = None
        self._stream: av.video.stream.VideoStream | None = None
        self._time_base: Fraction = Fraction(1, 1000)
        self._decode_iter: Any = None
        self._last_decoded_idx: int | None = None

        self._thread = threading.Thread(
            target=self._worker_loop,
            name="PyAVPreviewDecoder",
            daemon=True,
        )
        self._thread.start()

    @property
    def frame_count(self) -> int:
        return len(self._pts_ms_list)

    def _clamp_frame(self, frame_idx: int) -> int:
        if not self._pts_ms_list:
            return 0
        return max(0, min(int(frame_idx), len(self._pts_ms_list) - 1))

    def _pts_to_frame(self, pts_ms: int) -> int:
        pts = self._pts_ms_list
        if not pts:
            return 0
        pos = bisect.bisect_left(pts, int(pts_ms))
        if pos <= 0:
            return 0
        if pos >= len(pts):
            return len(pts) - 1
        before = pts[pos - 1]
        after = pts[pos]
        return pos - 1 if abs(pts_ms - before) <= abs(after - pts_ms) else pos

    def _nearest_keyframe_le(self, frame_idx: int) -> int:
        kfs = self._keyframe_indices
        if not kfs:
            return -1
        pos = bisect.bisect_right(kfs, frame_idx) - 1
        return kfs[pos] if pos >= 0 else -1

    def _prev_keyframe_lt(self, kf_idx: int) -> int:
        kfs = self._keyframe_indices
        if not kfs:
            return -1
        pos = bisect.bisect_left(kfs, kf_idx) - 1
        return kfs[pos] if pos >= 0 else -1

    def set_max_cache_bytes(self, max_bytes: int) -> None:
        self.cache.set_max_bytes(max_bytes)

    def request_frame(self, frame_idx: int, direction_hint: int = 0) -> YUVFrame | None:
        """Return cached ``YUVFrame`` immediately on hit, or queue async decode on miss."""
        if not self._pts_ms_list:
            return None
        target = self._clamp_frame(frame_idx)
        cached = self.cache.get(target)
        with self._cond:
            if direction_hint != 0:
                self._last_direction = 1 if direction_hint > 0 else -1
            self._last_target_idx = target
            if cached is not None:
                # Signal idle prefetch check without invalidating an active request unnecessarily
                self._completed_req_id = self._req_id
                self._prefetched_req_id = -1
                self._cond.notify()
                return cached
            self._req_id += 1
            self._pending_req = (self._req_id, target, self._last_direction)
            self._prefetched_req_id = -1
            self._cond.notify()
        return None

    def _is_superseded(self, req_id: int) -> bool:
        with self._cond:
            return self._stop or self._req_id != req_id

    def _ensure_open(self) -> bool:
        if self._container is not None and self._stream is not None:
            return True
        try:
            container = av.open(str(self._video_path))
            if not container.streams.video:
                container.close()
                return False
            stream = container.streams.video[0]
            try:
                stream.codec_context.thread_type = "AUTO"
            except Exception:
                pass
            self._container = container
            self._stream = stream
            self._time_base = stream.time_base or Fraction(1, 1000)
            self._decode_iter = None
            self._last_decoded_idx = None
            return True
        except Exception:
            return False

    def _close_container(self) -> None:
        self._decode_iter = None
        self._last_decoded_idx = None
        if self._container is not None:
            try:
                self._container.close()
            except Exception:
                pass
            self._container = None
            self._stream = None

    def _frame_pts_ms(self, av_frame: Any, fallback_idx: int) -> int:
        if av_frame.pts is not None:
            tb = av_frame.time_base or self._time_base
            return int(round(float(av_frame.pts * tb) * 1000.0)) - self._pts_origin_ms
        if self._pts_ms_list and 0 <= fallback_idx < len(self._pts_ms_list):
            return self._pts_ms_list[fallback_idx]
        min_ms = self._pts_ms_list[0] if self._pts_ms_list else 0
        return int(round(min_ms + max(0, fallback_idx) * self._step_ms))

    def _seek_container_ms(self, target_ms: int) -> bool:
        container = self._container
        stream = self._stream
        if container is None or stream is None:
            return False
        tb_float = float(self._time_base)
        min_pts_ms = self._pts_ms_list[0] if self._pts_ms_list else 0
        raw_target_ms = int(target_ms) + self._pts_origin_ms
        seek_ts = int(raw_target_ms / 1000.0 / tb_float) if tb_float > 0 else 0
        if stream.start_time is not None and target_ms <= min_pts_ms:
            seek_ts = min(seek_ts, int(stream.start_time))
        try:
            container.seek(seek_ts, backward=True, any_frame=False, stream=stream)
        except av.AVError:
            fallback_ts = int(stream.start_time) if stream.start_time is not None else 0
            try:
                container.seek(fallback_ts, backward=True, any_frame=False, stream=stream)
            except av.AVError:
                try:
                    container.seek(0, backward=True, any_frame=False)
                except av.AVError:
                    return False
        self.seek_count += 1
        self._decode_iter = iter(container.decode(stream))
        self._last_decoded_idx = None
        return True

    def _emit_frame(self, frame: YUVFrame) -> None:
        if self._on_frame_ready is not None:
            try:
                self._on_frame_ready(frame)
            except Exception:
                pass

    def _decode_request(self, req_id: int, target_idx: int) -> None:
        if not self._ensure_open():
            return

        # Re-check cache in case prefetch filled it between queue and wake
        cached = self.cache.get(target_idx)
        if cached is not None:
            if not self._is_superseded(req_id):
                self._emit_frame(cached)
            return

        target_kf = self._nearest_keyframe_le(target_idx)
        last_idx = self._last_decoded_idx

        # 1. Same-GOP sequential forward reuse: never seek when decoder is just behind target!
        can_seq_forward = (
            self._decode_iter is not None
            and last_idx is not None
            and target_idx > last_idx
            and (
                (target_kf <= last_idx)
                or (target_idx - last_idx) <= _SEQUENTIAL_FORWARD_MAX_GAP
            )
        )

        if can_seq_forward:
            result = self._advance_sequential_to(req_id, target_idx, cache_intermediate=False)
            if result is not None:
                self._emit_frame(result)
                return
            if self._is_superseded(req_id):
                return

        # 2. Backward or cross-GOP seek with whole-GOP caching along the way
        min_pts_ms = self._pts_ms_list[0]
        target_pts_ms = self._pts_ms_list[target_idx]
        if target_kf >= 0:
            initial_ms = self._pts_ms_list[target_kf]
        else:
            initial_ms = max(min_pts_ms, target_pts_ms - 500) if target_idx > 0 else min_pts_ms

        seek_candidates = [initial_ms]
        if initial_ms > min_pts_ms:
            wider = max(min_pts_ms, target_pts_ms - 3000)
            if wider < initial_ms:
                seek_candidates.append(wider)
            if min_pts_ms < seek_candidates[-1]:
                seek_candidates.append(min_pts_ms)

        for attempt_idx, seek_ms in enumerate(seek_candidates):
            if self._is_superseded(req_id):
                return
            if not self._seek_container_ms(seek_ms):
                return
            res = self._advance_sequential_to(
                req_id,
                target_idx,
                cache_intermediate=True,
                abort_on_overshoot=(attempt_idx < len(seek_candidates) - 1),
            )
            if res is not None:
                self._emit_frame(res)
                return
            if self._is_superseded(req_id):
                return

    def _advance_sequential_to(
        self,
        req_id: int,
        target_idx: int,
        *,
        cache_intermediate: bool,
        abort_on_overshoot: bool = False,
    ) -> YUVFrame | None:
        it = self._decode_iter
        if it is None:
            return None

        cache_lo = max(0, target_idx - _BACKWARD_GOP_CACHE_SPAN)
        last_yuv: YUVFrame | None = None
        first_seen = False

        while True:
            if self._is_superseded(req_id):
                return None
            try:
                av_frame = next(it)
            except StopIteration:
                self._decode_iter = None
                return last_yuv
            except Exception:
                self._decode_iter = None
                return None

            fallback_idx = (self._last_decoded_idx + 1) if self._last_decoded_idx is not None else 0
            f_pts_ms = self._frame_pts_ms(av_frame, fallback_idx)
            f_idx = self._pts_to_frame(f_pts_ms) if self._pts_ms_list else fallback_idx
            self._last_decoded_idx = f_idx
            self.sequential_decode_count += 1

            if not first_seen:
                first_seen = True
                if abort_on_overshoot and f_idx > target_idx:
                    return None

            if f_idx == target_idx:
                yuv = extract_yuv420p_frame(av_frame, f_idx, f_pts_ms, self._ycbcr_matrix)
                self.cache.put(yuv)
                return yuv

            if f_idx > target_idx:
                yuv = extract_yuv420p_frame(av_frame, f_idx, f_pts_ms, self._ycbcr_matrix)
                self.cache.put(yuv)
                return yuv

            if cache_intermediate and f_idx >= cache_lo and not self.cache.contains(f_idx):
                yuv = extract_yuv420p_frame(av_frame, f_idx, f_pts_ms, self._ycbcr_matrix)
                self.cache.put(yuv)
                last_yuv = yuv

    def _run_idle_prefetch(self, expected_req_id: int, last_target_idx: int, direction: int) -> None:
        if not self._ensure_open():
            return

        if direction >= 0:
            # Forward silent prefetch from current decode iterator (never seeks)
            if self._decode_iter is None or self._last_decoded_idx is None:
                return
            max_idx = len(self._pts_ms_list) - 1
            if self._last_decoded_idx >= max_idx:
                return
            remaining = _IDLE_PREFETCH_FRAMES
            while remaining > 0 and self._last_decoded_idx < max_idx:
                if self._is_superseded(expected_req_id):
                    return
                try:
                    av_frame = next(self._decode_iter)
                except StopIteration:
                    self._decode_iter = None
                    return
                except Exception:
                    self._decode_iter = None
                    return
                fallback_idx = self._last_decoded_idx + 1
                f_pts_ms = self._frame_pts_ms(av_frame, fallback_idx)
                f_idx = self._pts_to_frame(f_pts_ms)
                self._last_decoded_idx = f_idx
                self.sequential_decode_count += 1
                if not self.cache.contains(f_idx):
                    yuv = extract_yuv420p_frame(av_frame, f_idx, f_pts_ms, self._ycbcr_matrix)
                    self.cache.put(yuv)
                    self.prefetch_count += 1
                remaining -= 1
            return

        # Backward silent prefetch: cache previous GOP when approaching current GOP start
        target_kf = self._nearest_keyframe_le(last_target_idx)
        if target_kf <= 0 or (last_target_idx - target_kf) > _IDLE_PREFETCH_FRAMES:
            return
        if self.cache.contains(target_kf - 1):
            return
        prev_kf = self._prev_keyframe_lt(target_kf)
        if prev_kf < 0:
            return
        if not self._seek_container_ms(self._pts_ms_list[prev_kf]):
            return
        it = self._decode_iter
        if it is None:
            return
        cache_lo = max(0, target_kf - _BACKWARD_GOP_CACHE_SPAN)
        while True:
            if self._is_superseded(expected_req_id):
                return
            try:
                av_frame = next(it)
            except StopIteration:
                self._decode_iter = None
                return
            except Exception:
                self._decode_iter = None
                return
            fallback_idx = (self._last_decoded_idx + 1) if self._last_decoded_idx is not None else prev_kf
            f_pts_ms = self._frame_pts_ms(av_frame, fallback_idx)
            f_idx = self._pts_to_frame(f_pts_ms)
            self._last_decoded_idx = f_idx
            self.sequential_decode_count += 1
            if cache_lo <= f_idx < target_kf and not self.cache.contains(f_idx):
                yuv = extract_yuv420p_frame(av_frame, f_idx, f_pts_ms, self._ycbcr_matrix)
                self.cache.put(yuv)
                self.prefetch_count += 1
            if f_idx >= target_kf - 1:
                return

    def _worker_loop(self) -> None:
        try:
            while True:
                req: tuple[int, int, int] | None = None
                do_prefetch = False
                prefetch_req_id = 0
                prefetch_target = 0
                prefetch_dir = 1

                with self._cond:
                    while not self._stop and self._pending_req is None:
                        can_prefetch = (
                            self._last_target_idx is not None
                            and self._prefetched_req_id != self._completed_req_id
                        )
                        if not can_prefetch:
                            self._cond.wait()
                            continue
                        woke = self._cond.wait(timeout=_IDLE_PREFETCH_WAIT_SEC)
                        if self._stop or self._pending_req is not None:
                            break
                        if not woke and self._last_target_idx is not None:
                            do_prefetch = True
                            prefetch_req_id = self._req_id
                            prefetch_target = self._last_target_idx
                            prefetch_dir = self._last_direction
                            self._prefetched_req_id = self._completed_req_id
                            break

                    if self._stop:
                        return
                    if self._pending_req is not None:
                        req = self._pending_req
                        self._pending_req = None

                if req is not None:
                    req_id, target_idx, _ = req
                    self._decode_request(req_id, target_idx)
                    with self._cond:
                        if self._req_id == req_id:
                            self._completed_req_id = req_id
                elif do_prefetch:
                    self._run_idle_prefetch(prefetch_req_id, prefetch_target, prefetch_dir)
        finally:
            self._close_container()

    def close(self) -> None:
        """Stop the decoder thread, release the PyAV container, and clear the cache."""
        with self._cond:
            self._stop = True
            self._pending_req = None
            self._cond.notify_all()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)
        self._close_container()
        self.cache.clear()
