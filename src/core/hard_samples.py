"""Hard-sample storage and loading for CV regression evaluation and future ONNX fine-tuning."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .models import AlignResult, AnchorItem

_UNSAFE_CHARS_RE = re.compile(r"[^0-9A-Za-z._\-\u4e00-\u9fff]+")


def _sanitize_token(value: str, fallback: str = "sample") -> str:
    cleaned = _UNSAFE_CHARS_RE.sub("_", value.strip()).strip("._-")
    return cleaned[:48] if cleaned else fallback


def _normalize_frames_uint8(roi_frames: list[np.ndarray] | np.ndarray) -> np.ndarray:
    """Normalize a sequence of BGR/gray/BGRA frames into a contiguous ``(N, H, W, 3)`` uint8 array."""
    if isinstance(roi_frames, np.ndarray) and roi_frames.ndim == 4:
        arr = roi_frames
        if arr.shape[0] == 0:
            raise ValueError("roi_frames must not be empty.")
        if arr.shape[3] == 3 and arr.dtype == np.uint8:
            return np.ascontiguousarray(arr)
        frame_iter: list[np.ndarray] = [arr[i] for i in range(arr.shape[0])]
    else:
        frame_iter = list(roi_frames)
        if not frame_iter:
            raise ValueError("roi_frames must not be empty.")

    normalized: list[np.ndarray] = []
    ref_hw: tuple[int, int] | None = None
    for frame in frame_iter:
        f = np.asarray(frame)
        if f.ndim == 2:
            f = np.repeat(f[:, :, None], 3, axis=2)
        elif f.ndim == 3 and f.shape[2] == 4:
            f = f[:, :, :3]
        elif f.ndim == 3 and f.shape[2] == 1:
            f = np.repeat(f, 3, axis=2)
        elif f.ndim != 3 or f.shape[2] != 3:
            raise ValueError(f"Unsupported frame shape for hard sample: {f.shape!r}")

        if ref_hw is None:
            ref_hw = (int(f.shape[0]), int(f.shape[1]))
        elif (int(f.shape[0]), int(f.shape[1])) != ref_hw:
            raise ValueError(
                f"Inconsistent frame shapes in roi_frames: expected {ref_hw}, got {f.shape[:2]}"
            )

        if f.dtype != np.uint8:
            f = np.clip(np.round(f), 0, 255).astype(np.uint8)
        normalized.append(np.ascontiguousarray(f))

    return np.stack(normalized, axis=0)


def _unique_sample_dir(root: Path, base_id: str) -> tuple[str, Path]:
    candidate_id = base_id
    candidate_dir = root / candidate_id
    suffix = 1
    while candidate_dir.exists():
        candidate_id = f"{base_id}_{suffix:02d}"
        candidate_dir = root / candidate_id
        suffix += 1
    return candidate_id, candidate_dir


def save_hard_sample(
    output_dir: str | Path,
    item: AnchorItem,
    roi_frames: list[np.ndarray],
    pts_ms_list: list[int],
    global_start_frame: int,
    cv_prediction: AlignResult | None = None,
    video_name: str = "",
) -> Path:
    """Save a self-contained hard-sample folder containing ``frames.npz`` and ``meta.json``.

    Returns the created sample directory path ``<output_dir>/<sample_id>/``.
    """
    frames_arr = _normalize_frames_uint8(roi_frames)
    pts_arr = np.asarray([int(p) for p in pts_ms_list], dtype=np.int64)
    if pts_arr.shape[0] != frames_arr.shape[0]:
        raise ValueError(
            f"pts_ms_list length ({pts_arr.shape[0]}) must match roi_frames ({frames_arr.shape[0]})."
        )

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    ts_token = now.strftime("%Y%m%dT%H%M%SZ")
    parts: list[str] = []
    if video_name:
        parts.append(_sanitize_token(Path(video_name).stem, fallback="video"))
    parts.append(_sanitize_token(item.id, fallback="item"))
    parts.append(f"f{int(item.anchor_frame)}")
    parts.append(ts_token)
    base_id = "_".join(parts)

    sample_id, sample_dir = _unique_sample_dir(root, base_id)
    sample_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        sample_dir / "frames.npz",
        frames=frames_arr,
        pts_ms=pts_arr,
    )

    meta: dict[str, Any] = {
        "sample_id": sample_id,
        "video_name": str(video_name),
        "item_id": str(item.id),
        "anchor_frame": int(item.anchor_frame),
        "anchor_pts_ms": int(item.anchor_pts_ms),
        "global_start_frame": int(global_start_frame),
        "roi_norm": list(item.roi_norm) if item.roi_norm is not None else None,
        "frame_count": int(frames_arr.shape[0]),
        "frame_shape": [int(x) for x in frames_arr.shape[1:]],
        "human_gt": item.align_result.to_dict() if item.align_result is not None else None,
        "cv_prediction": cv_prediction.to_dict() if cv_prediction is not None else None,
        "created_at": now.isoformat(),
    }
    (sample_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return sample_dir


def load_hard_sample(sample_dir: str | Path) -> dict[str, Any]:
    """Load a saved hard sample from ``<sample_dir>/meta.json`` and ``frames.npz``."""
    target = Path(sample_dir)
    meta_path = target / "meta.json"
    npz_path = target / "frames.npz"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Hard sample metadata not found: {meta_path}")
    if not npz_path.is_file():
        raise FileNotFoundError(f"Hard sample frame archive not found: {npz_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as archive:
        frames = np.ascontiguousarray(archive["frames"])
        pts_ms = np.ascontiguousarray(archive["pts_ms"], dtype=np.int64)

    result: dict[str, Any] = dict(meta)
    result["sample_dir"] = str(target)
    result["meta"] = meta
    result["frames"] = frames
    result["pts_ms"] = pts_ms
    result["pts_ms_list"] = [int(v) for v in pts_ms.tolist()]
    return result


def list_hard_samples(root_dir: str | Path) -> list[Path]:
    """Return sorted sample directory paths under ``root_dir`` containing valid archives."""
    root = Path(root_dir)
    if not root.is_dir():
        return []
    samples: list[Path] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "meta.json").is_file() and (child / "frames.npz").is_file():
            samples.append(child)
    return samples
