"""Tests for hard-sample storage, ONNX/Hybrid aligners, factory, and evaluation script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from core.aligner import (
    CVAligner,
    HybridAligner,
    ONNXAligner,
    create_aligner,
)
from core.hard_samples import list_hard_samples, load_hard_sample, save_hard_sample
from core.models import AlignResult, AnchorItem, BaseAligner

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_aligner import evaluate_samples  # noqa: E402


def _make_synthetic_clip(
    total_frames: int = 40,
    w: int = 160,
    h: int = 60,
    *,
    gt_start: int = 10,
    gt_end: int = 28,
    fade_frames: int = 0,
    fps: float = 24.0,
) -> tuple[list[np.ndarray], list[int]]:
    """Build synthetic BGR ROI frames containing clean outlined text with optional fades."""
    bg = np.full((h, w, 3), (38, 44, 52), dtype=np.uint8)
    fg = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(fg, "TEST", (28, 42), cv2.FONT_HERSHEY_DUPLEX, 1.0, (12, 12, 20), 6, cv2.LINE_AA)
    cv2.putText(mask, "TEST", (28, 42), cv2.FONT_HERSHEY_DUPLEX, 1.0, 255, 6, cv2.LINE_AA)
    cv2.putText(fg, "TEST", (28, 42), cv2.FONT_HERSHEY_DUPLEX, 1.0, (245, 245, 250), 2, cv2.LINE_AA)
    cv2.putText(mask, "TEST", (28, 42), cv2.FONT_HERSHEY_DUPLEX, 1.0, 255, 2, cv2.LINE_AA)
    alpha_mask = mask.astype(np.float32) / 255.0

    frames: list[np.ndarray] = []
    pts: list[int] = []
    for i in range(total_frames):
        pts.append(int(round(i * 1000.0 / fps)))
        if fade_frames > 0:
            if i <= gt_start or i >= gt_end:
                op = 0.0
            elif i < gt_start + fade_frames:
                op = (i - gt_start) / float(fade_frames)
            elif i > gt_end - fade_frames:
                op = (gt_end - i) / float(fade_frames)
            else:
                op = 1.0
        else:
            op = 1.0 if gt_start <= i <= gt_end else 0.0

        if op <= 0.0:
            frames.append(bg.copy())
        else:
            a = np.clip(alpha_mask * op, 0.0, 1.0)[:, :, None]
            out = bg.astype(np.float32) * (1.0 - a) + fg.astype(np.float32) * a
            frames.append(np.clip(np.round(out), 0, 255).astype(np.uint8))
    return frames, pts


def test_hard_sample_save_load_list_roundtrip(tmp_path: Path) -> None:
    assert list_hard_samples(tmp_path / "missing_dir") == []

    frames, pts = _make_synthetic_clip(total_frames=24, gt_start=5, gt_end=18)
    global_start = 100
    cv_pred = AlignResult(
        start_frame=105,
        end_frame=118,
        start_ms=pts[5],
        hold_start_ms=pts[5],
        hold_end_ms=pts[18],
        end_ms=pts[18] + 20,
        flags=[],
        engine_used="cv",
    )
    human_gt = AlignResult(
        start_frame=104,
        end_frame=118,
        start_ms=pts[4],
        hold_start_ms=pts[4],
        hold_end_ms=pts[18],
        end_ms=pts[18] + 20,
        flags=[],
        engine_used="cv",
    )
    item = AnchorItem(
        id="007",
        anchor_frame=112,
        anchor_pts_ms=pts[12],
        roi_norm=(0.2, 0.7, 0.3, 0.1),
        align_result=human_gt,
    )

    sample_dir_1 = save_hard_sample(
        tmp_path,
        item,
        frames,
        pts,
        global_start_frame=global_start,
        cv_prediction=cv_pred,
        video_name="ep01_sample.mp4",
    )
    # Second save with identical timestamp/id should create a unique folder rather than overwrite
    sample_dir_2 = save_hard_sample(
        tmp_path,
        item,
        frames,
        pts,
        global_start_frame=global_start,
        cv_prediction=cv_pred,
        video_name="ep01_sample.mp4",
    )
    assert sample_dir_1 != sample_dir_2
    assert (sample_dir_1 / "frames.npz").is_file()
    assert (sample_dir_1 / "meta.json").is_file()

    listed = list_hard_samples(tmp_path)
    assert listed == sorted([sample_dir_1, sample_dir_2])

    loaded = load_hard_sample(sample_dir_1)
    assert loaded["item_id"] == "007"
    assert loaded["video_name"] == "ep01_sample.mp4"
    assert loaded["anchor_frame"] == 112
    assert loaded["anchor_pts_ms"] == pts[12]
    assert loaded["global_start_frame"] == global_start
    assert loaded["roi_norm"] == [0.2, 0.7, 0.3, 0.1]
    assert loaded["human_gt"] == human_gt.to_dict()
    assert loaded["cv_prediction"] == cv_pred.to_dict()
    assert loaded["pts_ms_list"] == pts
    assert loaded["frames"].dtype == np.uint8
    assert loaded["frames"].shape == (24, 60, 160, 3)
    assert np.array_equal(loaded["frames"], np.stack(frames, axis=0))
    assert "created_at" in loaded


def test_create_aligner_and_graceful_onnx_hybrid_fallback(tmp_path: Path) -> None:
    frames, pts = _make_synthetic_clip(total_frames=36, gt_start=8, gt_end=26)

    cv_aligner = create_aligner("cv")
    onnx_aligner = create_aligner("onnx", model_path=tmp_path / "missing.onnx")
    hybrid_aligner = create_aligner("hybrid", model_path=None)

    assert isinstance(cv_aligner, CVAligner)
    assert isinstance(onnx_aligner, ONNXAligner)
    assert isinstance(hybrid_aligner, HybridAligner)

    for aligner in (cv_aligner, onnx_aligner, hybrid_aligner):
        assert isinstance(aligner, BaseAligner)
        res = aligner.align(frames, 16, pts, global_start_frame=200)
        assert isinstance(res, AlignResult)
        assert abs(res.start_frame - 208) <= 1
        assert abs(res.end_frame - 226) <= 1
        assert res.engine_used == "cv"

    assert onnx_aligner.is_model_loaded is False
    assert hybrid_aligner.is_model_loaded is False

    with pytest.raises(ValueError, match="Unknown aligner engine"):
        create_aligner("invalid_engine")  # type: ignore[arg-type]


def test_onnx_provider_preference_and_hybrid_refinement(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_model = tmp_path / "dummy.onnx"
    fake_model.write_bytes(b"mock-onnx")

    recorded_providers: list[str] = []

    class _FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSession:
        def __init__(self, path: str, providers: list[str]) -> None:
            assert path == str(fake_model)
            recorded_providers.extend(providers)
            self._providers = list(providers)

        def get_providers(self) -> list[str]:
            return list(self._providers)

        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput("frames"), _FakeInput("anchor")]

        def run(self, _outputs: Any, feed: dict[str, Any]) -> list[np.ndarray]:
            n = int(feed["frames"].shape[0] and feed["frames"].shape[1])
            probs = np.zeros(n, dtype=np.float32)
            probs[5:31] = 0.95
            return [probs]

    class _FakeORT:
        @staticmethod
        def get_available_providers() -> list[str]:
            return ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]

        InferenceSession = _FakeSession

    monkeypatch.setitem(sys.modules, "onnxruntime", _FakeORT)

    onnx_aligner = ONNXAligner(model_path=fake_model)
    assert onnx_aligner.is_model_loaded is True
    # Zero CUDA lock-in: prefers DirectML then CPU
    assert recorded_providers == ["DmlExecutionProvider", "CPUExecutionProvider"]

    # Hard cut clip: Hybrid should trust CV and NOT invoke ONNX
    hc_frames, hc_pts = _make_synthetic_clip(total_frames=36, gt_start=8, gt_end=26, fade_frames=0)
    hybrid = HybridAligner(model_path=fake_model)
    assert hybrid.is_model_loaded is True
    hc_res = hybrid.align(hc_frames, 16, hc_pts, global_start_frame=0)
    assert hc_res.engine_used == "cv"

    # Fade clip: CV flags FADE_IN/FADE_OUT, so Hybrid invokes ONNX refinement
    fade_frames, fade_pts = _make_synthetic_clip(total_frames=46, gt_start=6, gt_end=38, fade_frames=8)
    fade_res = hybrid.align(fade_frames, 22, fade_pts, global_start_frame=10)
    assert fade_res.engine_used == "hybrid"
    assert fade_res.start_frame == 15
    assert fade_res.end_frame == 40


def test_evaluate_samples_exact_metrics_and_cli(tmp_path: Path) -> None:
    # Sample 1: clean hard cut (gt matches CV exact -> 0 err, no fade)
    hc_frames, hc_pts = _make_synthetic_clip(total_frames=36, gt_start=8, gt_end=26, fade_frames=0)
    hc_gt = AlignResult(
        start_frame=108,
        end_frame=126,
        start_ms=hc_pts[8],
        hold_start_ms=hc_pts[8],
        hold_end_ms=hc_pts[26],
        end_ms=hc_pts[26] + 20,
        flags=[],
    )
    save_hard_sample(
        tmp_path,
        AnchorItem(id="hc1", anchor_frame=116, anchor_pts_ms=hc_pts[16], align_result=hc_gt),
        hc_frames,
        hc_pts,
        global_start_frame=100,
        video_name="ep01.mp4",
    )

    # Sample 2: fade-in + fade-out (CV detects FADE_IN & FADE_OUT)
    f_frames, f_pts = _make_synthetic_clip(total_frames=52, gt_start=6, gt_end=44, fade_frames=10)
    f_gt = AlignResult(
        start_frame=206,
        end_frame=244,
        start_ms=f_pts[6],
        hold_start_ms=f_pts[16],
        hold_end_ms=f_pts[34],
        end_ms=f_pts[44],
        fade_in_ms=400,
        fade_out_ms=400,
        flags=["FADE_IN", "FADE_OUT"],
    )
    save_hard_sample(
        tmp_path,
        AnchorItem(id="fade1", anchor_frame=224, anchor_pts_ms=f_pts[24], align_result=f_gt),
        f_frames,
        f_pts,
        global_start_frame=200,
        video_name="ep01.mp4",
    )

    # Sample 3: missing human_gt -> should be skipped cleanly
    save_hard_sample(
        tmp_path,
        AnchorItem(id="nogt", anchor_frame=10, anchor_pts_ms=hc_pts[10], align_result=None),
        hc_frames,
        hc_pts,
        global_start_frame=0,
        video_name="ep01.mp4",
    )

    report = evaluate_samples(tmp_path, engine="cv")
    assert report["engine"] == "cv"
    assert report["total_samples"] == 3
    assert report["evaluated_samples"] == 2
    assert report["skipped_samples"] == 1
    assert report["start_mae"] <= 1.0
    assert report["end_mae"] <= 1.0
    assert report["start_within_1f_pct"] == 100.0
    assert report["end_within_1f_pct"] == 100.0
    assert report["fade_gt_count"] == 2
    assert report["fade_tp"] == 2
    assert report["fade_fp"] == 0
    assert report["fade_fn"] == 0
    assert report["fade_recall"] == 1.0
    assert report["fade_precision"] == 1.0
    assert report["fade_miss_rate"] == 0.0
    assert report["avg_runtime_ms"] >= 0.0
    assert len(report["per_sample"]) == 2

    # CLI smoke test
    proc = subprocess.run(
        [
            sys.executable,
            str(_SCRIPTS_DIR / "eval_aligner.py"),
            "--samples-dir",
            str(tmp_path),
            "--engine",
            "cv",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_report = json.loads(proc.stdout)
    assert cli_report["evaluated_samples"] == 2
    assert cli_report["fade_tp"] == 2
