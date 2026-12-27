"""Evaluate screen-text alignment engines against saved hard-sample ground truth.

Usage:
    .venv\\Scripts\\python.exe scripts/eval_aligner.py --samples-dir hard_samples --engine cv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from core.aligner import create_aligner
from core.hard_samples import list_hard_samples, load_hard_sample
from core.models import AlignEngineName

_FADE_FLAGS = ("FADE_IN", "FADE_OUT")


def evaluate_samples(
    samples_dir: str | Path,
    engine: AlignEngineName = "cv",
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run ``create_aligner(engine, model_path)`` across saved hard samples and compute metrics."""
    sample_paths = list_hard_samples(samples_dir)
    aligner = create_aligner(engine=engine, model_path=model_path)

    evaluated = 0
    skipped = 0
    start_errors: list[int] = []
    end_errors: list[int] = []
    start_within_1f = 0
    end_within_1f = 0

    fade_gt_count = 0
    fade_pred_count = 0
    fade_tp = 0
    fade_fp = 0
    fade_fn = 0

    runtimes_ms: list[float] = []
    per_sample: list[dict[str, Any]] = []

    for spath in sample_paths:
        sample = load_hard_sample(spath)
        gt = sample.get("human_gt")
        if not isinstance(gt, dict) or "start_frame" not in gt or "end_frame" not in gt:
            skipped += 1
            continue

        frames = sample["frames"]
        pts_ms_list = sample["pts_ms_list"]
        global_start = int(sample.get("global_start_frame", 0))
        anchor_frame = int(sample.get("anchor_frame", global_start))
        n = int(frames.shape[0])
        if n == 0 or len(pts_ms_list) != n:
            skipped += 1
            continue

        anchor_idx = max(0, min(n - 1, anchor_frame - global_start))
        roi_list = [frames[i] for i in range(n)]

        t0 = time.perf_counter()
        pred = aligner.align(
            roi_list,
            anchor_idx,
            pts_ms_list,
            global_start_frame=global_start,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        runtimes_ms.append(elapsed_ms)

        gt_start = int(gt["start_frame"])
        gt_end = int(gt["end_frame"])
        s_err = abs(int(pred.start_frame) - gt_start)
        e_err = abs(int(pred.end_frame) - gt_end)
        start_errors.append(s_err)
        end_errors.append(e_err)
        if s_err <= 1:
            start_within_1f += 1
        if e_err <= 1:
            end_within_1f += 1

        gt_flags = {str(f) for f in gt.get("flags", [])}
        pred_flags = {str(f) for f in pred.flags}
        for flag in _FADE_FLAGS:
            in_gt = flag in gt_flags
            in_pred = flag in pred_flags
            if in_gt:
                fade_gt_count += 1
            if in_pred:
                fade_pred_count += 1
            if in_gt and in_pred:
                fade_tp += 1
            elif not in_gt and in_pred:
                fade_fp += 1
            elif in_gt and not in_pred:
                fade_fn += 1

        evaluated += 1
        per_sample.append(
            {
                "sample_id": str(sample.get("sample_id", spath.name)),
                "gt_start": gt_start,
                "pred_start": int(pred.start_frame),
                "start_err": s_err,
                "gt_end": gt_end,
                "pred_end": int(pred.end_frame),
                "end_err": e_err,
                "gt_flags": sorted(gt_flags),
                "pred_flags": sorted(pred_flags),
                "engine_used": pred.engine_used,
                "runtime_ms": round(elapsed_ms, 2),
            }
        )

    if evaluated > 0:
        start_mae = sum(start_errors) / float(evaluated)
        end_mae = sum(end_errors) / float(evaluated)
        start_w1_pct = (start_within_1f / float(evaluated)) * 100.0
        end_w1_pct = (end_within_1f / float(evaluated)) * 100.0
        total_ms = sum(runtimes_ms)
        avg_ms = total_ms / float(evaluated)
    else:
        start_mae = 0.0
        end_mae = 0.0
        start_w1_pct = 0.0
        end_w1_pct = 0.0
        total_ms = 0.0
        avg_ms = 0.0

    fade_precision = (fade_tp / float(fade_pred_count)) if fade_pred_count > 0 else 1.0
    fade_recall = (fade_tp / float(fade_gt_count)) if fade_gt_count > 0 else 1.0
    fade_miss_rate = (fade_fn / float(fade_gt_count)) if fade_gt_count > 0 else 0.0

    return {
        "engine": str(engine),
        "samples_dir": str(samples_dir),
        "total_samples": len(sample_paths),
        "evaluated_samples": evaluated,
        "skipped_samples": skipped,
        "start_mae": round(start_mae, 4),
        "start_within_1f_count": start_within_1f,
        "start_within_1f_pct": round(start_w1_pct, 2),
        "end_mae": round(end_mae, 4),
        "end_within_1f_count": end_within_1f,
        "end_within_1f_pct": round(end_w1_pct, 2),
        "fade_gt_count": fade_gt_count,
        "fade_pred_count": fade_pred_count,
        "fade_tp": fade_tp,
        "fade_fp": fade_fp,
        "fade_fn": fade_fn,
        "fade_precision": round(fade_precision, 4),
        "fade_recall": round(fade_recall, 4),
        "fade_miss_rate": round(fade_miss_rate, 4),
        "avg_runtime_ms": round(avg_ms, 2),
        "total_runtime_ms": round(total_ms, 2),
        "per_sample": per_sample,
    }


def _print_report(report: dict[str, Any], *, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    n = report["evaluated_samples"]
    print("=== 对帧引擎难例评测报告 ===")
    print(f"引擎: {report['engine']} | 样本目录: {report['samples_dir']}")
    print(
        f"样本数: {n} / {report['total_samples']} (跳过无真值: {report['skipped_samples']})"
    )
    print(
        f"首帧 MAE: {report['start_mae']:.3f} 帧 | ±1帧准确率: "
        f"{report['start_within_1f_pct']:.1f}% ({report['start_within_1f_count']}/{n})"
    )
    print(
        f"尾帧 MAE: {report['end_mae']:.3f} 帧 | ±1帧准确率: "
        f"{report['end_within_1f_pct']:.1f}% ({report['end_within_1f_count']}/{n})"
    )
    print(
        f"淡入淡出标记 (FADE_IN/FADE_OUT): "
        f"召回率 {report['fade_recall']*100:.1f}% | "
        f"精确率 {report['fade_precision']*100:.1f}% | "
        f"漏标率 {report['fade_miss_rate']*100:.1f}% "
        f"(TP={report['fade_tp']}, FP={report['fade_fp']}, FN={report['fade_fn']})"
    )
    print(
        f"平均耗时: {report['avg_runtime_ms']:.2f} ms/条 "
        f"(总计 {report['total_runtime_ms']:.2f} ms)"
    )
    summary = {k: v for k, v in report.items() if k != "per_sample"}
    print("\n[JSON_SUMMARY]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate screen-text aligner on hard samples.")
    parser.add_argument(
        "--samples-dir",
        default="hard_samples",
        help="Root directory containing saved hard-sample folders.",
    )
    parser.add_argument(
        "--engine",
        default="cv",
        choices=("cv", "onnx", "hybrid"),
        help="Aligner engine to evaluate.",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional ONNX model path for onnx/hybrid engines.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print pure JSON report only.",
    )
    args = parser.parse_args(argv)

    report = evaluate_samples(
        args.samples_dir,
        engine=args.engine,
        model_path=args.model_path,
    )
    _print_report(report, as_json=args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
