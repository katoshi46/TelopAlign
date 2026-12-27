"""Shared data contracts and alignment interfaces locked for Phase 1."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

RoiNorm = tuple[float, float, float, float]  # (x, y, w, h) in [0, 1]
PointNorm = tuple[float, float]  # (x, y) in [0, 1]

AnchorStatus = Literal["PENDING", "ALIGNED", "DONE", "ERROR"]
AnchorSource = Literal["manual", "ass_import"]
AlignFlag = Literal["FADE_IN", "FADE_OUT", "MOVE_SCALE", "CROSSFADE", "ROI_CHECK"]
AlignEngineName = Literal["cv", "onnx", "hybrid"]

FADE_STEP_MS: int = 50


def quantize_fade_ms(
    ms: float,
    *,
    step_ms: int = FADE_STEP_MS,
    min_positive: bool = False,
) -> int:
    """Quantize fade duration to multiples of ``step_ms`` (default 50ms)."""
    val = float(ms)
    if val <= 0.0:
        return 0
    step = max(1, int(step_ms))
    quantized = int(math.floor(val / float(step) + 0.5)) * step
    if min_positive and quantized < step:
        return step
    return max(0, quantized)


def _to_roi_norm(value: Any) -> RoiNorm | None:
    if value is None:
        return None
    if len(value) != 4:
        raise ValueError(f"roi_norm must have 4 elements, got {value!r}")
    return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))


def _to_point_norm(value: Any) -> PointNorm | None:
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError(f"pos_hint_norm must have 2 elements, got {value!r}")
    return (float(value[0]), float(value[1]))


@dataclass
class VideoInfo:
    path: str = ""
    width: int = 1920
    height: int = 1080
    fps: float = 23.976
    frame_count: int = 0
    duration_ms: int = 0
    ycbcr_matrix: str = "TV.709"
    is_vfr: bool = False
    pts_ms_list: list[int] = field(default_factory=list)
    keyframe_indices: list[int] = field(default_factory=list)
    pts_origin_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "duration_ms": self.duration_ms,
            "ycbcr_matrix": self.ycbcr_matrix,
            "is_vfr": self.is_vfr,
            "pts_ms_list": list(self.pts_ms_list),
            "keyframe_indices": list(self.keyframe_indices),
            "pts_origin_ms": self.pts_origin_ms,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VideoInfo:
        return cls(
            path=str(data.get("path", "")),
            width=int(data.get("width", 1920)),
            height=int(data.get("height", 1080)),
            fps=float(data.get("fps", 23.976)),
            frame_count=int(data.get("frame_count", 0)),
            duration_ms=int(data.get("duration_ms", 0)),
            ycbcr_matrix=str(data.get("ycbcr_matrix", "TV.709")),
            is_vfr=bool(data.get("is_vfr", False)),
            pts_ms_list=[int(x) for x in data.get("pts_ms_list", [])],
            keyframe_indices=[int(x) for x in data.get("keyframe_indices", [])],
            pts_origin_ms=int(data.get("pts_origin_ms", 0)),
        )


@dataclass
class AssMeta:
    layer: int = 0
    style: str = "屏字"
    name: str = ""
    margin_l: int = 0
    margin_r: int = 0
    margin_v: int = 0
    effect: str = ""
    original_tags: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "style": self.style,
            "name": self.name,
            "margin_l": self.margin_l,
            "margin_r": self.margin_r,
            "margin_v": self.margin_v,
            "effect": self.effect,
            "original_tags": self.original_tags,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AssMeta:
        if not data:
            return cls()
        return cls(
            layer=int(data.get("layer", 0)),
            style=str(data.get("style", "屏字")),
            name=str(data.get("name", "")),
            margin_l=int(data.get("margin_l", 0)),
            margin_r=int(data.get("margin_r", 0)),
            margin_v=int(data.get("margin_v", 0)),
            effect=str(data.get("effect", "")),
            original_tags=str(data.get("original_tags", "")),
        )


@dataclass
class StyleSpec:
    use_pos: bool = True
    use_fad: bool = True
    use_color: bool = True
    an: int = 5
    fill_bgr: str | None = None
    border_bgr: str | None = None
    border_size: float | None = None
    candidate_colors_bgr: list[str] = field(default_factory=list)
    is_vertical: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "use_pos": self.use_pos,
            "use_fad": self.use_fad,
            "use_color": self.use_color,
            "an": self.an,
            "fill_bgr": self.fill_bgr,
            "border_bgr": self.border_bgr,
            "border_size": self.border_size,
            "candidate_colors_bgr": list(self.candidate_colors_bgr),
            "is_vertical": self.is_vertical,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> StyleSpec:
        if not data:
            return cls()
        border_size = data.get("border_size")
        return cls(
            use_pos=bool(data.get("use_pos", True)),
            use_fad=bool(data.get("use_fad", True)),
            use_color=bool(data.get("use_color", True)),
            an=int(data.get("an", 5)),
            fill_bgr=str(data["fill_bgr"]) if data.get("fill_bgr") is not None else None,
            border_bgr=str(data["border_bgr"]) if data.get("border_bgr") is not None else None,
            border_size=float(border_size) if border_size is not None else None,
            candidate_colors_bgr=[str(c) for c in data.get("candidate_colors_bgr", [])],
            is_vertical=bool(data.get("is_vertical", False)),
        )


@dataclass
class AlignResult:
    start_frame: int
    end_frame: int
    start_ms: int
    hold_start_ms: int
    hold_end_ms: int
    end_ms: int
    fade_in_ms: int = 0
    fade_out_ms: int = 0
    flags: list[AlignFlag] = field(default_factory=list)
    alpha_curve: list[float] = field(default_factory=list)
    curve_start_frame: int = 0
    engine_used: AlignEngineName = "cv"

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_ms": self.start_ms,
            "hold_start_ms": self.hold_start_ms,
            "hold_end_ms": self.hold_end_ms,
            "end_ms": self.end_ms,
            "fade_in_ms": self.fade_in_ms,
            "fade_out_ms": self.fade_out_ms,
            "flags": list(self.flags),
            "alpha_curve": [float(v) for v in self.alpha_curve],
            "curve_start_frame": self.curve_start_frame,
            "engine_used": self.engine_used,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AlignResult:
        return cls(
            start_frame=int(data["start_frame"]),
            end_frame=int(data["end_frame"]),
            start_ms=int(data["start_ms"]),
            hold_start_ms=int(data["hold_start_ms"]),
            hold_end_ms=int(data["hold_end_ms"]),
            end_ms=int(data["end_ms"]),
            fade_in_ms=int(data.get("fade_in_ms", 0)),
            fade_out_ms=int(data.get("fade_out_ms", 0)),
            flags=list(data.get("flags", [])),
            alpha_curve=[float(v) for v in data.get("alpha_curve", [])],
            curve_start_frame=int(data.get("curve_start_frame", 0)),
            engine_used=data.get("engine_used", "cv"),
        )


@dataclass
class AnchorItem:
    id: str
    source: AnchorSource = "manual"
    anchor_pts_ms: int = 0
    anchor_frame: int = 0
    roi_norm: RoiNorm | None = None
    rough_start_ms: int | None = None
    rough_end_ms: int | None = None
    pos_hint_norm: PointNorm | None = None
    roi_confidence: float = 1.0
    raw_text: str = ""
    zh_text: str = ""
    ass_text: str = ""
    status: AnchorStatus = "PENDING"
    ass_meta: AssMeta = field(default_factory=AssMeta)
    style: StyleSpec = field(default_factory=StyleSpec)
    align_result: AlignResult | None = None
    error_msg: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "anchor_pts_ms": self.anchor_pts_ms,
            "anchor_frame": self.anchor_frame,
            "roi_norm": list(self.roi_norm) if self.roi_norm is not None else None,
            "rough_start_ms": self.rough_start_ms,
            "rough_end_ms": self.rough_end_ms,
            "pos_hint_norm": list(self.pos_hint_norm) if self.pos_hint_norm is not None else None,
            "roi_confidence": self.roi_confidence,
            "raw_text": self.raw_text,
            "zh_text": self.zh_text,
            "ass_text": self.ass_text,
            "status": self.status,
            "ass_meta": self.ass_meta.to_dict(),
            "style": self.style.to_dict(),
            "align_result": self.align_result.to_dict() if self.align_result is not None else None,
            "error_msg": self.error_msg,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnchorItem:
        align_raw = data.get("align_result")
        rough_start = data.get("rough_start_ms")
        rough_end = data.get("rough_end_ms")
        return cls(
            id=str(data["id"]),
            source=data.get("source", "manual"),
            anchor_pts_ms=int(data.get("anchor_pts_ms", 0)),
            anchor_frame=int(data.get("anchor_frame", 0)),
            roi_norm=_to_roi_norm(data.get("roi_norm")),
            rough_start_ms=int(rough_start) if rough_start is not None else None,
            rough_end_ms=int(rough_end) if rough_end is not None else None,
            pos_hint_norm=_to_point_norm(data.get("pos_hint_norm")),
            roi_confidence=float(data.get("roi_confidence", 1.0)),
            raw_text=str(data.get("raw_text", "")),
            zh_text=str(data.get("zh_text", "")),
            ass_text=str(data.get("ass_text", "")),
            status=data.get("status", "PENDING"),
            ass_meta=AssMeta.from_dict(data.get("ass_meta")),
            style=StyleSpec.from_dict(data.get("style")),
            align_result=AlignResult.from_dict(align_raw) if align_raw is not None else None,
            error_msg=str(data.get("error_msg", "")),
        )


@dataclass
class ProjectState:
    video_path: str = ""
    play_res_x: int = 1920
    play_res_y: int = 1080
    ycbcr_matrix: str = "TV.709"
    items: list[AnchorItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_path": self.video_path,
            "play_res_x": self.play_res_x,
            "play_res_y": self.play_res_y,
            "ycbcr_matrix": self.ycbcr_matrix,
            "items": [item.to_dict() for item in self.items],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectState:
        return cls(
            video_path=str(data.get("video_path", "")),
            play_res_x=int(data.get("play_res_x", 1920)),
            play_res_y=int(data.get("play_res_y", 1080)),
            ycbcr_matrix=str(data.get("ycbcr_matrix", "TV.709")),
            items=[AnchorItem.from_dict(item) for item in data.get("items", [])],
        )

    def save_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load_json(cls, path: str | Path) -> ProjectState:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


@runtime_checkable
class BaseAligner(Protocol):
    """Unified interface implemented by CVAligner and future ONNXAligner / HybridAligner."""

    engine_name: AlignEngineName

    def align(
        self,
        roi_frames: list[Any],
        anchor_idx: int,
        pts_ms_list: list[int],
        global_start_frame: int = 0,
    ) -> AlignResult:
        ...
