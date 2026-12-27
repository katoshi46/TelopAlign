"""ASS bidirectional parsing, tag merging, frame-midpoint timing, K-Means color extraction, and export."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .models import (
    AnchorItem,
    AssMeta,
    PointNorm,
    ProjectState,
    RoiNorm,
    StyleSpec,
    quantize_fade_ms,
)

_ASS_TIME_RE = re.compile(
    r"^\s*(\d+):(\d{1,2}):(\d{1,2})(?:[.,](\d{1,3}))?\s*$"
)
_LEADING_BLOCK_RE = re.compile(r"^\{([^}]*)\}")
_OVERRIDE_BLOCK_RE = re.compile(r"\{([^}]*)\}")
_POS_TAG_RE = re.compile(
    r"^\\pos\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)$",
    re.IGNORECASE,
)
_MOVE_TAG_RE = re.compile(
    r"^\\move\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,",
    re.IGNORECASE,
)
_AN_TAG_RE = re.compile(r"^\\an([1-9])$", re.IGNORECASE)
_FAD_TAG_RE = re.compile(r"^\\fad\([^)]*\)$", re.IGNORECASE)
_FILL_COLOR_TAG_RE = re.compile(
    r"^\\(?:1c|c)(?:&H([0-9A-Fa-f]{1,8})&?)?$",
    re.IGNORECASE,
)
_BORDER_COLOR_TAG_RE = re.compile(
    r"^\\3c(?:&H([0-9A-Fa-f]{1,8})&?)?$",
    re.IGNORECASE,
)

DEFAULT_HORIZONTAL_STYLE_NAME = "屏字"
DEFAULT_VERTICAL_STYLE_NAME = "屏字 - 竖"
DEFAULT_HORIZONTAL_STYLE_LINE = (
    "Style: 屏字,思源黑体 CN,70,&H00FFFFFF,&H000019FF,&H00000000,&H00000000,"
    "-1,0,0,0,100,100,2,0,1,3,0,2,11,11,11,1"
)
DEFAULT_VERTICAL_STYLE_LINE = (
    "Style: 屏字 - 竖,@思源黑体 CN,200,&H00FFFFFF,&H000019FF,&H00000000,&H00000000,"
    "-1,0,0,0,100,100,10,-90,1,8,0,2,11,11,11,1"
)

_DEFAULT_EVENTS_FORMAT = [
    "layer",
    "start",
    "end",
    "style",
    "name",
    "marginl",
    "marginr",
    "marginv",
    "effect",
    "text",
]

# Coarse 3x3 numpad fallback positions for \an1..\an9 in normalized [0, 1] coordinates.
_AN_TO_NORM_POS: dict[int, PointNorm] = {
    1: (0.15, 0.85),
    2: (0.50, 0.85),
    3: (0.85, 0.85),
    4: (0.15, 0.50),
    5: (0.50, 0.50),
    6: (0.85, 0.50),
    7: (0.15, 0.15),
    8: (0.50, 0.15),
    9: (0.85, 0.15),
}


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _round_to_cs_ms(ms: float) -> int:
    """Round a millisecond value half-up to the nearest 10ms (centisecond)."""
    if ms <= 0.0:
        return 0
    return int(math.floor(ms / 10.0 + 0.5)) * 10


def _format_ass_number(value: float) -> str:
    """Format a numeric ASS parameter cleanly without trailing .0 noise."""
    rounded = round(float(value), 2)
    if abs(rounded) < 1e-9:
        return "0"
    text = f"{rounded:.2f}".rstrip("0").rstrip(".")
    return text


def _normalize_ass_bgr(color: str) -> str:
    """Normalize an ASS color token into canonical ``&HBBGGRR&`` format."""
    cleaned = color.strip()
    m = re.match(r"^(?:&H|&h)?([0-9A-Fa-f]{1,8})&?$", cleaned)
    if not m:
        return cleaned
    hex_digits = m.group(1).upper()
    if len(hex_digits) > 6:
        # Strip leading alpha byte if &HAABBGGRR& was provided.
        hex_digits = hex_digits[-6:]
    hex_digits = hex_digits.zfill(6)
    return f"&H{hex_digits}&"


def rgb_to_ass_bgr(r: int, g: int, b: int) -> str:
    """Convert 8-bit RGB channels to ASS BGR hex color ``&HBBGGRR&``."""
    rr = int(_clamp(round(r), 0, 255))
    gg = int(_clamp(round(g), 0, 255))
    bb = int(_clamp(round(b), 0, 255))
    return f"&H{bb:02X}{gg:02X}{rr:02X}&"


def ms_to_ass_time(ms: int) -> str:
    """Format milliseconds as ASS timestamp ``H:MM:SS.cc`` with centisecond rounding."""
    clamped = max(0, int(ms))
    total_cs = (clamped + 5) // 10
    cs = total_cs % 100
    total_s = total_cs // 100
    seconds = total_s % 60
    total_m = total_s // 60
    minutes = total_m % 60
    hours = total_m // 60
    return f"{hours}:{minutes:02d}:{seconds:02d}.{cs:02d}"


def ass_time_to_ms(ts: str) -> int:
    """Parse an ASS timestamp ``H:MM:SS.cc`` into integer milliseconds."""
    m = _ASS_TIME_RE.match(ts)
    if not m:
        raise ValueError(f"Invalid ASS timestamp: {ts!r}")
    hours = int(m.group(1))
    minutes = int(m.group(2))
    seconds = int(m.group(3))
    frac = m.group(4) or "00"
    if len(frac) == 1:
        sub_ms = int(frac) * 100
    elif len(frac) == 2:
        sub_ms = int(frac) * 10
    else:
        sub_ms = int(frac)
    return ((hours * 3600 + minutes * 60 + seconds) * 1000) + sub_ms


def frame_midpoint_ms(
    frame_idx: int,
    pts_ms_list: list[int],
    is_end: bool = False,
) -> int:
    """Compute Aegisub frame-midpoint boundary timestamp rounded to 10ms (0.01s).

    - Start boundary (``is_end=False``): midpoint of ``pts[frame_idx - 1]`` and
      ``pts[frame_idx]``, or ``0`` when ``frame_idx <= 0``.
    - End boundary (``is_end=True``, left-closed right-open): midpoint of
      ``pts[frame_idx]`` and ``pts[frame_idx + 1]``, extrapolating the last
      frame's duration when ``frame_idx`` is at or beyond the last frame.
    """
    n = len(pts_ms_list)
    if n == 0:
        return 0

    def _last_frame_duration() -> float:
        if n >= 2:
            diff = pts_ms_list[-1] - pts_ms_list[-2]
            if diff > 0:
                return float(diff)
            span = pts_ms_list[-1] - pts_ms_list[0]
            if span > 0:
                return float(span) / float(n - 1)
        return 42.0  # ~23.976fps fallback when only 1 frame exists

    if not is_end:
        if frame_idx <= 0:
            return 0
        if frame_idx < n:
            mid = (pts_ms_list[frame_idx - 1] + pts_ms_list[frame_idx]) / 2.0
            return _round_to_cs_ms(mid)
        last_dur = _last_frame_duration()
        prev_pts = pts_ms_list[-1] + (frame_idx - n) * last_dur
        curr_pts = prev_pts + last_dur
        return _round_to_cs_ms((prev_pts + curr_pts) / 2.0)

    # is_end == True (exclusive right boundary after inclusive last frame)
    if frame_idx < 0:
        return 0
    if frame_idx + 1 < n:
        mid = (pts_ms_list[frame_idx] + pts_ms_list[frame_idx + 1]) / 2.0
        return _round_to_cs_ms(mid)

    last_dur = _last_frame_duration()
    curr_pts = pts_ms_list[-1] + (frame_idx - (n - 1)) * last_dur
    next_pts = curr_pts + last_dur
    return _round_to_cs_ms((curr_pts + next_pts) / 2.0)


def _split_override_tokens(block_inner: str) -> tuple[str, list[str]]:
    """Split contents of an ASS ``{...}`` block into (leading_comment, tag_tokens).

    Parenthesis-aware so nested tags inside ``\\t(...)`` stay intact as one token.
    """
    comment_parts: list[str] = []
    tokens: list[str] = []
    current: list[str] = []
    in_tag = False
    paren_depth = 0

    for ch in block_inner:
        if ch == "\\" and paren_depth == 0:
            if in_tag:
                token = "".join(current)
                if token:
                    tokens.append(token)
            else:
                in_tag = True
            current = ["\\"]
            continue

        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1

        if in_tag:
            current.append(ch)
        else:
            comment_parts.append(ch)

    if in_tag and current:
        tokens.append("".join(current))

    return "".join(comment_parts), tokens


def parse_ass_input(
    text: str,
    video_width: int = 1920,
    video_height: int = 1080,
) -> list[AnchorItem]:
    """Parse a full ``.ass`` file or raw ``Dialogue:`` lines into ``AnchorItem`` list."""
    if not text or not text.strip():
        return []

    cleaned = text.lstrip("\ufeff")
    lines = cleaned.splitlines()

    play_res_x = max(1, int(video_width))
    play_res_y = max(1, int(video_height))
    events_format = list(_DEFAULT_EVENTS_FORMAT)

    section = ""
    items: list[AnchorItem] = []

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith(";"):
            continue

        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1].strip().lower()
            continue

        if section == "script info":
            if ":" in stripped:
                key, _, val = stripped.partition(":")
                key_low = key.strip().lower()
                val_str = val.strip()
                if key_low == "playresx":
                    try:
                        parsed_x = int(float(val_str))
                        if parsed_x > 0:
                            play_res_x = parsed_x
                    except ValueError:
                        pass
                elif key_low == "playresy":
                    try:
                        parsed_y = int(float(val_str))
                        if parsed_y > 0:
                            play_res_y = parsed_y
                    except ValueError:
                        pass
            continue

        if stripped.lower().startswith("format:") and (section in ("", "events")):
            fmt_body = stripped.split(":", 1)[1]
            parsed_fields = [f.strip().lower() for f in fmt_body.split(",") if f.strip()]
            if "text" in parsed_fields and "start" in parsed_fields and "end" in parsed_fields:
                events_format = parsed_fields
            continue

        if not stripped.lower().startswith("dialogue:"):
            continue

        payload = stripped.split(":", 1)[1].lstrip()
        max_splits = len(events_format) - 1
        parts = payload.split(",", max_splits)
        if len(parts) < len(events_format):
            continue

        field_map: dict[str, str] = {}
        for idx, field_name in enumerate(events_format):
            field_map[field_name] = parts[idx] if field_name == "text" else parts[idx].strip()

        try:
            rough_start_ms = ass_time_to_ms(field_map.get("start", "0:00:00.00"))
            rough_end_ms = ass_time_to_ms(field_map.get("end", "0:00:00.00"))
        except ValueError:
            continue

        if rough_end_ms < rough_start_ms:
            rough_end_ms = rough_start_ms

        def _parse_int(val: str, default: int = 0) -> int:
            try:
                return int(val)
            except ValueError:
                return default

        ass_text = field_map.get("text", "")
        plain_text = _OVERRIDE_BLOCK_RE.sub("", ass_text)

        leading_match = _LEADING_BLOCK_RE.match(ass_text)
        original_tags = leading_match.group(1) if leading_match else ""

        style = StyleSpec()
        pos_hint_norm: PointNorm | None = None
        move_hint_norm: PointNorm | None = None
        an_val: int | None = None

        for block_match in _OVERRIDE_BLOCK_RE.finditer(ass_text):
            _, tokens = _split_override_tokens(block_match.group(1))
            for tok in tokens:
                if pos_hint_norm is None:
                    m_pos = _POS_TAG_RE.match(tok)
                    if m_pos:
                        px = float(m_pos.group(1)) / float(play_res_x)
                        py = float(m_pos.group(2)) / float(play_res_y)
                        pos_hint_norm = (_clamp(px, 0.0, 1.0), _clamp(py, 0.0, 1.0))
                        continue
                if move_hint_norm is None:
                    m_move = _MOVE_TAG_RE.match(tok)
                    if m_move:
                        mx = float(m_move.group(1)) / float(play_res_x)
                        my = float(m_move.group(2)) / float(play_res_y)
                        move_hint_norm = (_clamp(mx, 0.0, 1.0), _clamp(my, 0.0, 1.0))
                        continue
                if an_val is None:
                    m_an = _AN_TAG_RE.match(tok)
                    if m_an:
                        an_val = int(m_an.group(1))
                        style.an = an_val
                        continue
                if style.fill_bgr is None:
                    m_fill = _FILL_COLOR_TAG_RE.match(tok)
                    if m_fill and m_fill.group(1):
                        style.fill_bgr = _normalize_ass_bgr(m_fill.group(1))
                        continue
                if style.border_bgr is None:
                    m_border = _BORDER_COLOR_TAG_RE.match(tok)
                    if m_border and m_border.group(1):
                        style.border_bgr = _normalize_ass_bgr(m_border.group(1))
                        continue

        if pos_hint_norm is None:
            if move_hint_norm is not None:
                pos_hint_norm = move_hint_norm
            elif an_val is not None:
                pos_hint_norm = _AN_TO_NORM_POS.get(an_val)

        ass_meta = AssMeta(
            layer=_parse_int(field_map.get("layer", "0"), 0),
            style=field_map.get("style", DEFAULT_HORIZONTAL_STYLE_NAME) or DEFAULT_HORIZONTAL_STYLE_NAME,
            name=field_map.get("name", ""),
            margin_l=_parse_int(field_map.get("marginl", "0"), 0),
            margin_r=_parse_int(field_map.get("marginr", "0"), 0),
            margin_v=_parse_int(field_map.get("marginv", "0"), 0),
            effect=field_map.get("effect", ""),
            original_tags=original_tags,
        )

        item_id = f"{len(items) + 1:03d}"
        items.append(
            AnchorItem(
                id=item_id,
                source="ass_import",
                anchor_pts_ms=(rough_start_ms + rough_end_ms) // 2,
                anchor_frame=0,
                roi_norm=None,
                rough_start_ms=rough_start_ms,
                rough_end_ms=rough_end_ms,
                pos_hint_norm=pos_hint_norm,
                roi_confidence=1.0,
                raw_text="",
                zh_text=plain_text,
                ass_text=ass_text,
                status="PENDING",
                ass_meta=ass_meta,
                style=style,
                align_result=None,
            )
        )

    return items


def merge_controlled_ass_tags(
    text: str,
    style: StyleSpec,
    pos_xy: tuple[float, float] | None = None,
    fade_in_ms: int = 0,
    fade_out_ms: int = 0,
) -> str:
    """Non-destructively update ``\\an``, ``\\pos``, ``\\fad``, ``\\1c``/``\\c``, and ``\\3c``.

    Only the leading ``{...}`` override block is modified. ``\\bord``, ``\\shad``,
    and all other user-written tags (e.g. ``\\frz``, ``\\fs``, ``\\blur``, ``\\fn``,
    ``\\fscx``, ``\\clip``, ``\\t(...)``) as well as all mid-line ``{...}`` blocks
    are preserved verbatim.
    """
    leading_match = _LEADING_BLOCK_RE.match(text)
    if leading_match:
        comment, tokens = _split_override_tokens(leading_match.group(1))
        body = text[leading_match.end():]
    else:
        comment, tokens = "", []
        body = text

    existing_pos_token: str | None = None
    existing_fill_token: str | None = None
    existing_border_token: str | None = None
    preserved_tokens: list[str] = []

    for tok in tokens:
        if _AN_TAG_RE.match(tok):
            continue
        if _POS_TAG_RE.match(tok):
            if existing_pos_token is None:
                existing_pos_token = tok
            continue
        if _FAD_TAG_RE.match(tok):
            continue
        if _FILL_COLOR_TAG_RE.match(tok):
            if existing_fill_token is None:
                existing_fill_token = tok
            continue
        if _BORDER_COLOR_TAG_RE.match(tok):
            if existing_border_token is None:
                existing_border_token = tok
            continue
        preserved_tokens.append(tok)

    controlled_tokens: list[str] = []

    if style.use_pos:
        if 1 <= int(style.an) <= 9:
            controlled_tokens.append(f"\\an{int(style.an)}")
        if pos_xy is not None:
            px = _format_ass_number(pos_xy[0])
            py = _format_ass_number(pos_xy[1])
            controlled_tokens.append(f"\\pos({px},{py})")
        elif existing_pos_token is not None:
            controlled_tokens.append(existing_pos_token)

    if style.use_fad:
        fi = quantize_fade_ms(fade_in_ms, min_positive=fade_in_ms > 0)
        fo = quantize_fade_ms(fade_out_ms, min_positive=fade_out_ms > 0)
        if fi > 0 or fo > 0:
            controlled_tokens.append(f"\\fad({fi},{fo})")

    if style.use_color:
        if style.fill_bgr is not None:
            controlled_tokens.append(f"\\1c{_normalize_ass_bgr(style.fill_bgr)}")
        elif existing_fill_token is not None:
            controlled_tokens.append(existing_fill_token)

        if style.border_bgr is not None:
            controlled_tokens.append(f"\\3c{_normalize_ass_bgr(style.border_bgr)}")
        elif existing_border_token is not None:
            controlled_tokens.append(existing_border_token)

    combined_inner = comment + "".join(controlled_tokens) + "".join(preserved_tokens)
    if combined_inner:
        return f"{{{combined_inner}}}{body}"
    return body


def _compute_item_pos_xy(
    item: AnchorItem,
    play_res_x: int,
    play_res_y: int,
) -> tuple[float, float] | None:
    if item.roi_norm is not None:
        rx, ry, rw, rh = item.roi_norm
        an = int(item.style.an) if 1 <= int(item.style.an) <= 9 else 5
        if an in (1, 4, 7):
            nx = rx
        elif an in (3, 6, 9):
            nx = rx + rw
        else:
            nx = rx + rw / 2.0

        if an in (7, 8, 9):
            ny = ry
        elif an in (1, 2, 3):
            ny = ry + rh
        else:
            ny = ry + rh / 2.0

        return (nx * float(play_res_x), ny * float(play_res_y))

    if item.pos_hint_norm is not None:
        return (
            item.pos_hint_norm[0] * float(play_res_x),
            item.pos_hint_norm[1] * float(play_res_y),
        )

    return None


def format_dialogue_line(
    item: AnchorItem,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
) -> str:
    """Format an ``AnchorItem`` as a single Aegisub-compatible ``Dialogue:`` line."""
    if item.align_result is not None:
        start_ms = item.align_result.start_ms
        end_ms = item.align_result.end_ms
        fade_in_ms = item.align_result.fade_in_ms
        fade_out_ms = item.align_result.fade_out_ms
    else:
        start_ms = (
            item.rough_start_ms
            if item.rough_start_ms is not None
            else item.anchor_pts_ms
        )
        end_ms = (
            item.rough_end_ms
            if item.rough_end_ms is not None
            else start_ms + 2000
        )
        fade_in_ms = 0
        fade_out_ms = 0

    if end_ms < start_ms:
        end_ms = start_ms

    if item.ass_text:
        base_text = item.ass_text
    else:
        plain = item.zh_text or item.raw_text
        if item.ass_meta.original_tags:
            base_text = f"{{{item.ass_meta.original_tags}}}{plain}"
        else:
            base_text = plain

    base_text = base_text.replace("\r\n", "\\N").replace("\n", "\\N").replace("\r", "\\N")
    pos_xy = _compute_item_pos_xy(item, play_res_x, play_res_y)
    merged_text = merge_controlled_ass_tags(
        base_text,
        item.style,
        pos_xy=pos_xy,
        fade_in_ms=fade_in_ms,
        fade_out_ms=fade_out_ms,
    )

    meta = item.ass_meta
    raw_style = meta.style.replace(",", " ") if meta.style else DEFAULT_HORIZONTAL_STYLE_NAME
    style_name = apply_vertical_style_name(raw_style, True) if item.style.is_vertical else raw_style
    actor_name = meta.name.replace(",", " ")
    effect_name = meta.effect.replace(",", " ")

    return (
        f"Dialogue: {int(meta.layer)},"
        f"{ms_to_ass_time(start_ms)},"
        f"{ms_to_ass_time(end_ms)},"
        f"{style_name},"
        f"{actor_name},"
        f"{int(meta.margin_l)},"
        f"{int(meta.margin_r)},"
        f"{int(meta.margin_v)},"
        f"{effect_name},"
        f"{merged_text}"
    )


def format_dialogue_lines(
    items: list[AnchorItem],
    play_res_x: int = 1920,
    play_res_y: int = 1080,
) -> str:
    """Format multiple ``AnchorItem`` objects as newline-separated ``Dialogue:`` lines."""
    return "\n".join(
        format_dialogue_line(item, play_res_x=play_res_x, play_res_y=play_res_y)
        for item in items
    )


def export_ass(
    project: ProjectState,
    output_path: str | Path,
) -> Path:
    """Write a complete UTF-8-SIG ``.ass`` file with PlayRes, YCbCr Matrix, Styles, and Events."""
    play_res_x = max(1, int(project.play_res_x))
    play_res_y = max(1, int(project.play_res_y))
    ycbcr_matrix = project.ycbcr_matrix or "TV.709"

    style_names: list[str] = [DEFAULT_HORIZONTAL_STYLE_NAME, DEFAULT_VERTICAL_STYLE_NAME]
    vertical_styles: set[str] = {DEFAULT_VERTICAL_STYLE_NAME}
    for item in project.items:
        raw_style = (item.ass_meta.style or DEFAULT_HORIZONTAL_STYLE_NAME).replace(",", " ")
        sname = apply_vertical_style_name(raw_style, True) if item.style.is_vertical else raw_style
        if sname not in style_names:
            style_names.append(sname)
        if item.style.is_vertical or sname.endswith(" - 竖") or sname.endswith("-V"):
            vertical_styles.add(sname)

    lines: list[str] = [
        "[Script Info]",
        "; Script generated by Screen Text Alignment Tool",
        "Title: Screen Text Alignment Output",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        f"YCbCr Matrix: {ycbcr_matrix}",
        f"PlayResX: {play_res_x}",
        f"PlayResY: {play_res_y}",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
    ]

    for sname in style_names:
        if sname == DEFAULT_HORIZONTAL_STYLE_NAME:
            lines.append(DEFAULT_HORIZONTAL_STYLE_LINE)
            continue
        if sname == DEFAULT_VERTICAL_STYLE_NAME:
            lines.append(DEFAULT_VERTICAL_STYLE_LINE)
            continue
        is_vert_style = sname in vertical_styles or sname.endswith(" - 竖") or sname.endswith("-V")
        if is_vert_style:
            lines.append(
                f"Style: {sname},@思源黑体 CN,200,&H00FFFFFF,&H000019FF,&H00000000,&H00000000,"
                f"-1,0,0,0,100,100,10,-90,1,8,0,2,11,11,11,1"
            )
        else:
            lines.append(
                f"Style: {sname},思源黑体 CN,70,&H00FFFFFF,&H000019FF,&H00000000,&H00000000,"
                f"-1,0,0,0,100,100,2,0,1,3,0,2,11,11,11,1"
            )

    lines.extend(
        [
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    for item in project.items:
        lines.append(
            format_dialogue_line(item, play_res_x=play_res_x, play_res_y=play_res_y)
        )

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return target


_VERTICAL_DEFAULT_STYLES_LOWER = frozenset(
    {"screen", "default", "screen-v", "屏字", "屏字 - 竖"}
)


def apply_vertical_style_name(style_name: str, is_vertical: bool) -> str:
    """Toggle the vertical ASS style suffix cleanly using ``屏字 - 竖`` / ``<Name> - 竖``.

    - When ``is_vertical=True``: default names (empty, ``Screen``, ``Default``, ``屏字``,
      ``Screen-V``, ``屏字 - 竖``) become ``"屏字 - 竖"``; custom styles become
      ``"<Name> - 竖"`` (converting trailing ``-V`` to `` - 竖`` idempotently).
    - When ``is_vertical=False``: ``"屏字 - 竖"`` -> ``"屏字"``, ``"Screen-V"`` -> ``"Screen"``,
      and custom styles strip trailing ``" - 竖"`` or ``"-V"``.
    """
    base = (style_name or "").strip()
    if is_vertical:
        if not base or base.lower() in _VERTICAL_DEFAULT_STYLES_LOWER:
            return "屏字 - 竖"
        if base.endswith(" - 竖"):
            return base
        if base.endswith("-V"):
            stem = base[:-2].strip()
            if not stem or stem.lower() in _VERTICAL_DEFAULT_STYLES_LOWER:
                return "屏字 - 竖"
            return f"{stem} - 竖"
        return f"{base} - 竖"

    if base == "屏字 - 竖":
        return DEFAULT_HORIZONTAL_STYLE_NAME
    if base.lower() == "screen-v":
        return "Screen"
    if base in ("- 竖", "-V"):
        return DEFAULT_HORIZONTAL_STYLE_NAME
    if base.endswith(" - 竖"):
        stripped = base[:-4].strip()
        return stripped if stripped else DEFAULT_HORIZONTAL_STYLE_NAME
    if base.endswith("-V"):
        stripped = base[:-2].strip()
        return stripped if stripped else DEFAULT_HORIZONTAL_STYLE_NAME
    return base if base else DEFAULT_HORIZONTAL_STYLE_NAME


def _analyze_near_square_vertical(roi_image: Any) -> bool:
    """Disambiguate near-square ROIs using gradient/edge spatial spread."""
    bgr = _to_bgr_array(roi_image)
    if bgr is None or bgr.shape[0] < 6 or bgr.shape[1] < 6:
        return False

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Trim a tiny outer margin to avoid ROI/frame border bias.
    my = min(2, h // 10)
    mx = min(2, w // 10)
    inner = gray[my : h - my, mx : w - mx] if (h - 2 * my >= 4 and w - 2 * mx >= 4) else gray

    gx = cv2.Sobel(inner, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(inner, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    peak = float(mag.max())
    if peak < 1e-3:
        return False

    thresh = max(float(np.percentile(mag, 85)), peak * 0.30)
    edge_mask = mag >= thresh
    ys, xs = np.nonzero(edge_mask)
    if len(ys) < 8:
        return False

    y_std = float(np.std(ys))
    x_std = float(np.std(xs))
    if x_std < 1e-3:
        return y_std > 0.0

    # Also compare 10th-90th percentile pixel span of strong edges.
    y_span = float(np.percentile(ys, 90) - np.percentile(ys, 10))
    x_span = float(np.percentile(xs, 90) - np.percentile(xs, 10))
    std_ratio = y_std / x_std
    span_ratio = (y_span / x_span) if x_span > 1e-3 else std_ratio
    return (0.5 * std_ratio + 0.5 * span_ratio) >= 1.12


def detect_vertical_orientation(
    roi_norm: RoiNorm | None = None,
    roi_image: Any = None,
    video_width: int = 1920,
    video_height: int = 1080,
) -> bool:
    """Detect whether a screen-text ROI is vertically oriented.

    Always evaluates pixel dimensions (never raw normalized aspect ratio) so a
    16:9 normalized square such as ``(0.1, 0.1, 0.1, 0.1)`` (192x108 px) is
    correctly classified as horizontal.
    """
    px_w = 0.0
    px_h = 0.0

    if roi_norm is not None:
        px_w = float(roi_norm[2]) * float(max(1, int(video_width)))
        px_h = float(roi_norm[3]) * float(max(1, int(video_height)))
    elif roi_image is not None:
        if isinstance(roi_image, Image.Image):
            iw, ih = roi_image.size
            px_w, px_h = float(iw), float(ih)
        else:
            arr = np.asarray(roi_image)
            if arr.ndim >= 2:
                px_h, px_w = float(arr.shape[0]), float(arr.shape[1])

    if px_w <= 0.0 or px_h <= 0.0:
        return False

    if px_h >= 1.35 * px_w:
        return True
    if px_w >= 1.25 * px_h:
        return False

    aspect = px_h / px_w
    if 1.05 <= aspect < 1.35 and roi_image is not None:
        return _analyze_near_square_vertical(roi_image)

    return False


def _to_bgr_array(roi_image: Any) -> np.ndarray | None:
    """Convert an OpenCV BGR array or PIL Image to a 3-channel uint8 BGR ndarray."""
    if roi_image is None:
        return None
    if isinstance(roi_image, Image.Image):
        rgb = np.asarray(roi_image.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    arr = np.asarray(roi_image)
    if arr.size == 0:
        return None
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[:, :, :3]
    else:
        return None
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _kmeans_dominant_bgrs(pixels_bgr: np.ndarray, k: int) -> list[tuple[np.ndarray, int]]:
    """Run deterministic OpenCV K-Means on (N, 3) BGR pixels, returning (center_bgr, count) desc."""
    if pixels_bgr.size == 0:
        return []
    pts = pixels_bgr.reshape(-1, 3)
    if len(pts) > 12000:
        stride = max(1, len(pts) // 12000)
        pts = pts[::stride]

    unique_colors = np.unique(pts, axis=0)
    effective_k = max(1, min(int(k), len(unique_colors)))
    if effective_k == 1:
        mean_bgr = np.mean(pts, axis=0)
        return [(mean_bgr, len(pts))]

    samples = pts.astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(42)
    _, labels, centers = cv2.kmeans(
        samples,
        effective_k,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    counts = np.bincount(labels.ravel(), minlength=effective_k)
    order = np.argsort(-counts)
    return [(centers[idx], int(counts[idx])) for idx in order if counts[idx] > 0]


def _bgr_vec_to_ass(bgr: np.ndarray) -> str:
    b, g, r = float(bgr[0]), float(bgr[1]), float(bgr[2])
    return rgb_to_ass_bgr(int(round(r)), int(round(g)), int(round(b)))


def _quantize_lab_clusters(
    bgr: np.ndarray,
    k: int,
    flat_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[int]]:
    """Quantize an (H, W, 3) BGR image in CIE Lab space via deterministic OpenCV K-Means.

    When ``flat_mask`` (bool HxW of low-gradient plateau pixels) is provided and has enough
    support, centers are fitted exclusively on flat pixels and near-duplicate Lab centers
    are merged so 1px anti-aliasing transition bands never steal clusters.

    Returns ``(label_map[H, W], cluster_median_bgrs, cluster_counts)`` ordered by
    cluster index ``0..len(kept)-1``.
    """
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab_flat = lab.reshape(-1, 3)
    bgr_flat = bgr.reshape(-1, 3)

    use_flat = False
    flat_vec: np.ndarray | None = None
    if flat_mask is not None and flat_mask.shape == (h, w):
        flat_vec = np.asarray(flat_mask, dtype=bool).ravel()
        if int(np.count_nonzero(flat_vec)) >= max(64, int(0.10 * h * w)):
            use_flat = True

    fit_lab = lab_flat[flat_vec] if (use_flat and flat_vec is not None) else lab_flat

    if len(fit_lab) > 20000:
        stride = max(1, len(fit_lab) // 20000)
        sample_lab = fit_lab[::stride]
    else:
        sample_lab = fit_lab

    unique_lab = np.unique(sample_lab, axis=0)
    effective_k = max(1, min(int(k), len(unique_lab)))

    if effective_k == 1:
        label_map = np.zeros((h, w), dtype=np.int32)
        src_bgr = bgr_flat[flat_vec] if (use_flat and flat_vec is not None and int(np.count_nonzero(flat_vec)) >= 16) else bgr_flat
        med = np.median(src_bgr, axis=0).astype(np.float32)
        return label_map, [med], [h * w]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    cv2.setRNGSeed(42)
    _, sample_labels, centers_lab = cv2.kmeans(
        sample_lab.astype(np.float32),
        effective_k,
        None,
        criteria,
        4,
        cv2.KMEANS_PP_CENTERS,
    )

    # Merge near-duplicate Lab centers (distance < 10.0) in descending sample-count order.
    sample_counts = np.bincount(sample_labels.ravel(), minlength=effective_k)
    order = np.argsort(-sample_counts)
    kept_centers: list[np.ndarray] = []
    for idx in order.tolist():
        if sample_counts[idx] <= 0:
            continue
        c = centers_lab[idx]
        if any(float(np.linalg.norm(c - prev)) < 10.0 for prev in kept_centers):
            continue
        kept_centers.append(c)
    if not kept_centers:
        kept_centers = [centers_lab[int(order[0])]]
    merged_centers = np.stack(kept_centers, axis=0).astype(np.float32)
    num_kept = int(merged_centers.shape[0])

    # Assign every pixel to its nearest kept Lab cluster center.
    diff = lab_flat[:, None, :].astype(np.float32) - merged_centers[None, :, :]
    sq_dists = np.sum(diff * diff, axis=2)
    labels_flat = np.argmin(sq_dists, axis=1).astype(np.int32)
    label_map = labels_flat.reshape(h, w)

    counts: list[int] = []
    median_bgrs: list[np.ndarray] = []
    for cid in range(num_kept):
        mask = labels_flat == cid
        cnt = int(np.count_nonzero(mask))
        counts.append(cnt)
        if cnt > 0:
            if flat_vec is not None:
                flat_cid = mask & flat_vec
                if int(np.count_nonzero(flat_cid)) >= 16:
                    median_bgrs.append(np.median(bgr_flat[flat_cid], axis=0).astype(np.float32))
                    continue
            median_bgrs.append(np.median(bgr_flat[mask], axis=0).astype(np.float32))
        else:
            median_bgrs.append(np.zeros(3, dtype=np.float32))

    return label_map, median_bgrs, counts


def _extract_interior_text_mask(mask: np.ndarray) -> np.ndarray:
    """Keep interior non-border-touching components when substantial interior exists."""
    h, w = mask.shape[:2]
    num_labels, comp_map, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    total_area = int(np.count_nonzero(mask))
    interior = np.zeros_like(mask)
    interior_area = 0
    for cid in range(1, num_labels):
        x, y, cw, ch, area = stats[cid]
        if area < 4:
            continue
        touches_border = (x <= 1) or (y <= 1) or (x + cw >= w - 1) or (y + ch >= h - 1)
        if not touches_border:
            interior[comp_map == cid] = 255
            interior_area += int(area)

    if interior_area >= max(16, int(total_area * 0.25)):
        return interior
    return mask


def extract_kmeans_colors(
    roi_image: Any,
    k: int = 4,
) -> StyleSpec:
    """Estimate text fill (``\\1c``) and immediate stroke outline (``\\3c``) ASS BGR colors.

    Expects an OpenCV BGR ``np.ndarray`` (or PIL ``Image``). Quantizes pixels in CIE Lab
    space, identifies the text-fill cluster by character-stroke geometry and insulation
    from background/banner plates, then samples a tight stroke-adjacent ring around the
    fill mask for the outline color. Always leaves ``border_size=None`` (``\\bord`` and
    ``\\shad`` are never auto-populated).
    """
    bgr = _to_bgr_array(roi_image)
    if bgr is None or bgr.shape[0] < 2 or bgr.shape[1] < 2:
        return StyleSpec(
            border_size=None,
            is_vertical=detect_vertical_orientation(roi_image=roi_image),
        )

    is_vertical = detect_vertical_orientation(roi_image=bgr)
    h, w = bgr.shape[:2]
    total_px = float(h * w)

    # Precompute Sobel gradient magnitude and flat plateau mask BEFORE Lab K-Means
    # so 1px anti-aliasing transition bands cannot steal cluster centers.
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    grad_norm = grad_mag / max(1.0, float(np.percentile(grad_mag, 98)))

    flat_thresh = max(20.0, float(np.percentile(grad_mag, 55)))
    flat_mask = grad_mag <= flat_thresh
    if int(np.count_nonzero(flat_mask)) < max(64, int(0.15 * total_px)):
        flat_thresh = max(25.0, float(np.percentile(grad_mag, 70)))
        flat_mask = grad_mag <= flat_thresh

    # Quantize with >= 5 clusters so outer bg, banner plate, polka-dots, outline, and text separate cleanly.
    k_quant = max(5, int(k))
    label_map, cluster_bgrs, cluster_counts = _quantize_lab_clusters(
        bgr, k_quant, flat_mask=flat_mask
    )
    num_clusters = len(cluster_bgrs)

    # Build candidate color list ordered by pixel weight descending.
    order_by_count = sorted(range(num_clusters), key=lambda i: -cluster_counts[i])
    raw_candidates: list[str] = []
    for cid in order_by_count:
        if cluster_counts[cid] <= 0:
            continue
        hex_col = _bgr_vec_to_ass(cluster_bgrs[cid])
        if hex_col not in raw_candidates:
            raw_candidates.append(hex_col)

    if num_clusters < 2:
        fill_hex = raw_candidates[0] if raw_candidates else "&HFFFFFF&"
        return StyleSpec(
            fill_bgr=fill_hex,
            border_bgr="&H000000&",
            border_size=None,
            candidate_colors_bgr=raw_candidates or [fill_hex],
            is_vertical=is_vertical,
        )

    # Build ROI border mask and central band mask.
    border_pad = max(1, min(2, h // 12, w // 12))
    border_mask = np.zeros((h, w), dtype=np.uint8)
    border_mask[:border_pad, :] = 255
    border_mask[h - border_pad :, :] = 255
    border_mask[:, :border_pad] = 255
    border_mask[:, w - border_pad :] = 255
    border_total = float(max(1, np.count_nonzero(border_mask)))

    y0 = int(round(h * 0.15))
    y1 = max(y0 + 1, int(round(h * 0.85)))
    x0 = int(round(w * 0.03))
    x1 = max(x0 + 1, int(round(w * 0.97)))
    center_mask = np.zeros((h, w), dtype=np.uint8)
    center_mask[y0:y1, x0:x1] = 255

    # 1. Identify background & banner-plate pixels:
    #    - Any connected component touching >= 2 sides of ROI border OR having high border occupancy
    #    - Any giant single interior plate spanning most of the ROI (>= 22% area & >= 65% width & >= 50% height)
    bg_plate_mask = np.zeros((h, w), dtype=np.uint8)
    cluster_masks: list[np.ndarray] = []
    cluster_stats: list[dict[str, float]] = []

    kernel3 = np.ones((3, 3), dtype=np.uint8)

    for cid in range(num_clusters):
        cmask = np.where(label_map == cid, 255, 0).astype(np.uint8)
        cluster_masks.append(cmask)
        area_px = float(cluster_counts[cid])
        area_frac = area_px / total_px

        border_hits = float(np.count_nonzero((cmask > 0) & (border_mask > 0)))
        border_share = border_hits / border_total
        border_self_ratio = border_hits / max(1.0, area_px)
        center_ratio = float(np.count_nonzero((cmask > 0) & (center_mask > 0))) / max(1.0, area_px)

        num_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(cmask, connectivity=8)
        interior_cc_count = 0
        medium_interior_cc = 0
        interior_px = 0.0
        max_cc_area_frac = 0.0
        min_x_span, max_x_span = w, 0
        plate_px = 0.0

        for idx in range(1, num_cc):
            cx, cy, cw, ch, carea = stats[idx]
            if carea < 4:
                continue
            cfrac = float(carea) / total_px
            if cfrac > max_cc_area_frac:
                max_cc_area_frac = cfrac

            touches_l = cx <= 1
            touches_r = (cx + cw) >= (w - 1)
            touches_t = cy <= 1
            touches_b = (cy + ch) >= (h - 1)
            edges_touched = int(touches_l) + int(touches_r) + int(touches_t) + int(touches_b)
            touches_any = edges_touched > 0

            is_giant_plate = (
                cfrac >= 0.22 and (cw / float(w)) >= 0.65 and (ch / float(h)) >= 0.50
            )
            is_spanning_edge = (
                edges_touched >= 3
                or (touches_l and touches_r and (ch / float(h)) >= 0.25)
                or (touches_t and touches_b and (cw / float(w)) >= 0.25)
                or (edges_touched >= 2 and cfrac >= 0.08)
            )
            is_bg_comp = (
                is_spanning_edge
                or (touches_any and cfrac >= 0.12)
                or is_giant_plate
            )
            if is_bg_comp:
                bg_plate_mask[cc_map == idx] = 255
                plate_px += float(carea)

            if not touches_any and not is_giant_plate:
                interior_cc_count += 1
                interior_px += float(carea)
                if 0.0005 <= cfrac <= 0.15:
                    medium_interior_cc += 1
                min_x_span = min(min_x_span, int(cx))
                max_x_span = max(max_x_span, int(cx + cw))

        horiz_spread = (
            float(max(0, max_x_span - min_x_span)) / float(w)
            if interior_cc_count > 0
            else 0.0
        )

        # Boundary edge contrast around this cluster's mask.
        boundary = cv2.dilate(cmask, kernel3, iterations=1) & (~cmask)
        boundary_contrast = (
            float(np.mean(grad_norm[boundary > 0]))
            if np.count_nonzero(boundary) > 0
            else 0.0
        )

        cluster_stats.append(
            {
                "area_frac": area_frac,
                "border_share": border_share,
                "border_self_ratio": border_self_ratio,
                "center_ratio": center_ratio,
                "interior_frac": interior_px / max(1.0, area_px),
                "plate_frac": plate_px / max(1.0, area_px),
                "interior_cc_count": float(interior_cc_count),
                "medium_interior_cc": float(medium_interior_cc),
                "horiz_spread": horiz_spread,
                "max_cc_area_frac": max_cc_area_frac,
                "boundary_contrast": boundary_contrast,
            }
        )

    # Dilate bg_plate_mask slightly so direct contact with background/banner plate is measured cleanly.
    bg_plate_dilated = cv2.dilate(bg_plate_mask, kernel3, iterations=1)

    # 2. Score each cluster as candidate text fill (\1c).
    best_fill_cid = order_by_count[0]
    best_fill_score = -1e9

    for cid in range(num_clusters):
        st = cluster_stats[cid]
        area_frac = st["area_frac"]
        if area_frac < 0.004:
            continue

        cmask = cluster_masks[cid]
        # Measure how much of this cluster's exterior boundary directly touches background/banner plate.
        # Text fill inside an outline is shielded (bg_contact ~= 0); outline directly touches plate/bg!
        interior_cmask = _extract_interior_text_mask(cmask)
        c_ring = cv2.dilate(interior_cmask, kernel3, iterations=1) & (~interior_cmask)
        c_ring_px = int(np.count_nonzero(c_ring))
        if c_ring_px > 0:
            bg_contact = float(np.count_nonzero((c_ring > 0) & (bg_plate_dilated > 0))) / float(c_ring_px)
        else:
            bg_contact = 1.0

        # Also check stroke thickness / compactness via distance transform (fill strokes are fuller than thin rings).
        dt = cv2.distanceTransform(interior_cmask, cv2.DIST_L2, 5)
        mean_dt = float(np.mean(dt[interior_cmask > 0])) if np.count_nonzero(interior_cmask) > 0 else 0.0
        dt_score = _clamp(mean_dt / max(2.0, h * 0.05), 0.0, 1.5)

        # Anti-aliasing fringe metrics: thin 1px high-gradient edges vanish on erosion and have low flat ratio.
        eroded_c = cv2.erode(interior_cmask, kernel3, iterations=1)
        erode_keep = float(np.count_nonzero(eroded_c)) / max(1.0, float(np.count_nonzero(interior_cmask)))
        cluster_flat_ratio = float(np.count_nonzero((cmask > 0) & flat_mask)) / max(1.0, float(cluster_counts[cid]))

        score = 0.0
        # Strong penalty for background / banner plate clusters.
        score -= 4.5 * st["plate_frac"]
        score -= 3.5 * st["border_share"]
        if area_frac > 0.65:
            score -= 4.0 * (area_frac - 0.65)
        elif area_frac < 0.015:
            score -= 1.5

        # Strong penalty for thin high-gradient anti-aliasing transition fringes.
        if cluster_flat_ratio < 0.30:
            score -= 3.5 * (0.30 - cluster_flat_ratio) / 0.30
        if erode_keep < 0.12:
            score -= 2.0 * (0.12 - erode_keep) / 0.12

        # Strong reward for sitting cleanly in the interior & central band.
        score += 2.5 * st["interior_frac"]
        score += 1.8 * st["center_ratio"]

        # Reward dominant non-plate text area so main body text beats minor local emphasis words.
        interior_area_frac = area_frac * st["interior_frac"]
        score += 3.0 * min(1.0, interior_area_frac / 0.25)

        # Key topological reward: text fill is insulated from bg/banner plate by its outline!
        score += 3.2 * (1.0 - bg_contact)

        # Multi-component character geometry (Japanese/Latin captions produce many interior strokes).
        score += 1.6 * min(1.0, st["medium_interior_cc"] / 6.0)
        score += 0.9 * st["horiz_spread"]

        # Crisp boundary contrast & compact stroke thickness.
        score += 1.2 * min(1.5, st["boundary_contrast"])
        score += 0.6 * dt_score

        if score > best_fill_score:
            best_fill_score = score
            best_fill_cid = cid

    # 3. Extract pure fill color (\1c) from eroded flat interior core of winning fill cluster.
    raw_fill_mask = cluster_masks[best_fill_cid]
    fill_mask = _extract_interior_text_mask(raw_fill_mask)
    eroded_fill = cv2.erode(fill_mask, kernel3, iterations=1)
    eroded_flat = (eroded_fill > 0) & flat_mask
    if int(np.count_nonzero(eroded_flat)) >= 16:
        sample_fill_mask = eroded_flat
    elif int(np.count_nonzero(eroded_fill)) >= 16:
        sample_fill_mask = eroded_fill > 0
    else:
        sample_fill_mask = fill_mask > 0
    fill_bgr_vec = np.median(bgr[sample_fill_mask], axis=0).astype(np.float32)
    fill_hex = _bgr_vec_to_ass(fill_bgr_vec)

    # 4. Identify text outline color (\3c) from a clean elliptical ring around fill_mask.
    short_side = min(h, w)
    ring_outer = max(2, min(5, int(round(short_side * 0.045))))
    outer_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (ring_outer * 2 + 1, ring_outer * 2 + 1)
    )
    dilated_outer = cv2.dilate(fill_mask, outer_kernel, iterations=1) > 0
    full_ring = dilated_outer & (fill_mask == 0)
    clean_ring = (
        dilated_outer & (cv2.dilate(fill_mask, kernel3, iterations=1) == 0)
        if ring_outer >= 3
        else None
    )

    def _sample_ring(ring_bool: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        ring_px = bgr[ring_bool]
        if len(ring_px) < 8:
            return None
        ring_lbl = label_map[ring_bool]
        ring_flt = flat_mask[ring_bool]

        # Return ALL distinct non-fill pixels inside the ring so thin 2-3px high-gradient
        # outlines (e.g. vertical white text with dark border) are never discarded before voting.
        d_all = np.linalg.norm(
            ring_px.astype(np.float32) - fill_bgr_vec.reshape(1, 3), axis=1
        )
        sel_all = d_all > 35.0
        if int(np.count_nonzero(sel_all)) >= 8:
            return ring_px[sel_all], ring_lbl[sel_all], ring_flt[sel_all]
        return None

    border_bgr_vec: np.ndarray | None = None
    ring_sample = _sample_ring(clean_ring) if clean_ring is not None else None
    if ring_sample is None:
        ring_sample = _sample_ring(full_ring)

    if ring_sample is not None:
        distinct_ring_px, distinct_ring_labels, distinct_ring_flat = ring_sample
        ring_counts: dict[int, int] = {}
        for cid_val in distinct_ring_labels.tolist():
            if cid_val == best_fill_cid:
                continue
            if float(np.linalg.norm(cluster_bgrs[cid_val] - fill_bgr_vec)) <= 35.0:
                continue
            ring_counts[cid_val] = ring_counts.get(cid_val, 0) + 1

        if ring_counts:
            total_votes = float(sum(ring_counts.values()))
            non_plate_votes = {
                cid_v: cnt
                for cid_v, cnt in ring_counts.items()
                if cluster_stats[cid_v]["plate_frac"] < 0.50
            }
            best_border_cid: int
            if non_plate_votes:
                top_np_cid, top_np_cnt = max(non_plate_votes.items(), key=lambda kv: kv[1])
                if (float(top_np_cnt) / max(1.0, total_votes)) >= 0.25:
                    best_border_cid = top_np_cid
                else:
                    best_border_cid = max(ring_counts.items(), key=lambda kv: kv[1])[0]
            else:
                best_border_cid = max(ring_counts.items(), key=lambda kv: kv[1])[0]

            sel_cid = distinct_ring_labels == best_border_cid
            sel_cnt = int(np.count_nonzero(sel_cid))
            sel_flat = sel_cid & distinct_ring_flat
            sel_flat_cnt = int(np.count_nonzero(sel_flat))
            if sel_cnt >= 8:
                if sel_flat_cnt >= 8 and (float(sel_flat_cnt) / float(sel_cnt)) >= 0.40:
                    border_bgr_vec = np.median(distinct_ring_px[sel_flat], axis=0).astype(np.float32)
                else:
                    border_bgr_vec = np.median(distinct_ring_px[sel_cid], axis=0).astype(np.float32)
            else:
                border_bgr_vec = cluster_bgrs[best_border_cid]
        else:
            border_clusters = _kmeans_dominant_bgrs(distinct_ring_px, 2)
            if border_clusters:
                border_bgr_vec = border_clusters[0][0]

    if border_bgr_vec is not None:
        border_hex = _bgr_vec_to_ass(border_bgr_vec)
    else:
        border_hex = "&H000000&"
        for col in raw_candidates:
            if col != fill_hex:
                border_hex = col
                break

    # Ensure fill and border appear first in candidate_colors_bgr without near-duplicates.
    def _parse_ass_bgr(hex_str: str) -> np.ndarray:
        hval = _normalize_ass_bgr(hex_str)[2:8]
        return np.array([int(hval[0:2], 16), int(hval[2:4], 16), int(hval[4:6], 16)], dtype=np.float32)

    ordered_candidates: list[str] = []
    ordered_vecs: list[np.ndarray] = []
    for col in [fill_hex, border_hex, *raw_candidates]:
        if not col:
            continue
        vec = _parse_ass_bgr(col)
        if any(float(np.linalg.norm(vec - prev)) < 18.0 for prev in ordered_vecs):
            continue
        ordered_candidates.append(col)
        ordered_vecs.append(vec)
    max_candidates = max(4, int(k))
    ordered_candidates = ordered_candidates[:max_candidates]

    return StyleSpec(
        fill_bgr=fill_hex,
        border_bgr=border_hex,
        border_size=None,
        candidate_colors_bgr=ordered_candidates,
        is_vertical=is_vertical,
    )
