"""Contact sheet, ZIP bundle export, Prompt template, and LLM translation reply parser."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import AnchorItem
from .style_ass import ms_to_ass_time

DEFAULT_PROMPT_TEMPLATE: str = (
    "请识别并翻译以下编号图片中的所有日文/英文屏字（看板、标题、注释等）为自然简洁的中文。\n"
    "请严格按编号逐行输出，格式为 `#001: 中文译文`，不要输出多余解释；\n"
    "若某格无法辨认或无需翻译，请输出 `#编号: [待核对]`。\n\n"
    "输出示例：\n"
    "#001: 东京都涩谷区\n"
    "#002: 三天后\n"
)

DEFAULT_PROMPT_PRESETS: list[dict[str, str]] = [
    {
        "name": "日综花字/吐槽",
        "prompt": (
            "你是资深日本综艺字幕组翻译。请识别以下编号图片中的日文花字、字幕条与吐槽屏字，"
            "翻译为地道、有综艺感且简洁自然的简体中文（保留人名习惯译法，避免机翻腔）。\n"
            "严格按编号逐行输出，每行格式为 `#001: 中文译文`，不要输出多余说明；\n"
            "若某格模糊无法辨认，请输出 `#编号: [待核对]`。\n"
        ),
    },
    {
        "name": "番剧招牌/屏幕文字",
        "prompt": (
            "你是动画字幕组屏字翻译。请识别以下编号图片中的日文/英文招牌、看板、手机界面、"
            "章节标题与注释文字，翻译为精炼准确的简体中文（尽量贴合原版排版长度）。\n"
            "严格按编号逐行输出，每行格式为 `#001: 中文译文`，不要输出多余解释；\n"
            "若某格无需翻译或无法辨认，请输出 `#编号: [待核对]`。\n"
        ),
    },
    {
        "name": "日剧人名/职务条",
        "prompt": (
            "你是日剧字幕组翻译。请识别以下编号图片中的人物姓名、年龄、职业、单位及地点时间条，"
            "翻译为规范简洁的简体中文（姓名与职务间用空格或换行清晰分隔）。\n"
            "严格按编号逐行输出，每行格式为 `#001: 中文译文`，不要输出多余解释；\n"
            "若某格无法辨认，请输出 `#编号: [待核对]`。\n"
        ),
    },
]

# Matches optional list/markdown prefixes followed by an item ID and translation body.
# Supports:
#   #001: text, #1：text, #001 - text, #001 text
#   001. text, 1. text, 001、text, 001: text, 1：text, 001) text
#   [001] text, [001]: text, 【001】text, (001) text
#   - #001: text, * [001] text, 1. #001: text, **#001**: text
_REPLY_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Bracketed ID: [001] text, 【001】text, (001): text, - **[001]**: text
    re.compile(
        r"^\s*(?:[-*•>]\s*)*(?:\d+[.)]\s+)?[*`_]*\s*"
        r"(?:\[|【|\(|（)\s*([A-Za-z0-9_-]+)\s*(?:\]|】|\)|）)"
        r"\s*[*`_]*\s*(?:[:：\-—–、.]\s*[*`_]*\s*|\s*)(.+?)\s*$"
    ),
    # Hash-prefixed ID: #001: text, **#001:** text, 1. #001 - text, #1 text
    re.compile(
        r"^\s*(?:[-*•>]\s*)*(?:\d+[.)]\s+)?[*`_]*\s*"
        r"#\s*([A-Za-z0-9_-]+)"
        r"\s*(?:[*`_]*\s*[:：\-—–、.]\s*[*`_]*\s*|[*`_]*\s+)(.+?)\s*$"
    ),
    # Bare ID with explicit delimiter: 001. text, 1：text, 001: text, 001) text, - 001、text
    re.compile(
        r"^\s*(?:[-*•>]\s*)*[*`_]*([A-Za-z0-9_-]+)"
        r"\s*[*`_]*\s*(?:[:：.、)）]|[-—–]\s+)\s*[*`_]*\s*(.+?)\s*$"
    ),
)


def _load_pil_crop(crop: Any) -> Image.Image | None:
    """Convert an OpenCV BGR ndarray, PIL Image, or file path to an RGB PIL Image."""
    if crop is None:
        return None
    if isinstance(crop, Image.Image):
        return crop.convert("RGB")
    if isinstance(crop, (str, Path)):
        path = Path(crop)
        if not path.is_file():
            return None
        with Image.open(path) as img:
            return img.convert("RGB")

    arr = np.asarray(crop)
    if arr.size == 0:
        return None
    if arr.ndim == 2:
        return Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
    if arr.ndim == 3 and arr.shape[2] == 3:
        # OpenCV convention: BGR -> RGB
        rgb = np.ascontiguousarray(arr[:, :, ::-1], dtype=np.uint8)
        return Image.fromarray(rgb, mode="RGB")
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgba = np.ascontiguousarray(arr[:, :, [2, 1, 0, 3]], dtype=np.uint8)
        return Image.fromarray(rgba, mode="RGBA").convert("RGB")
    return None


def _load_font(size: int = 18) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "arial.ttf",
        "segoeui.ttf",
        "DejaVuSans.ttf",
        "msyh.ttc",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_contact_sheet_image(
    items: list[AnchorItem],
    crops: dict[str, Any],
    cols: int = 4,
) -> Image.Image:
    """Build a stitched contact sheet RGB PIL Image with ``#id`` headers."""
    if not items:
        placeholder = Image.new("RGB", (320, 120), color=(32, 34, 40))
        draw = ImageDraw.Draw(placeholder)
        draw.text((16, 48), "No items to export", fill=(220, 220, 220), font=_load_font(16))
        return placeholder

    cols = max(1, min(int(cols), len(items)))
    rows = int(math.ceil(len(items) / float(cols)))

    loaded_crops: list[Image.Image | None] = [
        _load_pil_crop(crops.get(item.id)) for item in items
    ]

    valid_sizes = [img.size for img in loaded_crops if img is not None]
    if valid_sizes:
        max_w = max(w for w, _ in valid_sizes)
        max_h = max(h for _, h in valid_sizes)
        cell_img_w = max(160, min(420, max_w))
        cell_img_h = max(90, min(260, max_h))
    else:
        cell_img_w, cell_img_h = 240, 120

    header_h = 30
    inner_pad = 8
    grid_pad = 14
    tile_w = cell_img_w + inner_pad * 2
    tile_h = header_h + cell_img_h + inner_pad * 2

    canvas_w = grid_pad + cols * (tile_w + grid_pad)
    canvas_h = grid_pad + rows * (tile_h + grid_pad)

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(24, 26, 32))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(16)

    for idx, (item, crop_img) in enumerate(zip(items, loaded_crops)):
        r = idx // cols
        c = idx % cols
        x0 = grid_pad + c * (tile_w + grid_pad)
        y0 = grid_pad + r * (tile_h + grid_pad)
        x1 = x0 + tile_w
        y1 = y0 + tile_h

        # Tile background and border
        draw.rectangle([x0, y0, x1, y1], fill=(40, 44, 52), outline=(92, 100, 118), width=1)
        # Header bar
        draw.rectangle([x0 + 1, y0 + 1, x1 - 1, y0 + header_h], fill=(20, 92, 168))
        ts_ms = (
            item.align_result.start_ms
            if item.align_result is not None
            else (item.rough_start_ms if item.rough_start_ms is not None else item.anchor_pts_ms)
        )
        header_label = f"#{item.id}  {ms_to_ass_time(ts_ms)}"
        draw.text((x0 + 8, y0 + 6), header_label, fill=(255, 255, 255), font=font)

        img_box_x = x0 + inner_pad
        img_box_y = y0 + header_h + inner_pad

        if crop_img is not None:
            fitted = crop_img.copy()
            fitted.thumbnail((cell_img_w, cell_img_h), Image.Resampling.LANCZOS)
            paste_x = img_box_x + (cell_img_w - fitted.width) // 2
            paste_y = img_box_y + (cell_img_h - fitted.height) // 2
            canvas.paste(fitted, (paste_x, paste_y))
        else:
            draw.rectangle(
                [img_box_x, img_box_y, img_box_x + cell_img_w, img_box_y + cell_img_h],
                fill=(55, 58, 66),
            )
            draw.text(
                (img_box_x + 12, img_box_y + cell_img_h // 2 - 8),
                "[No Crop]",
                fill=(180, 185, 195),
                font=font,
            )

    return canvas


def export_contact_sheet(
    items: list[AnchorItem],
    crops: dict[str, Any],
    output_path: str | Path,
    cols: int = 4,
) -> Path:
    """Stitch numbered ROI crops into a padded Pillow contact sheet with ``#id`` headers."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas = build_contact_sheet_image(items, crops, cols=cols)
    canvas.save(target)
    return target


def export_zip_bundle(
    items: list[AnchorItem],
    crops: dict[str, Any],
    output_path: str | Path,
    prompt_template: str = "",
) -> Path:
    """Package numbered crops, manifest JSON/CSV, and prompt template into a ZIP."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    prompt_text = prompt_template if prompt_template.strip() else DEFAULT_PROMPT_TEMPLATE
    manifest_rows: list[dict[str, Any]] = []

    with zipfile.ZipFile(target, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in items:
            crop_img = _load_pil_crop(crops.get(item.id))
            crop_rel_path = ""
            if crop_img is not None:
                crop_rel_path = f"crops/{item.id}.png"
                buf = io.BytesIO()
                crop_img.save(buf, format="PNG")
                zf.writestr(crop_rel_path, buf.getvalue())

            start_ms = (
                item.align_result.start_ms
                if item.align_result is not None
                else (item.rough_start_ms if item.rough_start_ms is not None else item.anchor_pts_ms)
            )
            end_ms = (
                item.align_result.end_ms
                if item.align_result is not None
                else (item.rough_end_ms if item.rough_end_ms is not None else start_ms)
            )
            manifest_rows.append(
                {
                    "id": item.id,
                    "source": item.source,
                    "anchor_pts_ms": item.anchor_pts_ms,
                    "anchor_frame": item.anchor_frame,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "roi_norm": list(item.roi_norm) if item.roi_norm is not None else None,
                    "raw_text": item.raw_text,
                    "zh_text": item.zh_text,
                    "status": item.status,
                    "crop_file": crop_rel_path,
                }
            )

        zf.writestr(
            "manifest.json",
            json.dumps(manifest_rows, ensure_ascii=False, indent=2).encode("utf-8"),
        )

        csv_buf = io.StringIO()
        fieldnames = [
            "id",
            "source",
            "anchor_pts_ms",
            "anchor_frame",
            "start_ms",
            "end_ms",
            "raw_text",
            "zh_text",
            "status",
            "crop_file",
        ]
        writer = csv.DictWriter(csv_buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
        zf.writestr("manifest.csv", csv_buf.getvalue().encode("utf-8-sig"))

        zf.writestr("prompt.txt", prompt_text.encode("utf-8"))

    return target


def _build_id_lookup(items: list[AnchorItem]) -> tuple[dict[str, str], dict[int, str], dict[str, str]]:
    exact: dict[str, str] = {}
    numeric: dict[int, str] = {}
    lower: dict[str, str] = {}
    for item in items:
        item_id = str(item.id).strip()
        exact[item_id] = item.id
        lower[item_id.lower()] = item.id
        if item_id.isdigit():
            numeric.setdefault(int(item_id), item.id)
    return exact, numeric, lower


def _resolve_item_id(
    token: str,
    exact: dict[str, str],
    numeric: dict[int, str],
    lower: dict[str, str],
) -> str | None:
    cleaned = token.strip()
    if cleaned in exact:
        return exact[cleaned]
    if cleaned.isdigit():
        num = int(cleaned)
        if num in numeric:
            return numeric[num]
    if cleaned.lower() in lower:
        return lower[cleaned.lower()]
    return None


def parse_translation_reply(
    reply_text: str,
    items: list[AnchorItem],
) -> dict[str, str]:
    """Parse numbered translation lines (e.g. ``#001: ...``, ``001. ...``, ``[001] ...``, ``1：...``).

    Returns ``{item_id: translated_text}`` for every recognized ID present in ``items``.
    """
    if not reply_text or not items:
        return {}

    exact, numeric, lower = _build_id_lookup(items)
    results: dict[str, str] = {}

    for raw_line in reply_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```"):
            continue

        matched_id: str | None = None
        matched_text: str | None = None

        for pattern in _REPLY_PATTERNS:
            m = pattern.match(line)
            if not m:
                continue
            cand_id = _resolve_item_id(m.group(1), exact, numeric, lower)
            if cand_id is not None:
                matched_id = cand_id
                matched_text = m.group(2).strip()
                break

        if matched_id is not None and matched_text:
            results[matched_id] = matched_text

    return results
