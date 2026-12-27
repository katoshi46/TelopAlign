"""Unit tests for ASS parsing/merging/export, K-Means color extraction, and exporter tools."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from core.exporter import (
    DEFAULT_PROMPT_PRESETS,
    DEFAULT_PROMPT_TEMPLATE,
    build_contact_sheet_image,
    export_contact_sheet,
    export_zip_bundle,
    parse_translation_reply,
)
from core.models import AlignResult, AnchorItem, AssMeta, ProjectState, StyleSpec
from core.style_ass import (
    apply_vertical_style_name,
    ass_time_to_ms,
    detect_vertical_orientation,
    export_ass,
    extract_kmeans_colors,
    format_dialogue_line,
    format_dialogue_lines,
    frame_midpoint_ms,
    merge_controlled_ass_tags,
    ms_to_ass_time,
    parse_ass_input,
    rgb_to_ass_bgr,
)


# ---------------------------------------------------------------------------
# Timestamp conversion & Aegisub frame-midpoint timing
# ---------------------------------------------------------------------------


def test_ms_and_ass_time_roundtrip_and_rounding() -> None:
    assert ms_to_ass_time(0) == "0:00:00.00"
    assert ms_to_ass_time(-50) == "0:00:00.00"
    assert ms_to_ass_time(14) == "0:00:00.01"
    assert ms_to_ass_time(15) == "0:00:00.02"
    assert ms_to_ass_time(9995) == "0:00:10.00"
    assert ms_to_ass_time(3723456) == "1:02:03.46"

    assert ass_time_to_ms("0:00:00.00") == 0
    assert ass_time_to_ms("0:00:10.00") == 10000
    assert ass_time_to_ms("1:02:03.46") == 3723460
    assert ass_time_to_ms("01:02:03.5") == 3723500
    assert ass_time_to_ms("0:00:01,250") == 1250

    with pytest.raises(ValueError):
        ass_time_to_ms("not-a-timestamp")


def test_frame_midpoint_ms_cfr_vfr_and_edge_cases() -> None:
    # Empty list
    assert frame_midpoint_ms(0, [], is_end=False) == 0
    assert frame_midpoint_ms(0, [], is_end=True) == 0

    # Standard 23.976fps-like PTS list (approx 41.7ms/frame)
    pts = [0, 42, 83, 125, 167, 209]

    # First frame start is always 0 (also for negative index)
    assert frame_midpoint_ms(0, pts, is_end=False) == 0
    assert frame_midpoint_ms(-3, pts, is_end=False) == 0

    # Frame 0 end: midpoint(0, 42) = 21.0 -> 20ms
    assert frame_midpoint_ms(0, pts, is_end=True) == 20
    # Frame 1 start: midpoint(0, 42) = 21.0 -> 20ms (exact adjacency with frame 0 end)
    assert frame_midpoint_ms(1, pts, is_end=False) == 20

    # Middle frames: midpoint(42, 83) = 62.5 -> 60ms; midpoint(83, 125) = 104.0 -> 100ms
    assert frame_midpoint_ms(2, pts, is_end=False) == 60
    assert frame_midpoint_ms(2, pts, is_end=True) == 100
    assert frame_midpoint_ms(3, pts, is_end=False) == 100

    # Last frame end extrapolates last frame duration (209 - 167 = 42ms -> next=251 -> mid=230)
    assert frame_midpoint_ms(5, pts, is_end=True) == 230

    # Centisecond half-up boundary: midpoint(0, 50) = 25.0 -> 30ms; midpoint(0, 48) = 24.0 -> 20ms
    assert frame_midpoint_ms(1, [0, 50], is_end=False) == 30
    assert frame_midpoint_ms(1, [0, 48], is_end=False) == 20

    # VFR PTS list with mixed 24fps (42ms) and 60fps (17ms) intervals
    vfr_pts = [0, 42, 84, 101, 118, 160]
    # Frame 2->3 transition: midpoint(84, 101) = 92.5 -> 90ms
    assert frame_midpoint_ms(2, vfr_pts, is_end=True) == 90
    assert frame_midpoint_ms(3, vfr_pts, is_end=False) == 90
    # Frame 4->5 transition: midpoint(118, 160) = 139.0 -> 140ms
    assert frame_midpoint_ms(4, vfr_pts, is_end=True) == 140
    assert frame_midpoint_ms(5, vfr_pts, is_end=False) == 140
    # Extrapolate last VFR frame (dur = 160 - 118 = 42ms -> mid = 181 -> 180ms)
    assert frame_midpoint_ms(5, vfr_pts, is_end=True) == 180

    # Single-frame video fallback
    assert frame_midpoint_ms(0, [100], is_end=False) == 0
    assert frame_midpoint_ms(0, [100], is_end=True) == 120


# ---------------------------------------------------------------------------
# parse_ass_input (full .ass and raw Dialogue: snippets)
# ---------------------------------------------------------------------------


def test_parse_ass_input_full_file_with_custom_playres() -> None:
    ass_doc = "\ufeff" + "\n".join(
        [
            "[Script Info]",
            "; Test script",
            "ScriptType: v4.00+",
            "PlayResX: 1280",
            "PlayResY: 720",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize",
            "Style: Screen,Microsoft YaHei,40",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
            "Comment: 0,0:00:00.00,0:00:01.00,Screen,,0,0,0,,ignored comment",
            r"Dialogue: 2,0:00:01.20,0:00:03.60,Sign,Banner,10,12,15,fx,{\pos(640,180)\frz12\blur1.5\1c&H0000FF&\3c&HFFFFFF&\bord3}你好, 世界, 东京",
            r"Dialogue: 0,0:00:05.00,0:00:07.00,Screen,,0,0,0,,{\an8\fs48}顶部署名{\i1}斜体",
        ]
    )

    items = parse_ass_input(ass_doc, video_width=1920, video_height=1080)
    assert len(items) == 2

    first = items[0]
    assert first.id == "001"
    assert first.source == "ass_import"
    assert first.status == "PENDING"
    assert first.rough_start_ms == 1200
    assert first.rough_end_ms == 3600
    assert first.anchor_pts_ms == 2400
    # Normalized against PlayRes 1280x720, NOT video_width/video_height 1920x1080
    assert first.pos_hint_norm == pytest.approx((0.5, 0.25))
    assert first.zh_text == "你好, 世界, 东京"
    assert first.ass_text == r"{\pos(640,180)\frz12\blur1.5\1c&H0000FF&\3c&HFFFFFF&\bord3}你好, 世界, 东京"
    assert first.ass_meta == AssMeta(
        layer=2,
        style="Sign",
        name="Banner",
        margin_l=10,
        margin_r=12,
        margin_v=15,
        effect="fx",
        original_tags=r"\pos(640,180)\frz12\blur1.5\1c&H0000FF&\3c&HFFFFFF&\bord3",
    )
    assert first.style.fill_bgr == "&H0000FF&"
    assert first.style.border_bgr == "&HFFFFFF&"
    assert first.style.border_size is None

    second = items[1]
    assert second.id == "002"
    assert second.rough_start_ms == 5000
    assert second.rough_end_ms == 7000
    assert second.anchor_pts_ms == 6000
    assert second.style.an == 8
    # Coarse 3x3 fallback for \an8 (top-center)
    assert second.pos_hint_norm == pytest.approx((0.5, 0.15))
    assert second.zh_text == "顶部署名斜体"
    assert r"{\i1}" in second.ass_text


def test_parse_ass_input_raw_dialogue_snippet_fallback_resolution() -> None:
    snippet = "\n".join(
        [
            r"Dialogue: 0,0:00:10.00,0:00:12.50,Screen,,0,0,0,,{\pos(960,540)\fnSimHei}第一行, 含逗号",
            r"Dialogue: 1,0:00:13.00,0:00:15.00,Screen,,0,0,0,,纯文本无标签",
        ]
    )

    items = parse_ass_input(snippet, video_width=1920, video_height=1080)
    assert len(items) == 2
    assert items[0].pos_hint_norm == pytest.approx((0.5, 0.5))
    assert items[0].zh_text == "第一行, 含逗号"
    assert items[0].ass_meta.original_tags == r"\pos(960,540)\fnSimHei"

    assert items[1].pos_hint_norm is None
    assert items[1].zh_text == "纯文本无标签"
    assert items[1].ass_meta.layer == 1
    assert items[1].anchor_pts_ms == 14000


# ---------------------------------------------------------------------------
# merge_controlled_ass_tags (non-destructive updates & toggles)
# ---------------------------------------------------------------------------


def test_merge_controlled_ass_tags_preserves_custom_and_midline_tags() -> None:
    original = (
        r"{\frz-15\fs52\blur2.5\fn微软雅黑\fscx110\shad2\bord3.5\clip(0,0,100,100)"
        r"\t(0,300,\1c&H00FF00&\blur4)\pos(100,200)\an2\fad(50,50)\c&H112233&\3c&H445566&}"
        r"前半段{\i1\c&H00FF00&\blur1}中段{\r}后半段"
    )
    style = StyleSpec(
        use_pos=True,
        use_fad=True,
        use_color=True,
        an=5,
        fill_bgr="&H0000FF&",
        border_bgr="&HFFFFFF&",
        border_size=5.0,  # Must NEVER overwrite or emit \bord
    )

    merged = merge_controlled_ass_tags(
        original,
        style,
        pos_xy=(960.0, 540.5),
        fade_in_ms=250,
        fade_out_ms=167,
    )

    # Controlled tags updated (\1c and \3c only under use_color; never \bord or \shad)
    assert r"\an5" in merged
    assert r"\pos(960,540.5)" in merged
    assert r"\fad(250,150)" in merged
    assert r"\1c&H0000FF&" in merged
    assert r"\3c&HFFFFFF&" in merged
    assert r"\bord5" not in merged

    # Old controlled values removed from leading block
    assert r"\pos(100,200)" not in merged
    assert r"\an2" not in merged
    assert r"\fad(50,50)" not in merged
    assert r"\c&H112233&" not in merged
    assert r"\3c&H445566&" not in merged

    # User-written \bord, \shad, and all other custom tags strictly preserved verbatim
    assert r"\bord3.5" in merged
    assert r"\shad2" in merged
    assert r"\frz-15" in merged
    assert r"\fs52" in merged
    assert r"\blur2.5" in merged
    assert r"\fn微软雅黑" in merged
    assert r"\fscx110" in merged
    assert r"\clip(0,0,100,100)" in merged
    assert r"\t(0,300,\1c&H00FF00&\blur4)" in merged

    # Mid-line override blocks untouched verbatim
    assert merged.endswith(r"前半段{\i1\c&H00FF00&\blur1}中段{\r}后半段")


def test_merge_controlled_ass_tags_toggle_flags_and_hard_cut() -> None:
    base = r"{\an5\pos(500,300)\fad(120,80)\1c&H0000FF&\3c&H000000&\bord3.5\shad2\frz7\blur1}文字"

    # Disable all controlled tags -> user \bord3.5, \shad2, \frz7, \blur1 all stay intact
    disabled = StyleSpec(
        use_pos=False,
        use_fad=False,
        use_color=False,
        an=5,
        fill_bgr="&HFFFFFF&",
        border_bgr="&H111111&",
        border_size=3.0,
    )
    out = merge_controlled_ass_tags(base, disabled, pos_xy=(800, 400), fade_in_ms=200, fade_out_ms=200)
    assert out == r"{\bord3.5\shad2\frz7\blur1}文字"

    # Enabling color with no existing \bord/\shad must NOT auto-emit \bord or \shad
    plain_colored = merge_controlled_ass_tags(
        "无描边标签文本",
        StyleSpec(
            use_pos=False,
            use_fad=False,
            use_color=True,
            fill_bgr="&HFFFFFF&",
            border_bgr="&H000000&",
            border_size=2.5,
        ),
    )
    assert plain_colored == r"{\1c&HFFFFFF&\3c&H000000&}无描边标签文本"
    assert r"\bord" not in plain_colored
    assert r"\shad" not in plain_colored

    # Hard cut (0, 0) removes stale \fad, asymmetric (200, 0) keeps \fad(200,0)
    hard_cut = merge_controlled_ass_tags(
        r"{\fad(100,100)\frz3}硬切",
        StyleSpec(use_pos=False, use_fad=True, use_color=False),
        fade_in_ms=0,
        fade_out_ms=0,
    )
    assert hard_cut == r"{\frz3}硬切"

    asym = merge_controlled_ass_tags(
        r"{\frz3}仅淡入",
        StyleSpec(use_pos=False, use_fad=True, use_color=False),
        fade_in_ms=200,
        fade_out_ms=0,
    )
    assert asym == r"{\fad(200,0)\frz3}仅淡入"

    # Removing all tags from leading block leaves no dangling {}
    assert merge_controlled_ass_tags(
        r"{\pos(10,20)}纯文本",
        StyleSpec(use_pos=False, use_fad=False, use_color=False),
    ) == "纯文本"


def test_merge_controlled_ass_tags_fade_quantized_to_50ms_step() -> None:
    fad_only = StyleSpec(use_pos=False, use_fad=True, use_color=False)
    for raw_in, raw_out, expected in (
        (1, 0, r"{\fad(50,0)}字"),
        (24, 0, r"{\fad(50,0)}字"),
        (74, 0, r"{\fad(50,0)}字"),
        (75, 0, r"{\fad(100,0)}字"),
        (0, 124, r"{\fad(0,100)}字"),
        (0, 125, r"{\fad(0,150)}字"),
        (167, 250, r"{\fad(150,250)}字"),
        (0, 0, "字"),
    ):
        merged = merge_controlled_ass_tags("字", fad_only, fade_in_ms=raw_in, fade_out_ms=raw_out)
        assert merged == expected, f"({raw_in}, {raw_out}) -> {merged!r}, expected {expected!r}"


# ---------------------------------------------------------------------------
# format_dialogue_line round-trip & export_ass
# ---------------------------------------------------------------------------


def test_format_dialogue_line_clipboard_roundtrip_and_export_ass(tmp_path: Path) -> None:
    item = AnchorItem(
        id="001",
        source="manual",
        anchor_pts_ms=12450,
        anchor_frame=298,
        roi_norm=(0.25, 0.20, 0.50, 0.10),  # center = (0.50, 0.25) -> (960, 270) at 1080p
        zh_text="东京都, 涩谷区",
        ass_text=r"{\frz8\blur1}东京都, 涩谷区",
        status="ALIGNED",
        ass_meta=AssMeta(layer=1, style="Screen", name="Sign", margin_l=5, margin_r=6, margin_v=7, effect=""),
        style=StyleSpec(
            use_pos=True,
            use_fad=True,
            use_color=True,
            an=5,
            fill_bgr="&H00FFFF&",
            border_bgr="&H000000&",
            border_size=2.0,
        ),
        align_result=AlignResult(
            start_frame=286,
            end_frame=342,
            start_ms=11930,
            hold_start_ms=12180,
            hold_end_ms=14100,
            end_ms=14260,
            fade_in_ms=250,
            fade_out_ms=160,
            flags=["FADE_IN", "FADE_OUT"],
        ),
    )

    line = format_dialogue_line(item, play_res_x=1920, play_res_y=1080)
    assert line.startswith("Dialogue: 1,0:00:11.93,0:00:14.26,Screen,Sign,5,6,7,,")
    assert r"\an5\pos(960,270)\fad(250,150)\1c&H00FFFF&\3c&H000000&\frz8\blur1" in line
    assert r"\bord" not in line

    # Clipboard round-trip through parse_ass_input
    lines_blob = format_dialogue_lines([item], play_res_x=1920, play_res_y=1080)
    parsed = parse_ass_input(lines_blob, video_width=1920, video_height=1080)
    assert len(parsed) == 1
    reparsed = parsed[0]
    assert reparsed.rough_start_ms == 11930
    assert reparsed.rough_end_ms == 14260
    assert reparsed.zh_text == "东京都, 涩谷区"
    assert reparsed.pos_hint_norm == pytest.approx((0.50, 0.25))
    assert reparsed.ass_meta.layer == 1
    assert reparsed.ass_meta.name == "Sign"
    assert r"\frz8\blur1" in reparsed.ass_text

    # Full .ass file export with custom PlayRes & YCbCr Matrix
    project = ProjectState(
        video_path="ep01.mkv",
        play_res_x=1280,
        play_res_y=720,
        ycbcr_matrix="TV.709",
        items=[item],
    )
    out_path = export_ass(project, tmp_path / "out.ass")
    assert out_path.is_file()

    raw_bytes = out_path.read_bytes()
    assert raw_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8-SIG BOM
    content = raw_bytes.decode("utf-8-sig")
    assert "PlayResX: 1280" in content
    assert "PlayResY: 720" in content
    assert "YCbCr Matrix: TV.709" in content
    assert "ScaledBorderAndShadow: yes" in content
    assert "[V4+ Styles]" in content
    assert "[Events]" in content

    # Reparse exported full .ass and confirm 1280x720 pos_hint_norm round-trip
    reparsed_file = parse_ass_input(content)
    assert len(reparsed_file) == 1
    assert reparsed_file[0].pos_hint_norm == pytest.approx((0.50, 0.25))


# ---------------------------------------------------------------------------
# rgb_to_ass_bgr & extract_kmeans_colors
# ---------------------------------------------------------------------------


def test_rgb_to_ass_bgr_and_kmeans_colors_on_synthetic_bgr_image() -> None:
    assert rgb_to_ass_bgr(255, 0, 0) == "&H0000FF&"  # Pure Red -> BB=00, GG=00, RR=FF
    assert rgb_to_ass_bgr(0, 255, 0) == "&H00FF00&"  # Pure Green
    assert rgb_to_ass_bgr(0, 0, 255) == "&HFF0000&"  # Pure Blue -> BB=FF, GG=00, RR=00
    assert rgb_to_ass_bgr(18, 52, 86) == "&H563412&"

    # Synthetic BGR ROI: green background (0, 180, 0), blue outline (255, 0, 0), red fill (0, 0, 255)
    img = np.zeros((100, 220, 3), dtype=np.uint8)
    img[:, :] = (0, 180, 0)  # Green background in BGR
    # Outer bordered glyph block (blue in BGR = (255, 0, 0))
    cv2.rectangle(img, (30, 24), (190, 76), (255, 0, 0), thickness=-1)
    # Inner fill core (red in BGR = (0, 0, 255)), leaving 5px blue outline around it
    cv2.rectangle(img, (35, 29), (185, 71), (0, 0, 255), thickness=-1)

    spec = extract_kmeans_colors(img, k=4)
    assert spec.fill_bgr == "&H0000FF&"
    assert spec.border_bgr == "&HFF0000&"
    assert spec.border_size is None
    assert "&H0000FF&" in spec.candidate_colors_bgr
    assert "&HFF0000&" in spec.candidate_colors_bgr

    # Second synthetic image: dark background (10,10,10), dark-blue outline (160,0,0), white fill (255,255,255)
    img2 = np.full((90, 200, 3), (10, 10, 10), dtype=np.uint8)
    cv2.rectangle(img2, (25, 20), (175, 70), (160, 0, 0), thickness=-1)
    cv2.rectangle(img2, (30, 25), (170, 65), (255, 255, 255), thickness=-1)

    spec2 = extract_kmeans_colors(img2, k=4)
    assert spec2.fill_bgr == "&HFFFFFF&"
    assert spec2.border_bgr == "&HA00000&"
    assert spec2.border_size is None

    # Third synthetic image: actual stroked glyphs (yellow fill + dilated dark-red outline on gray bg)
    glyph_mask = np.zeros((100, 300), dtype=np.uint8)
    cv2.putText(glyph_mask, "TEST", (25, 75), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 255, 5, cv2.LINE_8)
    _, glyph_bin = cv2.threshold(glyph_mask, 127, 255, cv2.THRESH_BINARY)
    outline_bin = cv2.dilate(glyph_bin, np.ones((7, 7), dtype=np.uint8), iterations=1)
    img3 = np.full((100, 300, 3), (120, 120, 120), dtype=np.uint8)
    img3[outline_bin > 0] = (0, 0, 180)      # Dark red outline in BGR
    img3[glyph_bin > 0] = (0, 255, 255)      # Yellow fill in BGR
    spec3 = extract_kmeans_colors(img3, k=4)
    assert spec3.fill_bgr == "&H00FFFF&"  # Yellow in BGR (0, 255, 255)
    assert spec3.border_bgr == "&H0000B4&"  # Dark red in BGR (0, 0, 180)
    assert spec3.border_size is None


def _ass_bgr_to_rgb(ass_color: str | None) -> tuple[int, int, int]:
    assert ass_color is not None and ass_color.startswith("&H") and ass_color.endswith("&")
    hex_str = ass_color[2:-1]
    assert len(hex_str) == 6
    b = int(hex_str[0:2], 16)
    g = int(hex_str[2:4], 16)
    r = int(hex_str[4:6], 16)
    return (r, g, b)


def test_extract_kmeans_colors_red_polka_dot_banner_with_white_text_and_black_outline() -> None:
    # Build synthetic variety-show caption banner: outer gray/dark scene + red polka-dot plate
    # with black frame + white text fill + thick black text outline.
    h, w = 160, 760
    scene = np.full((h, w, 3), (180, 182, 184), dtype=np.uint8)
    scene[:28, 280:520] = (20, 20, 24)  # Dark clothing at top center

    # Banner frame + red plate
    bx0, by0, bx1, by1 = 18, 22, w - 18, h - 10
    cv2.rectangle(scene, (bx0 - 3, by0 - 3), (bx1 + 3, by1 + 3), (10, 10, 12), thickness=-1)
    cv2.rectangle(scene, (bx0, by0), (bx1, by1), (42, 42, 238), thickness=-1)  # Bright red in BGR
    # Darker red polka-dot pattern across banner plate
    for dy in range(by0 + 6, by1 - 4, 14):
        offset = 7 if ((dy - by0) // 14) % 2 else 0
        for dx in range(bx0 + 6 + offset, bx1 - 4, 14):
            cv2.circle(scene, (dx, dy), 3, (30, 30, 205), thickness=-1)

    # White text with thick black outline drawn inside banner
    glyph_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.putText(glyph_mask, "VARIETY CAPTION", (46, 118), cv2.FONT_HERSHEY_SIMPLEX, 2.3, 255, 10, cv2.LINE_8)
    _, glyph_bin = cv2.threshold(glyph_mask, 127, 255, cv2.THRESH_BINARY)
    outline_bin = cv2.dilate(glyph_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1)
    scene[outline_bin > 0] = (8, 8, 10)
    scene[glyph_bin > 0] = (252, 253, 255)

    for variant in (scene, scene[by0 + 4 : by1 - 4, bx0 + 4 : bx1 - 4]):
        spec = extract_kmeans_colors(variant, k=4)
        assert spec.border_size is None
        fr, fg, fb = _ass_bgr_to_rgb(spec.fill_bgr)
        br, bg, bb = _ass_bgr_to_rgb(spec.border_bgr)
        assert min(fr, fg, fb) >= 230, f"Expected white fill, got {spec.fill_bgr}"
        assert max(br, bg, bb) <= 40, f"Expected black outline, got {spec.border_bgr}"
        assert spec.candidate_colors_bgr[0] == spec.fill_bgr
        assert spec.candidate_colors_bgr[1] == spec.border_bgr


def test_extract_kmeans_colors_black_text_on_white_card_no_aa_gray() -> None:
    """Anti-aliased dark text on a white card must NOT pick the gray AA halo as fill."""
    h, w = 80, 900
    img = np.full((h, w, 3), (255, 255, 255), dtype=np.uint8)
    cv2.putText(
        img,
        "A4 SIZE ELECTRIC HOT PLATE 250C",
        (20, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.45,
        (58, 58, 58),
        6,
        cv2.LINE_AA,
    )
    # Simulate slight video compression / anti-aliasing halo around strokes
    img = cv2.GaussianBlur(img, (3, 3), 0.7)

    spec = extract_kmeans_colors(img, k=4)
    fr, fg, fb = _ass_bgr_to_rgb(spec.fill_bgr)
    br, bg, bb = _ass_bgr_to_rgb(spec.border_bgr)
    fill_dist = float(np.linalg.norm(np.array([fr, fg, fb], dtype=np.float32) - np.array([58, 58, 58])))
    border_dist = float(np.linalg.norm(np.array([br, bg, bb], dtype=np.float32) - np.array([255, 255, 255])))
    assert fill_dist <= 15.0, f"Expected dark charcoal fill ~#3A3A3A, got {spec.fill_bgr} (dist={fill_dist:.1f})"
    assert border_dist <= 15.0, f"Expected white card border ~#FFFFFF, got {spec.border_bgr} (dist={border_dist:.1f})"
    assert spec.border_size is None


def test_extract_kmeans_colors_black_main_text_beats_local_red_emphasis() -> None:
    """Dominant dark body text must beat a shorter local red emphasis phrase for \\1c."""
    h, w = 84, 960
    img = np.full((h, w, 3), (255, 255, 255), dtype=np.uint8)
    cv2.putText(
        img,
        "SOAK BREADCRUMBS IN MILK",
        (20, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (58, 58, 58),
        6,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "STEP 1",
        (730, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (4, 0, 252),  # Pure red in BGR
        6,
        cv2.LINE_AA,
    )

    spec = extract_kmeans_colors(img, k=4)
    fr, fg, fb = _ass_bgr_to_rgb(spec.fill_bgr)
    br, bg, bb = _ass_bgr_to_rgb(spec.border_bgr)
    fill_dist = float(np.linalg.norm(np.array([fr, fg, fb], dtype=np.float32) - np.array([58, 58, 58])))
    border_dist = float(np.linalg.norm(np.array([br, bg, bb], dtype=np.float32) - np.array([255, 255, 255])))
    assert fill_dist <= 20.0, f"Expected dominant dark fill ~#3A3A3A, got {spec.fill_bgr} (dist={fill_dist:.1f})"
    assert border_dist <= 20.0, f"Expected white border ~#FFFFFF, got {spec.border_bgr} (dist={border_dist:.1f})"
    assert spec.border_size is None


def test_extract_kmeans_colors_vertical_white_text_dark_outline_over_light_bg() -> None:
    """Vertical white text with dark outline over light-gray bg must pick dark outline for \\3c."""
    h, w = 500, 160
    img = np.full((h, w, 3), (215, 210, 208), dtype=np.uint8)
    # Build vertical column of thick block glyphs with dark outline
    glyph_mask = np.zeros((h, w), dtype=np.uint8)
    for idx, ch in enumerate(("V", "E", "R", "T")):
        cy = 105 + idx * 105
        cv2.putText(
            glyph_mask,
            ch,
            (48, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.4,
            255,
            10,
            cv2.LINE_AA,
        )
    _, glyph_bin = cv2.threshold(glyph_mask, 127, 255, cv2.THRESH_BINARY)
    outline_bin = cv2.dilate(glyph_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)), iterations=1)
    img[outline_bin > 0] = (20, 22, 24)
    img[glyph_bin > 0] = (253, 253, 253)
    img = cv2.GaussianBlur(img, (3, 3), 0.7)

    spec = extract_kmeans_colors(img, k=4)
    fr, fg, fb = _ass_bgr_to_rgb(spec.fill_bgr)
    br, bg, bb = _ass_bgr_to_rgb(spec.border_bgr)
    assert min(fr, fg, fb) >= 235, f"Expected white fill, got {spec.fill_bgr}"
    assert max(br, bg, bb) <= 55, f"Expected dark outline, got {spec.border_bgr}"
    assert spec.is_vertical is True
    assert spec.border_size is None


# ---------------------------------------------------------------------------
# exporter: contact sheet, ZIP bundle, and translation reply parser
# ---------------------------------------------------------------------------


def test_export_contact_sheet_and_zip_bundle(tmp_path: Path) -> None:
    items = [
        AnchorItem(id="001", anchor_pts_ms=1000, anchor_frame=24, roi_norm=(0.1, 0.2, 0.3, 0.1)),
        AnchorItem(id="002", anchor_pts_ms=3500, anchor_frame=84, roi_norm=(0.4, 0.5, 0.2, 0.1)),
        AnchorItem(id="003", anchor_pts_ms=6000, anchor_frame=144),
    ]
    # Mix OpenCV BGR ndarray, PIL Image, and missing crop
    crop1_bgr = np.full((80, 200, 3), (0, 0, 255), dtype=np.uint8)  # Red in BGR
    crop2_pil = Image.new("RGB", (180, 70), color=(30, 120, 220))
    crops = {"001": crop1_bgr, "002": crop2_pil}

    pil_sheet = build_contact_sheet_image(items, crops, cols=2)
    assert isinstance(pil_sheet, Image.Image)
    assert pil_sheet.mode == "RGB"
    assert pil_sheet.width > 300 and pil_sheet.height > 200

    sheet_path = export_contact_sheet(items, crops, tmp_path / "sheet.png", cols=2)
    assert sheet_path.is_file()
    with Image.open(sheet_path) as sheet:
        assert sheet.mode == "RGB"
        assert sheet.width > 300
        assert sheet.height > 200

    zip_path = export_zip_bundle(items, crops, tmp_path / "bundle.zip")
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "crops/001.png" in names
        assert "crops/002.png" in names
        assert "crops/003.png" not in names
        assert "manifest.json" in names
        assert "manifest.csv" in names
        assert "prompt.txt" in names

        # Check BGR->RGB conversion on crops/001.png (red pixel should be (255, 0, 0) in RGB)
        with Image.open(io.BytesIO(zf.read("crops/001.png"))) as c1:
            assert c1.getpixel((10, 10))[:3] == (255, 0, 0)

        manifest_json = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert len(manifest_json) == 3
        assert manifest_json[0]["id"] == "001"
        assert manifest_json[0]["crop_file"] == "crops/001.png"
        assert manifest_json[2]["crop_file"] == ""

        csv_rows = list(csv.DictReader(io.StringIO(zf.read("manifest.csv").decode("utf-8-sig"))))
        assert len(csv_rows) == 3
        assert csv_rows[1]["id"] == "002"

        assert zf.read("prompt.txt").decode("utf-8") == DEFAULT_PROMPT_TEMPLATE

    # Custom prompt template preserved
    custom_zip = export_zip_bundle(items[:1], crops, tmp_path / "custom.zip", prompt_template="CUSTOM PROMPT")
    with zipfile.ZipFile(custom_zip, "r") as zf:
        assert zf.read("prompt.txt").decode("utf-8") == "CUSTOM PROMPT"

    # Built-in DEFAULT_PROMPT_PRESETS are non-empty and work directly with export_zip_bundle
    assert len(DEFAULT_PROMPT_PRESETS) >= 3
    preset_names = {p["name"] for p in DEFAULT_PROMPT_PRESETS}
    assert "日综花字/吐槽" in preset_names
    assert "番剧招牌/屏幕文字" in preset_names
    assert "日剧人名/职务条" in preset_names
    for preset in DEFAULT_PROMPT_PRESETS:
        assert preset["name"].strip()
        assert "#001:" in preset["prompt"]

    preset_zip = export_zip_bundle(
        items[:1],
        crops,
        tmp_path / "preset.zip",
        prompt_template=DEFAULT_PROMPT_PRESETS[0]["prompt"],
    )
    with zipfile.ZipFile(preset_zip, "r") as zf:
        assert zf.read("prompt.txt").decode("utf-8") == DEFAULT_PROMPT_PRESETS[0]["prompt"]


def test_parse_translation_reply_formats() -> None:
    items = [AnchorItem(id=f"{i:03d}") for i in range(1, 9)]

    reply = """
好的，以下是翻译结果：
```text
#001: 东京都涩谷区
002. 三天后
[003] 紧急通知：请勿靠近 (10:30)
4：会议室 A
- #005: 第五条带项目符号
* **#006:** 粗体标记格式
1. 【007】中文方括号无空格
• (8) 圆括号简写编号
#999: 不存在的编号应被忽略
```
希望有帮助！
"""

    parsed = parse_translation_reply(reply, items)
    assert parsed == {
        "001": "东京都涩谷区",
        "002": "三天后",
        "003": "紧急通知：请勿靠近 (10:30)",
        "004": "会议室 A",
        "005": "第五条带项目符号",
        "006": "粗体标记格式",
        "007": "中文方括号无空格",
        "008": "圆括号简写编号",
    }


# ---------------------------------------------------------------------------
# Vertical orientation detection, -V style convention, and @Fontname export
# ---------------------------------------------------------------------------


def test_style_spec_is_vertical_roundtrip_and_legacy_default() -> None:
    legacy = StyleSpec.from_dict({"use_pos": True, "fill_bgr": "&HFFFFFF&"})
    assert legacy.is_vertical is False

    vert = StyleSpec(fill_bgr="&HFFFFFF&", border_bgr="&H000000&", is_vertical=True)
    payload = vert.to_dict()
    assert payload["is_vertical"] is True
    assert StyleSpec.from_dict(payload) == vert


def test_detect_vertical_orientation_and_extract_kmeans_flag() -> None:
    # Tall vertical box on 16:9 (100x300 px) -> True
    assert detect_vertical_orientation(
        roi_norm=(0.8, 0.2, 100 / 1920, 300 / 1080),
        video_width=1920,
        video_height=1080,
    ) is True

    # Wide horizontal box on 16:9 (400x100 px) -> False
    assert detect_vertical_orientation(
        roi_norm=(0.2, 0.7, 400 / 1920, 100 / 1080),
        video_width=1920,
        video_height=1080,
    ) is False

    # Normalized square on 16:9 is actually 192x108 px (horizontal!) -> False
    assert detect_vertical_orientation(
        roi_norm=(0.1, 0.1, 0.1, 0.1),
        video_width=1920,
        video_height=1080,
    ) is False

    # Near-square box (100x120 px) disambiguated by image edge spread
    vert_sq = np.full((120, 100, 3), (20, 20, 20), dtype=np.uint8)
    for cy in (20, 48, 76, 102):
        cv2.rectangle(vert_sq, (40, cy - 8), (60, cy + 8), (250, 250, 250), thickness=-1)
    assert detect_vertical_orientation(
        roi_norm=(0.2, 0.2, 100 / 1920, 120 / 1080),
        roi_image=vert_sq,
        video_width=1920,
        video_height=1080,
    ) is True

    horiz_sq = np.full((120, 100, 3), (20, 20, 20), dtype=np.uint8)
    for cx in (18, 40, 62, 84):
        cv2.rectangle(horiz_sq, (cx - 6, 52), (cx + 6, 68), (250, 250, 250), thickness=-1)
    assert detect_vertical_orientation(
        roi_norm=(0.2, 0.2, 100 / 1920, 120 / 1080),
        roi_image=horiz_sq,
        video_width=1920,
        video_height=1080,
    ) is False

    # Vertical cropped image passed directly to extract_kmeans_colors
    vert_crop = np.full((240, 80, 3), (30, 30, 30), dtype=np.uint8)
    for cy in (36, 86, 136, 186):
        cv2.rectangle(vert_crop, (22, cy - 16), (58, cy + 16), (0, 0, 0), thickness=-1)
        cv2.rectangle(vert_crop, (26, cy - 12), (54, cy + 12), (255, 255, 255), thickness=-1)
    spec = extract_kmeans_colors(vert_crop, k=4)
    assert spec.is_vertical is True
    assert spec.border_size is None
    assert spec.fill_bgr == "&HFFFFFF&"


def test_apply_vertical_style_name_roundtrip_and_export_ass(tmp_path: Path) -> None:
    assert apply_vertical_style_name("Screen", True) == "屏字 - 竖"
    assert apply_vertical_style_name("screen", True) == "屏字 - 竖"
    assert apply_vertical_style_name("Screen-V", True) == "屏字 - 竖"
    assert apply_vertical_style_name("Default", True) == "屏字 - 竖"
    assert apply_vertical_style_name("屏字", True) == "屏字 - 竖"
    assert apply_vertical_style_name("屏字 - 竖", True) == "屏字 - 竖"
    assert apply_vertical_style_name("", True) == "屏字 - 竖"
    assert apply_vertical_style_name("Sign", True) == "Sign - 竖"
    assert apply_vertical_style_name("Sign-V", True) == "Sign - 竖"
    assert apply_vertical_style_name("Sign - 竖", True) == "Sign - 竖"
    assert apply_vertical_style_name("标题", True) == "标题 - 竖"

    assert apply_vertical_style_name("屏字 - 竖", False) == "屏字"
    assert apply_vertical_style_name("Screen-V", False) == "Screen"
    assert apply_vertical_style_name("Screen", False) == "Screen"
    assert apply_vertical_style_name("Sign - 竖", False) == "Sign"
    assert apply_vertical_style_name("Sign-V", False) == "Sign"
    assert apply_vertical_style_name("标题 - 竖", False) == "标题"
    assert apply_vertical_style_name("Sign", False) == "Sign"
    assert apply_vertical_style_name("-V", False) == "屏字"
    assert apply_vertical_style_name(" - 竖", False) == "屏字"
    assert apply_vertical_style_name("", False) == "屏字"

    default_horiz_item = AnchorItem(
        id="000",
        zh_text="默认横排",
        rough_start_ms=0,
        rough_end_ms=900,
    )
    assert default_horiz_item.ass_meta.style == "屏字"

    horiz_item = AnchorItem(
        id="001",
        zh_text="横排标题",
        rough_start_ms=1000,
        rough_end_ms=3000,
        ass_meta=AssMeta(style="Screen"),
        style=StyleSpec(is_vertical=False),
    )
    vert_item = AnchorItem(
        id="002",
        zh_text="竖排说明",
        rough_start_ms=4000,
        rough_end_ms=6500,
        # Even if stored style is still "Screen", export normalizes vertical items to "屏字 - 竖".
        ass_meta=AssMeta(style="Screen"),
        style=StyleSpec(is_vertical=True),
    )
    legacy_vert_item = AnchorItem(
        id="003",
        zh_text="旧版竖排",
        rough_start_ms=7000,
        rough_end_ms=9000,
        ass_meta=AssMeta(style="Sign-V"),
        style=StyleSpec(is_vertical=False),
    )
    project = ProjectState(
        play_res_x=1920,
        play_res_y=1080,
        ycbcr_matrix="TV.709",
        items=[default_horiz_item, horiz_item, vert_item, legacy_vert_item],
    )
    out = export_ass(project, tmp_path / "vertical.ass")
    content = out.read_text(encoding="utf-8-sig")

    assert (
        "Style: 屏字,思源黑体 CN,70,&H00FFFFFF,&H000019FF,&H00000000,&H00000000,"
        "-1,0,0,0,100,100,2,0,1,3,0,2,11,11,11,1"
    ) in content
    assert (
        "Style: 屏字 - 竖,@思源黑体 CN,200,&H00FFFFFF,&H000019FF,&H00000000,&H00000000,"
        "-1,0,0,0,100,100,10,-90,1,8,0,2,11,11,11,1"
    ) in content
    assert "Style: Screen,思源黑体 CN,70," in content
    assert "Style: Sign-V,@思源黑体 CN,200," in content
    assert r"\frz270" not in content
    assert "Dialogue: 0,0:00:00.00,0:00:00.90,屏字," in content
    assert "Dialogue: 0,0:00:04.00,0:00:06.50,屏字 - 竖," in content
