"""Unit tests for shared data contracts, config presets, and MainWindow skeleton."""

from __future__ import annotations

import os
from pathlib import Path

from core.config import (
    ACTION_LABELS,
    KEYMAP_PRESETS,
    ApiConfig,
    AppConfig,
    AutosaveConfig,
    PromptPreset,
    apply_preset,
    export_keymap_preset,
    find_binding_conflicts,
    import_keymap_preset,
    load_config,
    normalize_trigger,
    save_config,
)
from core.models import (
    AlignResult,
    AnchorItem,
    AssMeta,
    BaseAligner,
    ProjectState,
    StyleSpec,
    VideoInfo,
)
from core.aligner import CVAligner


def test_anchor_and_project_json_roundtrip(tmp_path: Path) -> None:
    align_result = AlignResult(
        start_frame=286,
        end_frame=342,
        start_ms=11929,
        hold_start_ms=12179,
        hold_end_ms=14097,
        end_ms=14264,
        fade_in_ms=250,
        fade_out_ms=167,
        flags=["FADE_IN", "FADE_OUT", "ROI_CHECK"],
        alpha_curve=[0.0, 0.25, 0.75, 1.0],
        curve_start_frame=278,
        engine_used="cv",
    )
    item = AnchorItem(
        id="001",
        source="ass_import",
        anchor_pts_ms=12450,
        anchor_frame=298,
        roi_norm=(0.12, 0.78, 0.35, 0.09),
        rough_start_ms=11500,
        rough_end_ms=14800,
        pos_hint_norm=(0.5, 0.85),
        roi_confidence=0.82,
        raw_text="こんにちは",
        zh_text="你好",
        ass_text=r"{\pos(960,918)\fad(250,167)}你好",
        status="ALIGNED",
        ass_meta=AssMeta(
            layer=2,
            style="Screen",
            name="Sign",
            margin_l=10,
            margin_r=10,
            margin_v=20,
            effect="",
            original_tags=r"\frz5",
        ),
        style=StyleSpec(
            use_pos=True,
            use_fad=True,
            use_color=True,
            an=5,
            fill_bgr="&HFFFFFF&",
            border_bgr="&H000000&",
            border_size=2.5,
            candidate_colors_bgr=["&HFFFFFF&", "&H000000&"],
        ),
        align_result=align_result,
    )
    project = ProjectState(
        video_path="episode01.mkv",
        play_res_x=1920,
        play_res_y=1080,
        ycbcr_matrix="TV.709",
        items=[item],
    )

    save_path = tmp_path / "project.json"
    project.save_json(save_path)
    loaded = ProjectState.load_json(save_path)

    assert loaded == project
    assert loaded.items[0].roi_norm == (0.12, 0.78, 0.35, 0.09)
    assert loaded.items[0].pos_hint_norm == (0.5, 0.85)
    assert loaded.items[0].align_result is not None
    assert loaded.items[0].align_result.flags == ["FADE_IN", "FADE_OUT", "ROI_CHECK"]


def test_video_info_roundtrip() -> None:
    info = VideoInfo(
        path="sample.mp4",
        width=1280,
        height=720,
        fps=24.0,
        frame_count=100,
        duration_ms=4167,
        ycbcr_matrix="TV.709",
        is_vfr=True,
        pts_ms_list=[0, 42, 83, 125],
        keyframe_indices=[0, 2],
    )
    assert VideoInfo.from_dict(info.to_dict()) == info
    legacy_info = VideoInfo.from_dict({"path": "old.mp4", "pts_ms_list": [0, 42]})
    assert legacy_info.keyframe_indices == []


def test_base_aligner_protocol_satisfied_by_cv_stub() -> None:
    aligner = CVAligner()
    assert isinstance(aligner, BaseAligner)
    assert aligner.engine_name == "cv"


def test_app_config_defaults_and_roundtrip(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert cfg.step.fast_step_mode == "frames"
    assert cfg.step.fast_step_frames == 10
    assert cfg.step.fast_step_ms == 500
    assert cfg.aligner.import_margin_sec == 2.0
    assert cfg.aligner.engine == "cv"
    assert cfg.playback.default_speed == 1.0
    assert cfg.playback.dual_backend_preview is True
    assert cfg.playback.preview_cache_mb == 400

    cfg.playback.dual_backend_preview = False
    cfg.playback.preview_cache_mb = 512
    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded == cfg
    assert loaded.playback.dual_backend_preview is False
    assert loaded.playback.preview_cache_mb == 512
    assert len(loaded.api.prompt_presets) == 3
    assert loaded.api.active_prompt_preset == "日综花字/吐槽"
    assert [p.name for p in loaded.api.prompt_presets] == [
        "日综花字/吐槽",
        "番剧招牌/屏幕文字",
        "日剧人名/职务条",
    ]


def test_api_config_roundtrip_and_legacy_config_backfill(tmp_path: Path) -> None:
    import json

    cfg = AppConfig(
        api=ApiConfig(
            base_url="https://example.invalid/v1",
            api_key="sk-test",
            model="qwen3-vl-flash",
            active_prompt_preset="自定义预设",
            prompt_presets=[PromptPreset(name="自定义预设", prompt="只翻中文")],
        )
    )
    cfg_path = tmp_path / "api_cfg.json"
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.api == cfg.api

    # Legacy config missing jump_item_start/jump_item_end and api preserves custom Alt+1/Alt+2
    legacy_path = tmp_path / "legacy_config.json"
    legacy_payload = {
        "keymap": {
            "active_preset": "aegisub_default",
            "bindings": {
                "fast_prev": ["Alt+1", "Alt+WheelUp"],
                "fast_next": ["Alt+2", "Alt+WheelDown"],
            },
        }
    }
    legacy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    migrated = load_config(legacy_path)
    assert migrated.keymap.bindings["fast_prev"] == ["Alt+1", "Alt+WheelUp"]
    assert migrated.keymap.bindings["fast_next"] == ["Alt+2", "Alt+WheelDown"]
    assert migrated.keymap.bindings["jump_item_start"] == ["Ctrl+1"]
    assert migrated.keymap.bindings["jump_item_end"] == ["Ctrl+4"]
    assert migrated.keymap.bindings["save_project"] == ["Ctrl+S"]
    assert "G" in migrated.keymap.bindings["confirm_enqueue"]
    assert len(migrated.api.prompt_presets) == 3
    assert migrated.autosave == AutosaveConfig()


def test_autosave_config_roundtrip_and_clamping(tmp_path: Path) -> None:
    cfg = AppConfig(
        autosave=AutosaveConfig(
            enabled=True,
            interval_sec=45,
            max_backups=6,
            autosave_dir="my_autosave",
        )
    )
    cfg_path = tmp_path / "as_cfg.json"
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.autosave == cfg.autosave

    clamped = AutosaveConfig.from_dict({"interval_sec": 1, "max_backups": 999, "autosave_dir": ""})
    assert clamped.interval_sec == 10
    assert clamped.max_backups == 50
    assert clamped.autosave_dir == "autosave"


def test_load_missing_config_returns_defaults(tmp_path: Path) -> None:
    loaded = load_config(tmp_path / "does_not_exist.json")
    assert loaded == AppConfig()


def test_builtin_presets_have_no_conflicts_and_expected_bindings() -> None:
    assert "aegisub_default" in KEYMAP_PRESETS
    assert "one_hand_fast" in KEYMAP_PRESETS

    for preset_name, bindings in KEYMAP_PRESETS.items():
        conflicts = find_binding_conflicts(bindings)
        assert conflicts == {}, f"Preset {preset_name} has conflicts: {conflicts}"
        for action_id in ACTION_LABELS:
            assert action_id in bindings, f"{preset_name} missing action {action_id}"

        all_triggers = {t for ts in bindings.values() for t in ts}
        assert "WheelUp" in all_triggers
        assert "WheelDown" in all_triggers
        assert "Alt+WheelUp" in all_triggers
        assert "Alt+WheelDown" in all_triggers

    one_hand = KEYMAP_PRESETS["one_hand_fast"]
    assert "Alt+1" in one_hand["fast_prev"]
    assert "Alt+2" in one_hand["fast_next"]


def test_normalize_trigger_and_conflicts() -> None:
    assert normalize_trigger("shift+ctrl+alt+wheeldown") == "Ctrl+Alt+Shift+WheelDown"
    assert normalize_trigger("alt+left") == "Alt+Left"
    assert normalize_trigger(" enter ") == "Return"
    assert normalize_trigger("ctrl+c") == "Ctrl+C"
    assert normalize_trigger("xbutton1") == "MouseBack"
    assert normalize_trigger("f12") == "F12"
    assert normalize_trigger("   ") == ""

    conflicts = find_binding_conflicts(
        {
            "frame_next": ["Right", "wheel_down"],
            "next_item": ["WheelDown"],
            "dup_within_same": ["A", "a"],
        }
    )
    assert conflicts == {"WheelDown": ["frame_next", "next_item"]}


def test_preset_export_import_roundtrip(tmp_path: Path) -> None:
    cfg = AppConfig()
    apply_preset(cfg, "one_hand_fast")
    cfg.step.fast_step_mode = "ms"
    cfg.step.fast_step_ms = 750

    preset_file = tmp_path / "my_preset.json"
    export_keymap_preset(cfg, preset_file)

    other = AppConfig()
    assert other.keymap.active_preset == "aegisub_default"
    import_keymap_preset(other, preset_file)
    assert other.keymap.active_preset == "one_hand_fast"
    assert other.keymap.bindings == KEYMAP_PRESETS["one_hand_fast"]
    assert other.step.fast_step_mode == "ms"
    assert other.step.fast_step_ms == 750


def test_main_window_headless_smoke() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window.player_widget is not None
    assert window.timeline_bar is not None
    assert window.edit_panel is not None
    assert window.subtitle_grid is not None
    assert window.subtitle_grid.table.columnCount() == 7
    window.close()
    assert app is not None
