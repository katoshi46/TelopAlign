"""Comprehensive Phase 1 UI unit & integration tests (offscreen headless)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QKeyEvent, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QLineEdit,
    QPlainTextEdit,
    QSpinBox,
    QWidget,
)

from core.config import AppConfig, apply_preset, load_config
from core.models import AlignResult, AnchorItem, AssMeta, StyleSpec, VideoInfo
from ui.edit_panel import EditPanel
from ui.input_manager import InputManager
from ui.main_window import MainWindow
from ui.player_widget import PlayerWidget
from ui.settings_dialog import SettingsDialog
from ui.subtitle_grid import SubtitleGrid
from ui.timeline_bar import TimelineBar


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def _make_sample_items() -> list[AnchorItem]:
    curve_fade = [
        0.0, 0.0, 0.02, 0.14, 0.34, 0.58, 0.81, 0.96,
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        0.92, 0.70, 0.44, 0.18, 0.03, 0.0, 0.0,
    ]
    item1 = AnchorItem(
        id="001",
        source="manual",
        anchor_pts_ms=12800,
        anchor_frame=307,
        roi_norm=(0.14, 0.72, 0.42, 0.11),
        raw_text="東京都立第一高等学校",
        zh_text="东京都立第一高中",
        ass_text=r"{\an5\pos(672,837)\fad(250,167)\1c&HFFFFFF&\3c&H1E293B&\bord2\frz-2}东京都立第一高中",
        status="ALIGNED",
        ass_meta=AssMeta(style="Screen", layer=1),
        style=StyleSpec(
            use_pos=True,
            use_fad=True,
            use_color=True,
            an=5,
            fill_bgr="&HFFFFFF&",
            border_bgr="&H1E293B&",
            border_size=2.0,
            candidate_colors_bgr=["&HFFFFFF&", "&H1E293B&", "&H38BDF8&", "&H00A5FF&"],
        ),
        align_result=AlignResult(
            start_frame=286,
            end_frame=342,
            start_ms=11929,
            hold_start_ms=12179,
            hold_end_ms=14097,
            end_ms=14264,
            fade_in_ms=250,
            fade_out_ms=167,
            flags=["FADE_IN", "FADE_OUT"],
            alpha_curve=curve_fade,
            curve_start_frame=278,
            engine_used="cv",
        ),
    )
    item2 = AnchorItem(
        id="002",
        source="ass_import",
        anchor_pts_ms=26200,
        anchor_frame=628,
        roi_norm=(0.56, 0.18, 0.30, 0.10),
        rough_start_ms=25100,
        rough_end_ms=28000,
        roi_confidence=0.52,
        raw_text="生徒会室 · 立入禁止",
        zh_text="学生会室 · 禁止入内",
        ass_text=r"{\an5\pos(1363,248)\1c&H24D3FB&\3c&H0F172A&\bord2.5}学生会室 · 禁止入内",
        status="ALIGNED",
        ass_meta=AssMeta(style="Sign"),
        style=StyleSpec(
            fill_bgr="&H24D3FB&",
            border_bgr="&H0F172A&",
            border_size=2.5,
            candidate_colors_bgr=["&H24D3FB&", "&H0F172A&", "&HFFFFFF&"],
        ),
        align_result=AlignResult(
            start_frame=602,
            end_frame=672,
            start_ms=25108,
            hold_start_ms=25108,
            hold_end_ms=28028,
            end_ms=28028,
            fade_in_ms=0,
            fade_out_ms=0,
            flags=["ROI_CHECK"],
            alpha_curve=[0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            curve_start_frame=598,
            engine_used="cv",
        ),
    )
    item3 = AnchorItem(
        id="003",
        source="manual",
        anchor_pts_ms=41200,
        anchor_frame=988,
        roi_norm=(0.22, 0.80, 0.52, 0.09),
        raw_text="第1話「放課後の約束」",
        zh_text="第1话「放学后的约定」",
        ass_text=r"{\an5\pos(922,913)}第1话「放学后的约定」",
        status="ALIGNED",
        ass_meta=AssMeta(style="Title"),
        align_result=AlignResult(
            start_frame=960,
            end_frame=1032,
            start_ms=40040,
            hold_start_ms=40040,
            hold_end_ms=43043,
            end_ms=43043,
            fade_in_ms=0,
            fade_out_ms=0,
            flags=[],
            alpha_curve=[0.0, 1.0, 1.0, 1.0, 0.0],
            curve_start_frame=958,
            engine_used="cv",
        ),
    )
    return [item1, item2, item3]


# ---------- InputManager tests ----------


def test_input_manager_multi_slot_wheel_and_presets(qapp: QApplication) -> None:
    cfg = AppConfig()
    host = QWidget()
    mgr = InputManager(cfg, parent=host, scope_widget=host)
    triggered: list[str] = []
    mgr.action_triggered.connect(triggered.append)

    # Primary slot: Right -> frame_next
    ev_right = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier)
    assert mgr.eventFilter(host, ev_right) is True

    # Secondary slot: WheelDown -> frame_next
    ev_wheel = QWheelEvent(
        QPointF(10, 10),
        QPointF(10, 10),
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    assert mgr.eventFilter(host, ev_wheel) is True

    # Alt+WheelDown -> fast_next (including Alt horizontal axis swap fallback)
    ev_alt_wheel = QWheelEvent(
        QPointF(10, 10),
        QPointF(10, 10),
        QPoint(0, 0),
        QPoint(-120, 0),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.AltModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    assert mgr.eventFilter(host, ev_alt_wheel) is True

    # MiddleClick -> confirm_enqueue
    ev_mid = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(10, 10),
        QPointF(10, 10),
        Qt.MouseButton.MiddleButton,
        Qt.MouseButton.MiddleButton,
        Qt.KeyboardModifier.NoModifier,
    )
    assert mgr.eventFilter(host, ev_mid) is True

    assert triggered == ["frame_next", "frame_next", "fast_next", "confirm_enqueue"]

    # Switch to one_hand_fast preset: Alt+1 / Alt+2 -> fast_prev / fast_next
    apply_preset(cfg, "one_hand_fast")
    mgr.update_config(cfg)
    triggered.clear()

    ev_alt1 = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_1, Qt.KeyboardModifier.AltModifier)
    ev_alt2 = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_2, Qt.KeyboardModifier.AltModifier)
    assert mgr.eventFilter(host, ev_alt1) is True
    assert mgr.eventFilter(host, ev_alt2) is True
    assert triggered == ["fast_prev", "fast_next"]
    host.close()


def test_input_manager_focus_guard_blocks_text_inputs_and_dialogs(qapp: QApplication) -> None:
    cfg = AppConfig()
    host = QWidget()
    line_edit = QLineEdit(host)
    plain_edit = QPlainTextEdit(host)
    spin = QSpinBox(host)
    combo = QComboBox(host)
    combo.setEditable(True)
    dlg = QDialog(host)
    dlg_child = QWidget(dlg)

    mgr = InputManager(cfg, parent=host, scope_widget=host)
    triggered: list[str] = []
    mgr.action_triggered.connect(triggered.append)

    ev_space = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
    ev_left = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier)

    for guarded_widget in (line_edit, plain_edit, spin, combo, dlg, dlg_child):
        assert mgr.eventFilter(guarded_widget, ev_space) is False
        assert mgr.eventFilter(guarded_widget, ev_left) is False

    assert triggered == []
    host.close()


def test_input_manager_hold_to_speed_ignores_auto_repeat(qapp: QApplication) -> None:
    cfg = AppConfig()
    cfg.playback.hold_speed = 3.5
    cfg.playback.hold_release_action = "pause"
    host = QWidget()
    mgr = InputManager(cfg, parent=host, scope_widget=host)

    started: list[float] = []
    ended: list[str] = []
    mgr.hold_speed_started.connect(started.append)
    mgr.hold_speed_ended.connect(ended.append)

    # Initial press of E
    ev_press = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_E, Qt.KeyboardModifier.NoModifier, "", False
    )
    # OS auto-repeat presses & releases
    ev_rep_press = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_E, Qt.KeyboardModifier.NoModifier, "", True
    )
    ev_rep_release = QKeyEvent(
        QEvent.Type.KeyRelease, Qt.Key.Key_E, Qt.KeyboardModifier.NoModifier, "", True
    )
    # Real release
    ev_release = QKeyEvent(
        QEvent.Type.KeyRelease, Qt.Key.Key_E, Qt.KeyboardModifier.NoModifier, "", False
    )

    assert mgr.eventFilter(host, ev_press) is True
    assert mgr.is_hold_active is True
    assert mgr.eventFilter(host, ev_rep_press) is True
    assert mgr.eventFilter(host, ev_rep_release) is True
    assert mgr.is_hold_active is True
    assert started == [3.5]
    assert ended == []

    assert mgr.eventFilter(host, ev_release) is True
    assert mgr.is_hold_active is False
    assert ended == ["pause"]
    host.close()


# ---------- SettingsDialog tests ----------


def test_settings_dialog_presets_steps_capture_conflicts_and_save(
    qapp: QApplication, tmp_path: Path
) -> None:
    cfg = AppConfig()
    dlg = SettingsDialog(cfg)

    # 3-slot hotkey table exposes Return / G / MiddleClick directly
    assert dlg.keymap_table.columnCount() == 4
    confirm_slots = dlg._slot_widgets["confirm_enqueue"]
    assert [btn.trigger() for btn in confirm_slots] == ["Return", "G", "MiddleClick"]
    assert dlg._slot_widgets["jump_item_start"][0].trigger() == "Ctrl+1"
    assert dlg._slot_widgets["jump_item_end"][0].trigger() == "Ctrl+4"

    # Preset switch to one_hand_fast
    dlg.switch_preset("one_hand_fast")
    assert dlg._slot_widgets["fast_prev"][0].trigger() == "Alt+1"
    assert dlg._slot_widgets["fast_next"][0].trigger() == "Alt+2"
    assert [btn.trigger() for btn in dlg._slot_widgets["confirm_enqueue"]] == [
        "F",
        "G",
        "MiddleClick",
    ]
    assert dlg.get_conflicts() == {}

    # Step mode frames <-> ms
    ms_idx = dlg.fast_step_mode_combo.findData("ms")
    dlg.fast_step_mode_combo.setCurrentIndex(ms_idx)
    assert dlg.fast_step_frames_spin.isEnabled() is False
    assert dlg.fast_step_ms_spin.isEnabled() is True
    dlg.fast_step_ms_spin.setValue(750)

    # TriggerCaptureButton records wheel + keyboard + middle click
    cap_btn = dlg._slot_widgets["copy_crop"][1]
    cap_btn.start_recording()
    wheel_ev = QWheelEvent(
        QPointF(5, 5),
        QPointF(5, 5),
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ControlModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    cap_btn.wheelEvent(wheel_ev)
    assert cap_btn.trigger() == "Ctrl+WheelDown"

    # Also verify recording a keyboard combo and MiddleClick
    cap_mid = dlg._slot_widgets["speed_reset"][1]
    cap_mid.start_recording()
    cap_mid.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(5, 5),
            QPointF(5, 5),
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.MiddleButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert cap_mid.trigger() == "MiddleClick"
    # Clear it so it doesn't conflict with confirm_enqueue's MiddleClick
    cap_mid.set_trigger("", emit=True)

    cap_key = dlg._slot_widgets["speed_reset"][1]
    cap_key.start_recording()
    cap_key.keyPressEvent(
        QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_R,
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
        )
    )
    assert cap_key.trigger() == "Ctrl+Shift+R"

    # Introduce conflict: bind next_item primary slot to Space (already play_pause)
    dlg._slot_widgets["next_item"][0].set_trigger("Space", emit=True)
    conflicts = dlg.get_conflicts()
    assert "Space" in conflicts
    assert set(conflicts["Space"]) == {"play_pause", "next_item"}
    assert dlg._slot_widgets["next_item"][0].has_conflict is True
    assert "冲突" in dlg.conflict_banner.text()

    # Export & import preset JSON roundtrip
    preset_file = tmp_path / "preset.json"
    dlg.export_preset_to_file(preset_file)
    assert preset_file.is_file()

    # Resolve conflict, adjust aligner settings, accept & verify mutated AppConfig
    dlg._slot_widgets["next_item"][0].set_trigger("Alt+E", emit=True)
    assert dlg.get_conflicts() == {}
    dlg.engine_combo.setCurrentIndex(dlg.engine_combo.findData("hybrid"))
    dlg.import_margin_spin.setValue(3.5)
    dlg.save_hard_samples_cb.setChecked(True)
    dlg.hold_speed_spin.setValue(2.5)
    dlg.hold_release_combo.setCurrentIndex(dlg.hold_release_combo.findData("pause"))

    dlg.accept()
    assert cfg.keymap.active_preset == "one_hand_fast"
    assert cfg.step.fast_step_mode == "ms"
    assert cfg.step.fast_step_ms == 750
    assert cfg.aligner.engine == "hybrid"
    assert cfg.aligner.import_margin_sec == 3.5
    assert cfg.aligner.save_hard_samples is True
    assert cfg.playback.hold_speed == 2.5
    assert cfg.playback.hold_release_action == "pause"
    assert "Ctrl+WheelDown" in cfg.keymap.bindings["copy_crop"]


# ---------- SubtitleGrid, EditPanel, TimelineBar tests ----------


def test_subtitle_grid_filter_copy_and_paste(qapp: QApplication) -> None:
    grid = SubtitleGrid()
    items = _make_sample_items()
    grid.set_items(items)

    assert grid.table.columnCount() == 7
    assert grid.visible_item_ids() == ["001", "002", "003"]

    # Filter to Needs Review [CHECK/FADE] -> excludes item 003 (no flags)
    grid.set_filter("needs_review")
    assert grid.visible_item_ids() == ["001", "002"]

    # Copy selected row as Dialogue: line
    copied: list[str] = []
    grid.dialogue_copied.connect(copied.append)
    grid.select_item("001")
    text = grid.copy_selected_dialogue()
    assert text.startswith("Dialogue: 1,0:00:11.93,0:00:14.26,Screen,")
    assert "东京都立第一高中" in text
    assert copied == [text]

    # Paste clipboard emits ass_text_imported
    pasted: list[str] = []
    grid.ass_text_imported.connect(pasted.append)
    QApplication.clipboard().setText(text)
    grid.paste_clipboard_ass()
    assert pasted == [text]
    grid.close()


def test_edit_panel_non_destructive_tags_and_color_picking(qapp: QApplication) -> None:
    panel = EditPanel()
    assert not hasattr(panel, "bord_spin")
    item = _make_sample_items()[0]
    item.ass_text = (
        r"{\an5\pos(672,837)\fad(250,167)\1c&HFFFFFF&\3c&H1E293B&\bord3.5\shad2\frz-2}"
        "东京都立第一高中"
    )
    panel.load_item(item, play_res_x=1920, play_res_y=1080)

    assert "286-342" in panel.timing_label.text()
    assert r"\frz-2" in panel.text_edit.toPlainText()
    assert r"\bord3.5" in panel.text_edit.toPlainText()
    assert r"\shad2" in panel.text_edit.toPlainText()

    # Toggle off \fad -> removes \fad(...) but preserves manual \bord3.5, \shad2, \frz-2!
    panel.use_fad_cb.setChecked(False)
    updated_text = panel.text_edit.toPlainText()
    assert r"\fad(" not in updated_text
    assert r"\frz-2" in updated_text
    assert r"\bord3.5" in updated_text
    assert r"\shad2" in updated_text
    assert r"\pos(" in updated_text

    # Pick border color -> updates \3c and keeps \bord3.5, \shad2, \frz-2 verbatim
    panel.apply_picked_color("border", "&H112233&")
    assert item.style.border_bgr == "&H112233&"
    after_color = panel.text_edit.toPlainText()
    assert r"\3c&H112233&" in after_color
    assert r"\bord3.5" in after_color
    assert r"\shad2" in after_color
    assert r"\frz-2" in after_color
    panel.close()


def test_timeline_bar_boundaries_and_signal(qapp: QApplication) -> None:
    bar = TimelineBar()
    item = _make_sample_items()[0]
    bar.set_item(item, fps=23.976)

    assert bar.get_boundaries() == (11929, 12179, 14097, 14264)

    changes: list[tuple[int, int, int, int]] = []
    bar.boundaries_changed.connect(lambda a, b, c, d: changes.append((a, b, c, d)))
    # Clamping monotonic order when hold_start < start
    bar.set_boundaries(12000, 11800, 14000, 14300, emit=True)
    assert bar.get_boundaries() == (12000, 12000, 14000, 14300)
    assert changes[-1] == (12000, 12000, 14000, 14300)
    assert r"\fad(0, 300)" in bar.summary_label.text()
    bar.close()


def test_timeline_bar_drag_hold_markers_snap_to_50ms(qapp: QApplication) -> None:
    bar = TimelineBar()
    bar.resize(800, 200)
    bar.show()
    bar.set_boundaries(1000, 1000, 3000, 3000, emit=False)

    emitted: list[tuple[int, int, int, int]] = []
    bar.boundaries_changed.connect(lambda a, b, c, d: emitted.append((a, b, c, d)))

    canvas = bar.canvas
    plot = canvas._plot_rect()
    y_mid = plot.center().y()

    def _drag_to(x_from: float, x_targets: list[float]) -> None:
        p0 = QPointF(x_from, y_mid)
        canvas.mousePressEvent(
            QMouseEvent(
                QEvent.Type.MouseButtonPress,
                p0,
                p0,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )
        for xt in x_targets:
            pt = QPointF(xt, y_mid)
            canvas.mouseMoveEvent(
                QMouseEvent(
                    QEvent.Type.MouseMove,
                    pt,
                    pt,
                    Qt.MouseButton.NoButton,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                )
            )
        pf = QPointF(x_targets[-1], y_mid)
        canvas.mouseReleaseEvent(
            QMouseEvent(
                QEvent.Type.MouseButtonRelease,
                pf,
                pf,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )

    # Drag hold_start forward across several intermediate timestamps, then back to start (0)
    _drag_to(
        canvas._ms_to_x(1000),
        [canvas._ms_to_x(t) for t in (1015, 1030, 1074, 1076, 1132, 1010)],
    )
    assert emitted, "expected boundaries_changed events while dragging hold_start"
    for s, hs, he, e in emitted:
        assert (hs - s) % 50 == 0, f"fade_in not multiple of 50: {hs - s}"
        assert (e - he) % 50 == 0, f"fade_out not multiple of 50: {e - he}"
    assert bar.get_boundaries()[1] == 1000  # dragging near start snaps cleanly back to 0

    # Drag hold_end backward across intermediate timestamps, then back to end (0)
    emitted.clear()
    _drag_to(
        canvas._ms_to_x(3000),
        [canvas._ms_to_x(t) for t in (2985, 2970, 2924, 2860, 2990)],
    )
    assert emitted, "expected boundaries_changed events while dragging hold_end"
    for s, hs, he, e in emitted:
        assert (hs - s) % 50 == 0, f"fade_in not multiple of 50: {hs - s}"
        assert (e - he) % 50 == 0, f"fade_out not multiple of 50: {e - he}"
    assert bar.get_boundaries()[2] == 3000  # dragging near end snaps cleanly back to 0
    bar.close()


# ---------- PlayerWidget & MainWindow integration tests ----------


def test_player_widget_headless_controls_and_roi_drag(qapp: QApplication) -> None:
    player = PlayerWidget(enable_mpv=False)
    player.resize(640, 400)
    player.show()

    info = VideoInfo(
        path="demo.mkv",
        width=1920,
        height=1080,
        fps=24.0,
        frame_count=240,
        duration_ms=10000,
        pts_ms_list=[int(round(i * 1000.0 / 24.0)) for i in range(240)],
    )
    assert player.load_video("demo.mkv", video_info=info) is True
    assert player.toggle_play() is True
    player.set_speed(2.0)
    assert player.get_speed() == 2.0
    player.step_frames(10)
    assert player.current_frame() == 10
    assert player.is_playing is False
    player.step_ms(500)
    assert player.current_pts_ms() >= 900
    player.seek_to_frame(48)
    assert player.current_frame() == 48
    assert player.current_pts_ms() == 2000

    # Simulate dragging a new ROI box on canvas
    rois: list[tuple[float, float, float, float]] = []
    player.roi_changed.connect(rois.append)
    vr = player.canvas.video_rect()
    p1 = QPointF(vr.left() + vr.width() * 0.2, vr.top() + vr.height() * 0.6)
    p2 = QPointF(vr.left() + vr.width() * 0.6, vr.top() + vr.height() * 0.8)

    player.canvas.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress, p1, p1,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    player.canvas.mouseMoveEvent(
        QMouseEvent(
            QEvent.Type.MouseMove, p2, p2,
            Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    player.canvas.mouseReleaseEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonRelease, p2, p2,
            Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    assert len(rois) == 1
    rx, ry, rw, rh = rois[0]
    assert rx == pytest.approx(0.2, abs=0.02)
    assert ry == pytest.approx(0.6, abs=0.02)
    assert rw == pytest.approx(0.4, abs=0.02)
    assert rh == pytest.approx(0.2, abs=0.02)

    # Eyedropper mode picks fill (left) and border (right)
    img = QImage(160, 90, QImage.Format.Format_RGB32)
    img.fill(QColor(0x12, 0x34, 0x56))
    player.set_preview_image(img)
    picked: list[tuple[str, str]] = []
    player.color_picked.connect(lambda r, c: picked.append((r, c)))
    player.set_eyedropper_mode(True)
    center = vr.center()
    player.canvas.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress, center, center,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    player.canvas.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress, center, center,
            Qt.MouseButton.RightButton, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    assert picked == [("fill", "&H563412&"), ("border", "&H563412&")]

    player.set_ass_preview_enabled(True)
    assert player.ass_preview_btn.isChecked() is True
    player.close()


def test_main_window_item_wiring_ass_import_and_roi_update(
    qapp: QApplication, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "config.json"
    win = MainWindow(config=AppConfig(), config_path=cfg_path)
    items = _make_sample_items()
    win.load_items(items)

    assert win.get_selected_item() is not None
    assert win.get_selected_item().id == "001"
    assert win.player_widget.get_roi() == items[0].roi_norm
    assert win.timeline_bar.get_boundaries() == (11929, 12179, 14097, 14264)

    # Select item 002 (has ROI_CHECK) and adjust ROI -> clears ROI_CHECK & updates \pos
    win.select_item("002")
    assert win.get_selected_item().id == "002"
    win.player_widget.set_roi((0.50, 0.20, 0.28, 0.10), emit=True)
    assert win.get_selected_item().roi_norm == (0.50, 0.20, 0.28, 0.10)
    assert "ROI_CHECK" not in win.get_selected_item().align_result.flags
    assert r"\pos(" in win.get_selected_item().ass_text

    # Paste/import Dialogue: line via fallback or real parser
    dialogue_snippet = (
        "Dialogue: 0,0:01:02.10,0:01:05.40,Screen,,0,0,0,,{\\pos(960,540)}新导入的屏字\n"
    )
    imported = win.import_ass_text(dialogue_snippet)
    assert len(imported) == 1
    assert imported[0].id == "004"
    assert imported[0].zh_text == "新导入的屏字"
    assert len(win.project.items) == 4

    # Hold-to-speed restores playback speed cleanly
    win.player_widget.set_speed(1.0)
    win._on_hold_speed_started(3.0)
    assert win.player_widget.get_speed() == 3.0
    assert win.player_widget.is_playing is True
    win._on_hold_speed_ended("pause")
    assert win.player_widget.get_speed() == 1.0
    assert win.player_widget.is_playing is False

    # Saving config via load_config check
    win.config.playback.hold_speed = 2.5
    from core.config import save_config

    save_config(win.config, cfg_path)
    assert load_config(cfg_path).playback.hold_speed == 2.5
    win.close()


def test_main_window_real_h264_end_to_end_integration(
    qapp: QApplication, tmp_path: Path
) -> None:
    """End-to-end integration of MainWindow with real VideoReader, CVAligner, auto_locate_roi, style_ass, exporter."""
    import av
    import cv2
    import numpy as np
    from core.exporter import export_contact_sheet, export_zip_bundle, parse_translation_reply
    from core.style_ass import export_ass

    # Create a real 4-second H.264 .mp4 (320x180 @ 24fps) with text visible frames 30..66
    video_path = tmp_path / "integration_sample.mp4"
    width, height, fps, total_frames = 320, 180, 24, 96
    container = av.open(str(video_path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "18", "preset": "ultrafast"}

    for f in range(total_frames):
        frame = np.full((height, width, 3), 28, dtype=np.uint8)
        if 30 <= f <= 66:
            cv2.rectangle(frame, (52, 118), (268, 156), (16, 20, 28), -1)
            cv2.putText(
                frame,
                "SIGN TEST",
                (64, 146),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.95,
                (250, 250, 250),
                2,
                cv2.LINE_AA,
            )
        vf = av.VideoFrame.from_ndarray(frame, format="bgr24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()

    win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg.json")
    try:
        # 1. Open video & finish background PyAV indexing (also creates blank #001 placeholder)
        assert win.open_video(video_path) is True
        assert win.thread_pool.waitForDone(15000) is True
        qapp.processEvents()
        assert win.video_info.width == width
        assert win.video_info.height == height
        assert win.video_info.frame_count == total_frames
        assert win.project.play_res_x == width
        assert win.project.play_res_y == height
        assert len(win.project.items) == 1
        assert win.subtitle_grid.table.item(0, 1).text() == "待框选"

        # 2. Manual ROI enqueue fills blank #001 -> background CVAligner + K-Means + real TimelineBar thumbnails
        win.player_widget.seek_to_frame(48)
        win.player_widget.set_roi((48 / width, 114 / height, 224 / width, 46 / height))
        manual_item = win.enqueue_current_roi()
        assert manual_item is not None
        assert manual_item.id == "001"
        assert win.thread_pool.waitForDone(15000) is True
        qapp.processEvents()

        assert manual_item.status == "ALIGNED"
        assert manual_item.align_result is not None
        assert abs(manual_item.align_result.start_frame - 30) <= 2
        assert abs(manual_item.align_result.end_frame - 66) <= 2
        assert manual_item.style.fill_bgr is not None
        assert win.timeline_bar.get_boundaries()[0] == manual_item.align_result.start_ms
        # Real boundary thumbnails populated directly from _AlignWorker decoded frames
        thumbs = win.timeline_bar.get_thumbnails()
        assert len(thumbs) >= 4
        assert all(not img.isNull() and img.width() > 0 and img.height() > 0 for _f, img in thumbs)

        # 3. Rough ASS import -> background auto_locate_roi + CVAligner
        rough_ass = "Dialogue: 0,0:00:01.00,0:00:03.00,Screen,,0,0,0,,粗轴测试屏字\n"
        imported = win.import_ass_text(rough_ass)
        assert len(imported) == 1
        assert win.thread_pool.waitForDone(15000) is True
        qapp.processEvents()

        auto_item = imported[0]
        assert auto_item.roi_norm is not None
        assert auto_item.status == "ALIGNED"
        assert auto_item.align_result is not None
        assert abs(auto_item.align_result.start_frame - 30) <= 2
        assert abs(auto_item.align_result.end_frame - 66) <= 2

        # Confirm appends a trailing blank placeholder; exports must skip it cleanly
        win.confirm_current_item()
        assert len(win.project.items) == 3
        assert len(win._exportable_items()) == 2

        # 4. Real exporter + style_ass pipeline (skips blank placeholder)
        crops = win._collect_crops()
        assert manual_item.id in crops
        assert auto_item.id in crops
        assert len(crops) == 2

        sheet_path = export_contact_sheet(win._exportable_items(), crops, tmp_path / "sheet.png")
        zip_path = export_zip_bundle(win._exportable_items(), crops, tmp_path / "bundle.zip")
        ass_path = export_ass(win._exportable_project(), tmp_path / "out.ass")
        assert sheet_path.is_file() and sheet_path.stat().st_size > 0
        assert zip_path.is_file() and zip_path.stat().st_size > 0
        ass_content = ass_path.read_text(encoding="utf-8-sig")
        assert ass_content.count("Dialogue:") == 2

        reply_map = parse_translation_reply(f"#{manual_item.id}: 看板测试\n#{auto_item.id}: 粗轴译文", win._exportable_items())
        assert reply_map == {manual_item.id: "看板测试", auto_item.id: "粗轴译文"}
    finally:
        win.close()


# ---------- Fixes 1-4 tests ----------


def test_player_seek_coalescing_and_stale_sync_guard(qapp: QApplication) -> None:
    """Fix 1: keyboard/wheel stepping NEVER uses keyframes (uses frame-step seek / exact) and guards stale time_pos."""

    class _FakeMpv:
        def __init__(self) -> None:
            self.pause = True
            self.time_pos = 0.0
            self.duration = 20.0
            self.seeking = False
            self.speed = 1.0
            self.commands: list[tuple[object, ...]] = []

        def command_async(self, *args: object) -> None:
            self.commands.append(args)

        def play(self, _path: str) -> None:
            pass

        def terminate(self) -> None:
            pass

    player = PlayerWidget(enable_mpv=False)
    fake = _FakeMpv()
    player._mpv = fake
    info = VideoInfo(
        path="fake.mkv",
        width=1920,
        height=1080,
        fps=24.0,
        frame_count=480,
        duration_ms=20000,
        pts_ms_list=[int(round(i * 1000.0 / 24.0)) for i in range(480)],
    )
    player.load_video("fake.mkv", video_info=info)

    # Isolated +1 frame step when paused uses fast `frame-step 1 seek`
    player.step_frames(1)
    assert player.current_frame() == 1
    assert fake.commands[-1] == ("frame-step", 1, "seek")

    # Rapid forward burst of 5x Alt+Right (+10 frames each) -> coalesced `frame-step N seek`, NEVER keyframes!
    fake.commands.clear()
    player._last_step_monotonic = 0.0
    for _ in range(5):
        player.step_frames(10)

    assert player.current_frame() == 51
    # Stale mpv.time_pos=0.0 during seek guard / pending burst MUST NOT overwrite frame 51
    fake.time_pos = 0.0
    fake.seeking = True
    player._sync_from_mpv()
    assert player.current_frame() == 51

    # While mpv is seeking, flush defers without stacking; once seeking=False, flushes coalesced batch
    player._flush_forward_steps()
    fake.seeking = False
    player._flush_forward_steps()
    assert not any(cmd[0] == "seek" and cmd[2] == "absolute+keyframes" for cmd in fake.commands)
    assert any(cmd[0] == "frame-step" and cmd[2] == "seek" for cmd in fake.commands)

    # Backward burst of 3x Alt+Left (-10 frames each) -> exact seek ONLY (NEVER keyframes!)
    fake.commands.clear()
    player._last_step_monotonic = 0.0
    for _ in range(3):
        player.step_frames(-10)
    assert player.current_frame() == 21
    player._flush_exact_step_seek()
    player._flush_settle_seek()
    assert not any(cmd[0] == "seek" and cmd[2] == "absolute+keyframes" for cmd in fake.commands)
    assert fake.commands[-1][0] == "seek"
    assert fake.commands[-1][2] == "absolute+exact"
    assert abs(float(fake.commands[-1][1]) - (player.current_pts_ms() / 1000.0)) < 1e-3

    # Still guarded right after settle while paused -> stale mpv.time_pos ignored
    fake.time_pos = 0.04
    player._sync_from_mpv()
    assert player.current_frame() == 21

    # Slider thumb drag scrubbing IS allowed to use keyframes, settling with exact on release
    fake.commands.clear()
    player._on_slider_scrubbed(10000)
    player._flush_coalesced_seek()
    assert any(cmd[0] == "seek" and cmd[2] == "absolute+keyframes" for cmd in fake.commands)
    player._on_slider_finished(10000)
    assert fake.commands[-1][0] == "seek"
    assert fake.commands[-1][2] == "absolute+exact"
    player.close()


def test_delete_items_from_grid_context_menu_delete_key_and_edit_panel(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Fix 2: right-click context menu & Delete key in SubtitleGrid + EditPanel delete button."""
    win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg.json")
    info = VideoInfo(
        path="demo.mkv",
        width=1920,
        height=1080,
        fps=24.0,
        frame_count=1200,
        duration_ms=50000,
    )
    win.project.video_path = "demo.mkv"
    win.video_info = info
    win.player_widget.load_video("demo.mkv", video_info=info)
    win.load_items(_make_sample_items())

    # Move playhead to frame 500; deleting items must NOT seek video backward
    win.player_widget.seek_to_frame(500)

    # Verify SubtitleGrid context menu actions exist
    menu = win.subtitle_grid.build_context_menu()
    menu_texts = [act.text() for act in menu.actions() if not act.isSeparator()]
    assert "删除选中屏字 (Delete)" in menu_texts
    assert "定位到该屏字" in menu_texts
    assert "重新对帧" in menu_texts
    assert "复制为 Dialogue: (Ctrl+C)" in menu_texts
    assert "清空全部" in menu_texts

    # Delete key removes currently selected row (#001)
    win.subtitle_grid.select_item("001")
    del_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
    win.subtitle_grid.table.keyPressEvent(del_ev)
    assert [it.id for it in win.project.items] == ["002", "003"]
    assert win.player_widget.current_frame() == 500  # did NOT yank playhead

    # EditPanel delete button removes currently selected item (#002)
    assert win.edit_panel.current_item() is not None
    assert win.edit_panel.current_item().id == "002"
    ep_menu = win.edit_panel.build_context_menu()
    assert any(a.text() == "删除当前屏字" for a in ep_menu.actions())
    win.edit_panel.delete_btn.click()
    assert [it.id for it in win.project.items] == ["003"]

    # Deleting the last item clears editor, timeline, and ROI cleanly
    win.delete_items(["003"])
    assert win.project.items == []
    assert win.edit_panel.current_item() is None
    assert win.player_widget.get_roi() is None
    assert win.player_widget.current_frame() == 500
    win.close()


def test_new_draw_confirm_clear_and_no_yank_workflow(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Fix 3: draw creates new item immediately, align finish never yanks video, G clears box, handle adjusts."""
    win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg.json")
    win.resize(1280, 760)
    win.show()
    qapp.processEvents()

    info = VideoInfo(
        path="demo.mkv",
        width=1920,
        height=1080,
        fps=24.0,
        frame_count=600,
        duration_ms=25000,
        pts_ms_list=[int(round(i * 1000.0 / 24.0)) for i in range(600)],
    )
    win.project.video_path = ""  # keep workers manual so test is deterministic
    win.video_info = info
    win.player_widget.load_video("demo.mkv", video_info=info)
    win.player_widget.seek_to_frame(40)

    def _drag_canvas(nx1: float, ny1: float, nx2: float, ny2: float) -> None:
        vr = win.player_widget.canvas.video_rect()
        p1 = QPointF(vr.left() + vr.width() * nx1, vr.top() + vr.height() * ny1)
        p2 = QPointF(vr.left() + vr.width() * nx2, vr.top() + vr.height() * ny2)
        win.player_widget.canvas.mousePressEvent(
            QMouseEvent(
                QEvent.Type.MouseButtonPress, p1, p1,
                Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
            )
        )
        win.player_widget.canvas.mouseMoveEvent(
            QMouseEvent(
                QEvent.Type.MouseMove, p2, p2,
                Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
            )
        )
        win.player_widget.canvas.mouseReleaseEvent(
            QMouseEvent(
                QEvent.Type.MouseButtonRelease, p2, p2,
                Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
            )
        )

    # 1. Draw box #1 -> immediately creates item #001
    _drag_canvas(0.10, 0.70, 0.40, 0.85)
    assert len(win.project.items) == 1
    item1 = win.project.items[0]
    assert item1.id == "001"
    assert item1.anchor_frame == 40
    assert win.player_widget.get_roi() is not None

    # 2. User scans ahead to frame 120 BEFORE background alignment finishes
    win.player_widget.seek_to_frame(120)
    fake_res = AlignResult(
        start_frame=32, end_frame=68,
        start_ms=1333, hold_start_ms=1333, hold_end_ms=2833, end_ms=2833,
    )
    win._on_align_finished("001", fake_res, None)
    assert item1.status == "ALIGNED"
    assert win.player_widget.current_frame() == 120  # NEVER yanked back to frame 32!

    # 3. Press 'G' (confirm_enqueue) -> confirms #001, clears ROI box, AND appends & selects blank #002 row!
    g_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_G, Qt.KeyboardModifier.NoModifier)
    assert win.input_manager.eventFilter(win, g_ev) is True
    assert win.player_widget.get_roi() is None
    assert len(win.project.items) == 2
    assert win.project.items[1].id == "002"
    assert win.project.items[1].roi_norm is None
    assert win.get_selected_item().id == "002"
    assert win.subtitle_grid.table.item(1, 1).text() == "待框选"
    # Blank placeholder is skipped by copy_selected_dialogue and exportable items
    assert win.subtitle_grid.copy_selected_dialogue() == ""
    assert [it.id for it in win._exportable_items()] == ["001"]

    # 4. Draw box #2 at frame 120 -> fills blank #002 directly without overwriting #001
    orig_roi1 = item1.roi_norm
    _drag_canvas(0.55, 0.15, 0.85, 0.30)
    assert len(win.project.items) == 2
    assert win.project.items[0].roi_norm == orig_roi1
    assert win.project.items[1].id == "002"
    assert win.project.items[1].anchor_frame == 120
    assert win.project.items[1].roi_norm is not None

    # 5. Drag handle (bottom-right corner) on #002 -> adjusts #002 without creating #003
    roi2_before = win.project.items[1].roi_norm
    assert roi2_before is not None
    _drag_canvas(roi2_before[0] + roi2_before[2], roi2_before[1] + roi2_before[3], 0.90, 0.35)
    assert len(win.project.items) == 2
    assert win.project.items[1].roi_norm != roi2_before
    assert win.project.items[1].roi_norm[2] > roi2_before[2]

    # 6. Explicit click/select of #001 in SubtitleGrid seeks back to #001's start_frame
    win.project.video_path = "demo.mkv"
    win.select_item("001", seek_video=True)
    assert win.player_widget.current_frame() == 32
    win.close()


def test_undo_redo_across_draw_commit_delete_and_edit(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Undo/Redo via Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z restores draw, edit, commit, and delete states."""
    win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg.json")
    win.resize(1280, 760)
    win.show()
    qapp.processEvents()

    # Step 1: Draw #001
    win.player_widget.set_roi((0.1, 0.7, 0.3, 0.1), emit=True, as_draw=True)
    assert len(win.project.items) == 1
    assert win.project.items[0].id == "001"

    # Step 2: Edit style/tag on #001
    win.edit_panel.use_pos_cb.setChecked(False)
    assert win.project.items[0].style.use_pos is False

    # Step 3: Commit with G -> appends blank #002
    win.confirm_current_item()
    assert len(win.project.items) == 2
    assert win.project.items[1].roi_norm is None

    # Step 4: Delete #001
    win.delete_items(["001"])
    assert [it.id for it in win.project.items] == ["002"]

    # Ctrl+Z inside QPlainTextEdit is NOT intercepted by InputManager (preserves native text undo)
    ctrl_z = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert win.input_manager.eventFilter(win.edit_panel.text_edit, ctrl_z) is False
    assert [it.id for it in win.project.items] == ["002"]

    # Ctrl+Z on MainWindow undoes delete -> #001 and #002 restored
    assert win.input_manager.eventFilter(win, ctrl_z) is True
    assert [it.id for it in win.project.items] == ["001", "002"]

    # Ctrl+Z again undoes commit -> back to just #001
    assert win.input_manager.eventFilter(win, ctrl_z) is True
    assert [it.id for it in win.project.items] == ["001"]

    # Ctrl+Z again undoes edit -> use_pos restored to True
    assert win.input_manager.eventFilter(win, ctrl_z) is True
    assert win.project.items[0].style.use_pos is True

    # Ctrl+Y redoes edit -> use_pos becomes False again
    ctrl_y = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    assert win.input_manager.eventFilter(win, ctrl_y) is True
    assert win.project.items[0].style.use_pos is False

    # Ctrl+Shift+Z redoes commit -> #001 and blank #002 back again
    ctrl_shift_z = QKeyEvent(
        QEvent.Type.KeyPress,
        Qt.Key.Key_Z,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
    )
    assert win.input_manager.eventFilter(win, ctrl_shift_z) is True
    assert [it.id for it in win.project.items] == ["001", "002"]
    win.close()


def test_seek_slider_direct_click_drag_and_markers(qapp: QApplication) -> None:
    """Fix 4: _SeekSlider supports immediate click-to-jump, smooth drag scrubbing, and item markers."""
    player = PlayerWidget(enable_mpv=False)
    player.resize(640, 400)
    player.show()
    qapp.processEvents()

    info = VideoInfo(
        path="demo.mkv",
        width=1920,
        height=1080,
        fps=24.0,
        frame_count=241,
        duration_ms=10000,
        pts_ms_list=[int(round(i * 1000.0 / 24.0)) for i in range(241)],
    )
    player.load_video("demo.mkv", video_info=info)
    player.set_item_markers(_make_sample_items())
    assert len(player.seek_slider._markers) == 3

    tr = player.seek_slider._track_rect()
    mid_pt = QPointF(tr.left() + tr.width() * 0.5, tr.center().y())
    q3_pt = QPointF(tr.left() + tr.width() * 0.75, tr.center().y())

    # Direct click at 50% immediately jumps to ~5000ms (frame 120), NOT a small page-step
    player.seek_slider.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress, mid_pt, mid_pt,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    assert abs(player.current_pts_ms() - 5000) <= 100
    assert abs(player.current_frame() - 120) <= 3

    # Dragging to 75% scrubs smoothly and releasing lands accurately at ~7500ms (frame 180)
    player.seek_slider.mouseMoveEvent(
        QMouseEvent(
            QEvent.Type.MouseMove, q3_pt, q3_pt,
            Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    assert abs(player.current_pts_ms() - 7500) <= 100

    player.seek_slider.mouseReleaseEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonRelease, q3_pt, q3_pt,
            Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    assert abs(player.current_pts_ms() - 7500) <= 100
    assert abs(player.current_frame() - 180) <= 3
    player.close()


def test_jump_item_start_and_end_hotkeys_and_buttons(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Ctrl+1 / Ctrl+4 hotkeys and EditPanel buttons jump exact to selected item's start/end frame."""
    win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg.json")
    info = VideoInfo(
        path="demo.mkv",
        width=1920,
        height=1080,
        fps=24.0,
        frame_count=1200,
        duration_ms=50000,
        pts_ms_list=[int(round(i * 1000.0 / 24.0)) for i in range(1200)],
    )
    win.project.video_path = "demo.mkv"
    win.video_info = info
    win.player_widget.load_video("demo.mkv", video_info=info)
    win.load_items(_make_sample_items())  # selects #001 (start_frame=286, end_frame=342)
    win.player_widget.seek_to_frame(50)

    # Ctrl+1 -> jump to start_frame (286)
    ev_start = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_1, Qt.KeyboardModifier.ControlModifier)
    assert win.input_manager.eventFilter(win, ev_start) is True
    assert win.player_widget.current_frame() == 286

    # Ctrl+4 -> jump to end_frame (342)
    ev_end = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_4, Qt.KeyboardModifier.ControlModifier)
    assert win.input_manager.eventFilter(win, ev_end) is True
    assert win.player_widget.current_frame() == 342

    # EditPanel buttons work identically
    win.player_widget.seek_to_frame(10)
    win.edit_panel.jump_start_btn.click()
    assert win.player_widget.current_frame() == 286
    win.edit_panel.jump_end_btn.click()
    assert win.player_widget.current_frame() == 342
    win.close()


def test_vertical_roi_auto_marking_and_edit_panel_toggle(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Tall vertical ROI auto-marks 屏字 - 竖 in UI/Grid; EditPanel checkbox toggles 屏字 <-> 屏字 - 竖."""
    win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg.json")
    win.project.play_res_x = 1920
    win.project.play_res_y = 1080

    # Tall vertical box: 0.06 * 1920 = 115px wide, 0.45 * 1080 = 486px tall -> vertical!
    win.player_widget.set_roi((0.80, 0.20, 0.06, 0.45), emit=True, as_draw=True)
    item = win.get_selected_item()
    assert item is not None
    assert item.ass_meta.style == "屏字 - 竖"
    assert getattr(item.style, "is_vertical", True) is True
    assert win.edit_panel.vertical_check.isChecked() is True
    assert "竖排" in win.subtitle_grid.table.item(0, 1).text()
    assert win.subtitle_grid.table.item(0, 5).text() == "屏字 - 竖"
    assert win.subtitle_grid.filter_review_btn.text() == "需复核 [待查框/渐入渐出]"

    # Toggle off -> reverts to horizontal 屏字
    win.edit_panel.vertical_check.setChecked(False)
    assert item.ass_meta.style == "屏字"
    assert getattr(item.style, "is_vertical", False) is False
    assert win.subtitle_grid.table.item(0, 5).text() == "屏字"

    # Toggle back on -> 屏字 - 竖
    win.edit_panel.vertical_check.setChecked(True)
    assert item.ass_meta.style == "屏字 - 竖"
    assert win.subtitle_grid.table.item(0, 5).text() == "屏字 - 竖"

    # Verify Chinese localized badges in SubtitleGrid and EditPanel
    win.load_items(_make_sample_items())
    assert win.subtitle_grid.table.item(0, 1).text() == "渐入 渐出"
    assert win.subtitle_grid.table.item(1, 1).text() == "待查框"
    assert win.subtitle_grid.table.item(2, 1).text() == "正常"

    # 16:9 normalized square (0.1, 0.1, 0.1, 0.1) is 192x108 px -> horizontal!
    win.player_widget.set_roi((0.10, 0.10, 0.10, 0.10), emit=True, as_draw=True)
    horiz_item = win.get_selected_item()
    assert horiz_item is not None and horiz_item.id != item.id
    assert horiz_item.ass_meta.style == "屏字"
    assert win.edit_panel.vertical_check.isChecked() is False
    win.close()


def test_save_open_project_ctrl_s_in_editor_and_autosave_rotation(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Ctrl+S saves even when focused in QPlainTextEdit; open_project round-trips; autosave rotates pairs."""
    autosave_dir = tmp_path / "autosave"
    cfg = AppConfig()
    cfg.autosave.enabled = True
    cfg.autosave.interval_sec = 60
    cfg.autosave.max_backups = 3
    cfg.autosave.autosave_dir = str(autosave_dir)

    proj_path = tmp_path / "ep01.sta.json"
    win = MainWindow(config=cfg, config_path=tmp_path / "cfg.json")
    win.load_items(_make_sample_items())
    win.project_path = proj_path
    win._mark_dirty(True)
    assert "*" in win.windowTitle()

    # Ctrl+S MUST fire save_project even when focus is inside EditPanel.text_edit!
    ctrl_s = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
    assert win.input_manager.eventFilter(win.edit_panel.text_edit, ctrl_s) is True
    assert proj_path.is_file()
    assert win._is_dirty is False
    assert "*" not in win.windowTitle()

    # Open saved project into a fresh MainWindow
    win2 = MainWindow(config=cfg, config_path=tmp_path / "cfg2.json")
    assert win2.open_project(proj_path) is True
    assert len(win2.project.items) == 3
    assert win2.project.items[0].zh_text == "东京都立第一高中"
    assert win2._is_dirty is False

    # Run autosave 5 times -> writes both .autosave.sta.json and .autosave.ass, prunes to max_backups=3
    saved_paths = []
    for _ in range(5):
        p = win2.run_autosave(force=True)
        assert p is not None and p.is_file()
        saved_paths.append(p)

    json_files = sorted(autosave_dir.glob("*.autosave.sta.json"))
    ass_files = sorted(autosave_dir.glob("*.autosave.ass"))
    assert len(json_files) == 3
    assert len(ass_files) == 3
    assert "Dialogue:" in ass_files[-1].read_text(encoding="utf-8-sig")

    # Restore latest autosave
    win2.delete_items(["001", "002", "003"])
    assert len(win2.project.items) == 0
    assert win2.restore_latest_autosave() is True
    assert len(win2.project.items) == 3

    win.close()
    win2.close()


# ---------- Fixes: initial color tags, batch tag toggles, grid headers/widths, blank filtering ----------


def test_initial_color_tags_written_immediately_on_align_finished(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Color tags appear in item.ass_text and EditPanel immediately after align finishes, even if deselected."""
    win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg.json")
    win.project.play_res_x = 1920
    win.project.play_res_y = 1080

    win.player_widget.set_roi((0.20, 0.70, 0.40, 0.12), emit=True, as_draw=True)
    assert len(win.project.items) == 1
    # User immediately presses G to move to blank #002 BEFORE background align finishes
    win.confirm_current_item()
    assert win.get_selected_item().id == "002"

    fake_res = AlignResult(
        start_frame=10,
        end_frame=40,
        start_ms=420,
        hold_start_ms=420,
        hold_end_ms=1670,
        end_ms=1670,
        fade_in_ms=0,
        fade_out_ms=0,
        flags=[],
    )
    extracted = StyleSpec(
        fill_bgr="&H123456&",
        border_bgr="&H000000&",
        candidate_colors_bgr=["&H123456&", "&H000000&"],
        is_vertical=False,
    )
    win._on_align_finished("001", fake_res, extracted, [])

    item1 = win.project.items[0]
    assert r"\1c&H123456&" in item1.ass_text
    assert r"\3c&H000000&" in item1.ass_text

    # Selecting #001 displays color tags immediately without toggling use_color_cb
    win.select_item("001", seek_video=False)
    assert r"\1c&H123456&" in win.edit_panel.text_edit.toPlainText()
    assert r"\3c&H000000&" in win.edit_panel.text_edit.toPlainText()
    win.close()


def test_batch_controlled_tag_toggles_and_single_undo(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Selecting all rows and toggling color off updates all items, preserves manual tags, and undoes in 1 step."""
    from core.style_ass import export_ass

    win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg.json")
    items = _make_sample_items()
    win.load_items(items)

    # Select all 3 rows via button helper
    win.subtitle_grid.select_all_rows()
    qapp.processEvents()
    assert set(win.subtitle_grid.selected_item_ids()) == {"001", "002", "003"}
    assert win.edit_panel.batch_hint_label.isHidden() is False
    assert "3" in win.edit_panel.batch_hint_label.text()

    # Uncheck color checkbox in EditPanel -> disables color across ALL 3 selected rows
    win.edit_panel.use_color_cb.setChecked(False)
    qapp.processEvents()
    assert set(win.subtitle_grid.selected_item_ids()) == {"001", "002", "003"}
    for it in win.project.items:
        assert it.style.use_color is False
        assert r"\1c" not in it.ass_text
        assert r"\3c" not in it.ass_text
    # Manual tags (\bord, \frz) strictly preserved
    assert r"\bord2" in win.project.items[0].ass_text
    assert r"\frz-2" in win.project.items[0].ass_text
    assert r"\bord2.5" in win.project.items[1].ass_text

    # Exported ASS contains zero \1c / \3c tags
    out = export_ass(win._exportable_project(), tmp_path / "no_color.ass")
    ass_content = out.read_text(encoding="utf-8-sig")
    assert r"\1c" not in ass_content
    assert r"\3c" not in ass_content

    # Context menu batch signal also works (turn \pos off for all)
    win.subtitle_grid.batch_tag_toggle_requested.emit(["001", "002", "003"], "use_pos", False)
    assert all(it.style.use_pos is False for it in win.project.items)
    assert all(r"\pos(" not in it.ass_text for it in win.project.items)

    # Undo restores \pos, next undo restores color for all 3 items in one step each
    assert win.undo() is True
    assert all(it.style.use_pos is True for it in win.project.items)
    assert win.undo() is True
    assert all(it.style.use_color is True for it in win.project.items)
    assert r"\1c&HFFFFFF&" in win.project.items[0].ass_text
    win.close()


def test_subtitle_grid_chinese_headers_and_no_elide_column_widths(
    qapp: QApplication
) -> None:
    """SubtitleGrid shows localized Chinese headers and sizes fixed columns generously to avoid '...'."""
    grid = SubtitleGrid()
    grid.resize(1100, 320)
    grid.show()
    items = _make_sample_items()
    items.append(
        AnchorItem(
            id="1024",
            source="manual",
            anchor_pts_ms=50000,
            anchor_frame=1200,
            roi_norm=(0.8, 0.2, 0.05, 0.4),
            zh_text="超长竖排测试",
            status="ALIGNED",
            ass_meta=AssMeta(style="屏字 - 竖"),
            style=StyleSpec(is_vertical=True),
            align_result=AlignResult(
                start_frame=1180,
                end_frame=1280,
                start_ms=49160,
                hold_start_ms=49160,
                hold_end_ms=53330,
                end_ms=53330,
            ),
        )
    )
    grid.set_items(items)
    qapp.processEvents()

    headers = [grid.table.horizontalHeaderItem(i).text() for i in range(grid.table.columnCount())]
    assert headers == ["#", "状态标记", "开始时间", "结束时间", "帧区间", "样式", "文本"]
    assert grid.table.columnWidth(0) >= 52
    assert grid.table.columnWidth(1) >= 96
    assert grid.table.columnWidth(2) >= 96
    assert grid.table.columnWidth(3) >= 96
    assert grid.table.columnWidth(4) >= 88
    assert grid.table.columnWidth(5) >= 96
    # Verify actual content width fits with room to spare
    c_fm = grid.table.fontMetrics()
    assert grid.table.columnWidth(0) >= c_fm.horizontalAdvance("1024") + 16
    assert grid.table.columnWidth(5) >= c_fm.horizontalAdvance("屏字 - 竖") + 16
    grid.close()


def test_trailing_blank_placeholder_ignored_even_with_tag_only_text(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Tag-only text like {\\an5} on a blank row stays a placeholder and is excluded from all exports."""
    from ui.subtitle_grid import is_blank_placeholder

    win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg.json")
    win.player_widget.set_roi((0.2, 0.7, 0.3, 0.1), emit=True, as_draw=True)
    win.confirm_current_item()
    blank = win.project.items[-1]
    assert is_blank_placeholder(blank) is True

    # Toggling controlled tag checkboxes while on blank row must NOT inject {\an5}
    win.edit_panel.use_pos_cb.setChecked(False)
    win.edit_panel.use_pos_cb.setChecked(True)
    assert blank.ass_text == ""
    assert is_blank_placeholder(blank) is True

    # Even if a loaded/legacy blank row contains tag-only {\an5}, it is still ignored
    blank.ass_text = r"{\an5}"
    assert is_blank_placeholder(blank) is True
    export_items = win._exportable_items()
    assert [it.id for it in export_items] == ["001"]
    api_items = [it for it in win._exportable_items() if it.roi_norm is not None]
    assert [it.id for it in api_items] == ["001"]
    win.close()


def test_wheel_zone_routing_plain_wheel_vs_global_alt_wheel(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Plain wheel steps ONLY over video area (scrolls grid natively); Alt+wheel steps globally."""
    win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg.json")
    triggered: list[str] = []
    win.input_manager.action_triggered.connect(triggered.append)

    def _wheel(dy: int, mods: Qt.KeyboardModifier) -> QWheelEvent:
        return QWheelEvent(
            QPointF(10, 10),
            QPointF(10, 10),
            QPoint(0, 0),
            QPoint(0, dy),
            Qt.MouseButton.NoButton,
            mods,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )

    # Plain wheel over player canvas -> intercepted as frame_next / frame_prev
    assert win.input_manager.eventFilter(win.player_widget.canvas, _wheel(-120, Qt.KeyboardModifier.NoModifier)) is True
    assert win.input_manager.eventFilter(win.player_widget.canvas, _wheel(120, Qt.KeyboardModifier.NoModifier)) is True

    # Plain wheel over SubtitleGrid viewport -> NOT intercepted (allows normal vertical scrolling)
    assert win.input_manager.eventFilter(win.subtitle_grid.table.viewport(), _wheel(-120, Qt.KeyboardModifier.NoModifier)) is False
    assert win.input_manager.eventFilter(win.subtitle_grid.table.viewport(), _wheel(120, Qt.KeyboardModifier.NoModifier)) is False

    # Alt+Wheel over SubtitleGrid viewport -> intercepted globally as fast_next / fast_prev!
    assert win.input_manager.eventFilter(win.subtitle_grid.table.viewport(), _wheel(-120, Qt.KeyboardModifier.AltModifier)) is True
    assert win.input_manager.eventFilter(win.subtitle_grid.table.viewport(), _wheel(120, Qt.KeyboardModifier.AltModifier)) is True

    assert triggered == ["frame_next", "frame_prev", "fast_next", "fast_prev"]
    win.close()


def test_player_dual_backend_integration_and_settings_persistence(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Dual backend handles paused stepping, switches back to mpv on ASS preview or play resume."""
    import time
    import av
    import numpy as np
    from core.video_io import VideoReader

    vid_path = tmp_path / "dual_demo.mp4"
    c = av.open(str(vid_path), mode="w")
    s = c.add_stream("libx264", rate=24)
    s.codec_context.width = 160
    s.codec_context.height = 90
    s.codec_context.pix_fmt = "yuv420p"
    s.codec_context.options = {"crf": "20", "preset": "ultrafast", "g": "30"}
    for i in range(60):
        arr = np.full((90, 160, 3), 20 + i * 3, dtype=np.uint8)
        for pkt in s.encode(av.VideoFrame.from_ndarray(arr, format="bgr24")):
            c.mux(pkt)
    for pkt in s.encode():
        c.mux(pkt)
    c.close()

    with VideoReader(vid_path) as reader:
        info = reader.get_video_info()

    player = PlayerWidget(enable_mpv=False, dual_backend_preview=True, preview_cache_mb=128)
    player.load_video(vid_path, video_info=info)
    try:
        assert player._preview_backend is not None
        player.step_frames(10)
        deadline = time.monotonic() + 3.0
        while player.canvas.render_mode() != "pyav" and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert player.canvas.render_mode() == "pyav"
        assert player.current_frame() == 10

        # Enabling ASS preview switches back to mpv renderer
        player.set_ass_preview_enabled(True)
        assert player.canvas.render_mode() == "mpv"

        # Disabling ASS preview allows pyav again
        player.set_ass_preview_enabled(False)
        player.step_frames(5)
        deadline = time.monotonic() + 3.0
        while player.canvas.render_mode() != "pyav" and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert player.canvas.render_mode() == "pyav"

        # Resuming playback hands back to mpv
        player.set_paused(False)
        assert player.canvas.render_mode() == "mpv"
    finally:
        player.close()

    # SettingsDialog round-trips dual_backend_preview & preview_cache_mb
    cfg = AppConfig()
    dlg = SettingsDialog(cfg)
    assert dlg.dual_backend_cb.isChecked() is True
    assert dlg.preview_cache_mb_spin.value() == 400
    dlg.dual_backend_cb.setChecked(False)
    assert dlg.preview_cache_mb_spin.isEnabled() is False
    dlg.preview_cache_mb_spin.setValue(512)
    dlg.accept()
    assert cfg.playback.dual_backend_preview is False
    assert cfg.playback.preview_cache_mb == 512


def test_imported_ass_click_seeks_and_roi_fills_in_place(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Clicking an imported ASS row (even already-selected #001) seeks to rough midpoint; drawing ROI fills it."""
    win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg.json")
    info = VideoInfo(
        path="demo.mkv",
        width=1920,
        height=1080,
        fps=24.0,
        frame_count=600,
        duration_ms=25000,
        pts_ms_list=[int(round(i * 1000.0 / 24.0)) for i in range(600)],
    )
    win.project.video_path = "demo.mkv"
    win.video_info = info
    win.player_widget.load_video("demo.mkv", video_info=info)

    # Import ASS line without ROI or alignment: rough interval 10s..14s (midpoint 12s -> frame 288)
    snippet = "Dialogue: 0,0:00:10.00,0:00:14.00,屏字,,0,0,0,,外部导入待框选\n"
    imported = win.import_ass_text(snippet)
    assert len(imported) == 1
    item = imported[0]
    assert item.roi_norm is None
    assert item.anchor_pts_ms == 12000
    assert abs(item.anchor_frame - 288) <= 1

    # Even though #001 is already selected after import, clicking cell (0, 2) triggers seek to ~12s!
    win.player_widget.seek_to_frame(0)
    win.subtitle_grid.table.cellClicked.emit(0, 2)
    assert abs(win.player_widget.current_pts_ms() - 12000) <= 50
    assert abs(win.player_widget.current_frame() - 288) <= 2

    # Drawing ROI fills the selected unboxed ass_import row IN PLACE instead of appending #002
    win.player_widget.set_roi((0.20, 0.72, 0.40, 0.12), emit=True, as_draw=True)
    assert len(win.project.items) == 1
    assert win.project.items[0].id == item.id
    assert win.project.items[0].zh_text == "外部导入待框选"
    assert win.project.items[0].roi_norm == (0.20, 0.72, 0.40, 0.12)
    assert r"\pos(" in win.project.items[0].ass_text
    win.close()


def test_contact_sheet_clipboard_and_custom_prompt_dialog(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Contact sheet supports clipboard image copy + editable Prompt copy & preset save."""
    win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg.json")
    win.load_items(_make_sample_items())

    qimg = win.copy_contact_sheet_to_clipboard(cols=2)
    assert qimg is not None and not qimg.isNull()
    assert qimg.width() > 300 and qimg.height() > 200
    cb_img = QApplication.clipboard().image()
    assert not cb_img.isNull()

    dlg = win.build_contact_sheet_dialog()
    # Edit custom prompt and click copy prompt
    custom_prompt = "请严格按 #001: 中文译文 输出，不要解释。"
    dlg.prompt_edit.setPlainText(custom_prompt)
    dlg.copy_prompt_btn.click()
    assert QApplication.clipboard().text() == custom_prompt
    assert "Prompt" in dlg.status_label.text()

    # Save edited prompt back into active preset
    dlg.save_preset_btn.click()
    active_name = win.config.api.active_prompt_preset
    assert any(
        p.name == active_name and p.prompt == custom_prompt
        for p in win.config.api.prompt_presets
    )

    # Copy sheet button works and keeps dialog usable with prompt guidance
    dlg.copy_sheet_btn.click()
    assert not QApplication.clipboard().image().isNull()
    assert "复制 Prompt" in dlg.status_label.text()
    dlg.close()
    win.close()


def test_project_file_drag_and_drop_on_window_and_grid(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Dragging a .sta.json project file onto MainWindow or SubtitleGrid loads it cleanly."""
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDropEvent

    proj_path = tmp_path / "dropped_project.sta.json"
    src_win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg1.json")
    src_win.load_items(_make_sample_items())
    assert src_win.save_project(save_as=False, path=proj_path) is True
    src_win.close()

    def _make_drop_events(
        target_widget: QWidget, file_path: Path
    ) -> tuple[QMimeData, QDragEnterEvent, QDropEvent]:
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(file_path))])
        enter = QDragEnterEvent(
            QPoint(20, 20),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        drop = QDropEvent(
            QPointF(20, 20),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        return mime, enter, drop

    # 1. Drop onto MainWindow
    win1 = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg2.json")
    _mime1, enter1, drop1 = _make_drop_events(win1, proj_path)
    win1.dragEnterEvent(enter1)
    assert enter1.isAccepted() is True
    win1.dropEvent(drop1)
    assert drop1.isAccepted() is True
    assert len(win1.project.items) == 3
    assert win1.project.items[0].zh_text == "东京都立第一高中"
    assert win1.project_path == proj_path
    win1.close()

    # 2. Drop onto SubtitleGrid table
    win2 = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg3.json")
    _mime2, enter2, drop2 = _make_drop_events(win2.subtitle_grid.table, proj_path)
    win2.subtitle_grid.table.dragEnterEvent(enter2)
    assert enter2.isAccepted() is True
    win2.subtitle_grid.table.dropEvent(drop2)
    assert drop2.isAccepted() is True
    assert len(win2.project.items) == 3
    assert win2.project.items[1].zh_text == "学生会室 · 禁止入内"
    assert win2.project_path == proj_path
    win2.close()
