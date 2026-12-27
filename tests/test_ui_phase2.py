"""Phase 2/3 UI tests: eyedropper 8x loupe, TimelineBar polish, API/Prompt tab, batch translate, and hard samples."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent
from PySide6.QtWidgets import QApplication

from core.config import AppConfig
from core.models import AlignResult, AnchorItem, AssMeta, StyleSpec, VideoInfo
from ui.main_window import MainWindow
from ui.player_widget import PlayerWidget
from ui.settings_dialog import SettingsDialog
from ui.timeline_bar import TimelineBar


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def _make_sample_items() -> list[AnchorItem]:
    curve = [0.0, 0.2, 0.6, 1.0, 1.0, 1.0, 0.7, 0.25, 0.0]
    return [
        AnchorItem(
            id="001",
            source="manual",
            anchor_pts_ms=12800,
            anchor_frame=307,
            roi_norm=(0.14, 0.72, 0.42, 0.11),
            raw_text="東京都立第一高等学校",
            zh_text="东京都立第一高中",
            ass_text=r"{\an5\pos(672,837)\fad(250,167)\bord3\shad1}东京都立第一高中",
            status="ALIGNED",
            ass_meta=AssMeta(style="Screen", layer=1),
            style=StyleSpec(fill_bgr="&HFFFFFF&", border_bgr="&H08080B&"),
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
                alpha_curve=curve,
                curve_start_frame=280,
                engine_used="cv",
            ),
        ),
        AnchorItem(
            id="002",
            source="manual",
            anchor_pts_ms=26200,
            anchor_frame=628,
            roi_norm=(0.82, 0.22, 0.06, 0.44),
            raw_text="生徒会室",
            zh_text="学生会室",
            ass_text=r"{\an5\pos(1632,475)}学生会室",
            status="ALIGNED",
            ass_meta=AssMeta(style="屏字 - 竖", layer=0),
            style=StyleSpec(fill_bgr="&H24D3FB&", border_bgr="&H000000&", is_vertical=True),
            align_result=AlignResult(
                start_frame=602,
                end_frame=672,
                start_ms=25108,
                hold_start_ms=25108,
                hold_end_ms=28028,
                end_ms=28028,
                flags=[],
                alpha_curve=[0.0, 1.0, 1.0, 0.0],
                curve_start_frame=600,
                engine_used="cv",
            ),
        ),
    ]


def test_player_eyedropper_loupe_paint_and_dual_pick(qapp: QApplication) -> None:
    player = PlayerWidget(enable_mpv=False)
    player.resize(640, 380)
    player.show()

    # Build a crisp image with a white center pixel and black outline around it
    img = QImage(160, 90, QImage.Format.Format_RGB32)
    img.fill(QColor(220, 40, 40))  # red banner plate
    for y in range(38, 53):
        for x in range(72, 89):
            img.setPixelColor(x, y, QColor(10, 12, 14))  # black outline
    for y in range(42, 49):
        for x in range(76, 85):
            img.setPixelColor(x, y, QColor(250, 250, 250))  # white text fill

    player.set_preview_image(img)
    player.set_eyedropper_mode(True)

    vr = player.canvas.video_rect()
    center = vr.center()
    near_edge = QPointF(vr.right() - 4.0, vr.bottom() - 4.0)

    picked: list[tuple[str, str]] = []
    player.color_picked.connect(lambda r, c: picked.append((r, c)))

    # Hover center -> loupe paints cleanly
    player.canvas.mouseMoveEvent(
        QMouseEvent(
            QEvent.Type.MouseMove, center, center,
            Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    pix_center = player.grab()
    assert not pix_center.isNull()

    # Hover near bottom-right corner -> loupe auto-flips inside bounds without crashing
    player.canvas.mouseMoveEvent(
        QMouseEvent(
            QEvent.Type.MouseMove, near_edge, near_edge,
            Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    pix_edge = player.grab()
    assert not pix_edge.isNull()

    # Left click picks white fill, right click picks black border
    outline_pt = QPointF(vr.left() + vr.width() * (74 / 160.0), vr.top() + vr.height() * (45 / 90.0))
    player.canvas.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress, center, center,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    player.canvas.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress, outline_pt, outline_pt,
            Qt.MouseButton.RightButton, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    assert picked == [("fill", "&HFAFAFA&"), ("border", "&H0E0C0A&")]
    player.close()


def test_timeline_bar_thumbnail_click_seek_and_drag_pill(qapp: QApplication) -> None:
    bar = TimelineBar()
    bar.resize(540, 210)
    bar.show()

    item = _make_sample_items()[0]
    bar.set_item(item, fps=24.0)

    thumbs = []
    for fnum in (280, 286, 294, 305, 318, 330, 342, 350):
        img = QImage(80, 45, QImage.Format.Format_RGB32)
        img.fill(QColor(30, 40, 60))
        thumbs.append((fnum, img))
    bar.set_thumbnails(thumbs)

    seeks: list[int] = []
    bar.seek_requested.connect(seeks.append)

    # Click thumbnail slot #2 (frame 294 -> ~12250ms)
    tr = bar.canvas._thumb_rect()
    slot_w = tr.width() / 8.0
    click_pt = QPointF(tr.left() + slot_w * 2.5, tr.center().y())
    bar.canvas.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress, click_pt, click_pt,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    assert len(seeks) == 1
    assert abs(seeks[0] - round(294 * 1000.0 / 24.0)) <= 5

    # Drag start marker slightly right -> floating live readout pill renders cleanly
    mx = bar.canvas._ms_to_x(11929)
    pr = bar.canvas._plot_rect()
    start_pt = QPointF(mx, pr.center().y())
    move_pt = QPointF(mx + 22.0, pr.center().y())
    bar.canvas.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress, start_pt, start_pt,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    bar.canvas.mouseMoveEvent(
        QMouseEvent(
            QEvent.Type.MouseMove, move_pt, move_pt,
            Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    assert bar.canvas._dragging_marker == "start"
    pix_drag = bar.grab()
    assert not pix_drag.isNull()
    bar.canvas.mouseReleaseEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonRelease, move_pt, move_pt,
            Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    assert bar.canvas._dragging_marker is None
    bar.close()


def test_settings_dialog_api_tab_and_prompt_presets_crud(qapp: QApplication) -> None:
    cfg = AppConfig()
    dlg = SettingsDialog(cfg)

    # API tab exists and exposes recommended models
    tab_titles = [dlg.tabs.tabText(i) for i in range(dlg.tabs.count())]
    assert "API 翻译与 Prompt" in tab_titles
    assert "对帧与自动保存" in tab_titles

    dlg.api_base_url_edit.setText("https://api.example.invalid/v1")
    dlg.api_key_edit.setText("sk-phase2-secret")
    dlg.api_key_toggle_btn.setChecked(True)
    assert dlg.api_key_edit.echoMode() == dlg.api_key_edit.EchoMode.Normal
    dlg.api_model_combo.setCurrentText("gemini-2.5-flash-lite")

    # Add -> Edit -> Rename -> Delete fixed Prompt preset
    assert dlg.add_prompt_preset("测试预设", "原始 Prompt 内容") is True
    assert dlg.prompt_preset_combo.currentText() == "测试预设"
    dlg.prompt_text_edit.setPlainText("修改后的固定 Prompt")
    assert dlg.rename_current_prompt_preset("综艺精选预设") is True
    assert dlg.prompt_preset_combo.currentText() == "综艺精选预设"

    # Autosave settings persist cleanly
    dlg.autosave_interval_spin.setValue(90)
    dlg.autosave_max_backups_spin.setValue(12)
    dlg.autosave_dir_edit.setText("backups_dir")

    dlg.accept()
    assert cfg.api.base_url == "https://api.example.invalid/v1"
    assert cfg.api.api_key == "sk-phase2-secret"
    assert cfg.api.model == "gemini-2.5-flash-lite"
    assert cfg.api.active_prompt_preset == "综艺精选预设"
    assert any(
        p.name == "综艺精选预设" and p.prompt == "修改后的固定 Prompt"
        for p in cfg.api.prompt_presets
    )
    assert cfg.autosave.interval_sec == 90
    assert cfg.autosave.max_backups == 12
    assert cfg.autosave.autosave_dir == "backups_dir"

    # Deleting a preset works while always keeping >= 1
    dlg2 = SettingsDialog(cfg)
    assert dlg2.prompt_preset_combo.currentText() == "综艺精选预设"
    assert dlg2.delete_current_prompt_preset() is True
    dlg2.accept()
    assert all(p.name != "综艺精选预设" for p in cfg.api.prompt_presets)


def test_main_window_apply_translations_preserves_tags_and_saves_hard_sample(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = MainWindow(config=AppConfig(), config_path=tmp_path / "cfg.json")
    win.load_items(_make_sample_items())

    # Applying translations keeps leading {...} ASS tags (\bord, \shad, \pos, \fad) verbatim
    updated = win.apply_translations_map({"001": "新译文标题", "002": "学生会"})
    assert updated == 2
    assert win.project.items[0].zh_text == "新译文标题"
    assert win.project.items[0].ass_text == r"{\an5\pos(672,837)\fad(250,167)\bord3\shad1}新译文标题"
    assert win.project.items[1].ass_text == r"{\an5\pos(1632,475)}学生会"

    # Hard sample integration calls save_hard_sample with decoded ROI frames
    recorded_calls: list[dict[str, object]] = []

    def _fake_save(out_dir, item, roi_frames, pts_ms_list, global_start_frame, cv_prediction=None, video_name=""):
        target = Path(out_dir) / f"sample_{item.id}"
        target.mkdir(parents=True, exist_ok=True)
        recorded_calls.append(
            {
                "item_id": item.id,
                "num_frames": len(roi_frames),
                "global_start": global_start_frame,
                "video_name": video_name,
            }
        )
        return target

    class _FakeReader:
        def decode_window(self, start_ms, end_ms, roi_norm=None):
            frames = [np.zeros((24, 64, 3), dtype=np.uint8) for _ in range(10)]
            pts = [start_ms + i * 42 for i in range(10)]
            return frames, pts, 280

        def close(self):
            pass

    monkeypatch.setattr("ui.main_window._core_save_hard_sample", _fake_save)
    win.video_reader = _FakeReader()  # type: ignore[assignment]
    win.project.video_path = "episode01.mkv"

    saved_path = win.save_selected_hard_sample(output_dir=tmp_path / "hard_samples")
    assert saved_path is not None and saved_path.is_dir()
    assert recorded_calls == [
        {"item_id": "001", "num_frames": 10, "global_start": 280, "video_name": "episode01.mkv"}
    ]
    win.close()
