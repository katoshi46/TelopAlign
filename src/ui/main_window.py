"""Aegisub-style 3-pane main window wiring player, timeline, editor, grid, hotkeys, and async workers."""

from __future__ import annotations

import re
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QDragEnterEvent, QDropEvent, QIcon, QImage
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QSplitter,
    QToolBar,
    QVBoxLayout,
)

from core.aligner import CVAligner, align_with_auto_expand, auto_locate_roi
from core.config import AppConfig, PromptPreset, load_config, save_config
from core.exporter import (
    DEFAULT_PROMPT_TEMPLATE,
    build_contact_sheet_image,
    export_contact_sheet,
    export_zip_bundle,
    parse_translation_reply,
)
from core.models import (
    AlignResult,
    AnchorItem,
    AssMeta,
    ProjectState,
    RoiNorm,
    VideoInfo,
    quantize_fade_ms,
)
from core.style_ass import (
    DEFAULT_HORIZONTAL_STYLE_LINE,
    DEFAULT_VERTICAL_STYLE_LINE,
    _compute_item_pos_xy,
    export_ass,
    extract_kmeans_colors,
    format_dialogue_line,
    merge_controlled_ass_tags,
    parse_ass_input,
)
from core.mpv_loader import get_app_dir, get_app_name, get_resource_path
from core.video_io import VideoReader

from .edit_panel import EditPanel
from .input_manager import InputManager
from .player_widget import PlayerWidget, _is_offscreen_platform
from .settings_dialog import SettingsDialog
from .subtitle_grid import SubtitleGrid, is_blank_placeholder
from .timeline_bar import TimelineBar

try:
    from core.style_ass import (
        apply_vertical_style_name as _core_apply_vertical_style_name,
        detect_vertical_orientation as _core_detect_vertical_orientation,
    )
except ImportError:
    _core_apply_vertical_style_name = None  # type: ignore[assignment]
    _core_detect_vertical_orientation = None  # type: ignore[assignment]


try:
    from core.aligner import create_aligner as _core_create_aligner
except ImportError:
    _core_create_aligner = None  # type: ignore[assignment]

try:
    from core.hard_samples import save_hard_sample as _core_save_hard_sample
except ImportError:
    _core_save_hard_sample = None  # type: ignore[assignment]

try:
    from core.api_worker import ApiTranslationWorker as _CoreApiTranslationWorker
except ImportError:
    _CoreApiTranslationWorker = None  # type: ignore[assignment]


def _make_aligner(engine: str):
    if _core_create_aligner is not None:
        return _core_create_aligner(engine)  # type: ignore[arg-type]
    return CVAligner()


def _detect_vertical(
    roi_norm: RoiNorm | None = None,
    roi_image: Any = None,
    video_width: int = 1920,
    video_height: int = 1080,
) -> bool:
    if _core_detect_vertical_orientation is not None:
        return _core_detect_vertical_orientation(
            roi_norm=roi_norm,
            roi_image=roi_image,
            video_width=video_width,
            video_height=video_height,
        )
    if roi_norm is not None:
        px_w = float(roi_norm[2]) * max(1, int(video_width))
        px_h = float(roi_norm[3]) * max(1, int(video_height))
    elif roi_image is not None:
        arr = np.asarray(roi_image)
        if arr.ndim < 2:
            return False
        px_h, px_w = float(arr.shape[0]), float(arr.shape[1])
    else:
        return False
    if px_w <= 0 or px_h <= 0:
        return False
    return px_h >= 1.35 * px_w


def _apply_vertical_style(style_name: str, is_vertical: bool) -> str:
    if _core_apply_vertical_style_name is not None:
        return _core_apply_vertical_style_name(style_name, is_vertical)
    base = (style_name or "").strip()
    if is_vertical:
        if not base or base.lower() in ("screen", "default", "screen-v") or base in ("屏字", "屏字 - 竖"):
            return "屏字 - 竖"
        if base.endswith(" - 竖"):
            return base
        if base.endswith("-V") and len(base) > 2:
            return f"{base[:-2]} - 竖"
        return f"{base} - 竖"
    if base == "屏字 - 竖":
        return "屏字"
    if base.lower() == "screen-v":
        return "Screen"
    if base.endswith(" - 竖") and len(base) > 4:
        return base[:-4]
    if base.endswith("-V") and len(base) > 2:
        return base[:-2]
    return base or "屏字"

_VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".mov", ".avi", ".webm", ".ts", ".m4v", ".flv"})


def _is_project_file(path: str) -> bool:
    low = (path or "").lower()
    return low.endswith(".sta.json") or low.endswith(".json")

_DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #0B1120;
    color: #E2E8F0;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 12px;
}
QLabel {
    color: #CBD5E1;
}
QMenuBar {
    background-color: #0F172A;
    color: #CBD5E1;
    border-bottom: 1px solid #1E293B;
}
QMenuBar::item:selected, QMenu::item:selected {
    background-color: #1D4ED8;
    color: #FFFFFF;
}
QMenu {
    background-color: #0F172A;
    color: #E2E8F0;
    border: 1px solid #334155;
}
QToolBar {
    background-color: #0F172A;
    border-bottom: 1px solid #1E293B;
    spacing: 4px;
    padding: 3px 6px;
}
QToolButton {
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 4px 9px;
}
QToolButton:hover {
    background-color: #334155;
    border-color: #38BDF8;
}
QToolButton:pressed {
    background-color: #0284C7;
}
QSplitter::handle {
    background-color: #1E293B;
}
QSplitter::handle:hover {
    background-color: #38BDF8;
}
QPushButton {
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 4px 10px;
}
QPushButton:hover {
    background-color: #293548;
    border-color: #38BDF8;
}
QPushButton:checked {
    background-color: #0369A1;
    border-color: #38BDF8;
    color: #FFFFFF;
}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit {
    background-color: #0F172A;
    color: #F1F5F9;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 3px 6px;
}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus, QPlainTextEdit:focus {
    border-color: #38BDF8;
}
QTableWidget {
    background-color: #0F172A;
    alternate-background-color: #131C31;
    color: #E2E8F0;
    gridline-color: #1E293B;
    border: 1px solid #1E293B;
    selection-background-color: #1E3A5F;
    selection-color: #F8FAFC;
}
QHeaderView::section {
    background-color: #1E293B;
    color: #CBD5E1;
    border: 0px;
    border-right: 1px solid #334155;
    border-bottom: 1px solid #334155;
    padding: 4px 6px;
    font-weight: 600;
}
QStatusBar {
    background-color: #0F172A;
    color: #94A3B8;
    border-top: 1px solid #1E293B;
}
QCheckBox {
    color: #CBD5E1;
    spacing: 5px;
}
QGroupBox {
    border: 1px solid #334155;
    border-radius: 5px;
    margin-top: 10px;
    padding-top: 8px;
    font-weight: 600;
    color: #E2E8F0;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QTabWidget::pane {
    border: 1px solid #334155;
    background-color: #0B1120;
}
QTabBar::tab {
    background-color: #1E293B;
    color: #94A3B8;
    padding: 6px 14px;
    border: 1px solid #334155;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}
QTabBar::tab:selected {
    background-color: #0F172A;
    color: #38BDF8;
    font-weight: 600;
}
"""


def _parse_ass_time_to_ms(raw: str) -> int:
    m = re.match(r"^\s*(\d+):(\d{2}):(\d{2})[.:](\d{2,3})\s*$", raw)
    if not m:
        return 0
    h, mn, s, frac = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
    ms = int(frac) * 10 if len(frac) == 2 else int(frac)
    return ((h * 3600 + mn * 60 + s) * 1000) + ms


def _fallback_parse_ass_input(
    text: str,
    video_width: int = 1920,
    video_height: int = 1080,
) -> list[AnchorItem]:
    """Minimal ASS / Dialogue parser fallback if ``core.style_ass.parse_ass_input`` is stubbed."""
    play_res_x, play_res_y = video_width, video_height
    for line in text.splitlines():
        s = line.strip()
        if s.lower().startswith("playresx:"):
            try:
                play_res_x = max(1, int(s.split(":", 1)[1].strip()))
            except ValueError:
                pass
        elif s.lower().startswith("playresy:"):
            try:
                play_res_y = max(1, int(s.split(":", 1)[1].strip()))
            except ValueError:
                pass

    items: list[AnchorItem] = []
    idx = 0
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("Dialogue:"):
            continue
        payload = s[len("Dialogue:") :].strip()
        parts = payload.split(",", 9)
        if len(parts) < 10:
            continue
        idx += 1
        layer = int(parts[0].strip() or 0) if parts[0].strip().lstrip("-").isdigit() else 0
        start_ms = _parse_ass_time_to_ms(parts[1])
        end_ms = _parse_ass_time_to_ms(parts[2])
        style_name = parts[3].strip() or "屏字"
        name = parts[4].strip()
        ml = int(parts[5].strip() or 0) if parts[5].strip().isdigit() else 0
        mr = int(parts[6].strip() or 0) if parts[6].strip().isdigit() else 0
        mv = int(parts[7].strip() or 0) if parts[7].strip().isdigit() else 0
        effect = parts[8].strip()
        ass_text = parts[9]
        plain = re.sub(r"\{[^}]*\}", "", ass_text).strip()

        pos_hint = None
        pm = re.search(r"\\pos\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)", ass_text)
        if pm:
            px, py = float(pm.group(1)), float(pm.group(2))
            pos_hint = (
                max(0.0, min(1.0, px / max(1, play_res_x))),
                max(0.0, min(1.0, py / max(1, play_res_y))),
            )

        items.append(
            AnchorItem(
                id=f"{idx:03d}",
                source="ass_import",
                anchor_pts_ms=(start_ms + end_ms) // 2,
                rough_start_ms=start_ms,
                rough_end_ms=end_ms,
                pos_hint_norm=pos_hint,
                zh_text=plain,
                ass_text=ass_text,
                status="PENDING",
                ass_meta=AssMeta(
                    layer=layer,
                    style=style_name,
                    name=name,
                    margin_l=ml,
                    margin_r=mr,
                    margin_v=mv,
                    effect=effect,
                ),
            )
        )
    return items


def _extract_boundary_thumbnails(
    frames: list[Any],
    global_start: int,
    start_frame: int,
    end_frame: int,
    count: int = 8,
) -> list[tuple[int, QImage]]:
    """Sample up to ``count`` boundary QImage thumbnails from BGR or 2D grayscale frames."""
    if not frames:
        return []
    n = len(frames)
    lo = max(0, min(n - 1, (int(start_frame) - int(global_start)) - 4))
    hi = max(lo, min(n - 1, (int(end_frame) - int(global_start)) + 4))
    sample_count = min(max(1, count), hi - lo + 1)
    indices = sorted({int(round(v)) for v in np.linspace(lo, hi, sample_count)})

    thumbs: list[tuple[int, QImage]] = []
    for idx in indices:
        frame = frames[idx]
        if frame is None:
            continue
        arr = np.asarray(frame)
        if arr.size == 0:
            continue
        if arr.ndim == 2:
            gray = np.ascontiguousarray(arr, dtype=np.uint8)
            h, w = gray.shape
            qimg = QImage(gray.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            rgb = np.ascontiguousarray(arr[:, :, 2::-1], dtype=np.uint8)
            h, w, _ = rgb.shape
            qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        else:
            continue
        if not qimg.isNull():
            thumbs.append((int(global_start) + idx, qimg))
    return thumbs


class _WorkerSignals(QObject):
    align_finished = Signal(str, object, object, object)  # (item_id, AlignResult|None, StyleSpec|None, thumbs)
    locate_finished = Signal(str, object, int, float, object, object)  # (id, roi, anchor_frame, conf, AlignResult|None, thumbs)
    video_indexed = Signal(object)  # VideoInfo
    worker_error = Signal(str, str)  # (item_id, message)


class _VideoIndexWorker(QRunnable):
    def __init__(self, reader: VideoReader, path: str, signals: _WorkerSignals) -> None:
        super().__init__()
        self._reader = reader
        self._path = path
        self._signals = signals

    def run(self) -> None:
        try:
            info = self._reader.open(self._path)
            self._signals.video_indexed.emit(info)
        except NotImplementedError:
            self._signals.worker_error.emit("", "视频索引模块尚未就绪（video_io 占位中）")
        except Exception as exc:
            self._signals.worker_error.emit("", f"视频预索引失败: {exc}")


class _AlignWorker(QRunnable):
    def __init__(
        self,
        reader: VideoReader,
        item: AnchorItem,
        window_sec: float,
        signals: _WorkerSignals,
        engine: str = "cv",
    ) -> None:
        super().__init__()
        self._reader = reader
        self._item = item
        self._window_sec = max(1.0, float(window_sec))
        self._signals = signals
        self._engine = engine

    def run(self) -> None:
        if self._item.roi_norm is None:
            return
        try:
            aligner = _make_aligner(self._engine)
            result, frames, pts_list, global_start = align_with_auto_expand(
                self._reader,
                self._item.roi_norm,
                int(self._item.anchor_pts_ms),
                aligner,
                window_sec=self._window_sec,
            )
            if result is None or not frames or not pts_list:
                self._signals.worker_error.emit(self._item.id, "窗口解码无有效帧")
                return
            anchor_idx = min(
                range(len(pts_list)),
                key=lambda i: abs(pts_list[i] - self._item.anchor_pts_ms),
            )
            extracted_style = None
            try:
                anchor_bgr = None
                anchor_global_frame = global_start + anchor_idx
                if callable(getattr(self._reader, "crop_roi", None)):
                    try:
                        anchor_bgr = self._reader.crop_roi(
                            anchor_global_frame, self._item.roi_norm
                        )
                    except Exception:
                        anchor_bgr = None
                if anchor_bgr is None:
                    cand = frames[anchor_idx]
                    cand_arr = np.asarray(cand)
                    if cand_arr.ndim == 3 and cand_arr.shape[2] >= 3:
                        anchor_bgr = cand
                if anchor_bgr is not None:
                    extracted_style = extract_kmeans_colors(anchor_bgr)
            except (NotImplementedError, Exception):
                extracted_style = None
            thumbs = _extract_boundary_thumbnails(
                frames,
                global_start,
                result.start_frame,
                result.end_frame,
                count=8,
            )
            self._signals.align_finished.emit(self._item.id, result, extracted_style, thumbs)
        except NotImplementedError:
            self._signals.worker_error.emit(
                self._item.id, "对帧算法模块尚未就绪（aligner/video_io 占位中）"
            )
        except Exception as exc:
            self._signals.worker_error.emit(self._item.id, f"对帧失败: {exc}")


class _AutoLocateWorker(QRunnable):
    def __init__(
        self,
        reader: VideoReader,
        item: AnchorItem,
        margin_sec: float,
        signals: _WorkerSignals,
        engine: str = "cv",
    ) -> None:
        super().__init__()
        self._reader = reader
        self._item = item
        self._margin_sec = max(0.5, float(margin_sec))
        self._signals = signals
        self._engine = engine

    def run(self) -> None:
        try:
            margin_ms = int(self._margin_sec * 1000.0)
            rough_start = (
                self._item.rough_start_ms
                if self._item.rough_start_ms is not None
                else self._item.anchor_pts_ms
            )
            rough_end = (
                self._item.rough_end_ms
                if self._item.rough_end_ms is not None
                else rough_start + 2000
            )
            win_start = max(0, rough_start - margin_ms)
            win_end = rough_end + margin_ms
            frames, pts_list, global_start = self._reader.decode_window(win_start, win_end)
            if not frames or not pts_list:
                self._signals.worker_error.emit(self._item.id, "粗轴窗口解码失败")
                return
            roi_norm, anchor_idx, confidence = auto_locate_roi(
                frames,
                pts_list,
                rough_start,
                rough_end,
                pos_hint_norm=self._item.pos_hint_norm,
            )
            align_res = None
            thumbs: list[tuple[int, QImage]] = []
            if roi_norm is not None:
                roi_frames, roi_pts, roi_global = self._reader.decode_window(
                    win_start, win_end, roi_norm=roi_norm
                )
                if roi_frames and roi_pts:
                    safe_idx = max(0, min(anchor_idx, len(roi_frames) - 1))
                    align_res = _make_aligner(self._engine).align(
                        roi_frames,
                        safe_idx,
                        roi_pts,
                        global_start_frame=roi_global,
                    )
                    if confidence < 0.6 and "ROI_CHECK" not in align_res.flags:
                        align_res.flags.append("ROI_CHECK")
                    thumbs = _extract_boundary_thumbnails(
                        roi_frames,
                        roi_global,
                        align_res.start_frame,
                        align_res.end_frame,
                        count=8,
                    )
            self._signals.locate_finished.emit(
                self._item.id,
                roi_norm,
                global_start + max(0, anchor_idx),
                float(confidence),
                align_res,
                thumbs,
            )
        except NotImplementedError:
            self._signals.worker_error.emit(
                self._item.id, "自动框定位模块尚未就绪（aligner/video_io 占位中）"
            )
        except Exception as exc:
            self._signals.worker_error.emit(self._item.id, f"自动定位失败: {exc}")


class MainWindow(QMainWindow):
    """Three-pane Aegisub-style layout: video (top-left), align/edit (top-right), grid (bottom)."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        config_path: str | Path = "config.json",
    ) -> None:
        super().__init__()
        self.config = config if config is not None else load_config(config_path)
        self.config_path = Path(config_path)
        self.project = ProjectState()
        self.video_reader = VideoReader()
        self.video_info = VideoInfo()
        self.thread_pool = QThreadPool.globalInstance()
        self._worker_signals = _WorkerSignals(self)
        self._selected_item_id: str | None = None
        self._selected_item_ids: list[str] = []
        self._canvas_locked_item_id: str | None = None
        self._dispatched_align_ids: set[str] = set()
        self._manually_adjusted_ids: set[str] = set()
        self._cv_predictions: dict[str, AlignResult] = {}
        self._item_thumbnails: dict[str, list[tuple[int, QImage]]] = {}
        self._undo_stack: list[dict[str, Any]] = []
        self._redo_stack: list[dict[str, Any]] = []
        self._max_undo_depth: int = 50
        self._last_edit_undo_key: tuple[str, float] = ("", 0.0)
        self._pre_hold_speed: float = self.config.playback.default_speed
        self._pre_hold_was_playing: bool = False
        self._temp_ass_path: Path | None = None
        self.project_path: Path | None = None
        self._is_dirty: bool = False

        self.input_manager = InputManager(self.config, parent=self, scope_widget=self)

        self.setWindowTitle(get_app_name())
        for rel in ("assets/app_icon.png", "assets/app_icon.ico"):
            icon_path = get_resource_path(rel)
            if icon_path.is_file():
                icon = QIcon(str(icon_path))
                if not icon.isNull():
                    self.setWindowIcon(icon)
                    break
        self.resize(1280, 760)
        self.setAcceptDrops(True)
        self.setStyleSheet(_DARK_STYLESHEET)

        # Core 3-pane widgets
        self.player_widget = PlayerWidget(
            self,
            speed_presets=self.config.playback.speed_presets,
            dual_backend_preview=self.config.playback.dual_backend_preview,
            preview_cache_mb=self.config.playback.preview_cache_mb,
        )
        self.player_widget.set_speed(self.config.playback.default_speed)
        self.input_manager.set_wheel_zone_widget(self.player_widget)
        self.timeline_bar = TimelineBar(self)
        self.edit_panel = EditPanel(self)
        self.subtitle_grid = SubtitleGrid(self)

        self.right_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.right_splitter.addWidget(self.timeline_bar)
        self.right_splitter.addWidget(self.edit_panel)
        self.right_splitter.setStretchFactor(0, 1)
        self.right_splitter.setStretchFactor(1, 1)
        self.right_splitter.setSizes([210, 260])

        self.top_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.top_splitter.addWidget(self.player_widget)
        self.top_splitter.addWidget(self.right_splitter)
        self.top_splitter.setStretchFactor(0, 3)
        self.top_splitter.setStretchFactor(1, 2)
        self.top_splitter.setSizes([760, 500])

        self.main_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.main_splitter.addWidget(self.top_splitter)
        self.main_splitter.addWidget(self.subtitle_grid)
        self.main_splitter.setStretchFactor(0, 3)
        self.main_splitter.setStretchFactor(1, 2)
        self.main_splitter.setSizes([485, 225])

        self.setCentralWidget(self.main_splitter)

        self._build_menus_and_toolbar()
        self._build_status_bar()
        self._connect_signals()

        self._autosave_timer = QTimer(self)
        self._autosave_timer.timeout.connect(lambda: self.run_autosave(force=False))
        self._configure_autosave_timer()
        self._update_window_title()

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self.input_manager)

    def _build_menus_and_toolbar(self) -> None:
        self.act_open_video = QAction("打开视频", self)
        self.act_open_video.triggered.connect(self._on_open_video_dialog)

        self.act_open_project = QAction("打开工程", self)
        self.act_open_project.triggered.connect(self._on_open_project_dialog)

        self.act_save_project = QAction("保存 (Ctrl+S)", self)
        self.act_save_project.triggered.connect(lambda: self.save_project(save_as=False))

        self.act_save_project_as = QAction("另存为 (Ctrl+Shift+S)", self)
        self.act_save_project_as.triggered.connect(lambda: self.save_project(save_as=True))

        self.act_restore_autosave = QAction("从最近自动保存恢复", self)
        self.act_restore_autosave.triggered.connect(self.restore_latest_autosave)

        self.act_open_autosave_dir = QAction("打开自动保存目录", self)
        self.act_open_autosave_dir.triggered.connect(self._on_open_autosave_dir)

        self.act_import_ass = QAction("导入 ASS", self)
        self.act_import_ass.triggered.connect(self._on_import_ass_dialog)

        self.act_paste_ass = QAction("粘贴 ASS", self)
        self.act_paste_ass.triggered.connect(self.subtitle_grid.paste_clipboard_ass)

        self.act_enqueue = QAction("完成本条 (G/Enter)", self)
        self.act_enqueue.triggered.connect(self.confirm_current_item)

        self.act_export_contact = QAction("导出拼图", self)
        self.act_export_contact.triggered.connect(self._on_export_contact_sheet)

        self.act_export_zip = QAction("导出 ZIP", self)
        self.act_export_zip.triggered.connect(self._on_export_zip)

        self.act_import_trans = QAction("导入译文", self)
        self.act_import_trans.triggered.connect(self._on_import_translations_dialog)

        self.act_api_translate = QAction("API 批量翻译", self)
        self.act_api_translate.triggered.connect(self._on_api_translate_dialog)

        self.act_save_hard_sample = QAction("保存为难例样本", self)
        self.act_save_hard_sample.triggered.connect(lambda: self.save_selected_hard_sample())

        self.act_export_ass = QAction("导出 ASS", self)
        self.act_export_ass.triggered.connect(self._on_export_ass)

        self.act_settings = QAction("设置", self)
        self.act_settings.triggered.connect(self.open_settings_dialog)

        self.act_undo = QAction("撤销 (Ctrl+Z)", self)
        self.act_undo.setEnabled(False)
        self.act_undo.triggered.connect(self.undo)

        self.act_redo = QAction("重做 (Ctrl+Y)", self)
        self.act_redo.setEnabled(False)
        self.act_redo.triggered.connect(self.redo)

        # Menus
        file_menu = self.menuBar().addMenu("文件")
        file_menu.addAction(self.act_open_video)
        file_menu.addAction(self.act_open_project)
        file_menu.addAction(self.act_save_project)
        file_menu.addAction(self.act_save_project_as)
        file_menu.addSeparator()
        file_menu.addAction(self.act_restore_autosave)
        file_menu.addAction(self.act_open_autosave_dir)
        file_menu.addSeparator()
        file_menu.addAction(self.act_import_ass)
        file_menu.addAction(self.act_paste_ass)
        file_menu.addSeparator()
        file_menu.addAction(self.act_export_ass)

        edit_menu = self.menuBar().addMenu("编辑")
        edit_menu.addAction(self.act_undo)
        edit_menu.addAction(self.act_redo)
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_save_hard_sample)

        trans_menu = self.menuBar().addMenu("翻译与导出")
        trans_menu.addAction(self.act_enqueue)
        trans_menu.addSeparator()
        trans_menu.addAction(self.act_api_translate)
        trans_menu.addAction(self.act_export_contact)
        trans_menu.addAction(self.act_export_zip)
        trans_menu.addAction(self.act_import_trans)

        settings_menu = self.menuBar().addMenu("设置")
        settings_menu.addAction(self.act_settings)

        # Toolbar
        tb = QToolBar("主工具栏", self)
        tb.setMovable(False)
        for act in (
            self.act_open_video,
            self.act_save_project,
            self.act_import_ass,
            self.act_paste_ass,
            self.act_enqueue,
        ):
            tb.addAction(act)
        tb.addSeparator()
        for act in (
            self.act_api_translate,
            self.act_export_contact,
            self.act_export_zip,
            self.act_import_trans,
            self.act_export_ass,
        ):
            tb.addAction(act)
        tb.addSeparator()
        tb.addAction(self.act_settings)
        self.addToolBar(tb)

    def _build_status_bar(self) -> None:
        self.status_preset_label = QLabel(self)
        self.status_speed_label = QLabel(self)
        self.statusBar().addPermanentWidget(self.status_preset_label)
        self.statusBar().addPermanentWidget(self.status_speed_label)
        self._refresh_status_badges()
        self.statusBar().showMessage(
            "流程：拖框即建条并后台对帧 → 微调或按 G / Enter 完成清框 → 继续快进框下一条（点字幕行可回看复核）"
        )

    def _refresh_status_badges(self, hold_active: bool = False) -> None:
        self.status_preset_label.setText(f"键位预设: {self.config.keymap.active_preset}  |")
        speed = self.player_widget.get_speed()
        if hold_active:
            self.status_speed_label.setText(f"⚡ 临时倍速 {speed:g}x")
            self.status_speed_label.setStyleSheet("color: #38BDF8; font-weight: 700; padding: 0 6px;")
        else:
            self.status_speed_label.setText(f"倍速 {speed:g}x")
            self.status_speed_label.setStyleSheet("color: #94A3B8; padding: 0 6px;")

    def _connect_signals(self) -> None:
        # InputManager
        self.input_manager.action_triggered.connect(self._handle_action)
        self.input_manager.hold_speed_started.connect(self._on_hold_speed_started)
        self.input_manager.hold_speed_ended.connect(self._on_hold_speed_ended)

        # PlayerWidget
        self.player_widget.open_video_requested.connect(self._on_open_video_dialog)
        self.player_widget.roi_drawn.connect(self._on_player_roi_drawn)
        self.player_widget.roi_adjusted.connect(self._on_player_roi_adjusted)
        self.player_widget.color_picked.connect(self._on_player_color_picked)
        self.player_widget.ass_preview_toggled.connect(self._on_ass_preview_toggled)
        self.player_widget.fast_step_requested.connect(self._on_fast_step_direction)

        # SubtitleGrid
        self.subtitle_grid.item_selected.connect(
            lambda item_id: self.select_item(item_id, seek_video=True)
        )
        self.subtitle_grid.selection_changed.connect(self._on_grid_selection_changed)
        self.subtitle_grid.batch_tag_toggle_requested.connect(self.batch_set_controlled_tag)
        self.subtitle_grid.ass_text_imported.connect(self.import_ass_text)
        self.subtitle_grid.project_file_dropped.connect(self.open_project)
        self.subtitle_grid.video_file_dropped.connect(self.open_video)
        self.subtitle_grid.delete_requested.connect(self.delete_items)
        self.subtitle_grid.locate_requested.connect(
            lambda item_id: self.select_item(item_id, seek_video=True)
        )
        self.subtitle_grid.realign_requested.connect(self._on_realign_requested)
        self.subtitle_grid.clear_all_requested.connect(self._on_clear_all_requested)

        # EditPanel
        self.edit_panel.eyedropper_toggled.connect(self.player_widget.set_eyedropper_mode)
        self.edit_panel.about_to_modify.connect(self._on_edit_panel_about_to_modify)
        self.edit_panel.item_modified.connect(self._on_edit_panel_item_modified)
        self.edit_panel.batch_controlled_tag_toggled.connect(self._on_edit_panel_batch_tag_toggled)
        self.edit_panel.delete_requested.connect(lambda item_id: self.delete_items([item_id]))
        self.edit_panel.jump_start_requested.connect(self.jump_to_selected_start)
        self.edit_panel.jump_end_requested.connect(self.jump_to_selected_end)

        # TimelineBar
        self.timeline_bar.boundary_drag_started.connect(self.push_undo_snapshot)
        self.timeline_bar.boundaries_changed.connect(self._on_timeline_boundaries_changed)
        self.timeline_bar.seek_requested.connect(self.player_widget.seek_to_ms)

        # Async worker signals
        self._worker_signals.video_indexed.connect(self._on_video_indexed)
        self._worker_signals.align_finished.connect(self._on_align_finished)
        self._worker_signals.locate_finished.connect(self._on_locate_finished)
        self._worker_signals.worker_error.connect(self._on_worker_error)

    # ---------- Input actions & hold-to-speed ----------

    def _on_fast_step_direction(self, direction: int) -> None:
        step = self.config.step
        if step.fast_step_mode == "ms":
            self.player_widget.step_ms(direction * int(step.fast_step_ms))
        else:
            self.player_widget.step_frames(direction * int(step.fast_step_frames))

    def _on_big_step_direction(self, direction: int) -> None:
        step = self.config.step
        if step.big_step_mode == "ms":
            self.player_widget.step_ms(direction * int(step.big_step_value))
        else:
            self.player_widget.step_frames(direction * int(step.big_step_value))

    def _cycle_speed(self, delta: int) -> None:
        presets = sorted(self.config.playback.speed_presets or [1.0])
        cur = self.player_widget.get_speed()
        nearest_idx = min(range(len(presets)), key=lambda i: abs(presets[i] - cur))
        new_idx = max(0, min(len(presets) - 1, nearest_idx + delta))
        self.player_widget.set_speed(presets[new_idx])
        self._refresh_status_badges()

    def _handle_action(self, action_id: str) -> None:
        if action_id == "play_pause":
            self.player_widget.toggle_play()
        elif action_id == "frame_prev":
            self.player_widget.step_frames(-1)
        elif action_id == "frame_next":
            self.player_widget.step_frames(1)
        elif action_id == "fast_prev":
            self._on_fast_step_direction(-1)
        elif action_id == "fast_next":
            self._on_fast_step_direction(1)
        elif action_id == "big_prev":
            self._on_big_step_direction(-1)
        elif action_id == "big_next":
            self._on_big_step_direction(1)
        elif action_id == "speed_down":
            self._cycle_speed(-1)
        elif action_id == "speed_up":
            self._cycle_speed(1)
        elif action_id == "speed_reset":
            self.player_widget.set_speed(1.0)
            self._refresh_status_badges()
        elif action_id == "confirm_enqueue":
            self.confirm_current_item()
        elif action_id == "copy_crop":
            self._copy_current_crop_to_clipboard()
        elif action_id == "toggle_ass_preview":
            self.player_widget.set_ass_preview_enabled(
                not self.player_widget.ass_preview_btn.isChecked()
            )
        elif action_id == "prev_item":
            self._step_selected_item(-1)
        elif action_id == "next_item":
            self._step_selected_item(1)
        elif action_id == "jump_item_start":
            self.jump_to_selected_start()
        elif action_id == "jump_item_end":
            self.jump_to_selected_end()
        elif action_id == "save_project":
            self.save_project(save_as=False)
        elif action_id == "save_project_as":
            self.save_project(save_as=True)
        elif action_id == "undo":
            self.undo()
        elif action_id == "redo":
            self.redo()

    def jump_to_selected_start(self) -> int | None:
        """Pause and seek exact to the currently selected item's start frame."""
        item = self.get_selected_item()
        if item is None or is_blank_placeholder(item):
            return None
        self.player_widget.set_paused(True)
        if item.align_result is not None:
            self.player_widget.seek_to_frame(item.align_result.start_frame)
        elif item.rough_start_ms is not None:
            self.player_widget.seek_to_ms(item.rough_start_ms, coalesce=False)
        else:
            self.player_widget.seek_to_frame(item.anchor_frame)
        frame = self.player_widget.current_frame()
        self.statusBar().showMessage(f"已跳到 #{item.id} 首帧 (F {frame})", 2500)
        return frame

    def jump_to_selected_end(self) -> int | None:
        """Pause and seek exact to the currently selected item's end frame."""
        item = self.get_selected_item()
        if item is None or is_blank_placeholder(item):
            return None
        self.player_widget.set_paused(True)
        if item.align_result is not None:
            self.player_widget.seek_to_frame(item.align_result.end_frame)
        elif item.rough_end_ms is not None:
            self.player_widget.seek_to_ms(item.rough_end_ms, coalesce=False)
        else:
            self.player_widget.seek_to_frame(item.anchor_frame)
        frame = self.player_widget.current_frame()
        self.statusBar().showMessage(f"已跳到 #{item.id} 尾帧 (F {frame})", 2500)
        return frame

    def _on_hold_speed_started(self, hold_speed: float) -> None:
        self._pre_hold_speed = self.player_widget.get_speed()
        self._pre_hold_was_playing = self.player_widget.is_playing
        self.player_widget.set_speed(hold_speed)
        self.player_widget.set_paused(False)
        self._refresh_status_badges(hold_active=True)

    def _on_hold_speed_ended(self, release_action: str) -> None:
        self.player_widget.set_speed(self._pre_hold_speed)
        if release_action == "pause":
            self.player_widget.set_paused(True)
        else:
            self.player_widget.set_paused(not self._pre_hold_was_playing)
        self._refresh_status_badges(hold_active=False)

    # ---------- Project items & selection wiring ----------

    def _find_item(self, item_id: str | None) -> AnchorItem | None:
        if not item_id:
            return None
        for item in self.project.items:
            if item.id == item_id:
                return item
        return None

    def get_selected_item(self) -> AnchorItem | None:
        return self._find_item(self._selected_item_id)

    def _next_item_id(self) -> str:
        max_num = 0
        for item in self.project.items:
            if item.id.isdigit():
                max_num = max(max_num, int(item.id))
        return f"{max_num + 1:03d}"

    def _sync_player_markers(self) -> None:
        self.player_widget.set_item_markers(self._exportable_items())

    def _exportable_items(self) -> list[AnchorItem]:
        """Return project items excluding trailing/unboxed blank placeholder rows."""
        return [it for it in self.project.items if not is_blank_placeholder(it)]

    def _exportable_project(self) -> ProjectState:
        return ProjectState(
            video_path=self.project.video_path,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
            ycbcr_matrix=self.project.ycbcr_matrix,
            items=self._exportable_items(),
        )

    # ---------- Undo / Redo ----------

    def _capture_snapshot(self) -> dict[str, Any]:
        roi = self.player_widget.get_roi()
        return {
            "items": [it.to_dict() for it in self.project.items],
            "selected_id": self._selected_item_id,
            "canvas_locked_id": self._canvas_locked_item_id,
            "canvas_roi": list(roi) if roi is not None else None,
        }

    def _update_undo_redo_actions(self) -> None:
        self.act_undo.setEnabled(bool(self._undo_stack))
        self.act_redo.setEnabled(bool(self._redo_stack))

    def push_undo_snapshot(self) -> None:
        """Record a snapshot onto the undo stack (max 50 entries) and clear redo."""
        self._undo_stack.append(self._capture_snapshot())
        if len(self._undo_stack) > self._max_undo_depth:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._mark_dirty(True)
        self._update_undo_redo_actions()

    def _update_window_title(self) -> None:
        base = get_app_name()
        if self.project_path is not None:
            name = self.project_path.name
        elif self.project.video_path:
            name = Path(self.project.video_path).stem
        else:
            name = "未命名工程"
        star = " *" if self._is_dirty else ""
        self.setWindowTitle(f"{name}{star} - {base}")

    def _mark_dirty(self, dirty: bool = True) -> None:
        if self._is_dirty != bool(dirty):
            self._is_dirty = bool(dirty)
            self._update_window_title()

    def _configure_autosave_timer(self) -> None:
        aus = self.config.autosave
        interval_ms = max(10, int(aus.interval_sec)) * 1000
        self._autosave_timer.setInterval(interval_ms)
        if aus.enabled:
            if not self._autosave_timer.isActive():
                self._autosave_timer.start()
        else:
            self._autosave_timer.stop()

    def _autosave_dir_path(self) -> Path:
        raw = (self.config.autosave.autosave_dir or "autosave").strip() or "autosave"
        path = Path(raw)
        if not path.is_absolute():
            return get_app_dir() / path
        return path

    def _project_stem(self) -> str:
        if self.project_path is not None:
            stem = self.project_path.name
            if stem.endswith(".sta.json"):
                stem = stem[: -len(".sta.json")]
            else:
                stem = self.project_path.stem
            return stem or "project"
        if self.project.video_path:
            return Path(self.project.video_path).stem or "project"
        return "project"

    def _prune_autosave_backups(self, target_dir: Path) -> None:
        max_backups = max(1, int(self.config.autosave.max_backups))
        json_backups = sorted(
            target_dir.glob("*.autosave.sta.json"),
            key=lambda p: (p.stat().st_mtime, p.name),
            reverse=True,
        )
        for old_json in json_backups[max_backups:]:
            prefix = old_json.name[: -len(".autosave.sta.json")]
            old_ass = target_dir / f"{prefix}.autosave.ass"
            try:
                old_json.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                old_ass.unlink(missing_ok=True)
            except OSError:
                pass

    def run_autosave(self, force: bool = False) -> Path | None:
        """Write timestamped ``.autosave.sta.json`` and ``.autosave.ass`` backups and prune old pairs."""
        if not force and (not self.config.autosave.enabled or not self._is_dirty):
            return None
        export_proj = self._exportable_project()
        if not export_proj.items:
            return None

        target_dir = self._autosave_dir_path()
        target_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now()
        stamp = now.strftime("%Y%m%d-%H%M%S")
        stem = self._project_stem()
        json_path = target_dir / f"{stem}.{stamp}.autosave.sta.json"
        ass_path = target_dir / f"{stem}.{stamp}.autosave.ass"

        # Avoid overwriting same-second backup when tests call run_autosave rapidly
        suffix = 1
        while json_path.exists():
            json_path = target_dir / f"{stem}.{stamp}-{suffix:02d}.autosave.sta.json"
            ass_path = target_dir / f"{stem}.{stamp}-{suffix:02d}.autosave.ass"
            suffix += 1

        try:
            self.project.save_json(json_path)
            try:
                export_ass(export_proj, ass_path)
            except (NotImplementedError, Exception):
                self._write_fallback_ass(ass_path)
            self._prune_autosave_backups(target_dir)
        except OSError as exc:
            self.statusBar().showMessage(f"自动保存失败: {exc}", 3500)
            return None

        self.statusBar().showMessage(f"已自动保存 ({now.strftime('%H:%M:%S')})", 2500)
        return json_path

    def save_project(self, save_as: bool = False, path: str | Path | None = None) -> bool:
        """Save the current ``ProjectState`` to ``.sta.json``."""
        target: Path | None = Path(path) if path is not None else None
        if target is None:
            if not save_as and self.project_path is not None:
                target = self.project_path
            else:
                if self.project.video_path:
                    vp = Path(self.project.video_path)
                    default_path = str(vp.with_suffix(".sta.json"))
                elif self.project_path is not None:
                    default_path = str(self.project_path)
                else:
                    default_path = "screen_project.sta.json"
                chosen, _ = QFileDialog.getSaveFileName(
                    self,
                    "保存工程",
                    default_path,
                    "屏字对帧工程 (*.sta.json);;JSON 文件 (*.json)",
                )
                if not chosen:
                    return False
                target = Path(chosen)
        try:
            self.project.save_json(target)
        except OSError as exc:
            self.statusBar().showMessage(f"保存工程失败: {exc}", 4000)
            return False

        self.project_path = target
        self._mark_dirty(False)
        self._update_window_title()
        self.statusBar().showMessage(f"已保存工程: {target}", 3000)
        return True

    def open_project(self, path: str | Path) -> bool:
        """Load a ``.sta.json`` project and auto-open its referenced video if present."""
        target = Path(path)
        try:
            loaded = ProjectState.load_json(target)
        except Exception as exc:
            self.statusBar().showMessage(f"打开工程失败: {exc}", 4000)
            return False

        self.project = loaded
        self.project_path = target
        self._item_thumbnails.clear()
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._update_undo_redo_actions()

        self.load_items(self.project.items, select_first=True)
        self._mark_dirty(False)
        self._update_window_title()

        if loaded.video_path and Path(loaded.video_path).is_file():
            self.open_video(loaded.video_path)

        self.statusBar().showMessage(f"已打开工程: {target}", 3500)
        return True

    def restore_latest_autosave(self) -> bool:
        """Restore the newest ``*.autosave.sta.json`` backup from the autosave directory."""
        target_dir = self._autosave_dir_path()
        if not target_dir.is_dir():
            self.statusBar().showMessage("尚未找到自动保存目录", 3000)
            return False
        backups = sorted(
            target_dir.glob("*.autosave.sta.json"),
            key=lambda p: (p.stat().st_mtime, p.name),
            reverse=True,
        )
        if not backups:
            self.statusBar().showMessage("自动保存目录中暂无备份文件", 3000)
            return False
        return self.open_project(backups[0])

    def _on_open_project_dialog(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "打开工程",
            "",
            "屏字对帧工程 (*.sta.json);;JSON 文件 (*.json);;所有文件 (*)",
        )
        if chosen:
            self.open_project(chosen)

    def _on_open_autosave_dir(self) -> None:
        target = self._autosave_dir_path()
        target.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.resolve())))

    def _sync_vertical_style(self, item: AnchorItem, roi_image: Any = None) -> bool:
        """Auto-detect vertical orientation from pixel aspect & image and update ``StyleSpec`` + style name."""
        is_vert = _detect_vertical(
            roi_norm=item.roi_norm,
            roi_image=roi_image,
            video_width=self.project.play_res_x,
            video_height=self.project.play_res_y,
        )
        if hasattr(item.style, "is_vertical"):
            item.style.is_vertical = is_vert
        item.ass_meta.style = _apply_vertical_style(item.ass_meta.style or "屏字", is_vert)
        return is_vert

    def _sync_item_controlled_tags(self, item: AnchorItem) -> None:
        """Merge controlled tags into ``item.ass_text`` without emitting UI signals or seeking."""
        if is_blank_placeholder(item):
            return
        pos_xy = _compute_item_pos_xy(item, self.project.play_res_x, self.project.play_res_y)
        fade_in = item.align_result.fade_in_ms if item.align_result is not None else 0
        fade_out = item.align_result.fade_out_ms if item.align_result is not None else 0
        base_text = item.ass_text or item.zh_text or item.raw_text
        item.ass_text = merge_controlled_ass_tags(
            base_text,
            item.style,
            pos_xy=pos_xy,
            fade_in_ms=fade_in,
            fade_out_ms=fade_out,
        )

    def _on_grid_selection_changed(self, item_ids: list[str]) -> None:
        self._selected_item_ids = list(item_ids)
        selected_items = [
            it for it in (self._find_item(iid) for iid in item_ids) if it is not None
        ]
        if len(selected_items) > 1:
            self.edit_panel.set_batch_selection(selected_items)
        else:
            self.edit_panel.set_batch_selection([])

    def _on_edit_panel_batch_tag_toggled(self, field: str, enabled: bool) -> None:
        target_ids = list(self._selected_item_ids) or list(self.subtitle_grid.selected_item_ids())
        if len(target_ids) > 1:
            self.batch_set_controlled_tag(target_ids, field, enabled)

    def batch_set_controlled_tag(
        self,
        item_ids: list[str],
        field: str,
        enabled: bool,
    ) -> int:
        """Toggle ``use_pos`` / ``use_fad`` / ``use_color`` for multiple items in a single undo step."""
        if field not in ("use_pos", "use_fad", "use_color"):
            return 0
        id_set = set(item_ids)
        targets = [it for it in self.project.items if it.id in id_set]
        if not targets:
            return 0

        self.push_undo_snapshot()
        flag_val = bool(enabled)
        for item in targets:
            setattr(item.style, field, flag_val)
            if not is_blank_placeholder(item):
                self._sync_item_controlled_tags(item)

        self.subtitle_grid.set_items(
            self.project.items,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
        )
        sel_ids = self.subtitle_grid.selected_item_ids()
        sel_items = [it for it in (self._find_item(iid) for iid in sel_ids) if it is not None]
        active = self._find_item(self._selected_item_id) or (sel_items[0] if sel_items else None)
        if active is not None:
            self.edit_panel.load_item(
                active,
                play_res_x=self.project.play_res_x,
                play_res_y=self.project.play_res_y,
            )
        if len(sel_items) > 1:
            self.edit_panel.set_batch_selection(sel_items)
        else:
            self.edit_panel.set_batch_selection([])

        self._refresh_ass_preview_if_enabled()
        field_labels = {
            "use_pos": "\\pos",
            "use_fad": "\\fad",
            "use_color": "颜色 (\\1c/\\3c)",
        }
        action_word = "开启" if flag_val else "关闭"
        self.statusBar().showMessage(
            f"已批量{action_word} {len(targets)} 条屏字的 {field_labels[field]}",
            3000,
        )
        return len(targets)

    def _restore_snapshot(self, snap: dict[str, Any]) -> None:
        self.project.items = [AnchorItem.from_dict(d) for d in snap.get("items", [])]
        self._selected_item_id = snap.get("selected_id")
        self._canvas_locked_item_id = snap.get("canvas_locked_id")
        self.subtitle_grid.set_items(
            self.project.items,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
        )
        self._sync_player_markers()

        sel = self._find_item(self._selected_item_id)
        if sel is not None:
            self.subtitle_grid.select_item(sel.id)
            self.edit_panel.load_item(
                sel,
                play_res_x=self.project.play_res_x,
                play_res_y=self.project.play_res_y,
            )
            self.timeline_bar.set_item(sel, fps=self.video_info.fps)
            self.timeline_bar.set_thumbnails(self._item_thumbnails.get(sel.id, []))
        else:
            self._selected_item_id = None
            self.edit_panel.load_item(None)
            self.timeline_bar.set_item(None)
            self.timeline_bar.set_thumbnails([])

        raw_roi = snap.get("canvas_roi")
        restored_roi = tuple(float(v) for v in raw_roi) if raw_roi is not None else None
        locked = self._find_item(self._canvas_locked_item_id)
        has_warn = (
            locked is not None
            and locked.align_result is not None
            and "ROI_CHECK" in locked.align_result.flags
        )
        self.player_widget.set_roi(
            restored_roi,  # type: ignore[arg-type]
            label=f"#{locked.id}" if locked is not None else "",
            warning=has_warn,
            emit=False,
        )
        self._refresh_ass_preview_if_enabled()
        self._mark_dirty(True)
        self._update_undo_redo_actions()

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append(self._capture_snapshot())
        if len(self._redo_stack) > self._max_undo_depth:
            self._redo_stack.pop(0)
        snap = self._undo_stack.pop()
        self._restore_snapshot(snap)
        self.statusBar().showMessage("已撤销上一步操作", 2000)
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append(self._capture_snapshot())
        if len(self._undo_stack) > self._max_undo_depth:
            self._undo_stack.pop(0)
        snap = self._redo_stack.pop()
        self._restore_snapshot(snap)
        self.statusBar().showMessage("已重做操作", 2000)
        return True

    def _on_edit_panel_about_to_modify(self, item_id: str) -> None:
        now = time.monotonic()
        last_id, last_ts = self._last_edit_undo_key
        if item_id != last_id or (now - last_ts) > 0.6:
            self.push_undo_snapshot()
        self._last_edit_undo_key = (item_id, now)

    def _append_blank_placeholder(self, *, select: bool = True) -> AnchorItem:
        """Append an Aegisub-style blank ``待框选`` row and optionally select it without seeking."""
        blank = AnchorItem(
            id=self._next_item_id(),
            source="manual",
            anchor_pts_ms=self.player_widget.current_pts_ms(),
            anchor_frame=self.player_widget.current_frame(),
            roi_norm=None,
            status="PENDING",
        )
        self.project.items.append(blank)
        self.subtitle_grid.set_items(
            self.project.items,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
        )
        self._sync_player_markers()
        if select:
            self._selected_item_id = blank.id
            self._canvas_locked_item_id = None
            self.subtitle_grid.select_item(blank.id)
            self.edit_panel.load_item(
                blank,
                play_res_x=self.project.play_res_x,
                play_res_y=self.project.play_res_y,
            )
            self.timeline_bar.set_item(None)
            self.timeline_bar.set_thumbnails([])
            self.player_widget.set_roi(None, emit=False)
        return blank

    def load_items(self, items: list[AnchorItem], *, select_first: bool = True) -> None:
        """Replace project items and refresh grid, editor, timeline, and ROI overlay."""
        self.project.items = list(items)
        self.subtitle_grid.set_items(
            self.project.items,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
        )
        self._sync_player_markers()
        if select_first and self.project.items:
            first_id = self.project.items[0].id
            self.subtitle_grid.select_item(first_id)
            self.select_item(first_id, seek_video=False)
        else:
            self._selected_item_id = None
            self._canvas_locked_item_id = None
            self.edit_panel.load_item(None)
            self.timeline_bar.set_item(None)
            self.timeline_bar.set_thumbnails([])
            self.player_widget.set_roi(None)

    def select_item(self, item_id: str, *, seek_video: bool = True) -> None:
        item = self._find_item(item_id)
        self._selected_item_id = item.id if item is not None else None
        if item is None:
            self._canvas_locked_item_id = None
            self.edit_panel.load_item(None)
            self.timeline_bar.set_item(None)
            self.timeline_bar.set_thumbnails([])
            self.player_widget.set_roi(None)
            return

        blank = is_blank_placeholder(item)
        self._canvas_locked_item_id = None if blank else item.id
        self.edit_panel.load_item(
            item,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
        )
        self.timeline_bar.set_item(item, fps=self.video_info.fps)
        self.timeline_bar.set_thumbnails(self._item_thumbnails.get(item.id, []))

        has_roi_check = (
            item.align_result is not None and "ROI_CHECK" in item.align_result.flags
        )
        self.player_widget.set_roi(
            item.roi_norm,
            label="" if blank else f"#{item.id}",
            warning=has_roi_check,
            emit=False,
        )
        if seek_video and not blank and self.project.video_path:
            if item.align_result is not None:
                self.player_widget.seek_to_frame(item.align_result.start_frame)
            elif item.rough_start_ms is not None:
                self.player_widget.set_paused(True)
                if (
                    item.roi_norm is None
                    and item.rough_end_ms is not None
                    and item.rough_end_ms > item.rough_start_ms
                ):
                    target_ms = (item.rough_start_ms + item.rough_end_ms) // 2
                else:
                    target_ms = item.rough_start_ms
                self.player_widget.seek_to_ms(target_ms, coalesce=False)
            elif item.anchor_pts_ms > 0 and item.anchor_frame == 0:
                self.player_widget.set_paused(True)
                self.player_widget.seek_to_ms(item.anchor_pts_ms, coalesce=False)
            else:
                self.player_widget.seek_to_frame(item.anchor_frame)

    def _step_selected_item(self, delta: int) -> None:
        visible = self.subtitle_grid.visible_item_ids()
        if not visible:
            return
        if self._selected_item_id in visible:
            idx = visible.index(self._selected_item_id)
            new_idx = max(0, min(len(visible) - 1, idx + delta))
        else:
            new_idx = 0
        target_id = visible[new_idx]
        self.subtitle_grid.select_item(target_id)
        self.select_item(target_id, seek_video=True)

    def _create_or_fill_item_from_roi(
        self,
        roi: RoiNorm,
        *,
        record_undo: bool = True,
    ) -> AnchorItem:
        """Fill currently selected blank placeholder row or create a new AnchorItem, then dispatch align."""
        if record_undo:
            self.push_undo_snapshot()

        cur = self.get_selected_item()
        if cur is not None and (is_blank_placeholder(cur) or cur.roi_norm is None):
            item = cur
            item.anchor_pts_ms = self.player_widget.current_pts_ms()
            item.anchor_frame = self.player_widget.current_frame()
            item.roi_norm = roi
            item.roi_confidence = 1.0
            item.status = "PENDING"
            self._sync_vertical_style(item)
        else:
            item = AnchorItem(
                id=self._next_item_id(),
                source="manual",
                anchor_pts_ms=self.player_widget.current_pts_ms(),
                anchor_frame=self.player_widget.current_frame(),
                roi_norm=roi,
                status="PENDING",
            )
            self._sync_vertical_style(item)
            self.project.items.append(item)

        self._selected_item_id = item.id
        self._canvas_locked_item_id = item.id

        self.subtitle_grid.set_items(
            self.project.items,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
        )
        self.subtitle_grid.select_item(item.id)
        self.edit_panel.load_item(
            item,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
        )
        self.edit_panel.refresh_controlled_tags()
        self.timeline_bar.set_item(item, fps=self.video_info.fps)
        self.timeline_bar.set_thumbnails(self._item_thumbnails.get(item.id, []))
        self.player_widget.set_roi(roi, label=f"#{item.id}", warning=False, emit=False)
        self._sync_player_markers()

        if self.project.video_path:
            self._dispatch_align(item)
        self.statusBar().showMessage(
            f"已填入 #{item.id}（帧 {item.anchor_frame}）并后台对帧 — 可微调框或按 G / Enter 完成并新建下一行",
            4000,
        )
        return item

    def enqueue_current_roi(self) -> AnchorItem | None:
        """Create or fill a manual AnchorItem from current player frame + ROI and dispatch alignment."""
        roi = self.player_widget.get_roi()
        if roi is None:
            self.statusBar().showMessage("请先在视频画布上拖框选择屏字 ROI 区域", 3000)
            return None
        return self._create_or_fill_item_from_roi(roi)

    def confirm_current_item(self) -> AnchorItem | None:
        """Confirm the active item, clear ROI box, and immediately append & select a new blank row."""
        active_item = self._find_item(self._canvas_locked_item_id)
        if active_item is None:
            sel = self.get_selected_item()
            if sel is not None and not is_blank_placeholder(sel):
                active_item = sel

        if active_item is not None:
            self.push_undo_snapshot()
            if (
                self.config.aligner.save_hard_samples
                and active_item.id in self._manually_adjusted_ids
                and self.project.video_path
                and active_item.roi_norm is not None
            ):
                self._manually_adjusted_ids.discard(active_item.id)
                self.save_item_hard_sample(active_item)
            if (
                self.project.video_path
                and active_item.roi_norm is not None
                and active_item.align_result is None
                and active_item.id not in self._dispatched_align_ids
            ):
                self._dispatch_align(active_item)
            self._canvas_locked_item_id = None
            self.player_widget.set_roi(None, emit=False)

            if self.project.items and is_blank_placeholder(self.project.items[-1]):
                next_blank = self.project.items[-1]
                self.subtitle_grid.select_item(next_blank.id)
                self.select_item(next_blank.id, seek_video=False)
            else:
                next_blank = self._append_blank_placeholder(select=True)

            self.statusBar().showMessage(
                f"已完成 #{active_item.id}，已新建待框选行 #{next_blank.id} — 可继续快进并拖框下一条",
                3500,
            )
            return active_item

        draft_roi = self.player_widget.get_roi()
        if draft_roi is not None:
            self.push_undo_snapshot()
            item = self._create_or_fill_item_from_roi(draft_roi, record_undo=False)
            self._canvas_locked_item_id = None
            self.player_widget.set_roi(None, emit=False)
            next_blank = self._append_blank_placeholder(select=True)
            self.statusBar().showMessage(
                f"已完成 #{item.id}，已新建待框选行 #{next_blank.id} — 可继续快进并拖框下一条",
                3500,
            )
            return item

        self.statusBar().showMessage("当前已是待框选行 — 请直接在视频上拖框", 2500)
        return None

    def _on_player_roi_drawn(self, roi_norm: RoiNorm | None) -> None:
        """Drawing a fresh box fills a selected blank row or appends a new AnchorItem (never overwrites)."""
        if roi_norm is None:
            return
        self._create_or_fill_item_from_roi(roi_norm)

    def _on_player_roi_adjusted(self, roi_norm: RoiNorm | None) -> None:
        """Dragging handles or moving an existing box updates the active item and re-aligns quietly."""
        if roi_norm is None:
            return
        item = self._find_item(self._canvas_locked_item_id) or self.get_selected_item()
        if item is None or is_blank_placeholder(item):
            self._create_or_fill_item_from_roi(roi_norm)
            return
        self.push_undo_snapshot()
        item.roi_norm = roi_norm
        item.roi_confidence = 1.0
        self._sync_vertical_style(item)
        if item.align_result is not None and "ROI_CHECK" in item.align_result.flags:
            item.align_result.flags = [
                f for f in item.align_result.flags if f != "ROI_CHECK"
            ]
        self._canvas_locked_item_id = item.id
        self.player_widget.set_roi(roi_norm, label=f"#{item.id}", warning=False, emit=False)
        self.edit_panel.refresh_controlled_tags()
        self.subtitle_grid.update_item(item)
        self._sync_player_markers()
        if self.project.video_path:
            self._dispatch_align(item)
            self.statusBar().showMessage(f"已更新 #{item.id} ROI，正在后台重新对帧...", 2500)

    def delete_items(self, item_ids: list[str]) -> int:
        """Delete items by ID and refresh grid, editor, timeline, markers, and ASS preview without seeking."""
        to_delete = set(item_ids)
        if not to_delete:
            return 0

        old_items = self.project.items
        first_removed_idx = next(
            (idx for idx, it in enumerate(old_items) if it.id in to_delete),
            None,
        )
        if first_removed_idx is None:
            return 0

        self.push_undo_snapshot()
        self.project.items = [it for it in old_items if it.id not in to_delete]
        removed_count = len(old_items) - len(self.project.items)
        self._dispatched_align_ids.difference_update(to_delete)

        self.subtitle_grid.set_items(
            self.project.items,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
        )
        self._sync_player_markers()

        if self._canvas_locked_item_id in to_delete:
            self._canvas_locked_item_id = None
            self.player_widget.set_roi(None, emit=False)

        if self._selected_item_id in to_delete:
            if self.project.items:
                next_idx = min(first_removed_idx, len(self.project.items) - 1)
                next_id = self.project.items[next_idx].id
                self.subtitle_grid.select_item(next_id)
                self.select_item(next_id, seek_video=False)
            else:
                self._selected_item_id = None
                self._canvas_locked_item_id = None
                self.edit_panel.load_item(None)
                self.timeline_bar.set_item(None)
                self.timeline_bar.set_thumbnails([])
                self.player_widget.set_roi(None, emit=False)

        self._refresh_ass_preview_if_enabled()
        self.statusBar().showMessage(f"已删除 {removed_count} 条屏字", 3000)
        return removed_count

    def _on_realign_requested(self, item_id: str) -> None:
        item = self._find_item(item_id)
        if item is None or not self.project.video_path:
            return
        if item.roi_norm is not None:
            self._dispatch_align(item)
            self.statusBar().showMessage(f"正在后台重新对帧 #{item.id}...", 2500)
        else:
            self._dispatch_auto_locate(item)
            self.statusBar().showMessage(f"正在后台自动定位并重新对帧 #{item.id}...", 2500)

    def _on_clear_all_requested(self) -> None:
        if not self.project.items:
            return
        self.delete_items([it.id for it in self.project.items])

    def _on_player_color_picked(self, role: str, ass_bgr: str) -> None:
        self.edit_panel.apply_picked_color(role, ass_bgr)
        self.statusBar().showMessage(
            f"已吸取{'字色 (\\1c)' if role == 'fill' else '描边色 (\\3c)'}: {ass_bgr}",
            2500,
        )

    def _on_edit_panel_item_modified(self, item_id: str) -> None:
        item = self._find_item(item_id)
        if item is None:
            return
        self.subtitle_grid.update_item(item)
        self._refresh_ass_preview_if_enabled()

    def _on_timeline_boundaries_changed(
        self, start_ms: int, hold_start_ms: int, hold_end_ms: int, end_ms: int
    ) -> None:
        item = self.get_selected_item()
        if item is None:
            return
        self._manually_adjusted_ids.add(item.id)
        fps = max(1.0, self.video_info.fps)
        s_frame = max(0, int(round(start_ms * fps / 1000.0)))
        e_frame = max(s_frame, int(round(end_ms * fps / 1000.0)))
        fade_in = quantize_fade_ms(max(0, hold_start_ms - start_ms), min_positive=False)
        fade_out = quantize_fade_ms(max(0, end_ms - hold_end_ms), min_positive=False)
        hold_start_ms = min(end_ms, start_ms + fade_in)
        hold_end_ms = max(hold_start_ms, end_ms - fade_out)
        if item.align_result is None:
            item.align_result = AlignResult(
                start_frame=s_frame,
                end_frame=e_frame,
                start_ms=start_ms,
                hold_start_ms=hold_start_ms,
                hold_end_ms=hold_end_ms,
                end_ms=end_ms,
                fade_in_ms=fade_in,
                fade_out_ms=fade_out,
            )
        else:
            ar = item.align_result
            ar.start_ms = start_ms
            ar.hold_start_ms = hold_start_ms
            ar.hold_end_ms = hold_end_ms
            ar.end_ms = end_ms
            ar.start_frame = s_frame
            ar.end_frame = e_frame
            ar.fade_in_ms = fade_in
            ar.fade_out_ms = fade_out

        self.edit_panel.load_item(
            item,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
        )
        self.edit_panel.refresh_controlled_tags()
        self.subtitle_grid.update_item(item)
        self._sync_player_markers()

    # ---------- Async workers ----------

    def _dispatch_align(self, item: AnchorItem) -> None:
        self._dispatched_align_ids.add(item.id)
        worker = _AlignWorker(
            self.video_reader,
            item,
            self.config.aligner.window_sec,
            self._worker_signals,
            engine=self.config.aligner.engine,
        )
        self.thread_pool.start(worker)

    def _dispatch_auto_locate(self, item: AnchorItem) -> None:
        worker = _AutoLocateWorker(
            self.video_reader,
            item,
            self.config.aligner.import_margin_sec,
            self._worker_signals,
            engine=self.config.aligner.engine,
        )
        self.thread_pool.start(worker)

    def _on_video_indexed(self, info: VideoInfo) -> None:
        self.video_info = info
        self.project.play_res_x = info.width
        self.project.play_res_y = info.height
        self.project.ycbcr_matrix = info.ycbcr_matrix
        self.player_widget.set_video_info(info)
        updated_anchors = False
        if info.pts_ms_list:
            for item in self.project.items:
                if item.source == "ass_import" and item.anchor_frame == 0 and item.anchor_pts_ms > 0:
                    try:
                        item.anchor_frame = self.video_reader.ms_to_frame(item.anchor_pts_ms)
                        updated_anchors = True
                    except Exception:
                        pass
        if updated_anchors:
            self.subtitle_grid.set_items(
                self.project.items,
                play_res_x=self.project.play_res_x,
                play_res_y=self.project.play_res_y,
            )
        self._sync_player_markers()
        self.statusBar().showMessage(
            f"视频索引完成: {info.width}×{info.height} @ {info.fps:.3f}fps ({info.frame_count} 帧)",
            4000,
        )

    def _refresh_selected_item_views_without_seek(self, item: AnchorItem) -> None:
        """Update editor, timeline, thumbnails, and (only if locked) ROI badge without seeking video."""
        self._sync_item_controlled_tags(item)
        self.edit_panel.load_item(
            item,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
        )
        self.timeline_bar.set_item(item, fps=self.video_info.fps)
        self.timeline_bar.set_thumbnails(self._item_thumbnails.get(item.id, []))
        if self._canvas_locked_item_id == item.id:
            has_roi_check = (
                item.align_result is not None and "ROI_CHECK" in item.align_result.flags
            )
            self.player_widget.set_roi(
                item.roi_norm,
                label=f"#{item.id}",
                warning=has_roi_check,
                emit=False,
            )

    def _on_align_finished(
        self,
        item_id: str,
        result: Any,
        extracted_style: Any,
        thumbs: Any = None,
    ) -> None:
        self._dispatched_align_ids.discard(item_id)
        item = self._find_item(item_id)
        if item is None or result is None:
            return
        item.align_result = result
        item.status = "ALIGNED"
        self._cv_predictions[item.id] = result
        if extracted_style is not None:
            if extracted_style.fill_bgr:
                item.style.fill_bgr = extracted_style.fill_bgr
            if extracted_style.border_bgr:
                item.style.border_bgr = extracted_style.border_bgr
            if extracted_style.candidate_colors_bgr:
                item.style.candidate_colors_bgr = list(extracted_style.candidate_colors_bgr)
            if hasattr(extracted_style, "is_vertical"):
                is_vert = bool(extracted_style.is_vertical)
                if hasattr(item.style, "is_vertical"):
                    item.style.is_vertical = is_vert
                item.ass_meta.style = _apply_vertical_style(
                    item.ass_meta.style or "屏字", is_vert
                )
        else:
            self._sync_vertical_style(item)
        if thumbs:
            self._item_thumbnails[item.id] = list(thumbs)

        self._sync_item_controlled_tags(item)
        self.subtitle_grid.update_item(item)
        self._sync_player_markers()
        if self._selected_item_id == item.id:
            self._refresh_selected_item_views_without_seek(item)
        self._refresh_ass_preview_if_enabled()

    def _on_locate_finished(
        self,
        item_id: str,
        roi_norm: Any,
        anchor_frame: int,
        confidence: float,
        align_result: Any,
        thumbs: Any = None,
    ) -> None:
        item = self._find_item(item_id)
        if item is None:
            return
        item.roi_norm = roi_norm
        item.anchor_frame = anchor_frame
        item.roi_confidence = confidence
        if roi_norm is not None:
            self._sync_vertical_style(item)
        if align_result is not None:
            item.align_result = align_result
            item.status = "ALIGNED"
        if thumbs:
            self._item_thumbnails[item.id] = list(thumbs)
        self._sync_item_controlled_tags(item)
        self.subtitle_grid.update_item(item)
        self._sync_player_markers()
        if self._selected_item_id == item.id:
            self._refresh_selected_item_views_without_seek(item)
        self._refresh_ass_preview_if_enabled()

    def _on_worker_error(self, item_id: str, message: str) -> None:
        if item_id:
            self.statusBar().showMessage(f"[#{item_id}] {message}", 4000)
        else:
            self.statusBar().showMessage(message, 4000)

    # ---------- Video, ASS import/export, translations, settings ----------

    def open_video(self, path: str | Path) -> bool:
        video_path = str(Path(path))
        self.project.video_path = video_path
        ok = self.player_widget.load_video(video_path)
        if not self.project.items:
            self._append_blank_placeholder(select=True)
        self.statusBar().showMessage(f"已打开视频: {Path(video_path).name}（正在后台建立帧索引...）", 4000)
        self.thread_pool.start(_VideoIndexWorker(self.video_reader, video_path, self._worker_signals))
        return ok

    def import_ass_text(self, text: str) -> list[AnchorItem]:
        """Parse full ``.ass`` text or ``Dialogue:`` lines and append items to project."""
        if not text or not text.strip():
            return []
        try:
            parsed = parse_ass_input(
                text,
                video_width=self.project.play_res_x,
                video_height=self.project.play_res_y,
            )
        except NotImplementedError:
            parsed = _fallback_parse_ass_input(
                text,
                video_width=self.project.play_res_x,
                video_height=self.project.play_res_y,
            )
        except Exception as exc:
            self.statusBar().showMessage(f"ASS 解析失败: {exc}", 4000)
            return []

        if not parsed:
            self.statusBar().showMessage("未检测到可导入的 Dialogue: 行", 3000)
            return []

        self.push_undo_snapshot()
        # Remove trailing unboxed blank placeholder before appending imported ASS rows
        if self.project.items and is_blank_placeholder(self.project.items[-1]):
            self.project.items.pop()

        # Reassign unique sequential IDs when appending to existing project
        has_pts_index = bool(self.project.video_path and self.video_info.pts_ms_list)
        for item in parsed:
            item.id = self._next_item_id()
            if has_pts_index and item.anchor_pts_ms >= 0:
                item.anchor_frame = self.player_widget._pts_to_frame(item.anchor_pts_ms)
            self.project.items.append(item)

        self.subtitle_grid.set_items(
            self.project.items,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
        )
        self._sync_player_markers()
        first = parsed[0]
        self.subtitle_grid.select_item(first.id)
        self.select_item(first.id, seek_video=False)

        if self.project.video_path:
            for item in parsed:
                if item.roi_norm is None:
                    self._dispatch_auto_locate(item)

        self.statusBar().showMessage(f"已导入 {len(parsed)} 条 ASS 字幕", 3500)
        return parsed

    def _on_open_video_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开视频文件",
            "",
            "视频文件 (*.mp4 *.mkv *.mov *.avi *.webm *.ts *.m4v);;所有文件 (*)",
        )
        if path:
            self.open_video(path)

    def _on_import_ass_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "导入 ASS 文件", "", "ASS 字幕 (*.ass);;所有文件 (*)"
        )
        if not path:
            return
        try:
            content = Path(path).read_text(encoding="utf-8-sig")
        except OSError as exc:
            QMessageBox.warning(self, "读取失败", f"无法读取 ASS 文件：\n{exc}")
            return
        self.import_ass_text(content)

    def _collect_crops(self) -> dict[str, Any]:
        crops: dict[str, Any] = {}
        for item in self._exportable_items():
            if item.roi_norm is None:
                continue
            try:
                crops[item.id] = self.video_reader.crop_roi(item.anchor_frame, item.roi_norm)
            except (NotImplementedError, Exception):
                continue
        return crops

    def copy_contact_sheet_to_clipboard(self, cols: int = 4) -> QImage | None:
        """Render the contact sheet image for exportable items directly onto the system clipboard."""
        export_items = self._exportable_items()
        if not export_items:
            self.statusBar().showMessage("当前没有可导出的屏字条目", 3000)
            return None
        pil_img = build_contact_sheet_image(export_items, self._collect_crops(), cols=cols)
        rgb_img = pil_img.convert("RGB")
        w, h = rgb_img.size
        buf = rgb_img.tobytes()
        qimg = QImage(buf, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        cb = QApplication.clipboard()
        if cb is not None and not qimg.isNull():
            cb.setImage(qimg)
        self.statusBar().showMessage(
            f"拼图已复制到剪贴板（{len(export_items)} 条），可直接 Ctrl+V 粘贴给模型", 4000
        )
        return qimg

    def copy_prompt_to_clipboard(self, prompt_text: str) -> str:
        """Copy custom or default Prompt text to clipboard for web LLM translation."""
        payload = prompt_text.strip() or DEFAULT_PROMPT_TEMPLATE
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(payload)
        self.statusBar().showMessage("Prompt 已复制到剪贴板，可直接 Ctrl+V 粘贴给模型", 3500)
        return payload

    def build_contact_sheet_dialog(self) -> QDialog:
        """Build the dual-mode contact sheet export dialog (file save OR clipboard + editable Prompt)."""
        export_items = self._exportable_items()
        dlg = QDialog(self)
        dlg.setWindowTitle("导出拼图 / 复制到剪贴板")
        dlg.resize(580, 450)
        vbox = QVBoxLayout(dlg)
        vbox.setSpacing(8)

        # Header summary + columns control
        top_row = QHBoxLayout()
        summary_lbl = QLabel(
            f"共 {len(export_items)} 条可导出屏字（自动忽略尾部空白行）", dlg
        )
        summary_lbl.setStyleSheet("color: #E2E8F0; font-weight: 600;")
        top_row.addWidget(summary_lbl, 1)
        top_row.addWidget(QLabel("每行列数:", dlg))
        cols_spin = QSpinBox(dlg)
        cols_spin.setRange(1, 8)
        cols_spin.setValue(4)
        cols_spin.setFixedWidth(56)
        top_row.addWidget(cols_spin)
        vbox.addLayout(top_row)

        # Editable Prompt preset selector + body
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Prompt 预设:", dlg))
        preset_combo = QComboBox(dlg)
        for p in self.config.api.prompt_presets:
            preset_combo.addItem(p.name, p.prompt)
        cur_idx = preset_combo.findText(self.config.api.active_prompt_preset)
        if cur_idx >= 0:
            preset_combo.setCurrentIndex(cur_idx)
        preset_row.addWidget(preset_combo, 1)

        save_preset_btn = QPushButton("保存为当前预设", dlg)
        preset_row.addWidget(save_preset_btn)
        vbox.addLayout(preset_row)

        prompt_edit = QPlainTextEdit(dlg)
        initial_prompt = str(preset_combo.currentData() or self._active_prompt_text() or DEFAULT_PROMPT_TEMPLATE)
        prompt_edit.setPlainText(initial_prompt)
        prompt_edit.setPlaceholderText("可在此自定义翻译要求与输出格式（例如 #001: 译文）")
        vbox.addWidget(prompt_edit, 1)

        status_label = QLabel(
            "提示：先复制拼图去网页端 Ctrl+V 粘贴图片，再点击【复制 Prompt】粘贴提示词",
            dlg,
        )
        status_label.setWordWrap(True)
        status_label.setStyleSheet("color: #94A3B8; font-size: 11px;")
        vbox.addWidget(status_label)

        # Action buttons
        btn_row = QHBoxLayout()
        copy_sheet_btn = QPushButton("复制拼图到剪贴板", dlg)
        copy_sheet_btn.setStyleSheet(
            "QPushButton { background-color: #0284C7; border-color: #38BDF8; color: #FFFFFF; font-weight: 600; }"
            "QPushButton:hover { background-color: #0369A1; }"
        )
        copy_prompt_btn = QPushButton("复制 Prompt", dlg)
        save_file_btn = QPushButton("保存拼图到文件...", dlg)
        close_btn = QPushButton("关闭", dlg)

        btn_row.addWidget(copy_sheet_btn)
        btn_row.addWidget(copy_prompt_btn)
        btn_row.addWidget(save_file_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        vbox.addLayout(btn_row)

        def _on_preset_changed(idx: int) -> None:
            if idx < 0:
                return
            self.config.api.active_prompt_preset = preset_combo.currentText()
            text = str(preset_combo.currentData() or "")
            prompt_edit.setPlainText(text or DEFAULT_PROMPT_TEMPLATE)

        def _on_save_preset() -> None:
            name = preset_combo.currentText().strip() or "默认预设"
            new_text = prompt_edit.toPlainText()
            for p in self.config.api.prompt_presets:
                if p.name == name:
                    p.prompt = new_text
                    break
            else:
                self.config.api.prompt_presets.append(PromptPreset(name=name, prompt=new_text))
            self.config.api.active_prompt_preset = name
            idx = preset_combo.currentIndex()
            if idx >= 0:
                preset_combo.setItemData(idx, new_text)
            try:
                save_config(self.config, self.config_path)
            except OSError:
                pass
            status_label.setText(f"✓ 已将当前 Prompt 保存至预设「{name}」")
            status_label.setStyleSheet("color: #34D399; font-weight: 600; font-size: 11px;")

        def _on_copy_sheet() -> None:
            try:
                qimg = self.copy_contact_sheet_to_clipboard(cols=int(cols_spin.value()))
                if qimg is not None and not qimg.isNull():
                    status_label.setText(
                        "✓ 拼图已复制到剪贴板！请先在网页端 Ctrl+V 贴图，再点【复制 Prompt】"
                    )
                    status_label.setStyleSheet("color: #34D399; font-weight: 600; font-size: 11px;")
                    copy_prompt_btn.setStyleSheet(
                        "QPushButton { background-color: #059669; border-color: #34D399; color: #FFFFFF; font-weight: 600; }"
                        "QPushButton:hover { background-color: #047857; }"
                    )
            except Exception as exc:
                status_label.setText(f"✗ 复制拼图失败: {exc}")
                status_label.setStyleSheet("color: #F87171; font-size: 11px;")

        def _on_copy_prompt() -> None:
            self.copy_prompt_to_clipboard(prompt_edit.toPlainText())
            status_label.setText("✓ Prompt 已复制到剪贴板！可直接 Ctrl+V 发送给模型")
            status_label.setStyleSheet("color: #34D399; font-weight: 600; font-size: 11px;")

        def _on_save_file() -> None:
            path, _ = QFileDialog.getSaveFileName(
                dlg, "导出网格拼图", "contact_sheet.png", "PNG 图片 (*.png)"
            )
            if not path:
                return
            try:
                out = export_contact_sheet(
                    export_items, self._collect_crops(), path, cols=int(cols_spin.value())
                )
                status_label.setText(f"✓ 拼图已保存至: {out}")
                status_label.setStyleSheet("color: #34D399; font-weight: 600; font-size: 11px;")
                self.statusBar().showMessage(f"拼图已导出至: {out}", 4000)
            except Exception as exc:
                status_label.setText(f"✗ 导出失败: {exc}")
                status_label.setStyleSheet("color: #F87171; font-size: 11px;")

        preset_combo.currentIndexChanged.connect(_on_preset_changed)
        save_preset_btn.clicked.connect(_on_save_preset)
        copy_sheet_btn.clicked.connect(_on_copy_sheet)
        copy_prompt_btn.clicked.connect(_on_copy_prompt)
        save_file_btn.clicked.connect(_on_save_file)
        close_btn.clicked.connect(dlg.accept)

        dlg.cols_spin = cols_spin  # type: ignore[attr-defined]
        dlg.preset_combo = preset_combo  # type: ignore[attr-defined]
        dlg.prompt_edit = prompt_edit  # type: ignore[attr-defined]
        dlg.save_preset_btn = save_preset_btn  # type: ignore[attr-defined]
        dlg.copy_sheet_btn = copy_sheet_btn  # type: ignore[attr-defined]
        dlg.copy_prompt_btn = copy_prompt_btn  # type: ignore[attr-defined]
        dlg.save_file_btn = save_file_btn  # type: ignore[attr-defined]
        dlg.status_label = status_label  # type: ignore[attr-defined]
        return dlg

    def _on_export_contact_sheet(self) -> None:
        export_items = self._exportable_items()
        if not export_items:
            self.statusBar().showMessage("当前没有可导出的屏字条目", 3000)
            return
        dlg = self.build_contact_sheet_dialog()
        dlg.exec()

    def _active_prompt_text(self) -> str:
        active_name = self.config.api.active_prompt_preset
        for preset in self.config.api.prompt_presets:
            if preset.name == active_name:
                return preset.prompt
        if self.config.api.prompt_presets:
            return self.config.api.prompt_presets[0].prompt
        return ""

    def apply_translations_map(self, mapping: dict[str, str]) -> int:
        """Apply ``{item_id: zh_text}`` while preserving any leading ``{...}`` ASS override tags."""
        if not mapping:
            return 0
        self.push_undo_snapshot()
        updated = 0
        for item in self._exportable_items():
            if item.id in mapping:
                new_text = mapping[item.id]
                item.zh_text = new_text
                m_tag = re.match(r"^(\{[^}]*\})", item.ass_text or "")
                item.ass_text = f"{m_tag.group(1)}{new_text}" if m_tag else new_text
                updated += 1
        self.subtitle_grid.set_items(
            self.project.items,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
        )
        if self._selected_item_id:
            self.select_item(self._selected_item_id, seek_video=False)
        self._refresh_ass_preview_if_enabled()
        return updated

    def save_item_hard_sample(
        self,
        item: AnchorItem,
        output_dir: str | Path = "hard_samples",
    ) -> Path | None:
        """Archive ROI frame sequence + human GT boundaries via ``core.hard_samples.save_hard_sample``."""
        if _core_save_hard_sample is None:
            self.statusBar().showMessage("难例样本模块尚未就绪 (core.hard_samples)", 3500)
            return None
        if item.roi_norm is None or item.align_result is None or not self.project.video_path:
            return None
        try:
            half_ms = int(self.config.aligner.window_sec * 1000.0)
            start_ms = max(0, int(item.align_result.start_ms) - 1000)
            end_ms = int(item.align_result.end_ms) + 1000
            if end_ms <= start_ms:
                start_ms = max(0, int(item.anchor_pts_ms) - half_ms)
                end_ms = int(item.anchor_pts_ms) + half_ms
            frames, pts_list, global_start = self.video_reader.decode_window(
                start_ms, end_ms, roi_norm=item.roi_norm
            )
            if not frames or not pts_list:
                return None
            saved = _core_save_hard_sample(
                output_dir,
                item,
                frames,
                pts_list,
                global_start,
                cv_prediction=self._cv_predictions.get(item.id),
                video_name=Path(self.project.video_path).name,
            )
            self.statusBar().showMessage(f"已保存难例样本: {saved}", 3500)
            return saved
        except Exception as exc:
            self.statusBar().showMessage(f"保存难例样本失败: {exc}", 4000)
            return None

    def save_selected_hard_sample(self, output_dir: str | Path = "hard_samples") -> Path | None:
        item = self.get_selected_item()
        if item is None or is_blank_placeholder(item):
            self.statusBar().showMessage("请先选中一条已框选的屏字条目", 3000)
            return None
        return self.save_item_hard_sample(item, output_dir=output_dir)

    def _on_api_translate_dialog(self) -> None:
        export_items = [it for it in self._exportable_items() if it.roi_norm is not None]
        if not export_items:
            self.statusBar().showMessage("当前没有可翻译的屏字条目", 3000)
            return
        if _CoreApiTranslationWorker is None:
            QMessageBox.information(self, "模块尚未就绪", "API 翻译模块 (core.api_worker) 尚未就绪。")
            return
        if not self.config.api.base_url.strip() or not self.config.api.model.strip():
            QMessageBox.information(
                self, "请先配置 API", "请在“设置 → API 翻译与 Prompt”中填写 Base URL、API Key 与 Model。"
            )
            return

        dlg = QDialog(self)
        dlg.setWindowTitle("API 批量翻译")
        dlg.resize(480, 260)
        vbox = QVBoxLayout(dlg)

        form = QFormLayout()
        preset_combo = QComboBox(dlg)
        for p in self.config.api.prompt_presets:
            preset_combo.addItem(p.name, p.prompt)
        cur_idx = preset_combo.findText(self.config.api.active_prompt_preset)
        if cur_idx >= 0:
            preset_combo.setCurrentIndex(cur_idx)
        form.addRow("固定 Prompt 预设:", preset_combo)
        vbox.addLayout(form)

        mode_batch_rb = QRadioButton("逐条并发翻译（每条裁剪图独立请求）", dlg)
        mode_sheet_rb = QRadioButton("整张拼图一次翻译（更省请求次数）", dlg)
        mode_batch_rb.setChecked(True)
        vbox.addWidget(mode_batch_rb)
        vbox.addWidget(mode_sheet_rb)

        progress = QProgressBar(dlg)
        progress.setRange(0, len(export_items))
        progress.setValue(0)
        vbox.addWidget(progress)

        status_lbl = QLabel(f"待翻译 {len(export_items)} 条", dlg)
        vbox.addWidget(status_lbl)

        btn_row = QHBoxLayout()
        start_btn = QPushButton("开始翻译", dlg)
        cancel_btn = QPushButton("取消 / 关闭", dlg)
        btn_row.addStretch(1)
        btn_row.addWidget(start_btn)
        btn_row.addWidget(cancel_btn)
        vbox.addLayout(btn_row)

        cancel_event = threading.Event()

        class _TransSignals(QObject):
            prog = Signal(int, int)
            item_ok = Signal(str, str)
            finished_all = Signal(object, object)

        tsig = _TransSignals(dlg)
        results_acc: dict[str, str] = {}

        def _on_prog(done: int, total: int) -> None:
            progress.setRange(0, max(1, total))
            progress.setValue(done)
            status_lbl.setText(f"进度: {done} / {total}")

        def _on_item_ok(item_id: str, text: str) -> None:
            results_acc[item_id] = text

        def _on_done(translations: dict[str, str], errors: dict[str, str]) -> None:
            start_btn.setEnabled(True)
            applied = self.apply_translations_map(translations)
            err_msg = f"，失败 {len(errors)} 条" if errors else ""
            status_lbl.setText(f"完成：已回填 {applied} 条{err_msg}")
            self.statusBar().showMessage(f"API 翻译完成：已回填 {applied} 条{err_msg}", 4000)

        tsig.prog.connect(_on_prog)
        tsig.item_ok.connect(_on_item_ok)
        tsig.finished_all.connect(_on_done)

        class _ApiRunTask(QRunnable):
            def __init__(self, parent_win: MainWindow, prompt_str: str, use_sheet: bool) -> None:
                super().__init__()
                self._win = parent_win
                self._prompt_str = prompt_str
                self._use_sheet = use_sheet

            def run(self) -> None:
                crops = self._win._collect_crops()
                worker = _CoreApiTranslationWorker(
                    self._win.config.api,
                    prompt_text=self._prompt_str,
                )
                try:
                    if self._use_sheet:
                        tmp_sheet = Path(tempfile.gettempdir()) / "sta_api_contact_sheet.png"
                        export_contact_sheet(export_items, crops, tmp_sheet)
                        from PIL import Image

                        with Image.open(tmp_sheet) as img:
                            trans = worker.translate_contact_sheet(
                                export_items, img.copy(), prompt_text=self._prompt_str
                            )
                        tsig.prog.emit(len(export_items), len(export_items))
                        tsig.finished_all.emit(trans, {})
                    else:
                        trans, errs = worker.translate_batch(
                            export_items,
                            crops,
                            on_item_done=lambda i, t: tsig.item_ok.emit(i, t),
                            on_progress=lambda d, tot: tsig.prog.emit(d, tot),
                            cancel_event=cancel_event,
                        )
                        tsig.finished_all.emit(trans, errs)
                except Exception as exc:
                    tsig.finished_all.emit(results_acc, {"__all__": str(exc)})

        def _start() -> None:
            cancel_event.clear()
            start_btn.setEnabled(False)
            chosen_name = preset_combo.currentText()
            self.config.api.active_prompt_preset = chosen_name
            prompt_str = str(preset_combo.currentData() or self._active_prompt_text())
            status_lbl.setText("正在请求 API...")
            self.thread_pool.start(_ApiRunTask(self, prompt_str, mode_sheet_rb.isChecked()))

        def _cancel() -> None:
            cancel_event.set()
            dlg.reject()

        start_btn.clicked.connect(_start)
        cancel_btn.clicked.connect(_cancel)
        dlg.exec()

    def _on_export_zip(self) -> None:
        export_items = self._exportable_items()
        if not export_items:
            self.statusBar().showMessage("当前没有可导出的屏字条目", 3000)
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出编号小图 ZIP", "screen_crops.zip", "ZIP 压缩包 (*.zip)"
        )
        if not path:
            return
        try:
            out = export_zip_bundle(
                export_items,
                self._collect_crops(),
                path,
                prompt_template=self._active_prompt_text(),
            )
            self.statusBar().showMessage(f"ZIP 包已导出至: {out}", 4000)
        except NotImplementedError:
            QMessageBox.information(self, "模块尚未就绪", "ZIP 导出功能将在 export-ass 完成后启用。")
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))

    def _on_import_translations_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("批量回填译文")
        dlg.resize(520, 340)
        vbox = QVBoxLayout(dlg)
        vbox.addWidget(QLabel("粘贴大模型返回的编号译文（例如 #001: 东京都立第一高中）：", dlg))
        editor = QPlainTextEdit(dlg)
        vbox.addWidget(editor, 1)
        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dlg
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        vbox.addWidget(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        reply_text = editor.toPlainText().strip()
        if not reply_text:
            return
        try:
            mapping = parse_translation_reply(reply_text, self.project.items)
        except NotImplementedError:
            mapping = {}
            for line in reply_text.splitlines():
                m = re.match(r"^\s*#?(\d{1,4})\s*[:：\-]\s*(.+)$", line)
                if m:
                    mapping[f"{int(m.group(1)):03d}"] = m.group(2).strip()
        except Exception as exc:
            QMessageBox.warning(self, "回填解析失败", str(exc))
            return

        self.push_undo_snapshot()
        updated = 0
        for item in self._exportable_items():
            if item.id in mapping:
                new_text = mapping[item.id]
                item.zh_text = new_text
                m_tag = re.match(r"^(\{[^}]*\})", item.ass_text or "")
                item.ass_text = f"{m_tag.group(1)}{new_text}" if m_tag else new_text
                updated += 1
        self.subtitle_grid.set_items(
            self.project.items,
            play_res_x=self.project.play_res_x,
            play_res_y=self.project.play_res_y,
        )
        if self._selected_item_id:
            self.select_item(self._selected_item_id, seek_video=False)
        self.statusBar().showMessage(f"已回填 {updated} 条译文", 3500)

    def _on_export_ass(self) -> None:
        export_proj = self._exportable_project()
        if not export_proj.items:
            self.statusBar().showMessage("当前没有可导出的字幕条目", 3000)
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 ASS 字幕", "screen_text.ass", "ASS 字幕 (*.ass)"
        )
        if not path:
            return
        try:
            out = export_ass(export_proj, path)
            self.statusBar().showMessage(f"ASS 已导出至: {out}", 4000)
        except NotImplementedError:
            self._write_fallback_ass(Path(path))
            self.statusBar().showMessage(f"ASS 已导出至: {path}", 4000)
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))

    def _write_fallback_ass(self, target: Path) -> Path:
        lines = [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {self.project.play_res_x}",
            f"PlayResY: {self.project.play_res_y}",
            f"YCbCr Matrix: {self.project.ycbcr_matrix}",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            DEFAULT_HORIZONTAL_STYLE_LINE,
            DEFAULT_VERTICAL_STYLE_LINE,
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
        for item in self._exportable_items():
            try:
                lines.append(
                    format_dialogue_line(
                        item,
                        play_res_x=self.project.play_res_x,
                        play_res_y=self.project.play_res_y,
                    )
                )
            except NotImplementedError:
                from .subtitle_grid import _fallback_format_dialogue

                lines.append(_fallback_format_dialogue(item))
        target.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
        return target

    def _on_ass_preview_toggled(self, enabled: bool) -> None:
        if enabled:
            self._refresh_ass_preview_if_enabled()

    def _refresh_ass_preview_if_enabled(self) -> None:
        export_proj = self._exportable_project()
        if not self.player_widget.ass_preview_btn.isChecked() or not export_proj.items:
            return
        if self._temp_ass_path is None:
            tmp_dir = Path(tempfile.gettempdir())
            self._temp_ass_path = tmp_dir / "screen_text_aligner_preview.ass"
        try:
            export_ass(export_proj, self._temp_ass_path)
        except (NotImplementedError, Exception):
            self._write_fallback_ass(self._temp_ass_path)
        self.player_widget.update_ass_preview_file(self._temp_ass_path)

    def _copy_current_crop_to_clipboard(self) -> None:
        roi = self.player_widget.get_roi()
        if roi is None:
            return
        cb = QApplication.clipboard()
        if cb is None:
            return
        pix = self.player_widget.canvas.grab()
        vr = self.player_widget.canvas.video_rect()
        x = int(vr.left() + roi[0] * vr.width())
        y = int(vr.top() + roi[1] * vr.height())
        w = max(1, int(roi[2] * vr.width()))
        h = max(1, int(roi[3] * vr.height()))
        cropped = pix.copy(x, y, w, h)
        if not cropped.isNull():
            cb.setPixmap(cropped)
            self.statusBar().showMessage("已复制当前 ROI 裁剪图到剪贴板", 2500)

    def open_settings_dialog(self) -> bool:
        """Open ``SettingsDialog`` and persist ``config.json`` on accept."""
        dlg = SettingsDialog(self.config, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return False
        self.input_manager.update_config(self.config)
        self.player_widget.set_speed_presets(self.config.playback.speed_presets)
        self.player_widget.configure_dual_backend(
            self.config.playback.dual_backend_preview,
            self.config.playback.preview_cache_mb,
        )
        self._configure_autosave_timer()
        self._refresh_status_badges()
        try:
            save_config(self.config, self.config_path)
        except OSError as exc:
            self.statusBar().showMessage(f"保存配置失败: {exc}", 4000)
        else:
            self.statusBar().showMessage(f"设置已保存至 {self.config_path}", 3000)
        return True

    # ---------- Window drag & drop ----------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        md = event.mimeData()
        if md.hasUrls():
            for url in md.urls():
                local = url.toLocalFile()
                suffix = Path(local).suffix.lower()
                if suffix == ".ass" or _is_project_file(local) or suffix in _VIDEO_EXTENSIONS:
                    event.acceptProposedAction()
                    return
        if md.hasText() and ("Dialogue:" in md.text() or "[Events]" in md.text()):
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        md = event.mimeData()
        if md.hasUrls():
            for url in md.urls():
                local = url.toLocalFile()
                suffix = Path(local).suffix.lower()
                if _is_project_file(local):
                    self.open_project(local)
                    event.acceptProposedAction()
                    return
                if suffix == ".ass":
                    try:
                        self.import_ass_text(Path(local).read_text(encoding="utf-8-sig"))
                    except OSError:
                        pass
                    event.acceptProposedAction()
                    return
                if suffix in _VIDEO_EXTENSIONS:
                    self.open_video(local)
                    event.acceptProposedAction()
                    return
        if md.hasText():
            self.import_ass_text(md.text())
            event.acceptProposedAction()
            return
        event.ignore()

    def closeEvent(self, event) -> None:
        if (
            not _is_offscreen_platform()
            and self._is_dirty
            and self._exportable_items()
        ):
            reply = QMessageBox.question(
                self,
                "未保存的工程",
                "当前工程有未保存的修改，是否在退出前保存？",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if reply == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
            if reply == QMessageBox.StandardButton.Save:
                if not self.save_project(save_as=False):
                    event.ignore()
                    return

        self._autosave_timer.stop()
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self.input_manager)
        self.player_widget.shutdown()
        self.video_reader.close()
        super().closeEvent(event)
