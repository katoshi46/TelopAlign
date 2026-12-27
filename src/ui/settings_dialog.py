"""Settings dialog for playback speed, step modes, multi-slot key/wheel capture, presets, and aligner."""

from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QKeyEvent, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.config import (
    ACTION_LABELS,
    KEYMAP_PRESETS,
    AppConfig,
    PromptPreset,
    apply_preset,
    export_keymap_preset,
    find_binding_conflicts,
    import_keymap_preset,
    normalize_trigger,
)
from core.mpv_loader import get_app_name

try:
    from core.api_worker import test_api_connection as _core_test_api_connection
except ImportError:
    _core_test_api_connection = None  # type: ignore[assignment]
from ui.input_manager import (
    qt_key_event_to_trigger,
    qt_mouse_event_to_trigger,
    qt_wheel_event_to_trigger,
)

_PRESET_DISPLAY_NAMES: dict[str, str] = {
    "aegisub_default": "Aegisub 默认 + 滚轮备用 (aegisub_default)",
    "one_hand_fast": "单手极速流 (one_hand_fast)",
}


class _ApiTestSignals(QObject):
    finished = Signal(bool, str)


class _ApiTestWorker(QRunnable):
    def __init__(self, api_cfg, signals: _ApiTestSignals) -> None:
        super().__init__()
        self._api_cfg = api_cfg
        self._signals = signals

    def run(self) -> None:
        if _core_test_api_connection is None:
            self._signals.finished.emit(False, "API 模块尚未就绪")
            return
        try:
            ok, msg = _core_test_api_connection(self._api_cfg, timeout_sec=12.0)
            self._signals.finished.emit(bool(ok), str(msg))
        except Exception as exc:
            self._signals.finished.emit(False, str(exc))


class TriggerCaptureButton(QPushButton):
    """Button that records keyboard combos, mouse wheel, and middle/side mouse clicks."""

    trigger_changed = Signal(str)

    def __init__(self, trigger: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._trigger: str = normalize_trigger(trigger)
        self._recording: bool = False
        self._conflict_text: str = ""
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumWidth(128)
        self.clicked.connect(self.start_recording)
        self._refresh_visual()

    def trigger(self) -> str:
        return self._trigger

    def set_trigger(self, trigger: str, *, emit: bool = False) -> None:
        norm = normalize_trigger(trigger)
        changed = norm != self._trigger
        self._trigger = norm
        self._recording = False
        self._refresh_visual()
        if emit and changed:
            self.trigger_changed.emit(self._trigger)

    def set_conflict(self, conflict_tooltip: str) -> None:
        self._conflict_text = conflict_tooltip
        self._refresh_visual()

    @property
    def has_conflict(self) -> bool:
        return bool(self._conflict_text)

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start_recording(self) -> None:
        self._recording = True
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self._refresh_visual()

    def cancel_recording(self) -> None:
        if self._recording:
            self._recording = False
            self._refresh_visual()

    def _finish_capture(self, trigger: str) -> None:
        self._recording = False
        norm = normalize_trigger(trigger)
        self._trigger = norm
        self._refresh_visual()
        self.trigger_changed.emit(self._trigger)

    def _refresh_visual(self) -> None:
        if self._recording:
            self.setText("请按键或滚动滚轮...")
            self.setStyleSheet(
                "QPushButton { background-color: #1D4ED8; color: #FFFFFF; "
                "border: 2px solid #60A5FA; border-radius: 4px; padding: 3px 8px; }"
            )
            self.setToolTip("按下键盘组合键、滚动鼠标滚轮或点击鼠标中键/侧键；按 Esc 取消，右键清空")
            return

        label = self._trigger if self._trigger else "(未绑定)"
        self.setText(label)
        if self._conflict_text:
            self.setStyleSheet(
                "QPushButton { background-color: #7F1D1D; color: #FEE2E2; "
                "border: 2px solid #EF4444; border-radius: 4px; padding: 3px 8px; font-weight: 600; }"
            )
            self.setToolTip(self._conflict_text)
        else:
            fg = "#E2E8F0" if self._trigger else "#64748B"
            self.setStyleSheet(
                f"QPushButton {{ background-color: #1E293B; color: {fg}; "
                f"border: 1px solid #475569; border-radius: 4px; padding: 3px 8px; }}"
                f"QPushButton:hover {{ border-color: #38BDF8; }}"
            )
            self.setToolTip("左键点击录键（支持键盘与滚轮/中键/侧键），右键清空")

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if not self._recording:
            super().keyPressEvent(event)
            return
        if event.key() == Qt.Key.Key_Escape:
            self.cancel_recording()
            event.accept()
            return
        trig = qt_key_event_to_trigger(event)
        if trig:
            self._finish_capture(trig)
            event.accept()
            return
        event.accept()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self._recording:
            super().wheelEvent(event)
            return
        trig = qt_wheel_event_to_trigger(event)
        if trig:
            self._finish_capture(trig)
            event.accept()
            return
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self._finish_capture("")
            event.accept()
            return
        if self._recording:
            trig = qt_mouse_event_to_trigger(event)
            if trig:
                self._finish_capture(trig)
                event.accept()
                return
        super().mousePressEvent(event)

    def focusOutEvent(self, event) -> None:
        self.cancel_recording()
        super().focusOutEvent(event)


class SettingsDialog(QDialog):
    """Full settings dialog editing playback, steps, multi-slot keymap, presets, and aligner."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._draft = copy.deepcopy(config)
        self._action_ids = list(ACTION_LABELS.keys())
        self._slot_widgets: dict[
            str, tuple[TriggerCaptureButton, TriggerCaptureButton, TriggerCaptureButton]
        ] = {}
        self._extra_bindings: dict[str, list[str]] = {}
        self._syncing_preset = False
        self._syncing_prompt = False
        self._prompt_presets: list[PromptPreset] = []
        self._api_test_signals = _ApiTestSignals(self)
        self._api_test_signals.finished.connect(self._on_api_test_finished)

        self.setWindowTitle(f"设置 - {get_app_name()}")
        self.resize(820, 600)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        self.tabs = QTabWidget(self)
        root.addWidget(self.tabs, 1)

        self._build_playback_step_tab()
        self._build_keymap_tab()
        self._build_aligner_tab()
        self._build_api_prompt_tab()

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        root.addWidget(self.button_box)

        self._load_from_draft()

    def _build_playback_step_tab(self) -> None:
        page = QWidget(self)
        vbox = QVBoxLayout(page)

        # Playback group
        pb_group = QGroupBox("播放与倍速设置", page)
        pb_form = QFormLayout(pb_group)

        self.default_speed_spin = QDoubleSpinBox(pb_group)
        self.default_speed_spin.setRange(0.25, 8.0)
        self.default_speed_spin.setSingleStep(0.25)
        self.default_speed_spin.setSuffix("x")
        pb_form.addRow("默认倍速:", self.default_speed_spin)

        self.speed_presets_edit = QLineEdit(pb_group)
        self.speed_presets_edit.setPlaceholderText("0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0")
        pb_form.addRow("倍速档位列表:", self.speed_presets_edit)

        self.hold_speed_spin = QDoubleSpinBox(pb_group)
        self.hold_speed_spin.setRange(0.5, 16.0)
        self.hold_speed_spin.setSingleStep(0.5)
        self.hold_speed_spin.setSuffix("x")
        pb_form.addRow("按住临时倍速:", self.hold_speed_spin)

        self.hold_release_combo = QComboBox(pb_group)
        self.hold_release_combo.addItem("恢复原速 (restore)", "restore")
        self.hold_release_combo.addItem("松手暂停 (pause)", "pause")
        pb_form.addRow("松手动作:", self.hold_release_combo)
        vbox.addWidget(pb_group)

        # Step group
        step_group = QGroupBox("多档位步进与跳帧模式", page)
        step_form = QFormLayout(step_group)

        self.fast_step_mode_combo = QComboBox(step_group)
        self.fast_step_mode_combo.addItem("按帧数 (frames)", "frames")
        self.fast_step_mode_combo.addItem("按毫秒 (ms)", "ms")
        self.fast_step_mode_combo.currentIndexChanged.connect(self._update_step_mode_ui)
        step_form.addRow("倍率快进/退模式:", self.fast_step_mode_combo)

        self.fast_step_frames_spin = QSpinBox(step_group)
        self.fast_step_frames_spin.setRange(1, 1000)
        self.fast_step_frames_spin.setSuffix(" 帧")
        step_form.addRow("快进/退帧数:", self.fast_step_frames_spin)

        self.fast_step_ms_spin = QSpinBox(step_group)
        self.fast_step_ms_spin.setRange(10, 60000)
        self.fast_step_ms_spin.setSingleStep(50)
        self.fast_step_ms_spin.setSuffix(" ms")
        step_form.addRow("快进/退毫秒:", self.fast_step_ms_spin)

        self.big_step_mode_combo = QComboBox(step_group)
        self.big_step_mode_combo.addItem("按帧数 (frames)", "frames")
        self.big_step_mode_combo.addItem("按毫秒 (ms)", "ms")
        self.big_step_mode_combo.currentIndexChanged.connect(self._update_step_mode_ui)
        step_form.addRow("大跳模式:", self.big_step_mode_combo)

        self.big_step_value_spin = QSpinBox(step_group)
        self.big_step_value_spin.setRange(1, 60000)
        step_form.addRow("大跳数值:", self.big_step_value_spin)

        self.dual_backend_cb = QCheckBox(
            "启用暂停态双后端极速跳帧（PyAV 内存缓存 + GLSL，关闭为纯 mpv 兼容模式）",
            step_group,
        )
        self.preview_cache_mb_spin = QSpinBox(step_group)
        self.preview_cache_mb_spin.setRange(64, 2048)
        self.preview_cache_mb_spin.setSingleStep(64)
        self.preview_cache_mb_spin.setSuffix(" MB")
        self.dual_backend_cb.toggled.connect(self.preview_cache_mb_spin.setEnabled)
        step_form.addRow("双后端预览:", self.dual_backend_cb)
        step_form.addRow("预览帧缓存上限:", self.preview_cache_mb_spin)

        vbox.addWidget(step_group)
        vbox.addStretch(1)
        self.tabs.addTab(page, "播放与步进")

    def _build_keymap_tab(self) -> None:
        page = QWidget(self)
        vbox = QVBoxLayout(page)
        vbox.setSpacing(6)

        top = QHBoxLayout()
        top.addWidget(QLabel("键位预设:", page))
        self.preset_combo = QComboBox(page)
        for preset_key in KEYMAP_PRESETS:
            self.preset_combo.addItem(_PRESET_DISPLAY_NAMES.get(preset_key, preset_key), preset_key)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_combo_changed)
        top.addWidget(self.preset_combo, 1)

        self.import_preset_btn = QPushButton("导入预设 JSON", page)
        self.import_preset_btn.clicked.connect(self._on_import_preset_clicked)
        self.export_preset_btn = QPushButton("导出预设 JSON", page)
        self.export_preset_btn.clicked.connect(self._on_export_preset_clicked)
        self.reset_defaults_btn = QPushButton("恢复默认", page)
        self.reset_defaults_btn.clicked.connect(self.reset_to_defaults)

        top.addWidget(self.import_preset_btn)
        top.addWidget(self.export_preset_btn)
        top.addWidget(self.reset_defaults_btn)
        vbox.addLayout(top)

        self.conflict_banner = QLabel("无键位冲突", page)
        self.conflict_banner.setWordWrap(True)
        vbox.addWidget(self.conflict_banner)

        self.keymap_table = QTableWidget(len(self._action_ids), 4, page)
        self.keymap_table.setHorizontalHeaderLabels(["动作", "主热键", "备用 1", "备用 2"])
        self.keymap_table.verticalHeader().setVisible(False)
        self.keymap_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        hdr = self.keymap_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

        for row, action_id in enumerate(self._action_ids):
            label_item = QTableWidgetItem(ACTION_LABELS[action_id])
            label_item.setData(Qt.ItemDataRole.UserRole, action_id)
            label_item.setFlags(label_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.keymap_table.setItem(row, 0, label_item)

            primary_btn = TriggerCaptureButton("", self.keymap_table)
            secondary_btn = TriggerCaptureButton("", self.keymap_table)
            tertiary_btn = TriggerCaptureButton("", self.keymap_table)
            primary_btn.trigger_changed.connect(lambda _t, a=action_id: self._on_binding_edited(a))
            secondary_btn.trigger_changed.connect(lambda _t, a=action_id: self._on_binding_edited(a))
            tertiary_btn.trigger_changed.connect(lambda _t, a=action_id: self._on_binding_edited(a))

            self.keymap_table.setCellWidget(row, 1, primary_btn)
            self.keymap_table.setCellWidget(row, 2, secondary_btn)
            self.keymap_table.setCellWidget(row, 3, tertiary_btn)
            self._slot_widgets[action_id] = (primary_btn, secondary_btn, tertiary_btn)

        vbox.addWidget(self.keymap_table, 1)
        self.tabs.addTab(page, "热键与滚轮")

    def _build_aligner_tab(self) -> None:
        page = QWidget(self)
        vbox = QVBoxLayout(page)
        group = QGroupBox("局部对帧引擎设置", page)
        form = QFormLayout(group)

        self.engine_combo = QComboBox(group)
        self.engine_combo.addItem("纯 CV 引擎 (cv)", "cv")
        self.engine_combo.addItem("轻量 ONNX 引擎 (onnx)", "onnx")
        self.engine_combo.addItem("混合引擎 (hybrid)", "hybrid")
        form.addRow("对帧引擎:", self.engine_combo)

        self.window_sec_spin = QDoubleSpinBox(group)
        self.window_sec_spin.setRange(1.0, 30.0)
        self.window_sec_spin.setSingleStep(0.5)
        self.window_sec_spin.setSuffix(" 秒")
        form.addRow("手动锚点搜索窗口:", self.window_sec_spin)

        self.import_margin_spin = QDoubleSpinBox(group)
        self.import_margin_spin.setRange(0.5, 15.0)
        self.import_margin_spin.setSingleStep(0.5)
        self.import_margin_spin.setSuffix(" 秒")
        form.addRow("粗轴 ASS 扩展边距:", self.import_margin_spin)

        self.save_hard_samples_cb = QCheckBox("保存人工校准后的难例真值样本 (save_hard_samples)", group)
        form.addRow("", self.save_hard_samples_cb)

        vbox.addWidget(group)

        # Autosave group
        as_group = QGroupBox("工程自动保存（类 Aegisub）", page)
        as_form = QFormLayout(as_group)

        self.autosave_enabled_cb = QCheckBox("启用定时自动保存（同时备份 .sta.json 与 .ass）", as_group)
        as_form.addRow("", self.autosave_enabled_cb)

        self.autosave_interval_spin = QSpinBox(as_group)
        self.autosave_interval_spin.setRange(10, 600)
        self.autosave_interval_spin.setSingleStep(10)
        self.autosave_interval_spin.setSuffix(" 秒")
        as_form.addRow("自动保存间隔:", self.autosave_interval_spin)

        self.autosave_max_backups_spin = QSpinBox(as_group)
        self.autosave_max_backups_spin.setRange(1, 50)
        self.autosave_max_backups_spin.setSuffix(" 份")
        as_form.addRow("最多保留备份:", self.autosave_max_backups_spin)

        dir_row = QHBoxLayout()
        self.autosave_dir_edit = QLineEdit(as_group)
        self.autosave_dir_edit.setPlaceholderText("autosave")
        self.open_autosave_dir_btn = QPushButton("打开目录", as_group)
        self.open_autosave_dir_btn.clicked.connect(self._on_open_autosave_dir)
        dir_row.addWidget(self.autosave_dir_edit, 1)
        dir_row.addWidget(self.open_autosave_dir_btn)
        as_form.addRow("自动保存目录:", dir_row)

        vbox.addWidget(as_group)
        vbox.addStretch(1)
        self.tabs.addTab(page, "对帧与自动保存")

    def _build_api_prompt_tab(self) -> None:
        page = QWidget(self)
        vbox = QVBoxLayout(page)
        vbox.setSpacing(8)

        # OpenAI-compatible BYOK settings
        conn_group = QGroupBox("OpenAI 兼容 VLM API（BYOK）", page)
        conn_form = QFormLayout(conn_group)

        self.api_base_url_edit = QLineEdit(conn_group)
        self.api_base_url_edit.setPlaceholderText("https://dashscope.aliyuncs.com/compatible-mode/v1")
        conn_form.addRow("Base URL:", self.api_base_url_edit)

        key_row = QHBoxLayout()
        self.api_key_edit = QLineEdit(conn_group)
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("sk-...")
        self.api_key_toggle_btn = QPushButton("显示", conn_group)
        self.api_key_toggle_btn.setCheckable(True)
        self.api_key_toggle_btn.setFixedWidth(56)
        self.api_key_toggle_btn.toggled.connect(self._on_toggle_api_key_visibility)
        key_row.addWidget(self.api_key_edit, 1)
        key_row.addWidget(self.api_key_toggle_btn)
        conn_form.addRow("API Key:", key_row)

        self.api_model_combo = QComboBox(conn_group)
        self.api_model_combo.setEditable(True)
        self.api_model_combo.addItems(
            [
                "qwen3-vl-flash",
                "glm-4.6v",
                "gemini-2.5-flash-lite",
                "gemini-2.5-flash",
            ]
        )
        conn_form.addRow("Model:", self.api_model_combo)

        test_row = QHBoxLayout()
        self.api_test_btn = QPushButton("测试 API 连接", conn_group)
        self.api_test_btn.clicked.connect(self._on_test_api_clicked)
        self.api_test_status_label = QLabel("未测试", conn_group)
        self.api_test_status_label.setStyleSheet("color: #94A3B8;")
        self.api_test_status_label.setWordWrap(True)
        test_row.addWidget(self.api_test_btn)
        test_row.addWidget(self.api_test_status_label, 1)
        conn_form.addRow("", test_row)
        vbox.addWidget(conn_group)

        # Fixed Prompt Presets Manager
        pr_group = QGroupBox("固定 Prompt 预设（用于 ZIP 导出与 API 翻译）", page)
        pr_vbox = QVBoxLayout(pr_group)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("当前预设:", pr_group))
        self.prompt_preset_combo = QComboBox(pr_group)
        self.prompt_preset_combo.currentIndexChanged.connect(self._on_prompt_preset_selected)
        bar.addWidget(self.prompt_preset_combo, 1)

        self.prompt_new_btn = QPushButton("新建预设", pr_group)
        self.prompt_new_btn.clicked.connect(self._on_new_prompt_preset)
        self.prompt_rename_btn = QPushButton("重命名", pr_group)
        self.prompt_rename_btn.clicked.connect(self._on_rename_prompt_preset)
        self.prompt_delete_btn = QPushButton("删除预设", pr_group)
        self.prompt_delete_btn.clicked.connect(self._on_delete_prompt_preset)

        bar.addWidget(self.prompt_new_btn)
        bar.addWidget(self.prompt_rename_btn)
        bar.addWidget(self.prompt_delete_btn)
        pr_vbox.addLayout(bar)

        self.prompt_text_edit = QPlainTextEdit(pr_group)
        self.prompt_text_edit.setPlaceholderText("输入固定翻译 Prompt，例如：你是日综字幕组翻译……")
        self.prompt_text_edit.textChanged.connect(self._on_prompt_text_edited)
        pr_vbox.addWidget(self.prompt_text_edit, 1)

        vbox.addWidget(pr_group, 1)
        self.tabs.addTab(page, "API 翻译与 Prompt")

    def _on_toggle_api_key_visibility(self, checked: bool) -> None:
        self.api_key_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        )
        self.api_key_toggle_btn.setText("隐藏" if checked else "显示")

    def _load_api_tab_from_draft(self) -> None:
        api = self._draft.api
        self.api_base_url_edit.setText(str(api.base_url))
        self.api_key_edit.setText(str(api.api_key))
        if api.model:
            if self.api_model_combo.findText(api.model) < 0:
                self.api_model_combo.addItem(api.model)
            self.api_model_combo.setCurrentText(api.model)
        else:
            self.api_model_combo.setCurrentText("qwen3-vl-flash")

        self._prompt_presets = [
            PromptPreset(name=p.name, prompt=p.prompt) for p in api.prompt_presets
        ]
        if not self._prompt_presets:
            self._prompt_presets = [PromptPreset(name="默认预设", prompt="")]

        self._refresh_prompt_combo(select_name=api.active_prompt_preset)

    def _refresh_prompt_combo(self, select_name: str = "") -> None:
        self._syncing_prompt = True
        try:
            self.prompt_preset_combo.clear()
            for preset in self._prompt_presets:
                self.prompt_preset_combo.addItem(preset.name)
            idx = self.prompt_preset_combo.findText(select_name)
            if idx < 0:
                idx = 0
            self.prompt_preset_combo.setCurrentIndex(idx)
            self.prompt_text_edit.setPlainText(self._prompt_presets[idx].prompt)
            self.prompt_delete_btn.setEnabled(len(self._prompt_presets) > 1)
        finally:
            self._syncing_prompt = False

    def _on_prompt_preset_selected(self, idx: int) -> None:
        if self._syncing_prompt or not (0 <= idx < len(self._prompt_presets)):
            return
        self._syncing_prompt = True
        try:
            self.prompt_text_edit.setPlainText(self._prompt_presets[idx].prompt)
        finally:
            self._syncing_prompt = False

    def _on_prompt_text_edited(self) -> None:
        if self._syncing_prompt:
            return
        idx = self.prompt_preset_combo.currentIndex()
        if 0 <= idx < len(self._prompt_presets):
            self._prompt_presets[idx].prompt = self.prompt_text_edit.toPlainText()

    def add_prompt_preset(self, name: str, prompt: str = "") -> bool:
        cleaned = name.strip()
        if not cleaned:
            return False
        if any(p.name == cleaned for p in self._prompt_presets):
            return False
        self._prompt_presets.append(PromptPreset(name=cleaned, prompt=prompt))
        self._refresh_prompt_combo(select_name=cleaned)
        return True

    def rename_current_prompt_preset(self, new_name: str) -> bool:
        idx = self.prompt_preset_combo.currentIndex()
        cleaned = new_name.strip()
        if not (0 <= idx < len(self._prompt_presets)) or not cleaned:
            return False
        if any(i != idx and p.name == cleaned for i, p in enumerate(self._prompt_presets)):
            return False
        self._prompt_presets[idx].name = cleaned
        self._refresh_prompt_combo(select_name=cleaned)
        return True

    def delete_current_prompt_preset(self) -> bool:
        if len(self._prompt_presets) <= 1:
            return False
        idx = self.prompt_preset_combo.currentIndex()
        if not (0 <= idx < len(self._prompt_presets)):
            return False
        self._prompt_presets.pop(idx)
        next_name = self._prompt_presets[min(idx, len(self._prompt_presets) - 1)].name
        self._refresh_prompt_combo(select_name=next_name)
        return True

    def _on_new_prompt_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "新建 Prompt 预设", "预设名称:")
        if ok and name.strip():
            if not self.add_prompt_preset(name.strip(), ""):
                QMessageBox.warning(self, "提示", f"预设名称“{name.strip()}”已存在或无效。")

    def _on_rename_prompt_preset(self) -> None:
        idx = self.prompt_preset_combo.currentIndex()
        if not (0 <= idx < len(self._prompt_presets)):
            return
        cur_name = self._prompt_presets[idx].name
        name, ok = QInputDialog.getText(self, "重命名 Prompt 预设", "新名称:", text=cur_name)
        if ok and name.strip() and name.strip() != cur_name:
            if not self.rename_current_prompt_preset(name.strip()):
                QMessageBox.warning(self, "提示", f"预设名称“{name.strip()}”已存在或无效。")

    def _on_delete_prompt_preset(self) -> None:
        if len(self._prompt_presets) <= 1:
            QMessageBox.information(self, "提示", "至少保留一个 Prompt 预设。")
            return
        self.delete_current_prompt_preset()

    def _on_test_api_clicked(self) -> None:
        cfg = self.get_config()
        if _core_test_api_connection is None:
            self.api_test_status_label.setText("✗ API 模块尚未就绪")
            self.api_test_status_label.setStyleSheet("color: #F87171;")
            return
        self.api_test_btn.setEnabled(False)
        self.api_test_status_label.setText("正在测试连接...")
        self.api_test_status_label.setStyleSheet("color: #38BDF8;")
        worker = _ApiTestWorker(cfg.api, self._api_test_signals)
        QThreadPool.globalInstance().start(worker)

    def _on_api_test_finished(self, ok: bool, message: str) -> None:
        self.api_test_btn.setEnabled(True)
        if ok:
            self.api_test_status_label.setText(f"✓ {message}")
            self.api_test_status_label.setStyleSheet("color: #34D399; font-weight: 600;")
        else:
            self.api_test_status_label.setText(f"✗ {message}")
            self.api_test_status_label.setStyleSheet("color: #F87171; font-weight: 600;")

    def _select_combo_data(self, combo: QComboBox, value: str) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _load_from_draft(self) -> None:
        pb = self._draft.playback
        self.default_speed_spin.setValue(float(pb.default_speed))
        self.speed_presets_edit.setText(", ".join(f"{v:g}" for v in pb.speed_presets))
        self.hold_speed_spin.setValue(float(pb.hold_speed))
        self._select_combo_data(self.hold_release_combo, pb.hold_release_action)
        self.dual_backend_cb.setChecked(bool(pb.dual_backend_preview))
        self.preview_cache_mb_spin.setValue(max(64, min(2048, int(pb.preview_cache_mb))))
        self.preview_cache_mb_spin.setEnabled(bool(pb.dual_backend_preview))

        st = self._draft.step
        self._select_combo_data(self.fast_step_mode_combo, st.fast_step_mode)
        self.fast_step_frames_spin.setValue(int(st.fast_step_frames))
        self.fast_step_ms_spin.setValue(int(st.fast_step_ms))
        self._select_combo_data(self.big_step_mode_combo, st.big_step_mode)
        self.big_step_value_spin.setValue(int(st.big_step_value))
        self._update_step_mode_ui()

        al = self._draft.aligner
        self._select_combo_data(self.engine_combo, al.engine)
        self.window_sec_spin.setValue(float(al.window_sec))
        self.import_margin_spin.setValue(float(al.import_margin_sec))
        self.save_hard_samples_cb.setChecked(bool(al.save_hard_samples))

        aus = self._draft.autosave
        self.autosave_enabled_cb.setChecked(bool(aus.enabled))
        self.autosave_interval_spin.setValue(max(10, min(600, int(aus.interval_sec))))
        self.autosave_max_backups_spin.setValue(max(1, min(50, int(aus.max_backups))))
        self.autosave_dir_edit.setText(str(aus.autosave_dir or "autosave"))

        self._load_api_tab_from_draft()
        self._load_keymap_table()

    def _load_keymap_table(self) -> None:
        self._syncing_preset = True
        try:
            preset = self._draft.keymap.active_preset
            idx = self.preset_combo.findData(preset)
            if idx >= 0:
                self.preset_combo.setCurrentIndex(idx)
        finally:
            self._syncing_preset = False

        self._extra_bindings.clear()
        for action_id, (btn1, btn2, btn3) in self._slot_widgets.items():
            slots = [normalize_trigger(t) for t in self._draft.keymap.bindings.get(action_id, []) if t]
            btn1.set_trigger(slots[0] if len(slots) >= 1 else "")
            btn2.set_trigger(slots[1] if len(slots) >= 2 else "")
            btn3.set_trigger(slots[2] if len(slots) >= 3 else "")
            if len(slots) > 3:
                self._extra_bindings[action_id] = slots[3:]

        self.refresh_conflicts()

    def _update_step_mode_ui(self) -> None:
        fast_mode = str(self.fast_step_mode_combo.currentData() or "frames")
        self.fast_step_frames_spin.setEnabled(fast_mode == "frames")
        self.fast_step_ms_spin.setEnabled(fast_mode == "ms")

        big_mode = str(self.big_step_mode_combo.currentData() or "frames")
        self.big_step_value_spin.setSuffix(" 帧" if big_mode == "frames" else " ms")

    def _collect_bindings(self) -> dict[str, list[str]]:
        bindings: dict[str, list[str]] = {}
        for action_id, (btn1, btn2, btn3) in self._slot_widgets.items():
            slots: list[str] = []
            for trig in (
                btn1.trigger(),
                btn2.trigger(),
                btn3.trigger(),
                *self._extra_bindings.get(action_id, []),
            ):
                norm = normalize_trigger(trig)
                if norm and norm not in slots:
                    slots.append(norm)
            bindings[action_id] = slots
        return bindings

    def _on_binding_edited(self, _action_id: str) -> None:
        self._draft.keymap.bindings = self._collect_bindings()
        self.refresh_conflicts()

    def refresh_conflicts(self) -> dict[str, list[str]]:
        """Recompute conflicts via ``find_binding_conflicts`` and highlight conflicting slots."""
        bindings = self._collect_bindings()
        conflicts = find_binding_conflicts(bindings)

        for action_id, (btn1, btn2, btn3) in self._slot_widgets.items():
            for btn in (btn1, btn2, btn3):
                trig = btn.trigger()
                if trig and trig in conflicts:
                    others = [
                        ACTION_LABELS.get(aid, aid)
                        for aid in conflicts[trig]
                        if aid != action_id
                    ]
                    btn.set_conflict(f"冲突: {trig} 同时也绑定到了 {', '.join(others)}")
                else:
                    btn.set_conflict("")

        if conflicts:
            parts = [
                f"{trig} ({' / '.join(ACTION_LABELS.get(a, a) for a in acts)})"
                for trig, acts in conflicts.items()
            ]
            self.conflict_banner.setText("⚠ 检测到热键冲突: " + "；".join(parts))
            self.conflict_banner.setStyleSheet(
                "background-color: #450A0A; color: #FCA5A5; border: 1px solid #EF4444; "
                "border-radius: 4px; padding: 4px 8px; font-weight: 600;"
            )
        else:
            self.conflict_banner.setText("✓ 当前键位无冲突（左键录键支持键盘与滚轮/中键/侧键，右键清空）")
            self.conflict_banner.setStyleSheet(
                "background-color: #052E16; color: #86EFAC; border: 1px solid #16A34A; "
                "border-radius: 4px; padding: 4px 8px;"
            )
        return conflicts

    def get_conflicts(self) -> dict[str, list[str]]:
        return find_binding_conflicts(self._collect_bindings())

    def switch_preset(self, preset_name: str) -> None:
        """Apply a built-in preset to the dialog draft and refresh the keymap table."""
        apply_preset(self._draft, preset_name)
        self._load_keymap_table()

    def _on_preset_combo_changed(self, idx: int) -> None:
        if self._syncing_preset or idx < 0:
            return
        preset_key = self.preset_combo.itemData(idx)
        if isinstance(preset_key, str) and preset_key in KEYMAP_PRESETS:
            self.switch_preset(preset_key)

    def reset_to_defaults(self) -> None:
        self._draft = AppConfig()
        self._load_from_draft()

    def import_preset_from_file(self, path: str | Path) -> None:
        import_keymap_preset(self._draft, path)
        self._load_from_draft()

    def export_preset_to_file(self, path: str | Path) -> None:
        cfg = self.get_config()
        export_keymap_preset(cfg, path)

    def _on_import_preset_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "导入键位预设 JSON", "", "JSON 文件 (*.json);;所有文件 (*)"
        )
        if not path:
            return
        try:
            self.import_preset_from_file(path)
        except Exception as exc:
            QMessageBox.warning(self, "导入失败", f"无法解析预设文件：\n{exc}")

    def _on_export_preset_clicked(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "导出键位预设 JSON", "keymap_preset.json", "JSON 文件 (*.json)"
        )
        if not path:
            return
        try:
            self.export_preset_to_file(path)
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", f"无法写入预设文件：\n{exc}")

    def _parse_speed_presets(self) -> list[float]:
        raw = self.speed_presets_edit.text().replace("，", ",")
        values: list[float] = []
        for token in raw.split(","):
            token = token.strip().rstrip("xX")
            if not token:
                continue
            try:
                val = float(token)
            except ValueError:
                continue
            if 0.1 <= val <= 16.0:
                values.append(val)
        return sorted(set(values)) if values else [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]

    def get_config(self) -> AppConfig:
        """Build a fresh ``AppConfig`` reflecting all current dialog fields."""
        cfg = copy.deepcopy(self._draft)
        cfg.playback.default_speed = float(self.default_speed_spin.value())
        cfg.playback.speed_presets = self._parse_speed_presets()
        cfg.playback.hold_speed = float(self.hold_speed_spin.value())
        cfg.playback.hold_release_action = self.hold_release_combo.currentData() or "restore"
        cfg.playback.dual_backend_preview = self.dual_backend_cb.isChecked()
        cfg.playback.preview_cache_mb = int(self.preview_cache_mb_spin.value())

        cfg.step.fast_step_mode = self.fast_step_mode_combo.currentData() or "frames"
        cfg.step.fast_step_frames = int(self.fast_step_frames_spin.value())
        cfg.step.fast_step_ms = int(self.fast_step_ms_spin.value())
        cfg.step.big_step_mode = self.big_step_mode_combo.currentData() or "frames"
        cfg.step.big_step_value = int(self.big_step_value_spin.value())

        cfg.aligner.engine = self.engine_combo.currentData() or "cv"
        cfg.aligner.window_sec = float(self.window_sec_spin.value())
        cfg.aligner.import_margin_sec = float(self.import_margin_spin.value())
        cfg.aligner.save_hard_samples = self.save_hard_samples_cb.isChecked()

        cfg.autosave.enabled = self.autosave_enabled_cb.isChecked()
        cfg.autosave.interval_sec = int(self.autosave_interval_spin.value())
        cfg.autosave.max_backups = int(self.autosave_max_backups_spin.value())
        cfg.autosave.autosave_dir = self.autosave_dir_edit.text().strip() or "autosave"

        cfg.api.base_url = self.api_base_url_edit.text().strip()
        cfg.api.api_key = self.api_key_edit.text().strip()
        cfg.api.model = self.api_model_combo.currentText().strip()
        cfg.api.prompt_presets = [
            PromptPreset(name=p.name, prompt=p.prompt) for p in self._prompt_presets
        ]
        cfg.api.active_prompt_preset = self.prompt_preset_combo.currentText().strip()

        cfg.keymap.bindings = self._collect_bindings()
        return cfg

    def _on_open_autosave_dir(self) -> None:
        raw_dir = self.autosave_dir_edit.text().strip() or "autosave"
        target = Path(raw_dir)
        target.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.resolve())))

    def apply_to_config(self) -> AppConfig:
        """Commit dialog edits into ``self.config`` and return it."""
        updated = self.get_config()
        self.config.playback = updated.playback
        self.config.step = updated.step
        self.config.aligner = updated.aligner
        self.config.autosave = updated.autosave
        self.config.api = updated.api
        self.config.keymap = updated.keymap
        return self.config

    def accept(self) -> None:
        self.apply_to_config()
        super().accept()
