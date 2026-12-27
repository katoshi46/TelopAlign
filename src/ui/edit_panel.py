"""Single-line timing, style, color swatches, and non-destructive ASS tag editor."""

from __future__ import annotations

import re

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.models import AnchorItem, StyleSpec, quantize_fade_ms
from core.style_ass import merge_controlled_ass_tags

try:
    from core.style_ass import apply_vertical_style_name as _core_apply_vertical_style_name
except ImportError:
    _core_apply_vertical_style_name = None  # type: ignore[assignment]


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


_FLAG_COLORS: dict[str, tuple[str, str]] = {
    "FADE_IN": ("#0EA5E9", "#082F49"),
    "FADE_OUT": ("#8B5CF6", "#2E1065"),
    "ROI_CHECK": ("#F59E0B", "#451A03"),
    "MOVE_SCALE": ("#F43F5E", "#4C0519"),
    "CROSSFADE": ("#EC4899", "#500724"),
}

_FLAG_LABELS: dict[str, str] = {
    "FADE_IN": "渐入",
    "FADE_OUT": "渐出",
    "MOVE_SCALE": "位移/缩放",
    "CROSSFADE": "交叉换字",
    "ROI_CHECK": "待查框",
}

_STATUS_LABELS: dict[str, str] = {
    "PENDING": "待对帧",
    "ALIGNED": "已对帧",
    "DONE": "已完成",
    "ERROR": "出错",
    "OK": "正常",
}

_ASS_TAG_STRIP_RE = re.compile(r"\{[^}]*\}")
_CONTROLLED_TAG_RE = re.compile(
    r"\\(?:an\d+|pos\([^)]*\)|fad\([^)]*\)|1c&H[0-9A-Fa-f]+&?|3c&H[0-9A-Fa-f]+&?)"
)


def ass_bgr_to_qcolor(ass_bgr: str | None) -> QColor:
    """Convert ASS ``&HBBGGRR&`` string to a ``QColor``."""
    if not ass_bgr:
        return QColor("#FFFFFF")
    m = re.search(r"&H([0-9A-Fa-f]{6})&?", ass_bgr)
    if not m:
        return QColor("#FFFFFF")
    hex6 = m.group(1)
    b = int(hex6[0:2], 16)
    g = int(hex6[2:4], 16)
    r = int(hex6[4:6], 16)
    return QColor(r, g, b)


def _fmt_ass_time(ms: int) -> str:
    ms = max(0, int(ms))
    total_cs = round(ms / 10.0)
    cs = total_cs % 100
    total_sec = total_cs // 100
    sec = total_sec % 60
    total_min = total_sec // 60
    minutes = total_min % 60
    hours = total_min // 60
    return f"{hours}:{minutes:02d}:{sec:02d}.{cs:02d}"


def _fallback_merge_controlled_tags(
    text: str,
    style: StyleSpec,
    pos_xy: tuple[float, float] | None = None,
    fade_in_ms: int = 0,
    fade_out_ms: int = 0,
) -> str:
    """Non-destructive fallback when ``core.style_ass.merge_controlled_ass_tags`` is still stubbed."""
    leading_match = re.match(r"^\{([^}]*)\}", text)
    existing_block = leading_match.group(1) if leading_match else ""
    body = text[leading_match.end() :] if leading_match else text

    preserved = _CONTROLLED_TAG_RE.sub("", existing_block)
    new_tags: list[str] = []

    if style.use_pos:
        new_tags.append(f"\\an{int(style.an)}")
        if pos_xy is not None:
            new_tags.append(f"\\pos({pos_xy[0]:.0f},{pos_xy[1]:.0f})")
    if style.use_fad:
        fi = quantize_fade_ms(fade_in_ms, min_positive=fade_in_ms > 0)
        fo = quantize_fade_ms(fade_out_ms, min_positive=fade_out_ms > 0)
        if fi > 0 or fo > 0:
            new_tags.append(f"\\fad({fi},{fo})")
    if style.use_color:
        if style.fill_bgr:
            new_tags.append(f"\\1c{style.fill_bgr}")
        if style.border_bgr:
            new_tags.append(f"\\3c{style.border_bgr}")

    combined = "".join(new_tags) + preserved
    return f"{{{combined}}}{body}" if combined else body


def _safe_merge_tags(
    text: str,
    style: StyleSpec,
    pos_xy: tuple[float, float] | None,
    fade_in_ms: int,
    fade_out_ms: int,
) -> str:
    try:
        return merge_controlled_ass_tags(
            text,
            style,
            pos_xy=pos_xy,
            fade_in_ms=fade_in_ms,
            fade_out_ms=fade_out_ms,
        )
    except NotImplementedError:
        return _fallback_merge_controlled_tags(
            text,
            style,
            pos_xy=pos_xy,
            fade_in_ms=fade_in_ms,
            fade_out_ms=fade_out_ms,
        )


class _ColorSwatchButton(QPushButton):
    """Clickable color chip: left-click picks fill color, right-click picks border color."""

    color_chosen = Signal(str, str)  # (role, ass_bgr)

    def __init__(self, ass_bgr: str = "&HFFFFFF&", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ass_bgr = ass_bgr
        self.setFixedSize(24, 22)
        self.set_color(ass_bgr)

    def set_color(self, ass_bgr: str) -> None:
        self.ass_bgr = ass_bgr
        qcol = ass_bgr_to_qcolor(ass_bgr)
        self.setStyleSheet(
            f"QPushButton {{ background-color: {qcol.name()}; border: 1px solid #94A3B8; "
            f"border-radius: 3px; }} QPushButton:hover {{ border: 2px solid #38BDF8; }}"
        )
        self.setToolTip(f"{ass_bgr}\n左键设为字色 (\\1c) | 右键设为描边色 (\\3c)")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.color_chosen.emit("fill", self.ass_bgr)
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.color_chosen.emit("border", self.ass_bgr)
            event.accept()
            return
        super().mousePressEvent(event)


class EditPanel(QWidget):
    """Single-line editor synced with selected AnchorItem and controlled ASS tags."""

    item_modified = Signal(str)
    about_to_modify = Signal(str)
    eyedropper_toggled = Signal(bool)
    style_tags_changed = Signal(str)
    batch_controlled_tag_toggled = Signal(str, bool)
    delete_requested = Signal(str)
    jump_start_requested = Signal()
    jump_end_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(180)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)
        self._item: AnchorItem | None = None
        self._batch_item_ids: list[str] = []
        self._play_res_x: int = 1920
        self._play_res_y: int = 1080
        self._syncing: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)
        root.setSpacing(6)

        # Row 1: Timing readout + Style selector + Flag badges
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self.timing_label = QLabel("开始: -- | 结束: -- | 帧: --")
        self.timing_label.setStyleSheet(
            "font-family: Consolas, monospace; color: #E2E8F0; font-weight: 600;"
        )
        row1.addWidget(self.timing_label)

        row1.addWidget(QLabel("样式:", self))
        self.style_combo = QComboBox(self)
        self.style_combo.setEditable(True)
        self.style_combo.addItems(["屏字", "屏字 - 竖", "Screen", "Sign", "Title", "Default"])
        self.style_combo.setMinimumWidth(96)
        self.style_combo.currentTextChanged.connect(self._on_style_name_changed)
        row1.addWidget(self.style_combo)

        self.flags_container = QHBoxLayout()
        self.flags_container.setSpacing(4)
        row1.addLayout(self.flags_container)
        row1.addStretch(1)

        self.delete_btn = QPushButton("删除当前条", self)
        self.delete_btn.setEnabled(False)
        self.delete_btn.setStyleSheet(
            "QPushButton { padding: 2px 8px; color: #FCA5A5; border-color: #7F1D1D; }"
            "QPushButton:hover { background-color: #7F1D1D; color: #FFFFFF; border-color: #EF4444; }"
            "QPushButton:disabled { color: #475569; border-color: #1E293B; }"
        )
        self.delete_btn.clicked.connect(self._on_delete_clicked)
        row1.addWidget(self.delete_btn)
        root.addLayout(row1)

        # Row 2: Controlled Tag toggles (\pos, \fad, 颜色) + \an + \bord
        row2 = QHBoxLayout()
        row2.setSpacing(10)
        row2.addWidget(QLabel("受控 Tag:", self))

        self.use_pos_cb = QCheckBox("\\pos", self)
        self.use_pos_cb.setTristate(False)
        self.use_pos_cb.setChecked(True)
        self.use_pos_cb.checkStateChanged.connect(
            lambda _st: self._on_controlled_checkbox_changed("use_pos", self.use_pos_cb)
        )

        self.use_fad_cb = QCheckBox("\\fad", self)
        self.use_fad_cb.setTristate(False)
        self.use_fad_cb.setChecked(True)
        self.use_fad_cb.checkStateChanged.connect(
            lambda _st: self._on_controlled_checkbox_changed("use_fad", self.use_fad_cb)
        )

        self.use_color_cb = QCheckBox("颜色", self)
        self.use_color_cb.setTristate(False)
        self.use_color_cb.setChecked(True)
        self.use_color_cb.checkStateChanged.connect(
            lambda _st: self._on_controlled_checkbox_changed("use_color", self.use_color_cb)
        )

        row2.addWidget(self.use_pos_cb)
        row2.addWidget(self.use_fad_cb)
        row2.addWidget(self.use_color_cb)

        self.batch_hint_label = QLabel("", self)
        self.batch_hint_label.setStyleSheet(
            "background-color: #082F49; color: #38BDF8; border: 1px solid #0284C7; "
            "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 700;"
        )
        self.batch_hint_label.hide()
        row2.addWidget(self.batch_hint_label)

        row2.addWidget(QLabel("\\an:", self))
        self.an_spin = QSpinBox(self)
        self.an_spin.setRange(1, 9)
        self.an_spin.setValue(5)
        self.an_spin.setFixedWidth(48)
        self.an_spin.valueChanged.connect(self._on_controlled_option_changed)
        row2.addWidget(self.an_spin)

        self.vertical_check = QCheckBox("竖排", self)
        self.vertical_check.setToolTip("纵向竖排标记（自动切换样式为 屏字 - 竖）")
        self.vertical_check.toggled.connect(self._on_vertical_toggled)
        row2.addWidget(self.vertical_check)

        row2.addStretch(1)

        self.jump_start_btn = QPushButton("首帧 (Ctrl+1)", self)
        self.jump_start_btn.setEnabled(False)
        self.jump_start_btn.setStyleSheet("padding: 2px 8px;")
        self.jump_start_btn.clicked.connect(self.jump_start_requested)
        row2.addWidget(self.jump_start_btn)

        self.jump_end_btn = QPushButton("尾帧 (Ctrl+4)", self)
        self.jump_end_btn.setEnabled(False)
        self.jump_end_btn.setStyleSheet("padding: 2px 8px;")
        self.jump_end_btn.clicked.connect(self.jump_end_requested)
        row2.addWidget(self.jump_end_btn)

        root.addLayout(row2)

        # Row 3: Active Fill/Border preview + Candidate swatches + Eyedropper toggle
        row3 = QHBoxLayout()
        row3.setSpacing(8)

        self.fill_chip = QLabel("字色 \\1c", self)
        self.fill_chip.setFixedHeight(22)
        self.border_chip = QLabel("描边 \\3c", self)
        self.border_chip.setFixedHeight(22)
        row3.addWidget(self.fill_chip)
        row3.addWidget(self.border_chip)

        row3.addWidget(QLabel("候选色:", self))
        self.swatch_buttons: list[_ColorSwatchButton] = []
        self._swatch_layout = QHBoxLayout()
        self._swatch_layout.setSpacing(4)
        for default_col in ("&HFFFFFF&", "&H000000&", "&H22D3EE&", "&H3B82F6&"):
            btn = _ColorSwatchButton(default_col, self)
            btn.color_chosen.connect(self.apply_picked_color)
            self.swatch_buttons.append(btn)
            self._swatch_layout.addWidget(btn)
        row3.addLayout(self._swatch_layout)

        row3.addStretch(1)
        self.eyedropper_btn = QPushButton("吸管取色 (左字/右描边)", self)
        self.eyedropper_btn.setCheckable(True)
        self.eyedropper_btn.toggled.connect(self.eyedropper_toggled)
        row3.addWidget(self.eyedropper_btn)
        root.addLayout(row3)

        # Row 4: Raw ASS Text box
        self.text_edit = QPlainTextEdit(self)
        self.text_edit.setPlaceholderText(r"在此编辑单行 ASS 文本，例如：{\an5\pos(960,860)\fad(250,150)}示例屏字")
        self.text_edit.setStyleSheet(
            "QPlainTextEdit { font-family: Consolas, 'Microsoft YaHei UI', monospace; font-size: 12px; }"
        )
        self.text_edit.textChanged.connect(self._on_raw_text_changed)
        root.addWidget(self.text_edit, 1)

        self._update_active_color_chips(None, None)

    def current_item(self) -> AnchorItem | None:
        return self._item

    def set_eyedropper_checked(self, checked: bool) -> None:
        self.eyedropper_btn.blockSignals(True)
        self.eyedropper_btn.setChecked(bool(checked))
        self.eyedropper_btn.blockSignals(False)

    def _clear_flags(self) -> None:
        while self.flags_container.count():
            child = self.flags_container.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

    def _render_flags(self, flags: list[str], status: str, *, is_vertical: bool = False) -> None:
        self._clear_flags()
        if is_vertical:
            vlbl = QLabel("竖排", self)
            vlbl.setStyleSheet(
                "background-color: #2E1065; color: #C4B5FD; border: 1px solid #A78BFA; "
                "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 700;"
            )
            self.flags_container.addWidget(vlbl)
        if not flags:
            if status in ("ALIGNED", "DONE"):
                badge_text = "正常"
            else:
                badge_text = _STATUS_LABELS.get(status, status)
            lbl = QLabel(badge_text, self)
            lbl.setStyleSheet(
                "background-color: #1E293B; color: #94A3B8; border: 1px solid #334155; "
                "border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 600;"
            )
            self.flags_container.addWidget(lbl)
            return

        for flag in flags:
            fg, bg = _FLAG_COLORS.get(flag, ("#E2E8F0", "#334155"))
            label_text = _FLAG_LABELS.get(flag, flag)
            lbl = QLabel(label_text, self)
            lbl.setStyleSheet(
                f"background-color: {bg}; color: {fg}; border: 1px solid {fg}; "
                f"border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 700;"
            )
            self.flags_container.addWidget(lbl)

    def _update_active_color_chips(self, fill_bgr: str | None, border_bgr: str | None) -> None:
        f_col = ass_bgr_to_qcolor(fill_bgr or "&HFFFFFF&")
        b_col = ass_bgr_to_qcolor(border_bgr or "&H000000&")
        f_txt = "#0F172A" if f_col.lightness() > 140 else "#F8FAFC"
        b_txt = "#0F172A" if b_col.lightness() > 140 else "#F8FAFC"
        self.fill_chip.setText(f" \\1c {fill_bgr or '自动'} ")
        self.fill_chip.setStyleSheet(
            f"background-color: {f_col.name()}; color: {f_txt}; border: 1px solid #64748B; "
            f"border-radius: 3px; font-family: Consolas, monospace; font-size: 10px;"
        )
        self.border_chip.setText(f" \\3c {border_bgr or '自动'} ")
        self.border_chip.setStyleSheet(
            f"background-color: {b_col.name()}; color: {b_txt}; border: 1px solid #64748B; "
            f"border-radius: 3px; font-family: Consolas, monospace; font-size: 10px;"
        )

    def _compute_pos_xy(self, item: AnchorItem) -> tuple[float, float] | None:
        if item.roi_norm is not None:
            rx, ry, rw, rh = item.roi_norm
            return ((rx + rw * 0.5) * self._play_res_x, (ry + rh * 0.5) * self._play_res_y)
        if item.pos_hint_norm is not None:
            return (
                item.pos_hint_norm[0] * self._play_res_x,
                item.pos_hint_norm[1] * self._play_res_y,
            )
        return None

    def set_batch_selection(self, items: list[AnchorItem]) -> None:
        """Show multi-selection batch hint and sync tristate controlled-tag checkboxes."""
        if len(items) <= 1:
            self._batch_item_ids = []
            self.batch_hint_label.hide()
            return
        self._batch_item_ids = [it.id for it in items]
        self.batch_hint_label.setText(f"批量: 已选 {len(items)} 条")
        self.batch_hint_label.show()

        self._syncing = True
        try:
            for cb, attr in (
                (self.use_pos_cb, "use_pos"),
                (self.use_fad_cb, "use_fad"),
                (self.use_color_cb, "use_color"),
            ):
                vals = {bool(getattr(it.style, attr)) for it in items}
                if vals == {True}:
                    cb.setCheckState(Qt.CheckState.Checked)
                elif vals == {False}:
                    cb.setCheckState(Qt.CheckState.Unchecked)
                else:
                    cb.setCheckState(Qt.CheckState.PartiallyChecked)
        finally:
            self._syncing = False

    def load_item(
        self,
        item: AnchorItem | None,
        play_res_x: int = 1920,
        play_res_y: int = 1080,
    ) -> None:
        """Populate editor widgets from ``item`` without emitting spurious modification signals."""
        self._syncing = True
        self._item = item
        self._play_res_x = max(1, int(play_res_x))
        self._play_res_y = max(1, int(play_res_y))

        try:
            if item is None:
                self.timing_label.setText("开始: -- | 结束: -- | 帧: --")
                self._clear_flags()
                self.text_edit.setPlainText("")
                self._update_active_color_chips(None, None)
                self.delete_btn.setEnabled(False)
                self.jump_start_btn.setEnabled(False)
                self.jump_end_btn.setEnabled(False)
                return

            self.delete_btn.setEnabled(True)
            has_timing = not (item.roi_norm is None and item.source == "manual" and item.align_result is None)
            self.jump_start_btn.setEnabled(has_timing)
            self.jump_end_btn.setEnabled(has_timing)

            style_raw = item.ass_meta.style or "屏字"
            is_vert = bool(
                getattr(item.style, "is_vertical", False)
                or style_raw.endswith(" - 竖")
                or style_raw.endswith("-V")
            )
            if item.align_result is not None:
                ar = item.align_result
                dur_frames = max(1, ar.end_frame - ar.start_frame + 1)
                self.timing_label.setText(
                    f"{_fmt_ass_time(ar.start_ms)} → {_fmt_ass_time(ar.end_ms)} | "
                    f"{ar.start_frame}-{ar.end_frame} ({dur_frames}f)"
                )
                self._render_flags(list(ar.flags), item.status, is_vertical=is_vert)
            elif item.rough_start_ms is not None and item.rough_end_ms is not None:
                self.timing_label.setText(
                    f"粗轴: {_fmt_ass_time(item.rough_start_ms)} → {_fmt_ass_time(item.rough_end_ms)}"
                )
                self._render_flags([], item.status, is_vertical=is_vert)
            elif item.roi_norm is None and item.source == "manual":
                self.timing_label.setText("待框选（请在视频上拖框自动填入）")
                self._render_flags([], "待框选", is_vertical=False)
            else:
                self.timing_label.setText(
                    f"锚点帧: {item.anchor_frame} ({_fmt_ass_time(item.anchor_pts_ms)})"
                )
                self._render_flags([], item.status, is_vertical=is_vert)

            style_name = item.ass_meta.style or "屏字"
            if self.style_combo.findText(style_name) < 0:
                self.style_combo.addItem(style_name)
            self.style_combo.setCurrentText(style_name)

            self.use_pos_cb.setChecked(bool(item.style.use_pos))
            self.use_fad_cb.setChecked(bool(item.style.use_fad))
            self.use_color_cb.setChecked(bool(item.style.use_color))
            self.an_spin.setValue(max(1, min(9, int(item.style.an))))
            self.vertical_check.setChecked(is_vert)
            self._update_active_color_chips(item.style.fill_bgr, item.style.border_bgr)

            candidates = list(item.style.candidate_colors_bgr)
            defaults = ["&HFFFFFF&", "&H000000&", "&H22D3EE&", "&H3B82F6&"]
            for i, btn in enumerate(self.swatch_buttons):
                col = candidates[i] if i < len(candidates) else defaults[i]
                btn.set_color(col)

            display_text = item.ass_text or item.zh_text or item.raw_text
            self.text_edit.setPlainText(display_text)
        finally:
            self._syncing = False

    def _is_blank_item(self, item: AnchorItem) -> bool:
        plain_ass = _ASS_TAG_STRIP_RE.sub("", item.ass_text or "").strip()
        return (
            item.source == "manual"
            and item.roi_norm is None
            and item.align_result is None
            and not (plain_ass or (item.zh_text or "").strip() or (item.raw_text or "").strip())
        )

    def refresh_controlled_tags(self) -> None:
        """Non-destructively rebuild controlled ASS tags while keeping manual tags intact."""
        if self._item is None:
            return
        item = self._item
        if self._is_blank_item(item):
            self._syncing = True
            try:
                item.ass_text = ""
                if self.text_edit.toPlainText():
                    self.text_edit.setPlainText("")
            finally:
                self._syncing = False
            return
        pos_xy = self._compute_pos_xy(item)
        fade_in = item.align_result.fade_in_ms if item.align_result is not None else 0
        fade_out = item.align_result.fade_out_ms if item.align_result is not None else 0

        base_text = self.text_edit.toPlainText() or item.ass_text or item.zh_text or item.raw_text
        merged = _safe_merge_tags(base_text, item.style, pos_xy, fade_in, fade_out)

        self._syncing = True
        try:
            item.ass_text = merged
            self.text_edit.setPlainText(merged)
        finally:
            self._syncing = False

        self.style_tags_changed.emit(item.id)
        self.item_modified.emit(item.id)

    def apply_picked_color(self, role: str, ass_bgr: str) -> None:
        """Apply a fill (``\\1c``) or border (``\\3c``) color picked from swatches or eyedropper."""
        if self._item is None:
            return
        if role not in ("fill", "border"):
            return
        self.about_to_modify.emit(self._item.id)
        if role == "fill":
            self._item.style.fill_bgr = ass_bgr
        else:
            self._item.style.border_bgr = ass_bgr

        if ass_bgr not in self._item.style.candidate_colors_bgr:
            self._item.style.candidate_colors_bgr.insert(0, ass_bgr)
            self._item.style.candidate_colors_bgr = self._item.style.candidate_colors_bgr[:4]

        self._update_active_color_chips(self._item.style.fill_bgr, self._item.style.border_bgr)
        self.refresh_controlled_tags()

    def _on_vertical_toggled(self, checked: bool) -> None:
        if self._syncing or self._item is None:
            return
        self.about_to_modify.emit(self._item.id)
        is_vert = bool(checked)
        if hasattr(self._item.style, "is_vertical"):
            self._item.style.is_vertical = is_vert
        new_style = _apply_vertical_style(self._item.ass_meta.style or "屏字", is_vert)
        self._item.ass_meta.style = new_style
        self._syncing = True
        try:
            if self.style_combo.findText(new_style) < 0:
                self.style_combo.addItem(new_style)
            self.style_combo.setCurrentText(new_style)
            flags = list(self._item.align_result.flags) if self._item.align_result else []
            self._render_flags(flags, self._item.status, is_vertical=is_vert)
        finally:
            self._syncing = False
        self.item_modified.emit(self._item.id)

    def _on_style_name_changed(self, text: str) -> None:
        if self._syncing or self._item is None:
            return
        self.about_to_modify.emit(self._item.id)
        style_name = text.strip() or "屏字"
        self._item.ass_meta.style = style_name
        is_vert = style_name.endswith(" - 竖") or style_name.endswith("-V")
        if hasattr(self._item.style, "is_vertical"):
            self._item.style.is_vertical = is_vert
        self._syncing = True
        try:
            self.vertical_check.setChecked(is_vert)
            flags = list(self._item.align_result.flags) if self._item.align_result else []
            self._render_flags(flags, self._item.status, is_vertical=is_vert)
        finally:
            self._syncing = False
        self.item_modified.emit(self._item.id)

    def _on_controlled_checkbox_changed(self, field_name: str, cb: QCheckBox) -> None:
        if self._syncing:
            return
        checked = cb.checkState() == Qt.CheckState.Checked
        if len(self._batch_item_ids) > 1:
            self.batch_controlled_tag_toggled.emit(field_name, checked)
            return
        self._on_controlled_option_changed()

    def _on_controlled_option_changed(self, *_args) -> None:
        if self._syncing or self._item is None:
            return
        self.about_to_modify.emit(self._item.id)
        self._item.style.use_pos = self.use_pos_cb.isChecked()
        self._item.style.use_fad = self.use_fad_cb.isChecked()
        self._item.style.use_color = self.use_color_cb.isChecked()
        self._item.style.an = int(self.an_spin.value())
        self.refresh_controlled_tags()

    def _on_raw_text_changed(self) -> None:
        if self._syncing or self._item is None:
            return
        self.about_to_modify.emit(self._item.id)
        raw = self.text_edit.toPlainText()
        self._item.ass_text = raw
        plain = re.sub(r"\{[^}]*\}", "", raw).strip()
        if plain:
            self._item.zh_text = plain
        self.item_modified.emit(self._item.id)

    def _on_delete_clicked(self) -> None:
        if self._item is not None:
            self.delete_requested.emit(self._item.id)

    def build_context_menu(self) -> QMenu:
        menu = QMenu(self)
        act_del = menu.addAction("删除当前屏字")
        act_del.setEnabled(self._item is not None)
        act_del.triggered.connect(self._on_delete_clicked)
        return menu

    def _show_context_menu(self, pos: QPoint) -> None:
        menu = self.build_context_menu()
        menu.exec(self.mapToGlobal(pos))
