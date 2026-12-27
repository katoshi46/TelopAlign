"""Aegisub-style bottom subtitle grid with flag filtering, .ass drag/drop, and Dialogue: clipboard sync."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QItemSelectionModel, QPoint, Qt, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QFontMetrics, QKeyEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.models import AnchorItem
from core.style_ass import format_dialogue_line

_HEADERS = ["#", "状态标记", "开始时间", "结束时间", "帧区间", "样式", "文本"]
_MIN_COL_WIDTHS = (52, 96, 96, 96, 88, 96)
_ASS_TAG_STRIP_RE = re.compile(r"\{[^}]*\}")
_REVIEW_FLAGS = frozenset({"FADE_IN", "FADE_OUT", "MOVE_SCALE", "CROSSFADE", "ROI_CHECK"})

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


def format_flag_label(flag: str) -> str:
    return _FLAG_LABELS.get(flag, flag)


def is_vertical_style_name(style_name: str) -> bool:
    s = (style_name or "").strip()
    return s.endswith(" - 竖") or s.endswith("-V")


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


def _fallback_format_dialogue(item: AnchorItem) -> str:
    if item.align_result is not None:
        start_ms = item.align_result.start_ms
        end_ms = item.align_result.end_ms
    else:
        start_ms = item.rough_start_ms if item.rough_start_ms is not None else item.anchor_pts_ms
        end_ms = item.rough_end_ms if item.rough_end_ms is not None else start_ms + 2000
    m = item.ass_meta
    text = (item.ass_text or item.zh_text or item.raw_text).replace("\r\n", "\\N").replace("\n", "\\N")
    return (
        f"Dialogue: {m.layer},{_fmt_ass_time(start_ms)},{_fmt_ass_time(end_ms)},"
        f"{m.style},{m.name},{m.margin_l},{m.margin_r},{m.margin_v},{m.effect},{text}"
    )


def _safe_format_dialogue(item: AnchorItem, play_res_x: int, play_res_y: int) -> str:
    try:
        return format_dialogue_line(item, play_res_x=play_res_x, play_res_y=play_res_y)
    except NotImplementedError:
        return _fallback_format_dialogue(item)


def is_blank_placeholder(item: AnchorItem) -> bool:
    """Return True if ``item`` is an unboxed empty Aegisub-style placeholder row."""
    plain_ass = _ASS_TAG_STRIP_RE.sub("", item.ass_text or "").strip()
    plain_zh = (item.zh_text or "").strip()
    plain_raw = (item.raw_text or "").strip()
    return (
        item.source == "manual"
        and item.roi_norm is None
        and item.align_result is None
        and not (plain_ass or plain_zh or plain_raw)
    )


def item_needs_review(item: AnchorItem) -> bool:
    """Return True if ``item`` carries any review/fade/anomaly flag or error status."""
    if is_blank_placeholder(item):
        return False
    if item.status == "ERROR":
        return True
    if item.align_result is not None:
        return any(flag in _REVIEW_FLAGS for flag in item.align_result.flags)
    return False


_VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".mov", ".avi", ".webm", ".ts", ".m4v", ".flv"})


def _is_project_path(path: str) -> bool:
    low = (path or "").lower()
    return low.endswith(".sta.json") or low.endswith(".json")


class _SubtitleTable(QTableWidget):
    """QTableWidget supporting Ctrl+C Dialogue export, Ctrl+V ASS paste, Delete, and file drops."""

    copy_requested = Signal()
    paste_requested = Signal()
    delete_key_pressed = Signal()
    ass_file_dropped = Signal(str)
    ass_text_dropped = Signal(str)
    project_file_dropped = Signal(str)
    video_file_dropped = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(0, len(_HEADERS), parent)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_requested.emit()
            event.accept()
            return
        if event.matches(QKeySequence.StandardKey.Paste):
            self.paste_requested.emit()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Delete:
            self.delete_key_pressed.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        md = event.mimeData()
        if md.hasUrls():
            for url in md.urls():
                local = url.toLocalFile()
                suffix = Path(local).suffix.lower()
                if suffix == ".ass" or _is_project_path(local) or suffix in _VIDEO_EXTENSIONS:
                    event.acceptProposedAction()
                    return
        if md.hasText() and ("Dialogue:" in md.text() or "[Events]" in md.text()):
            event.acceptProposedAction()
            return
        event.ignore()

    def dragMoveEvent(self, event) -> None:
        event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        md = event.mimeData()
        if md.hasUrls():
            for url in md.urls():
                local = url.toLocalFile()
                suffix = Path(local).suffix.lower()
                if _is_project_path(local):
                    self.project_file_dropped.emit(local)
                    event.acceptProposedAction()
                    return
                if suffix == ".ass":
                    self.ass_file_dropped.emit(local)
                    event.acceptProposedAction()
                    return
                if suffix in _VIDEO_EXTENSIONS:
                    self.video_file_dropped.emit(local)
                    event.acceptProposedAction()
                    return
        if md.hasText():
            text = md.text()
            if text.strip():
                self.ass_text_dropped.emit(text)
                event.acceptProposedAction()
                return
        event.ignore()


class SubtitleGrid(QWidget):
    """Aegisub-style bottom subtitle table with review filter, drag/drop, and clipboard sync."""

    item_selected = Signal(str)
    selection_changed = Signal(list)
    batch_tag_toggle_requested = Signal(list, str, bool)
    ass_text_imported = Signal(str)
    ass_file_dropped = Signal(str)
    project_file_dropped = Signal(str)
    video_file_dropped = Signal(str)
    dialogue_copied = Signal(str)
    filter_changed = Signal(str)
    delete_requested = Signal(list)
    locate_requested = Signal(str)
    realign_requested = Signal(str)
    clear_all_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(160)
        self.setAcceptDrops(True)

        self._items: list[AnchorItem] = []
        self._visible_items: list[AnchorItem] = []
        self._filter_mode: str = "all"  # "all" | "needs_review"
        self._play_res_x: int = 1920
        self._play_res_y: int = 1080
        self._suppress_select: bool = False
        self._last_emitted_single_id: str | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Filter & quick-action bar
        bar = QHBoxLayout()
        bar.setContentsMargins(2, 0, 2, 0)
        bar.setSpacing(6)

        self.filter_all_btn = QPushButton("全部", self)
        self.filter_all_btn.setCheckable(True)
        self.filter_all_btn.setChecked(True)

        self.filter_review_btn = QPushButton("需复核 [待查框/渐入渐出]", self)
        self.filter_review_btn.setCheckable(True)

        self._filter_group = QButtonGroup(self)
        self._filter_group.setExclusive(True)
        self._filter_group.addButton(self.filter_all_btn)
        self._filter_group.addButton(self.filter_review_btn)

        self.filter_all_btn.clicked.connect(lambda: self.set_filter("all"))
        self.filter_review_btn.clicked.connect(lambda: self.set_filter("needs_review"))

        self.count_label = QLabel("共 0 条 | 需复核 0 条", self)
        self.count_label.setStyleSheet("color: #94A3B8; font-size: 11px;")

        self.select_all_btn = QPushButton("全选", self)
        self.select_all_btn.clicked.connect(self.select_all_rows)

        self.paste_btn = QPushButton("粘贴 ASS (Ctrl+V)", self)
        self.paste_btn.clicked.connect(self.paste_clipboard_ass)

        self.copy_btn = QPushButton("复制 Dialogue: (Ctrl+C)", self)
        self.copy_btn.clicked.connect(self.copy_selected_dialogue)

        bar.addWidget(self.filter_all_btn)
        bar.addWidget(self.filter_review_btn)
        bar.addWidget(self.count_label)
        bar.addStretch(1)
        bar.addWidget(self.select_all_btn)
        bar.addWidget(self.paste_btn)
        bar.addWidget(self.copy_btn)
        layout.addLayout(bar)

        # Table
        self.table = _SubtitleTable(self)
        self.table.setHorizontalHeaderLabels(_HEADERS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._show_context_menu)

        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(44)
        header.setStretchLastSection(True)
        for col in range(6):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self._fit_fixed_columns()

        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.cellClicked.connect(self._on_cell_clicked)
        self.table.copy_requested.connect(self.copy_selected_dialogue)
        self.table.paste_requested.connect(self.paste_clipboard_ass)
        self.table.delete_key_pressed.connect(self._emit_delete_selected)
        self.table.ass_file_dropped.connect(self._on_ass_file_dropped)
        self.table.ass_text_dropped.connect(self.ass_text_imported)
        self.table.project_file_dropped.connect(self.project_file_dropped)
        self.table.video_file_dropped.connect(self.video_file_dropped)
        layout.addWidget(self.table, 1)

    @property
    def filter_mode(self) -> str:
        return self._filter_mode

    def set_items(
        self,
        items: list[AnchorItem],
        play_res_x: int = 1920,
        play_res_y: int = 1080,
    ) -> None:
        self._items = list(items)
        self._play_res_x = max(1, int(play_res_x))
        self._play_res_y = max(1, int(play_res_y))
        self._rebuild_rows(preserve_selection=True)

    def update_item(self, item: AnchorItem) -> None:
        for i, existing in enumerate(self._items):
            if existing.id == item.id:
                self._items[i] = item
                break
        else:
            self._items.append(item)
        self._rebuild_rows(preserve_selection=True)

    def set_filter(self, mode: str) -> None:
        normalized = "needs_review" if mode == "needs_review" else "all"
        if normalized != self._filter_mode:
            self._filter_mode = normalized
            self.filter_changed.emit(normalized)
        self.filter_all_btn.setChecked(normalized == "all")
        self.filter_review_btn.setChecked(normalized == "needs_review")
        self._rebuild_rows(preserve_selection=True)

    def select_item(self, item_id: str) -> None:
        for row, item in enumerate(self._visible_items):
            if item.id == item_id:
                self.table.selectRow(row)
                return

    def select_all_rows(self) -> None:
        """Select every currently visible row in the subtitle grid."""
        self.table.selectAll()
        self.table.setFocus()

    def _fit_fixed_columns(self) -> None:
        """Size columns 0..5 cleanly so #, headers, timestamps, and styles never elide."""
        header = self.table.horizontalHeader()
        header_font = header.font()
        header_font.setBold(True)
        h_fm = QFontMetrics(header_font)
        c_fm = self.table.fontMetrics()

        for col in range(6):
            width = max(_MIN_COL_WIDTHS[col], h_fm.horizontalAdvance(_HEADERS[col]) + 26)
            for row in range(self.table.rowCount()):
                cell = self.table.item(row, col)
                if cell is None:
                    continue
                width = max(width, c_fm.horizontalAdvance(cell.text()) + 24)
            self.table.setColumnWidth(col, width)

    def selected_item_ids(self) -> list[str]:
        rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()})
        return [
            self._visible_items[r].id
            for r in rows
            if 0 <= r < len(self._visible_items)
        ]

    def visible_item_ids(self) -> list[str]:
        return [item.id for item in self._visible_items]

    def _rebuild_rows(self, *, preserve_selection: bool) -> None:
        prev_ids = self.selected_item_ids() if preserve_selection else []
        review_count = sum(1 for it in self._items if item_needs_review(it))
        self.count_label.setText(f"共 {len(self._items)} 条 | 需复核 {review_count} 条")

        if self._filter_mode == "needs_review":
            self._visible_items = [it for it in self._items if item_needs_review(it)]
        else:
            self._visible_items = list(self._items)

        prev_id_set = set(prev_ids)
        self._suppress_select = True
        self._last_emitted_single_id = None
        try:
            self.table.setRowCount(len(self._visible_items))
            for row, item in enumerate(self._visible_items):
                self._populate_row(row, item)
            if prev_id_set:
                sel_model = self.table.selectionModel()
                model = self.table.model()
                first_row: int | None = None
                for row, item in enumerate(self._visible_items):
                    if item.id in prev_id_set:
                        if first_row is None:
                            first_row = row
                        sel_model.select(
                            model.index(row, 0),
                            QItemSelectionModel.SelectionFlag.Select
                            | QItemSelectionModel.SelectionFlag.Rows,
                        )
                if first_row is not None:
                    sel_model.setCurrentIndex(
                        model.index(first_row, 0),
                        QItemSelectionModel.SelectionFlag.NoUpdate,
                    )
            self._fit_fixed_columns()
        finally:
            self._suppress_select = False

    def _populate_row(self, row: int, item: AnchorItem) -> None:
        blank = is_blank_placeholder(item)
        if blank:
            start_str = "--"
            end_str = "--"
            frames_str = "--"
            flag_str = "待框选"
            text_str = ""
        elif item.align_result is not None:
            ar = item.align_result
            start_str = _fmt_ass_time(ar.start_ms)
            end_str = _fmt_ass_time(ar.end_ms)
            frames_str = f"{ar.start_frame}-{ar.end_frame}"
            flag_str = (
                " ".join(format_flag_label(f) for f in ar.flags)
                if ar.flags
                else "正常"
            )
            raw_flags = set(ar.flags)
            text_str = item.ass_text or item.zh_text or item.raw_text
        else:
            start_ms = item.rough_start_ms if item.rough_start_ms is not None else item.anchor_pts_ms
            end_ms = item.rough_end_ms if item.rough_end_ms is not None else start_ms
            start_str = _fmt_ass_time(start_ms)
            end_str = _fmt_ass_time(end_ms) if item.rough_end_ms is not None else "--"
            frames_str = f"@{item.anchor_frame}"
            flag_str = _STATUS_LABELS.get(item.status, item.status)
            raw_flags = set()
            text_str = item.ass_text or item.zh_text or item.raw_text

        style_str = item.ass_meta.style or "屏字"
        is_vert = bool(
            getattr(item.style, "is_vertical", False) or is_vertical_style_name(style_str)
        )
        if is_vert and not blank:
            flag_str = f"{flag_str} [竖排]"

        values = [
            item.id,
            flag_str,
            start_str,
            end_str,
            frames_str,
            style_str,
            text_str,
        ]
        for col, text in enumerate(values):
            cell = QTableWidgetItem(text)
            cell.setData(Qt.ItemDataRole.UserRole, item.id)
            if col in (0, 2, 3, 4, 5):
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if col == 5 and is_vert:
                cell.setForeground(QColor("#C4B5FD"))
            if col == 1:
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if flag_str == "待框选":
                    cell.setForeground(QColor("#60A5FA"))
                elif "ROI_CHECK" in raw_flags or "待查框" in flag_str:
                    cell.setForeground(QColor("#FBBF24"))
                elif (
                    "MOVE_SCALE" in raw_flags
                    or "CROSSFADE" in raw_flags
                    or item.status == "ERROR"
                    or "位移/缩放" in flag_str
                    or "交叉换字" in flag_str
                    or "出错" in flag_str
                ):
                    cell.setForeground(QColor("#FB7185"))
                elif "FADE_IN" in raw_flags or "FADE_OUT" in raw_flags or "渐入" in flag_str or "渐出" in flag_str:
                    cell.setForeground(QColor("#38BDF8"))
                elif is_vert and "正常" in flag_str:
                    cell.setForeground(QColor("#C4B5FD"))
                elif flag_str == "正常":
                    cell.setForeground(QColor("#34D399"))
                else:
                    cell.setForeground(QColor("#94A3B8"))
            self.table.setItem(row, col, cell)

    def _on_selection_changed(self) -> None:
        if self._suppress_select:
            return
        ids = self.selected_item_ids()
        self.selection_changed.emit(ids)
        if len(ids) == 1:
            self._last_emitted_single_id = ids[0]
            self.item_selected.emit(ids[0])
        else:
            self._last_emitted_single_id = None

    def _on_cell_clicked(self, row: int, _col: int) -> None:
        """Allow clicking an already-selected sole row (e.g. #001 after ASS import) to jump video."""
        if self._suppress_select or not (0 <= row < len(self._visible_items)):
            return
        ids = self.selected_item_ids()
        clicked_id = self._visible_items[row].id
        if len(ids) == 1 and ids[0] == clicked_id and self._last_emitted_single_id != clicked_id:
            self._last_emitted_single_id = clicked_id
            self.item_selected.emit(clicked_id)
        elif len(ids) == 1 and ids[0] == clicked_id:
            # Re-click on the same already-selected row explicitly requests seeking again
            self.item_selected.emit(clicked_id)

    def _emit_delete_selected(self) -> None:
        ids = self.selected_item_ids()
        if ids:
            self.delete_requested.emit(ids)

    def build_context_menu(self, pos: QPoint | None = None) -> QMenu:
        """Build right-click context menu for the subtitle table."""
        if pos is not None:
            clicked_item = self.table.itemAt(pos)
            if clicked_item is not None:
                clicked_row = clicked_item.row()
                selected_rows = {idx.row() for idx in self.table.selectionModel().selectedRows()}
                if clicked_row not in selected_rows:
                    self.table.selectRow(clicked_row)

        selected_ids = self.selected_item_ids()
        has_sel = bool(selected_ids)

        menu = QMenu(self)
        act_delete = menu.addAction("删除选中屏字 (Delete)")
        act_delete.setEnabled(has_sel)
        act_delete.triggered.connect(lambda: self.delete_requested.emit(list(selected_ids)))

        act_locate = menu.addAction("定位到该屏字")
        act_locate.setEnabled(has_sel)
        if has_sel:
            first_id = selected_ids[0]
            act_locate.triggered.connect(lambda: self.locate_requested.emit(first_id))

        act_realign = menu.addAction("重新对帧")
        act_realign.setEnabled(has_sel)
        if has_sel:
            first_id = selected_ids[0]
            act_realign.triggered.connect(lambda: self.realign_requested.emit(first_id))

        act_copy = menu.addAction("复制为 Dialogue: (Ctrl+C)")
        act_copy.setEnabled(has_sel)
        act_copy.triggered.connect(self.copy_selected_dialogue)

        batch_menu = menu.addMenu("批量开关受控 Tag")
        batch_menu.setEnabled(has_sel)
        for label, field, enabled in (
            ("开启 \\pos", "use_pos", True),
            ("关闭 \\pos", "use_pos", False),
            ("开启 \\fad", "use_fad", True),
            ("关闭 \\fad", "use_fad", False),
            ("开启 颜色 (\\1c/\\3c)", "use_color", True),
            ("关闭 颜色 (\\1c/\\3c)", "use_color", False),
        ):
            act = batch_menu.addAction(label)
            act.setEnabled(has_sel)
            act.triggered.connect(
                lambda _checked=False, f=field, en=enabled, ids=list(selected_ids): (
                    self.batch_tag_toggle_requested.emit(ids, f, en)
                )
            )

        menu.addSeparator()

        act_clear = menu.addAction("清空全部")
        act_clear.setEnabled(bool(self._items))
        act_clear.triggered.connect(self.clear_all_requested)
        return menu

    def _show_context_menu(self, pos: QPoint) -> None:
        menu = self.build_context_menu(pos)
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def copy_selected_dialogue(self) -> str:
        """Copy selected non-blank rows as standard Aegisub ``Dialogue:`` lines to clipboard."""
        ids = self.selected_item_ids()
        if not ids:
            return ""
        by_id = {it.id: it for it in self._visible_items}
        lines = [
            _safe_format_dialogue(by_id[item_id], self._play_res_x, self._play_res_y)
            for item_id in ids
            if item_id in by_id and not is_blank_placeholder(by_id[item_id])
        ]
        if not lines:
            return ""
        payload = "\n".join(lines)
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(payload)
        self.dialogue_copied.emit(payload)
        return payload

    def paste_clipboard_ass(self) -> str:
        """Read clipboard text and emit ``ass_text_imported`` if non-empty."""
        cb = QApplication.clipboard()
        text = cb.text() if cb is not None else ""
        if text and text.strip():
            self.ass_text_imported.emit(text)
            return text
        return ""

    def _on_ass_file_dropped(self, file_path: str) -> None:
        self.ass_file_dropped.emit(file_path)
        try:
            content = Path(file_path).read_text(encoding="utf-8-sig")
        except OSError:
            return
        if content.strip():
            self.ass_text_imported.emit(content)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        self.table.dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.table.dropEvent(event)
