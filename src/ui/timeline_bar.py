"""Micro-alignment timeline strip with thumbnails, alpha curve, and 4 draggable markers."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from core.models import FADE_STEP_MS, AlignResult, AnchorItem, quantize_fade_ms

_MARKER_NAMES = ("start", "hold_start", "hold_end", "end")

_MARKER_STYLES: dict[str, tuple[QColor, str]] = {
    "start": (QColor("#10B981"), "S"),
    "hold_start": (QColor("#38BDF8"), "HI"),
    "hold_end": (QColor("#F59E0B"), "HO"),
    "end": (QColor("#F43F5E"), "E"),
}


def _fmt_ms(ms: int) -> str:
    ms = max(0, int(ms))
    total_cs = round(ms / 10.0)
    cs = total_cs % 100
    total_sec = total_cs // 100
    sec = total_sec % 60
    total_min = total_sec // 60
    minutes = total_min % 60
    hours = total_min // 60
    return f"{hours}:{minutes:02d}:{sec:02d}.{cs:02d}"


class _TimelineCanvas(QWidget):
    """QPainter canvas for thumbnail slots, alpha_curve, fade zones, and 4 boundary markers."""

    boundaries_changed = Signal(int, int, int, int)
    boundary_drag_started = Signal()
    seek_requested = Signal(int)

    _PAD_LEFT = 36
    _PAD_RIGHT = 14
    _PAD_TOP = 8
    _PAD_BOTTOM = 22
    _THUMB_HEIGHT = 44
    _THUMB_GAP = 6
    _HIT_RADIUS = 8

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(140)
        self.setMouseTracking(True)

        self._alpha_curve: list[float] = []
        self._curve_start_frame: int = 0
        self._fps: float = 23.976
        self._window_start_ms: int = 0
        self._window_end_ms: int = 4000
        self._start_ms: int = 500
        self._hold_start_ms: int = 500
        self._hold_end_ms: int = 3000
        self._end_ms: int = 3000
        self._has_data: bool = False
        self._thumbnails: list[tuple[int, QImage]] = []
        self._dragging_marker: str | None = None
        self._hovered_marker: str | None = None

    def set_data(
        self,
        result: AlignResult | None,
        fps: float = 23.976,
    ) -> None:
        self._fps = max(1.0, float(fps or 23.976))
        if result is None:
            self._has_data = False
            self._alpha_curve = []
            self.update()
            return

        self._has_data = True
        self._alpha_curve = [float(v) for v in result.alpha_curve]
        self._curve_start_frame = int(result.curve_start_frame)
        self._start_ms = int(result.start_ms)
        self._hold_start_ms = max(self._start_ms, int(result.hold_start_ms))
        self._hold_end_ms = max(self._hold_start_ms, int(result.hold_end_ms))
        self._end_ms = max(self._hold_end_ms, int(result.end_ms))

        frame_ms = 1000.0 / self._fps
        span = max(400, self._end_ms - self._start_ms)
        pad = max(int(frame_ms * 8), int(span * 0.18))
        if self._alpha_curve:
            curve_start_ms = int(round(self._curve_start_frame * frame_ms))
            curve_end_ms = int(
                round((self._curve_start_frame + max(1, len(self._alpha_curve) - 1)) * frame_ms)
            )
            self._window_start_ms = min(self._start_ms - pad, curve_start_ms)
            self._window_end_ms = max(self._end_ms + pad, curve_end_ms)
        else:
            self._window_start_ms = max(0, self._start_ms - pad)
            self._window_end_ms = self._end_ms + pad

        if self._window_end_ms <= self._window_start_ms:
            self._window_end_ms = self._window_start_ms + 1000

        self.update()

    def set_boundaries(
        self,
        start_ms: int,
        hold_start_ms: int,
        hold_end_ms: int,
        end_ms: int,
        *,
        emit: bool = False,
    ) -> None:
        s = int(start_ms)
        hs = max(s, int(hold_start_ms))
        he = max(hs, int(hold_end_ms))
        e = max(he, int(end_ms))
        self._start_ms = s
        self._hold_start_ms = hs
        self._hold_end_ms = he
        self._end_ms = e
        self._has_data = True
        if s < self._window_start_ms:
            self._window_start_ms = max(0, s - 200)
        if e > self._window_end_ms:
            self._window_end_ms = e + 200
        self.update()
        if emit:
            self.boundaries_changed.emit(s, hs, he, e)

    def get_boundaries(self) -> tuple[int, int, int, int]:
        return (self._start_ms, self._hold_start_ms, self._hold_end_ms, self._end_ms)

    def set_thumbnails(self, thumbnails: list[tuple[int, QImage]]) -> None:
        self._thumbnails = list(thumbnails)
        self.update()

    def _plot_rect(self) -> QRectF:
        x = float(self._PAD_LEFT)
        y = float(self._PAD_TOP + self._THUMB_HEIGHT + self._THUMB_GAP)
        w = max(40.0, float(self.width() - self._PAD_LEFT - self._PAD_RIGHT))
        h = max(40.0, float(self.height() - y - self._PAD_BOTTOM))
        return QRectF(x, y, w, h)

    def _thumb_rect(self) -> QRectF:
        x = float(self._PAD_LEFT)
        y = float(self._PAD_TOP)
        w = max(40.0, float(self.width() - self._PAD_LEFT - self._PAD_RIGHT))
        return QRectF(x, y, w, float(self._THUMB_HEIGHT))

    def _ms_to_x(self, ms: int) -> float:
        rect = self._plot_rect()
        denom = max(1, self._window_end_ms - self._window_start_ms)
        frac = (ms - self._window_start_ms) / denom
        return rect.left() + max(0.0, min(1.0, frac)) * rect.width()

    def _x_to_ms(self, x: float) -> int:
        rect = self._plot_rect()
        frac = (x - rect.left()) / max(1.0, rect.width())
        frac = max(0.0, min(1.0, frac))
        return int(round(self._window_start_ms + frac * (self._window_end_ms - self._window_start_ms)))

    def _marker_value(self, name: str) -> int:
        return {
            "start": self._start_ms,
            "hold_start": self._hold_start_ms,
            "hold_end": self._hold_end_ms,
            "end": self._end_ms,
        }[name]

    def _hit_test_marker(self, x: float) -> str | None:
        if not self._has_data:
            return None
        best_name: str | None = None
        best_dist = float(self._HIT_RADIUS)
        # Prefer inner markers if overlapping so user can pull fade handles apart.
        for name in ("hold_start", "hold_end", "start", "end"):
            mx = self._ms_to_x(self._marker_value(name))
            dist = abs(x - mx)
            if dist <= best_dist:
                best_dist = dist
                best_name = name
        return best_name

    def _hit_test_thumbnail(self, pt: QPointF) -> int | None:
        tr = self._thumb_rect()
        if not tr.contains(pt):
            return None
        slot_count = 8
        slot_w = tr.width() / slot_count
        idx = int((pt.x() - tr.left()) // max(1.0, slot_w))
        idx = max(0, min(slot_count - 1, idx))
        if idx < len(self._thumbnails):
            frame_num, _img = self._thumbnails[idx]
            return int(round(frame_num * 1000.0 / self._fps))
        if self._has_data:
            frac = (idx + 0.5) / slot_count
            return int(
                round(
                    self._window_start_ms
                    + frac * max(1, self._window_end_ms - self._window_start_ms)
                )
            )
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            x = pos.x()
            if self._has_data:
                hit = self._hit_test_marker(x)
                if hit is not None:
                    self._dragging_marker = hit
                    self.setCursor(Qt.CursorShape.SplitHCursor)
                    self.boundary_drag_started.emit()
                    self.update()
                    event.accept()
                    return
            thumb_ms = self._hit_test_thumbnail(pos)
            if thumb_ms is not None:
                self.seek_requested.emit(thumb_ms)
                event.accept()
                return
            if self._has_data:
                rect = self._plot_rect()
                if rect.left() <= x <= rect.right():
                    self.seek_requested.emit(self._x_to_ms(x))
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        x = event.position().x()
        if self._dragging_marker is not None:
            ms = self._x_to_ms(x)
            if self._dragging_marker == "start":
                self._start_ms = min(ms, self._hold_start_ms)
            elif self._dragging_marker == "hold_start":
                max_fade = max(0, self._hold_end_ms - self._start_ms)
                max_step = (max_fade // FADE_STEP_MS) * FADE_STEP_MS
                raw_fade = max(0, min(ms, self._hold_end_ms) - self._start_ms)
                snapped = min(max_step, quantize_fade_ms(raw_fade, min_positive=False))
                self._hold_start_ms = self._start_ms + snapped
            elif self._dragging_marker == "hold_end":
                max_fade = max(0, self._end_ms - self._hold_start_ms)
                max_step = (max_fade // FADE_STEP_MS) * FADE_STEP_MS
                raw_fade = max(0, self._end_ms - max(self._hold_start_ms, min(ms, self._end_ms)))
                snapped = min(max_step, quantize_fade_ms(raw_fade, min_positive=False))
                self._hold_end_ms = self._end_ms - snapped
            elif self._dragging_marker == "end":
                self._end_ms = max(ms, self._hold_end_ms)
            self.update()
            self.boundaries_changed.emit(
                self._start_ms,
                self._hold_start_ms,
                self._hold_end_ms,
                self._end_ms,
            )
            event.accept()
            return

        hit = self._hit_test_marker(x)
        if hit != self._hovered_marker:
            self._hovered_marker = hit
            self.setCursor(
                Qt.CursorShape.SplitHCursor if hit is not None else Qt.CursorShape.ArrowCursor
            )
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging_marker is not None and event.button() == Qt.MouseButton.LeftButton:
            self._dragging_marker = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#111827"))

        thumb_rect = self._thumb_rect()
        plot_rect = self._plot_rect()

        # Thumbnail filmstrip bar
        p.fillRect(thumb_rect, QColor("#0B1120"))
        p.setPen(QPen(QColor("#1F2937"), 1))
        p.drawRect(thumb_rect)
        self._draw_thumbnails(p, thumb_rect)

        # Plot background & grid
        p.fillRect(plot_rect, QColor("#0F172A"))
        p.setPen(QPen(QColor("#1E293B"), 1))
        p.drawRect(plot_rect)

        font_small = QFont("Consolas", 8)
        p.setFont(font_small)

        for level, label in ((1.0, "1.0"), (0.5, "0.5"), (0.0, "0.0")):
            y = plot_rect.bottom() - level * plot_rect.height()
            pen = QPen(QColor("#1E293B"), 1, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(QPointF(plot_rect.left(), y), QPointF(plot_rect.right(), y))
            p.setPen(QColor("#64748B"))
            p.drawText(
                QRectF(2, y - 7, self._PAD_LEFT - 6, 14),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                label,
            )

        if not self._has_data:
            p.setPen(QColor("#64748B"))
            p.drawText(
                plot_rect,
                Qt.AlignmentFlag.AlignCenter,
                "选择一条已对帧的屏字，查看 α(t) 曲线与 4 点微距校准",
            )
            p.end()
            return

        # Shaded zones: fade-in, hold, fade-out
        x_s = self._ms_to_x(self._start_ms)
        x_hs = self._ms_to_x(self._hold_start_ms)
        x_he = self._ms_to_x(self._hold_end_ms)
        x_e = self._ms_to_x(self._end_ms)

        if x_hs > x_s:
            p.fillRect(
                QRectF(x_s, plot_rect.top(), x_hs - x_s, plot_rect.height()),
                QColor(56, 189, 248, 45),
            )
        if x_he > x_hs:
            p.fillRect(
                QRectF(x_hs, plot_rect.top(), x_he - x_hs, plot_rect.height()),
                QColor(16, 185, 129, 26),
            )
        if x_e > x_he:
            p.fillRect(
                QRectF(x_he, plot_rect.top(), x_e - x_he, plot_rect.height()),
                QColor(245, 158, 11, 45),
            )

        # Alpha curve polyline + subtle fill
        if len(self._alpha_curve) >= 2:
            frame_ms = 1000.0 / self._fps
            pts: list[QPointF] = []
            for idx, val in enumerate(self._alpha_curve):
                clamped = max(0.0, min(1.05, float(val)))
                ms = int(round((self._curve_start_frame + idx) * frame_ms))
                px = self._ms_to_x(ms)
                py = plot_rect.bottom() - min(1.0, clamped) * (plot_rect.height() - 4) - 2
                pts.append(QPointF(px, py))

            fill_path = QPainterPath()
            fill_path.moveTo(pts[0].x(), plot_rect.bottom())
            for pt in pts:
                fill_path.lineTo(pt)
            fill_path.lineTo(pts[-1].x(), plot_rect.bottom())
            fill_path.closeSubpath()
            p.fillPath(fill_path, QBrush(QColor(56, 189, 248, 38)))

            curve_path = QPainterPath(pts[0])
            for pt in pts[1:]:
                curve_path.lineTo(pt)
            p.setPen(QPen(QColor("#38BDF8"), 2.0))
            p.drawPath(curve_path)

            # Sample points
            p.setBrush(QColor("#E0F2FE"))
            p.setPen(Qt.PenStyle.NoPen)
            step = max(1, len(pts) // 36)
            for pt in pts[::step]:
                p.drawEllipse(pt, 2.0, 2.0)

        # 4 draggable vertical boundary markers
        for name in _MARKER_NAMES:
            color, badge = _MARKER_STYLES[name]
            mx = self._ms_to_x(self._marker_value(name))
            active = name in (self._dragging_marker, self._hovered_marker)
            width = 2.5 if active else 1.8
            p.setPen(QPen(color, width))
            p.drawLine(QPointF(mx, thumb_rect.top()), QPointF(mx, plot_rect.bottom()))

            # Top triangle handle
            tri = QPolygonF(
                [
                    QPointF(mx - 6, plot_rect.top()),
                    QPointF(mx + 6, plot_rect.top()),
                    QPointF(mx, plot_rect.top() + 8),
                ]
            )
            p.setBrush(color)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawPolygon(tri)

            # Bottom badge
            badge_rect = QRectF(mx - 12, plot_rect.bottom() + 2, 24, 15)
            p.setBrush(color if active else QColor("#1E293B"))
            p.setPen(QPen(color, 1))
            p.drawRoundedRect(badge_rect, 3, 3)
            p.setPen(QColor("#0F172A") if active else color)
            p.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge)

        # Live floating readout pill while dragging any of the 4 markers
        if self._dragging_marker is not None:
            mname = self._dragging_marker
            mcolor, mbadge = _MARKER_STYLES[mname]
            ms_val = self._marker_value(mname)
            frame_num = max(0, int(round(ms_val * self._fps / 1000.0)))
            fad_in = quantize_fade_ms(max(0, self._hold_start_ms - self._start_ms), min_positive=False)
            fad_out = quantize_fade_ms(max(0, self._end_ms - self._hold_end_ms), min_positive=False)
            pill_text = f"{mbadge} F{frame_num} {_fmt_ms(ms_val)} | \\fad({fad_in},{fad_out})"
            p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
            fm = p.fontMetrics()
            pw = fm.horizontalAdvance(pill_text) + 14.0
            ph = 20.0
            mx = self._ms_to_x(ms_val)
            px = max(plot_rect.left() + 2.0, min(mx - pw * 0.5, plot_rect.right() - pw - 2.0))
            py = plot_rect.top() + 8.0
            pill_rect = QRectF(px, py, pw, ph)
            p.setBrush(QColor(15, 23, 42, 235))
            p.setPen(QPen(mcolor, 1.5))
            p.drawRoundedRect(pill_rect, 5.0, 5.0)
            p.setPen(mcolor)
            p.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, pill_text)

        p.end()

    def _draw_thumbnails(self, p: QPainter, rect: QRectF) -> None:
        slot_count = 8
        slot_w = rect.width() / slot_count
        frame_ms = 1000.0 / self._fps
        font = QFont("Consolas", 7)
        p.setFont(font)

        for i in range(slot_count):
            sx = rect.left() + i * slot_w
            cell = QRectF(sx + 1, rect.top() + 2, max(6.0, slot_w - 2), rect.height() - 4)
            if i < len(self._thumbnails):
                frame_num, img = self._thumbnails[i]
                p.drawImage(cell, img)
                label = f"F{frame_num}"
            else:
                # Stylized filmstrip slot showing frame number along the window
                frac = (i + 0.5) / slot_count
                ms = int(
                    round(
                        self._window_start_ms
                        + frac * max(1, self._window_end_ms - self._window_start_ms)
                    )
                )
                frame_num = max(0, int(round(ms / frame_ms)))
                in_active = self._has_data and self._start_ms <= ms <= self._end_ms
                bg = QColor("#1E293B") if in_active else QColor("#111827")
                p.fillRect(cell, bg)
                p.setPen(QPen(QColor("#334155") if in_active else QColor("#1F2937"), 1))
                p.drawRect(cell)
                label = f"F{frame_num}" if self._has_data else f"#{i + 1}"

            # Frame index caption inside bottom of thumbnail slot
            cap_rect = QRectF(cell.left() + 2, cell.bottom() - 13, cell.width() - 4, 12)
            p.fillRect(cap_rect, QColor(15, 23, 42, 175))
            p.setPen(QColor("#CBD5E1"))
            p.drawText(cap_rect, Qt.AlignmentFlag.AlignCenter, label)


class TimelineBar(QWidget):
    """Micro-alignment strip showing alpha_curve, fade zones, thumbnails, and 4 markers."""

    boundaries_changed = Signal(int, int, int, int)
    boundary_drag_started = Signal()
    seek_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(165)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        self.title_label = QLabel("微距对帧区 · α(t) 曲线与四点校准")
        self.title_label.setStyleSheet("font-weight: 600; color: #E2E8F0;")
        self.summary_label = QLabel("未选中条目")
        self.summary_label.setStyleSheet("font-family: Consolas, monospace; color: #94A3B8; font-size: 11px;")
        header.addWidget(self.title_label)
        header.addStretch(1)
        header.addWidget(self.summary_label)
        layout.addLayout(header)

        self.canvas = _TimelineCanvas(self)
        self.canvas.boundaries_changed.connect(self._on_canvas_boundaries)
        self.canvas.boundary_drag_started.connect(self.boundary_drag_started)
        self.canvas.seek_requested.connect(self.seek_requested)
        layout.addWidget(self.canvas, 1)

    def _update_summary(self, s: int, hs: int, he: int, e: int) -> None:
        fade_in = quantize_fade_ms(max(0, hs - s), min_positive=False)
        fade_out = quantize_fade_ms(max(0, e - he), min_positive=False)
        self.summary_label.setText(
            f"{_fmt_ms(s)} → {_fmt_ms(e)}  |  \\fad({fade_in}, {fade_out})"
        )

    def _on_canvas_boundaries(self, s: int, hs: int, he: int, e: int) -> None:
        self._update_summary(s, hs, he, e)
        self.boundaries_changed.emit(s, hs, he, e)

    def set_item(self, item: AnchorItem | None, fps: float = 23.976) -> None:
        if item is None or item.align_result is None:
            self.canvas.set_data(None, fps=fps)
            self.summary_label.setText("未对帧" if item is not None else "未选中条目")
            return
        self.set_align_result(item.align_result, fps=fps)

    def set_align_result(self, result: AlignResult | None, fps: float = 23.976) -> None:
        self.canvas.set_data(result, fps=fps)
        if result is None:
            self.summary_label.setText("未对帧")
        else:
            self._update_summary(
                result.start_ms,
                result.hold_start_ms,
                result.hold_end_ms,
                result.end_ms,
            )

    def set_boundaries(
        self,
        start_ms: int,
        hold_start_ms: int,
        hold_end_ms: int,
        end_ms: int,
        *,
        emit: bool = False,
    ) -> None:
        self.canvas.set_boundaries(start_ms, hold_start_ms, hold_end_ms, end_ms, emit=emit)
        s, hs, he, e = self.canvas.get_boundaries()
        self._update_summary(s, hs, he, e)

    def get_boundaries(self) -> tuple[int, int, int, int]:
        return self.canvas.get_boundaries()

    def set_thumbnails(self, thumbnails: list[tuple[int, QImage]]) -> None:
        self.canvas.set_thumbnails(thumbnails)

    def get_thumbnails(self) -> list[tuple[int, QImage]]:
        return list(self.canvas._thumbnails)
