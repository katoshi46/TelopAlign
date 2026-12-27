"""Video player widget: QOpenGLWidget + libmpv Render API, coalesced seeking, seek bar, and ROI overlay."""

from __future__ import annotations

import bisect
import os
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
)
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLPixelTransferOptions,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QOpenGLVertexArrayObject,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from core.frame_cache import PreviewFrameBackend, YUVFrame
from core.models import AnchorItem, RoiNorm, VideoInfo
from core.mpv_loader import ensure_libmpv_path

_GL_TEXTURE0 = 0x84C0
_GL_TRIANGLE_STRIP = 0x0005
_GL_COLOR_BUFFER_BIT = 0x00004000
_GL_BLEND = 0x0BE2
_GL_DEPTH_TEST = 0x0B71
_GL_FLOAT = 0x1406

_YUV_VERT_SHADER = """#version 150 core
in vec2 a_pos;
in vec2 a_uv;
out vec2 v_uv;
void main() {
    v_uv = a_uv;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"""

_YUV_FRAG_SHADER = """#version 150 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex_y;
uniform sampler2D u_tex_u;
uniform sampler2D u_tex_v;
uniform int u_color_mode; // 0: TV.709, 1: PC.709, 2: TV.601, 3: PC.601
void main() {
    float y = texture(u_tex_y, v_uv).r;
    float u = texture(u_tex_u, v_uv).r;
    float v = texture(u_tex_v, v_uv).r;

    if (u_color_mode == 0 || u_color_mode == 2) {
        y = (y - 16.0 / 255.0) * (255.0 / 219.0);
        u = (u - 128.0 / 255.0) * (255.0 / 224.0);
        v = (v - 128.0 / 255.0) * (255.0 / 224.0);
    } else {
        u = u - 128.0 / 255.0;
        v = v - 128.0 / 255.0;
    }

    vec3 rgb;
    if (u_color_mode == 2 || u_color_mode == 3) {
        // BT.601
        rgb.r = y + 1.4020 * v;
        rgb.g = y - 0.3441 * u - 0.7141 * v;
        rgb.b = y + 1.7720 * u;
    } else {
        // BT.709
        rgb.r = y + 1.5748 * v;
        rgb.g = y - 0.1873 * u - 0.4681 * v;
        rgb.b = y + 1.8556 * u;
    }
    fragColor = vec4(clamp(rgb, 0.0, 1.0), 1.0);
}
"""


def _ycbcr_matrix_to_mode(matrix: str) -> int:
    m = (matrix or "TV.709").upper()
    is_pc = m.startswith("PC.")
    is_601 = ("601" in m) or ("FCC" in m) or ("170M" in m) or ("470" in m)
    if is_601:
        return 3 if is_pc else 2
    return 1 if is_pc else 0

_HANDLE_SIZE = 8.0
_HIT_TOLERANCE = 9.0
_MIN_ROI_NORM = 0.015

_HANDLE_CURSORS: dict[str, Qt.CursorShape] = {
    "tl": Qt.CursorShape.SizeFDiagCursor,
    "br": Qt.CursorShape.SizeFDiagCursor,
    "tr": Qt.CursorShape.SizeBDiagCursor,
    "bl": Qt.CursorShape.SizeBDiagCursor,
    "t": Qt.CursorShape.SizeVerCursor,
    "b": Qt.CursorShape.SizeVerCursor,
    "l": Qt.CursorShape.SizeHorCursor,
    "r": Qt.CursorShape.SizeHorCursor,
    "move": Qt.CursorShape.SizeAllCursor,
}

_MARKER_KIND_COLORS: dict[str, QColor] = {
    "check": QColor("#F59E0B"),
    "fade": QColor("#38BDF8"),
    "ok": QColor("#10B981"),
    "pending": QColor("#64748B"),
}


def rgb_to_ass_bgr(r: int, g: int, b: int) -> str:
    """Convert 8-bit RGB channels to ASS ``&HBBGGRR&`` color string."""
    return f"&H{int(b) & 0xFF:02X}{int(g) & 0xFF:02X}{int(r) & 0xFF:02X}&"


def _fmt_timecode(ms: int) -> str:
    ms = max(0, int(ms))
    millis = ms % 1000
    total_sec = ms // 1000
    sec = total_sec % 60
    total_min = total_sec // 60
    minutes = total_min % 60
    hours = total_min // 60
    return f"{hours:02d}:{minutes:02d}:{sec:02d}.{millis:03d}"


def _clamp_roi(x: float, y: float, w: float, h: float) -> RoiNorm:
    w = max(_MIN_ROI_NORM, min(1.0, w))
    h = max(_MIN_ROI_NORM, min(1.0, h))
    x = max(0.0, min(1.0 - w, x))
    y = max(0.0, min(1.0 - h, y))
    return (round(x, 6), round(y, 6), round(w, 6), round(h, 6))


class _SeekSlider(QWidget):
    """Aegisub-style direct click-to-jump and drag-to-scrub progress bar with item markers."""

    seek_clicked = Signal(int)  # target_ms
    scrub_moved = Signal(int)  # target_ms (coalesced keyframe scrub)
    scrub_finished = Signal(int)  # target_ms (final exact seek)

    _PAD_X = 8.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(22)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._duration_ms: int = 0
        self._current_ms: int = 0
        self._fps: float = 23.976
        self._frame_count: int = 0
        self._markers: list[tuple[int, int, str]] = []  # (start_ms, end_ms, kind)
        self._dragging: bool = False
        self._hover_x: float | None = None

    def set_range(self, duration_ms: int, frame_count: int = 0, fps: float = 23.976) -> None:
        self._duration_ms = max(0, int(duration_ms))
        self._frame_count = max(0, int(frame_count))
        self._fps = max(1.0, float(fps or 23.976))
        if self._duration_ms == 0 and self._frame_count > 1:
            self._duration_ms = int(round((self._frame_count - 1) * 1000.0 / self._fps))
        self._current_ms = min(self._current_ms, self._duration_ms) if self._duration_ms > 0 else 0
        self.update()

    def set_position_ms(self, pts_ms: int) -> None:
        if self._dragging:
            return
        clamped = max(0, int(pts_ms))
        if self._duration_ms > 0:
            clamped = min(clamped, self._duration_ms)
        if clamped != self._current_ms:
            self._current_ms = clamped
            self.update()

    def current_ms(self) -> int:
        return self._current_ms

    def duration_ms(self) -> int:
        return self._duration_ms

    def set_markers(self, markers: list[tuple[int, int, str]]) -> None:
        self._markers = list(markers)
        self.update()

    def _track_rect(self) -> QRectF:
        w = max(10.0, float(self.width()) - 2.0 * self._PAD_X)
        return QRectF(self._PAD_X, 7.0, w, 8.0)

    def _x_to_ms(self, x: float) -> int:
        if self._duration_ms <= 0:
            return 0
        tr = self._track_rect()
        frac = (x - tr.left()) / max(1.0, tr.width())
        frac = max(0.0, min(1.0, frac))
        return int(round(frac * self._duration_ms))

    def _ms_to_x(self, ms: int) -> float:
        tr = self._track_rect()
        if self._duration_ms <= 0:
            return tr.left()
        frac = max(0.0, min(1.0, ms / float(self._duration_ms)))
        return tr.left() + frac * tr.width()

    def _ms_to_frame_approx(self, ms: int) -> int:
        frame = max(0, int(round(ms * self._fps / 1000.0)))
        if self._frame_count > 0:
            frame = min(frame, self._frame_count - 1)
        return frame

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._duration_ms > 0:
            self._dragging = True
            target_ms = self._x_to_ms(event.position().x())
            self._current_ms = target_ms
            self.update()
            self.seek_clicked.emit(target_ms)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        x = event.position().x()
        self._hover_x = x
        if self._duration_ms > 0:
            hover_ms = self._x_to_ms(x)
            hover_frame = self._ms_to_frame_approx(hover_ms)
            tip = f"{_fmt_timecode(hover_ms)} | F {hover_frame}"
            self.setToolTip(tip)
            if self._dragging:
                self._current_ms = hover_ms
                self.update()
                self.scrub_moved.emit(hover_ms)
                QToolTip.showText(event.globalPosition().toPoint(), tip, self)
                event.accept()
                return
        self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            target_ms = self._x_to_ms(event.position().x())
            self._current_ms = target_ms
            self.update()
            self.scrub_finished.emit(target_ms)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_x = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        tr = self._track_rect()

        # Background groove
        p.setPen(QPen(QColor("#334155"), 1.0))
        p.setBrush(QColor("#0F172A"))
        p.drawRoundedRect(tr, 4.0, 4.0)

        # Played fill
        if self._duration_ms > 0:
            hx = self._ms_to_x(self._current_ms)
            played_w = max(0.0, hx - tr.left())
            if played_w > 0.5:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(14, 165, 233, 120))
                p.drawRoundedRect(QRectF(tr.left(), tr.top(), played_w, tr.height()), 4.0, 4.0)

            # AnchorItem range markers
            for start_ms, end_ms, kind in self._markers:
                color = _MARKER_KIND_COLORS.get(kind, _MARKER_KIND_COLORS["ok"])
                x1 = self._ms_to_x(start_ms)
                x2 = self._ms_to_x(max(start_ms, end_ms))
                span_w = max(3.0, x2 - x1)
                marker_rect = QRectF(x1, tr.top() + 1.0, span_w, tr.height() - 2.0)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(color.red(), color.green(), color.blue(), 210))
                p.drawRoundedRect(marker_rect, 1.5, 1.5)

            # Hover indicator line
            if self._hover_x is not None and tr.left() <= self._hover_x <= tr.right() and not self._dragging:
                p.setPen(QPen(QColor(226, 232, 240, 120), 1.0))
                p.drawLine(QPointF(self._hover_x, 3.0), QPointF(self._hover_x, self.height() - 3.0))

            # Playhead thumb
            cy = tr.center().y()
            radius = 6.0 if self._dragging else 5.0
            p.setBrush(QColor("#F8FAFC"))
            p.setPen(QPen(QColor("#38BDF8"), 2.0))
            p.drawEllipse(QPointF(hx, cy), radius, radius)

        p.end()


class _VideoSurfaceBase:
    """Shared video-rect geometry, ROI box drawing/editing, and eyedropper logic."""

    def _init_overlay_state(self) -> None:
        self._video_width: int = 1920
        self._video_height: int = 1080
        self._roi_norm: RoiNorm | None = None
        self._roi_label: str = ""
        self._roi_warning: bool = False
        self._eyedropper_enabled: bool = False
        self._preview_image: QImage | None = None
        self._ass_overlay_text: str = ""
        self._ass_preview_enabled: bool = False
        self._status_hint: str = "打开视频 (MP4 / MKV) 或拖入视频 / .ass / 工程 (.sta.json) 开始对帧"

        self._drag_mode: str | None = None  # "draw" | "move" | handle name
        self._drag_start_norm: tuple[float, float] = (0.0, 0.0)
        self._drag_orig_roi: RoiNorm | None = None
        self._hover_pos: QPointF | None = None
        self._last_loupe_frame: QImage | None = None

    def set_video_dimensions(self, width: int, height: int) -> None:
        self._video_width = max(1, int(width))
        self._video_height = max(1, int(height))
        self.update()  # type: ignore[attr-defined]

    def set_preview_image(self, image: QImage | None) -> None:
        self._preview_image = image
        if image is not None and not image.isNull():
            self._video_width = max(1, image.width())
            self._video_height = max(1, image.height())
        self.update()  # type: ignore[attr-defined]

    def set_status_hint(self, text: str) -> None:
        self._status_hint = text
        self.update()  # type: ignore[attr-defined]

    def set_roi_state(
        self,
        roi_norm: RoiNorm | None,
        *,
        label: str = "",
        warning: bool = False,
    ) -> None:
        self._roi_norm = _clamp_roi(*roi_norm) if roi_norm is not None else None
        self._roi_label = label
        self._roi_warning = warning
        self.update()  # type: ignore[attr-defined]

    def get_roi_norm(self) -> RoiNorm | None:
        return self._roi_norm

    def set_eyedropper_mode(self, enabled: bool) -> None:
        self._eyedropper_enabled = bool(enabled)
        if not enabled:
            self._last_loupe_frame = None
        self.setCursor(  # type: ignore[attr-defined]
            Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor
        )
        self.update()  # type: ignore[attr-defined]

    def set_ass_overlay_hint(self, enabled: bool, text: str = "") -> None:
        self._ass_preview_enabled = bool(enabled)
        self._ass_overlay_text = text
        self.update()  # type: ignore[attr-defined]

    def video_rect(self) -> QRectF:
        """Compute letterboxed display rectangle matching video aspect ratio."""
        w = max(1.0, float(self.width()))  # type: ignore[attr-defined]
        h = max(1.0, float(self.height()))  # type: ignore[attr-defined]
        aspect = self._video_width / max(1.0, float(self._video_height))
        if w / h > aspect:
            disp_h = h
            disp_w = disp_h * aspect
        else:
            disp_w = w
            disp_h = disp_w / aspect
        left = (w - disp_w) * 0.5
        top = (h - disp_h) * 0.5
        return QRectF(left, top, disp_w, disp_h)

    def _widget_to_norm(self, pt: QPointF) -> tuple[float, float]:
        vr = self.video_rect()
        nx = (pt.x() - vr.left()) / max(1.0, vr.width())
        ny = (pt.y() - vr.top()) / max(1.0, vr.height())
        return (max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny)))

    def _roi_to_widget_rect(self, roi: RoiNorm) -> QRectF:
        vr = self.video_rect()
        return QRectF(
            vr.left() + roi[0] * vr.width(),
            vr.top() + roi[1] * vr.height(),
            roi[2] * vr.width(),
            roi[3] * vr.height(),
        )

    def _handle_points(self, rect: QRectF) -> dict[str, QPointF]:
        cx = rect.center().x()
        cy = rect.center().y()
        return {
            "tl": QPointF(rect.left(), rect.top()),
            "t": QPointF(cx, rect.top()),
            "tr": QPointF(rect.right(), rect.top()),
            "r": QPointF(rect.right(), cy),
            "br": QPointF(rect.right(), rect.bottom()),
            "b": QPointF(cx, rect.bottom()),
            "bl": QPointF(rect.left(), rect.bottom()),
            "l": QPointF(rect.left(), cy),
        }

    def _hit_test_roi(self, pt: QPointF) -> str | None:
        if self._roi_norm is None:
            return None
        rect = self._roi_to_widget_rect(self._roi_norm)
        for name, hpt in self._handle_points(rect).items():
            if abs(pt.x() - hpt.x()) <= _HIT_TOLERANCE and abs(pt.y() - hpt.y()) <= _HIT_TOLERANCE:
                return name
        if rect.top() - _HIT_TOLERANCE <= pt.y() <= rect.bottom() + _HIT_TOLERANCE:
            if abs(pt.x() - rect.left()) <= _HIT_TOLERANCE:
                return "l"
            if abs(pt.x() - rect.right()) <= _HIT_TOLERANCE:
                return "r"
        if rect.left() - _HIT_TOLERANCE <= pt.x() <= rect.right() + _HIT_TOLERANCE:
            if abs(pt.y() - rect.top()) <= _HIT_TOLERANCE:
                return "t"
            if abs(pt.y() - rect.bottom()) <= _HIT_TOLERANCE:
                return "b"
        if rect.contains(pt):
            return "move"
        return None

    def _sample_color_at(self, pt: QPointF) -> str:
        if self._preview_image is not None and not self._preview_image.isNull():
            nx, ny = self._widget_to_norm(pt)
            px = max(0, min(self._preview_image.width() - 1, int(nx * self._preview_image.width())))
            py = max(0, min(self._preview_image.height() - 1, int(ny * self._preview_image.height())))
            c = self._preview_image.pixelColor(px, py)
            return rgb_to_ass_bgr(c.red(), c.green(), c.blue())
        pix = self.grab()  # type: ignore[attr-defined]
        img = pix.toImage()
        if not img.isNull():
            px = max(0, min(img.width() - 1, int(pt.x())))
            py = max(0, min(img.height() - 1, int(pt.y())))
            c = img.pixelColor(px, py)
            return rgb_to_ass_bgr(c.red(), c.green(), c.blue())
        return "&HFFFFFF&"

    def _handle_overlay_mouse_press(self, event: QMouseEvent) -> bool:
        pt = event.position()
        if self._eyedropper_enabled:
            if event.button() == Qt.MouseButton.LeftButton:
                self.color_picked.emit("fill", self._sample_color_at(pt))  # type: ignore[attr-defined]
                return True
            if event.button() == Qt.MouseButton.RightButton:
                self.color_picked.emit("border", self._sample_color_at(pt))  # type: ignore[attr-defined]
                return True
            return False

        if event.button() != Qt.MouseButton.LeftButton:
            return False

        hit = self._hit_test_roi(pt)
        nx, ny = self._widget_to_norm(pt)
        self._drag_start_norm = (nx, ny)
        if hit is not None and self._roi_norm is not None:
            self._drag_mode = hit
            self._drag_orig_roi = self._roi_norm
        else:
            self._drag_mode = "draw"
            self._drag_orig_roi = (nx, ny, _MIN_ROI_NORM, _MIN_ROI_NORM)
            self._roi_norm = self._drag_orig_roi
            self._roi_label = ""
            self._roi_warning = False
        self.update()  # type: ignore[attr-defined]
        return True

    def _handle_overlay_mouse_move(self, event: QMouseEvent) -> bool:
        pt = event.position()
        self._hover_pos = pt
        if self._eyedropper_enabled:
            self.setCursor(Qt.CursorShape.CrossCursor)  # type: ignore[attr-defined]
            self.update()  # type: ignore[attr-defined]
            return True

        if self._drag_mode is None:
            hit = self._hit_test_roi(pt)
            cursor = _HANDLE_CURSORS.get(hit, Qt.CursorShape.CrossCursor) if hit else Qt.CursorShape.CrossCursor
            self.setCursor(cursor)  # type: ignore[attr-defined]
            return False

        nx, ny = self._widget_to_norm(pt)
        sx, sy = self._drag_start_norm
        orig = self._drag_orig_roi
        if orig is None:
            return False
        ox, oy, ow, oh = orig

        if self._drag_mode == "draw":
            left = min(sx, nx)
            top = min(sy, ny)
            w = max(_MIN_ROI_NORM, abs(nx - sx))
            h = max(_MIN_ROI_NORM, abs(ny - sy))
            self._roi_norm = _clamp_roi(left, top, w, h)
        elif self._drag_mode == "move":
            dx = nx - sx
            dy = ny - sy
            self._roi_norm = _clamp_roi(ox + dx, oy + dy, ow, oh)
        else:
            x1, y1, x2, y2 = ox, oy, ox + ow, oy + oh
            if "l" in self._drag_mode:
                x1 = min(nx, x2 - _MIN_ROI_NORM)
            if "r" in self._drag_mode:
                x2 = max(nx, x1 + _MIN_ROI_NORM)
            if "t" in self._drag_mode:
                y1 = min(ny, y2 - _MIN_ROI_NORM)
            if "b" in self._drag_mode:
                y2 = max(ny, y1 + _MIN_ROI_NORM)
            self._roi_norm = _clamp_roi(x1, y1, x2 - x1, y2 - y1)

        self.update()  # type: ignore[attr-defined]
        return True

    def _handle_overlay_mouse_release(self, event: QMouseEvent) -> bool:
        if event.button() != Qt.MouseButton.LeftButton or self._drag_mode is None:
            return False
        mode = self._drag_mode
        self._drag_mode = None
        self._drag_orig_roi = None
        if self._roi_norm is not None:
            self.roi_changed.emit(self._roi_norm)  # type: ignore[attr-defined]
            if mode == "draw":
                self.roi_drawn.emit(self._roi_norm)  # type: ignore[attr-defined]
            else:
                self.roi_adjusted.emit(self._roi_norm)  # type: ignore[attr-defined]
        self.update()  # type: ignore[attr-defined]
        return True

    def _paint_overlay(self, p: QPainter, *, draw_backdrop: bool) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        vr = self.video_rect()

        if draw_backdrop:
            p.fillRect(self.rect(), QColor("#090D16"))  # type: ignore[attr-defined]
            if self._preview_image is not None and not self._preview_image.isNull():
                p.drawImage(vr, self._preview_image)
            else:
                p.fillRect(vr, QColor("#0F172A"))
                p.setPen(QPen(QColor("#1E293B"), 1))
                p.drawRect(vr.adjusted(0.5, 0.5, -0.5, -0.5))
                p.setPen(QColor("#64748B"))
                p.setFont(QFont("Microsoft YaHei UI", 10))
                p.drawText(vr, Qt.AlignmentFlag.AlignCenter, self._status_hint)

        if self._ass_preview_enabled:
            badge = QRectF(vr.left() + 10, vr.top() + 10, 118, 22)
            p.setBrush(QColor(16, 185, 129, 200))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(badge, 4, 4)
            p.setPen(QColor("#022C22"))
            p.setFont(QFont("Microsoft YaHei UI", 8, QFont.Weight.Bold))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, "ASS 预览: ON")

        if self._roi_norm is not None:
            rect = self._roi_to_widget_rect(self._roi_norm)
            accent = QColor("#F59E0B") if self._roi_warning else QColor("#22D3EE")
            fill = QColor(245, 158, 11, 34) if self._roi_warning else QColor(34, 211, 238, 30)

            p.fillRect(rect, fill)
            pen_style = Qt.PenStyle.DashLine if self._roi_warning else Qt.PenStyle.SolidLine
            p.setPen(QPen(accent, 2.0, pen_style))
            p.drawRect(rect)

            cx, cy = rect.center().x(), rect.center().y()
            p.setPen(QPen(QColor(accent.red(), accent.green(), accent.blue(), 130), 1.0))
            p.drawLine(QPointF(cx - 7, cy), QPointF(cx + 7, cy))
            p.drawLine(QPointF(cx, cy - 7), QPointF(cx, cy + 7))

            half = _HANDLE_SIZE * 0.5
            p.setBrush(QColor("#0F172A"))
            p.setPen(QPen(accent, 1.6))
            for hpt in self._handle_points(rect).values():
                p.drawRect(QRectF(hpt.x() - half, hpt.y() - half, _HANDLE_SIZE, _HANDLE_SIZE))

            rx, ry, rw, rh = self._roi_norm
            px_w = int(round(rw * self._video_width))
            px_h = int(round(rh * self._video_height))
            tag_prefix = f"{self._roi_label} " if self._roi_label else "ROI "
            tag_text = f"{tag_prefix}({rx:.2f},{ry:.2f}) {px_w}×{px_h}"
            p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(tag_text) + 12
            tag_y = max(vr.top() + 4, rect.top() - 22)
            tag_rect = QRectF(rect.left(), tag_y, tw, 18)
            p.setBrush(QColor(15, 23, 42, 215))
            p.setPen(QPen(accent, 1.0))
            p.drawRoundedRect(tag_rect, 3, 3)
            p.setPen(accent)
            p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, tag_text)

        if self._eyedropper_enabled:
            eb = QRectF(vr.right() - 165, vr.top() + 10, 155, 22)
            p.setBrush(QColor(124, 58, 237, 215))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(eb, 4, 4)
            p.setPen(QColor("#F8FAFC"))
            p.setFont(QFont("Microsoft YaHei UI", 8, QFont.Weight.Bold))
            p.drawText(eb, Qt.AlignmentFlag.AlignCenter, "吸管模式: 左字色 / 右描边")

            if self._hover_pos is not None and vr.contains(self._hover_pos):
                self._paint_eyedropper_loupe(p, vr, self._hover_pos)

    def _loupe_source_and_pixel(self, pt: QPointF) -> tuple[QImage | None, int, int]:
        if self._preview_image is not None and not self._preview_image.isNull():
            nx, ny = self._widget_to_norm(pt)
            px = max(0, min(self._preview_image.width() - 1, int(nx * self._preview_image.width())))
            py = max(0, min(self._preview_image.height() - 1, int(ny * self._preview_image.height())))
            return (self._preview_image, px, py)
        # Try cached framebuffer grab from QOpenGLWidget when live video is active
        src = getattr(self, "_last_loupe_frame", None)
        if src is not None and not src.isNull():
            w_self = max(1.0, float(self.width()))  # type: ignore[attr-defined]
            h_self = max(1.0, float(self.height()))  # type: ignore[attr-defined]
            px = max(0, min(src.width() - 1, int(round(pt.x() * src.width() / w_self))))
            py = max(0, min(src.height() - 1, int(round(pt.y() * src.height() / h_self))))
            return (src, px, py)
        return (None, 0, 0)

    def _paint_eyedropper_loupe(self, p: QPainter, vr: QRectF, pt: QPointF) -> None:
        src, px, py = self._loupe_source_and_pixel(pt)
        if src is None or src.isNull():
            return

        zoom = 8
        patch_radius = 7  # 15x15 pixels -> 120x120 zoomed loupe
        patch_size = patch_radius * 2 + 1
        loupe_size = patch_size * zoom
        info_h = 34.0
        total_h = loupe_size + info_h + 4.0

        # Offset near cursor and auto-flip inside widget bounds
        w_lim = float(self.width()) - 6.0  # type: ignore[attr-defined]
        h_lim = float(self.height()) - 6.0  # type: ignore[attr-defined]
        lx = pt.x() + 18.0
        ly = pt.y() - total_h * 0.5
        if lx + loupe_size > w_lim:
            lx = pt.x() - loupe_size - 18.0
        lx = max(6.0, min(lx, w_lim - loupe_size))
        ly = max(6.0, min(ly, h_lim - total_h))

        loupe_rect = QRectF(lx, ly, float(loupe_size), float(loupe_size))
        panel_rect = QRectF(lx - 3.0, ly - 3.0, float(loupe_size) + 6.0, total_h + 6.0)

        p.setBrush(QColor(15, 23, 42, 235))
        p.setPen(QPen(QColor("#A78BFA"), 1.6))
        p.drawRoundedRect(panel_rect, 8.0, 8.0)

        # Sample and paint magnified pixel grid
        sw, sh = src.width(), src.height()
        for dy in range(-patch_radius, patch_radius + 1):
            sy = py + dy
            row_y = ly + (dy + patch_radius) * zoom
            for dx in range(-patch_radius, patch_radius + 1):
                sx = px + dx
                col_x = lx + (dx + patch_radius) * zoom
                if 0 <= sx < sw and 0 <= sy < sh:
                    c = src.pixelColor(sx, sy)
                else:
                    c = QColor("#090D16")
                p.fillRect(QRectF(col_x, row_y, float(zoom), float(zoom)), c)

        # Subtle pixel grid lines
        p.setPen(QPen(QColor(255, 255, 255, 28), 0.5))
        for i in range(1, patch_size):
            gx = lx + i * zoom
            gy = ly + i * zoom
            p.drawLine(QPointF(gx, ly), QPointF(gx, ly + loupe_size))
            p.drawLine(QPointF(lx, gy), QPointF(lx + loupe_size, gy))

        # Center pixel highlight box
        cx = lx + patch_radius * zoom
        cy = ly + patch_radius * zoom
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#0F172A"), 2.2))
        p.drawRect(QRectF(cx, cy, float(zoom), float(zoom)))
        p.setPen(QPen(QColor("#FDE047"), 1.2))
        p.drawRect(QRectF(cx, cy, float(zoom), float(zoom)))

        # Crisp border around loupe image
        p.setPen(QPen(QColor("#475569"), 1.0))
        p.drawRect(loupe_rect)

        # Center color swatch + ASS BGR hex + RGB readout
        center_col = src.pixelColor(px, py)
        ass_bgr = rgb_to_ass_bgr(center_col.red(), center_col.green(), center_col.blue())
        chip_rect = QRectF(lx + 2.0, ly + loupe_size + 7.0, 20.0, 20.0)
        p.setBrush(center_col)
        p.setPen(QPen(QColor("#CBD5E1"), 1.0))
        p.drawRoundedRect(chip_rect, 3.0, 3.0)

        p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        p.setPen(QColor("#F8FAFC"))
        p.drawText(
            QRectF(lx + 28.0, ly + loupe_size + 4.0, loupe_size - 28.0, 14.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            ass_bgr,
        )
        p.setFont(QFont("Consolas", 7))
        p.setPen(QColor("#94A3B8"))
        p.drawText(
            QRectF(lx + 28.0, ly + loupe_size + 18.0, loupe_size - 28.0, 13.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"RGB({center_col.red()},{center_col.green()},{center_col.blue()})",
        )


class _FallbackVideoCanvas(QWidget, _VideoSurfaceBase):
    """Software QPainter canvas used in offscreen tests or when libmpv/GL is unavailable."""

    roi_changed = Signal(object)
    roi_drawn = Signal(object)
    roi_adjusted = Signal(object)
    color_picked = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._init_overlay_state()
        self._render_mode: str = "mpv"
        self._pyav_frame: YUVFrame | None = None
        self.setMouseTracking(True)
        self.setMinimumSize(400, 225)

    def render_mode(self) -> str:
        return self._render_mode

    def set_render_mode(self, mode: str) -> None:
        target = "pyav" if mode == "pyav" else "mpv"
        if target != self._render_mode:
            self._render_mode = target
            self.update()

    def set_pyav_frame(self, frame: YUVFrame) -> None:
        self._pyav_frame = frame
        self._video_width = max(1, int(frame.width))
        self._video_height = max(1, int(frame.height))
        self._render_mode = "pyav"
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        self._paint_overlay(p, draw_backdrop=True)
        p.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._handle_overlay_mouse_press(event):
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._handle_overlay_mouse_move(event):
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._handle_overlay_mouse_release(event):
            event.accept()
            return
        super().mouseReleaseEvent(event)


class _MpvGLCanvas(QOpenGLWidget, _VideoSurfaceBase):
    """QOpenGLWidget rendering either libmpv frames or PyAV YUV420P planes via GLSL shader."""

    roi_changed = Signal(object)
    roi_drawn = Signal(object)
    roi_adjusted = Signal(object)
    color_picked = Signal(str, str)
    _mpv_frame_ready = Signal()
    mpv_frame_rendered = Signal()

    def __init__(self, mpv_player: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._init_overlay_state()
        self._mpv = mpv_player
        self._render_ctx: Any = None
        self._proc_addr_fn: Any = None

        self._render_mode: str = "mpv"  # "mpv" | "pyav"
        self._pyav_frame: YUVFrame | None = None
        self._pyav_dirty: bool = False
        self._gl_program: QOpenGLShaderProgram | None = None
        self._gl_vao: QOpenGLVertexArrayObject | None = None
        self._gl_vbo: QOpenGLBuffer | None = None
        self._tex_y: QOpenGLTexture | None = None
        self._tex_u: QOpenGLTexture | None = None
        self._tex_v: QOpenGLTexture | None = None
        self._tex_dims: tuple[int, int] = (0, 0)
        self._gl_init_failed: bool = False

        self.setMouseTracking(True)
        self.setMinimumSize(400, 225)
        self._mpv_frame_ready.connect(self._handle_mpv_frame_ready, Qt.ConnectionType.QueuedConnection)

    def render_mode(self) -> str:
        return self._render_mode

    def set_render_mode(self, mode: str) -> None:
        target = "pyav" if mode == "pyav" else "mpv"
        if target != self._render_mode:
            self._render_mode = target
            self.update()

    def set_pyav_frame(self, frame: YUVFrame) -> None:
        self._pyav_frame = frame
        self._pyav_dirty = True
        self._video_width = max(1, int(frame.width))
        self._video_height = max(1, int(frame.height))
        self._render_mode = "pyav"
        self.update()

    def _on_mpv_update(self) -> None:
        self._mpv_frame_ready.emit()

    def _handle_mpv_frame_ready(self) -> None:
        self.mpv_frame_rendered.emit()
        if self._render_mode == "mpv":
            self.update()

    def initializeGL(self) -> None:
        if self._mpv is None or self._render_ctx is not None:
            return
        try:
            import mpv

            ctx = self.context()
            if ctx is None:
                return

            def _get_proc_addr(_ctx: Any, name: bytes) -> int:
                addr = ctx.getProcAddress(name)
                return int(addr) if addr else 0

            self._proc_addr_fn = mpv.MpvGlGetProcAddressFn(_get_proc_addr)
            self._render_ctx = mpv.MpvRenderContext(
                self._mpv,
                "opengl",
                opengl_init_params={"get_proc_address": self._proc_addr_fn},
            )
            self._render_ctx.update_cb = self._on_mpv_update
        except Exception:
            self._render_ctx = None

    def _ensure_yuv_gl(self) -> bool:
        if self._gl_init_failed:
            return False
        if self._gl_program is not None:
            return True
        try:
            import numpy as np
            import shiboken6

            prog = QOpenGLShaderProgram(self)
            if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _YUV_VERT_SHADER):
                self._gl_init_failed = True
                return False
            if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _YUV_FRAG_SHADER):
                self._gl_init_failed = True
                return False
            prog.bindAttributeLocation("a_pos", 0)
            prog.bindAttributeLocation("a_uv", 1)
            if not prog.link():
                self._gl_init_failed = True
                return False

            vao = QOpenGLVertexArrayObject(self)
            if not vao.create():
                self._gl_init_failed = True
                return False
            vao.bind()

            verts = np.array(
                [
                    -1.0, -1.0, 0.0, 1.0,
                     1.0, -1.0, 1.0, 1.0,
                    -1.0,  1.0, 0.0, 0.0,
                     1.0,  1.0, 1.0, 0.0,
                ],
                dtype=np.float32,
            )
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            if not vbo.create():
                vao.release()
                self._gl_init_failed = True
                return False
            vbo.bind()
            vbo.allocate(shiboken6.VoidPtr(verts.ctypes.data), verts.nbytes)

            stride = 4 * 4  # 4 float32s per vertex
            prog.bind()
            prog.enableAttributeArray(0)
            prog.setAttributeBuffer(0, _GL_FLOAT, 0, 2, stride)
            prog.enableAttributeArray(1)
            prog.setAttributeBuffer(1, _GL_FLOAT, 2 * 4, 2, stride)
            prog.setUniformValue1i("u_tex_y", 0)
            prog.setUniformValue1i("u_tex_u", 1)
            prog.setUniformValue1i("u_tex_v", 2)
            prog.release()
            vbo.release()
            vao.release()

            self._gl_program = prog
            self._gl_vao = vao
            self._gl_vbo = vbo
            return True
        except Exception:
            self._gl_init_failed = True
            return False

    @staticmethod
    def _alloc_r8_texture(width: int, height: int) -> QOpenGLTexture:
        tex = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
        tex.setFormat(QOpenGLTexture.TextureFormat.R8_UNorm)
        tex.setSize(max(1, int(width)), max(1, int(height)))
        tex.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
        tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
        tex.allocateStorage()
        return tex

    def _destroy_yuv_textures(self) -> None:
        for attr in ("_tex_y", "_tex_u", "_tex_v"):
            tex = getattr(self, attr, None)
            if tex is not None:
                try:
                    tex.destroy()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._tex_dims = (0, 0)

    def _render_pyav_yuv(self) -> bool:
        frame = self._pyav_frame
        ctx = self.context()
        if frame is None or ctx is None:
            return False
        if not self._ensure_yuv_gl():
            return False

        import shiboken6

        gl = ctx.functions()
        dpr = self.devicePixelRatioF()
        fbo_w = max(1, int(round(self.width() * dpr)))
        fbo_h = max(1, int(round(self.height() * dpr)))

        try:
            yw, yh = int(frame.y_plane.shape[1]), int(frame.y_plane.shape[0])
            uw, uh = int(frame.u_plane.shape[1]), int(frame.u_plane.shape[0])
            if (yw, yh) != self._tex_dims or self._tex_y is None or self._tex_u is None or self._tex_v is None:
                self._destroy_yuv_textures()
                self._tex_y = self._alloc_r8_texture(yw, yh)
                self._tex_u = self._alloc_r8_texture(uw, uh)
                self._tex_v = self._alloc_r8_texture(uw, uh)
                self._tex_dims = (yw, yh)
                self._pyav_dirty = True

            if self._pyav_dirty:
                opts = QOpenGLPixelTransferOptions()
                opts.setAlignment(1)
                opts.setRowLength(0)
                self._tex_y.setData(
                    QOpenGLTexture.PixelFormat.Red,
                    QOpenGLTexture.PixelType.UInt8,
                    shiboken6.VoidPtr(frame.y_plane.ctypes.data),
                    opts,
                )
                self._tex_u.setData(
                    QOpenGLTexture.PixelFormat.Red,
                    QOpenGLTexture.PixelType.UInt8,
                    shiboken6.VoidPtr(frame.u_plane.ctypes.data),
                    opts,
                )
                self._tex_v.setData(
                    QOpenGLTexture.PixelFormat.Red,
                    QOpenGLTexture.PixelType.UInt8,
                    shiboken6.VoidPtr(frame.v_plane.ctypes.data),
                    opts,
                )
                self._pyav_dirty = False

            gl.glViewport(0, 0, fbo_w, fbo_h)
            gl.glDisable(_GL_BLEND)
            gl.glDisable(_GL_DEPTH_TEST)
            gl.glClearColor(9.0 / 255.0, 13.0 / 255.0, 22.0 / 255.0, 1.0)
            gl.glClear(_GL_COLOR_BUFFER_BIT)

            vr = self.video_rect()
            vx = int(round(vr.left() * dpr))
            vw = max(1, int(round(vr.width() * dpr)))
            vh = max(1, int(round(vr.height() * dpr)))
            vy = fbo_h - int(round((vr.top() + vr.height()) * dpr))
            gl.glViewport(vx, vy, vw, vh)

            assert self._gl_program is not None and self._gl_vao is not None
            self._gl_program.bind()
            self._gl_program.setUniformValue1i("u_color_mode", _ycbcr_matrix_to_mode(frame.ycbcr_matrix))
            self._tex_y.bind(0)
            self._tex_u.bind(1)
            self._tex_v.bind(2)
            self._gl_vao.bind()
            gl.glDrawArrays(_GL_TRIANGLE_STRIP, 0, 4)

            # Strictly restore OpenGL state before QPainter runs
            self._gl_vao.release()
            self._tex_v.release(2)
            self._tex_u.release(1)
            self._tex_y.release(0)
            self._gl_program.release()
            gl.glActiveTexture(_GL_TEXTURE0)
            gl.glViewport(0, 0, fbo_w, fbo_h)
            return True
        except Exception:
            return False

    def paintGL(self) -> None:
        drew_video = False
        if self._render_mode == "pyav" and self._pyav_frame is not None:
            drew_video = self._render_pyav_yuv()

        if not drew_video and self._render_ctx is not None:
            try:
                dpr = self.devicePixelRatioF()
                w = max(1, int(round(self.width() * dpr)))
                h = max(1, int(round(self.height() * dpr)))
                self._render_ctx.render(
                    flip_y=True,
                    opengl_fbo={"w": w, "h": h, "fbo": self.defaultFramebufferObject()},
                )
                drew_video = True
            except Exception:
                drew_video = False

        if drew_video and self._eyedropper_enabled:
            try:
                self._last_loupe_frame = self.grabFramebuffer()
            except Exception:
                pass

        p = QPainter(self)
        self._paint_overlay(p, draw_backdrop=not drew_video)
        p.end()

    def shutdown_gl(self) -> None:
        try:
            self.makeCurrent()
            self._destroy_yuv_textures()
            if self._gl_vbo is not None:
                self._gl_vbo.destroy()
                self._gl_vbo = None
            if self._gl_vao is not None:
                self._gl_vao.destroy()
                self._gl_vao = None
            self._gl_program = None
            if self._render_ctx is not None:
                self._render_ctx.free()
                self._render_ctx = None
            self.doneCurrent()
        except Exception:
            self._render_ctx = None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._handle_overlay_mouse_press(event):
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._handle_overlay_mouse_move(event):
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._handle_overlay_mouse_release(event):
            event.accept()
            return
        super().mouseReleaseEvent(event)


def _is_offscreen_platform() -> bool:
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return True
    try:
        return QGuiApplication.platformName().strip().lower() == "offscreen"
    except Exception:
        return False


class PlayerWidget(QWidget):
    """QOpenGLWidget + libmpv Render API video player with coalesced seek, seek bar, and ROI overlay."""

    roi_changed = Signal(object)
    roi_drawn = Signal(object)
    roi_adjusted = Signal(object)
    color_picked = Signal(str, str)
    video_loaded = Signal(str)
    playback_state_changed = Signal(bool)
    frame_changed = Signal(int, int)
    ass_preview_toggled = Signal(bool)
    open_video_requested = Signal()
    fast_step_requested = Signal(int)  # -1 or +1
    _pyav_frame_ready = Signal(object)

    _SEEK_GUARD_SEC = 0.28
    _BURST_THRESHOLD_SEC = 0.08
    _FORWARD_COALESCE_MS = 25
    _EXACT_COALESCE_MS = 30
    _SLIDER_COALESCE_MS = 20
    _SETTLE_INTERVAL_MS = 75

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        speed_presets: list[float] | None = None,
        enable_mpv: bool = True,
        dual_backend_preview: bool = True,
        preview_cache_mb: int = 400,
    ) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 270)

        self._mpv: Any = None
        self._dual_backend_enabled: bool = bool(dual_backend_preview)
        self._preview_cache_mb: int = max(64, min(2048, int(preview_cache_mb)))
        self._preview_backend: PreviewFrameBackend | None = None
        self._awaiting_mpv_handoff: bool = False
        self._video_path: str = ""
        self._video_info: VideoInfo = VideoInfo()
        self._pts_ms_list: list[int] = []
        self._fps: float = 23.976
        self._frame_count: int = 0
        self._duration_ms: int = 0
        self._current_frame: int = 0
        self._current_pts_ms: int = 0
        self._is_playing: bool = False
        self._speed: float = 1.0
        self._ass_preview_enabled: bool = False
        self._ass_preview_path: str | None = None
        self._ass_track_added: bool = False
        self._speed_presets: list[float] = list(
            speed_presets or [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
        )

        # Seek-guard, forward frame-step queue, backward exact-seek coalesce, & slider scrub state
        self._last_user_seek_monotonic: float = 0.0
        self._last_step_monotonic: float = 0.0
        self._pending_seek_sec: float | None = None
        self._pending_forward_frames: int = 0
        self._in_seek_burst: bool = False

        self._forward_step_timer = QTimer(self)
        self._forward_step_timer.setSingleShot(True)
        self._forward_step_timer.setInterval(self._FORWARD_COALESCE_MS)
        self._forward_step_timer.timeout.connect(self._flush_forward_steps)

        self._step_exact_timer = QTimer(self)
        self._step_exact_timer.setSingleShot(True)
        self._step_exact_timer.setInterval(self._EXACT_COALESCE_MS)
        self._step_exact_timer.timeout.connect(self._flush_exact_step_seek)

        self._seek_coalesce_timer = QTimer(self)
        self._seek_coalesce_timer.setSingleShot(True)
        self._seek_coalesce_timer.setInterval(self._SLIDER_COALESCE_MS)
        self._seek_coalesce_timer.timeout.connect(self._flush_coalesced_seek)

        self._seek_settle_timer = QTimer(self)
        self._seek_settle_timer.setSingleShot(True)
        self._seek_settle_timer.setInterval(self._SETTLE_INTERVAL_MS)
        self._seek_settle_timer.timeout.connect(self._flush_settle_seek)

        self._handoff_timer = QTimer(self)
        self._handoff_timer.setSingleShot(True)
        self._handoff_timer.setInterval(250)
        self._handoff_timer.timeout.connect(self._finish_mpv_handoff)

        self._pyav_frame_ready.connect(
            self._on_pyav_frame_ready, Qt.ConnectionType.QueuedConnection
        )

        # Initialize libmpv only when live OpenGL rendering is available
        use_gl_mpv = enable_mpv and not _is_offscreen_platform()
        if use_gl_mpv:
            self._mpv = self._try_create_mpv()

        if self._mpv is not None:
            self.canvas: _FallbackVideoCanvas | _MpvGLCanvas = _MpvGLCanvas(self._mpv, self)
            self.canvas.mpv_frame_rendered.connect(self._on_mpv_frame_rendered)
        else:
            self.canvas = _FallbackVideoCanvas(self)

        self.canvas.roi_changed.connect(self.roi_changed)
        self.canvas.roi_drawn.connect(self.roi_drawn)
        self.canvas.roi_adjusted.connect(self.roi_adjusted)
        self.canvas.color_picked.connect(self.color_picked)

        # Layout
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)
        root.addWidget(self.canvas, 1)

        # Aegisub-style direct click & drag seek slider directly below video canvas
        self.seek_slider = _SeekSlider(self)
        self.seek_slider.seek_clicked.connect(self._on_slider_clicked)
        self.seek_slider.scrub_moved.connect(self._on_slider_scrubbed)
        self.seek_slider.scrub_finished.connect(self._on_slider_finished)
        root.addWidget(self.seek_slider)

        # Bottom control strip
        ctrl = QHBoxLayout()
        ctrl.setContentsMargins(2, 0, 2, 0)
        ctrl.setSpacing(4)

        self.open_btn = QPushButton("打开视频", self)
        self.open_btn.setStyleSheet("padding: 3px 8px;")
        self.open_btn.clicked.connect(self.open_video_requested)

        self.play_btn = QPushButton("播放", self)
        self.play_btn.setMinimumWidth(48)
        self.play_btn.setStyleSheet("padding: 3px 8px;")
        self.play_btn.clicked.connect(self.toggle_play)

        self.fast_prev_btn = QPushButton("«", self)
        self.fast_prev_btn.setToolTip("倍率快退")
        self.fast_prev_btn.setFixedWidth(26)
        self.fast_prev_btn.setStyleSheet("padding: 3px 0px;")
        self.fast_prev_btn.clicked.connect(lambda: self.fast_step_requested.emit(-1))

        self.prev_frame_btn = QPushButton("‹", self)
        self.prev_frame_btn.setToolTip("上一帧 (-1)")
        self.prev_frame_btn.setFixedWidth(24)
        self.prev_frame_btn.setStyleSheet("padding: 3px 0px;")
        self.prev_frame_btn.clicked.connect(lambda: self.step_frames(-1))

        self.next_frame_btn = QPushButton("›", self)
        self.next_frame_btn.setToolTip("下一帧 (+1)")
        self.next_frame_btn.setFixedWidth(24)
        self.next_frame_btn.setStyleSheet("padding: 3px 0px;")
        self.next_frame_btn.clicked.connect(lambda: self.step_frames(1))

        self.fast_next_btn = QPushButton("»", self)
        self.fast_next_btn.setToolTip("倍率快进")
        self.fast_next_btn.setFixedWidth(26)
        self.fast_next_btn.setStyleSheet("padding: 3px 0px;")
        self.fast_next_btn.clicked.connect(lambda: self.fast_step_requested.emit(1))

        self.time_readout = QLabel("00:00:00.000 | F 0", self)
        self.time_readout.setStyleSheet(
            "font-family: Consolas, monospace; color: #E2E8F0; font-size: 11px; padding: 0 4px;"
        )

        self.speed_combo = QComboBox(self)
        self.speed_combo.setMinimumWidth(64)
        self.speed_combo.currentIndexChanged.connect(self._on_speed_combo_changed)

        self.ass_preview_btn = QPushButton("预览 ASS 效果", self)
        self.ass_preview_btn.setCheckable(True)
        self.ass_preview_btn.setStyleSheet("padding: 3px 8px;")
        self.ass_preview_btn.toggled.connect(self._on_ass_preview_button_toggled)

        ctrl.addWidget(self.open_btn)
        ctrl.addWidget(self.play_btn)
        ctrl.addWidget(self.fast_prev_btn)
        ctrl.addWidget(self.prev_frame_btn)
        ctrl.addWidget(self.next_frame_btn)
        ctrl.addWidget(self.fast_next_btn)
        ctrl.addWidget(self.time_readout, 1)
        ctrl.addWidget(self.speed_combo)
        ctrl.addWidget(self.ass_preview_btn)
        root.addLayout(ctrl)

        self.set_speed_presets(self._speed_presets)
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(40)
        self._poll_timer.timeout.connect(self._sync_from_mpv)
        if self._mpv is not None:
            self._poll_timer.start()

    @staticmethod
    def _try_create_mpv() -> Any:
        try:
            ensure_libmpv_path()
            import mpv

            return mpv.MPV(
                vo="libmpv",
                hwdec="auto-safe",
                audio_pitch_correction=True,
                keep_open="yes",
                pause=True,
                ytdl=False,
                hr_seek="yes",
                hr_seek_framedrop=True,
                demuxer_max_bytes="150MiB",
                demuxer_max_back_bytes="100MiB",
            )
        except Exception:
            return None

    @property
    def has_mpv(self) -> bool:
        return self._mpv is not None

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    def set_speed_presets(self, presets: list[float]) -> None:
        cleaned = sorted({round(float(p), 2) for p in presets if float(p) > 0})
        if not cleaned:
            cleaned = [1.0]
        self._speed_presets = cleaned
        self.speed_combo.blockSignals(True)
        self.speed_combo.clear()
        for val in self._speed_presets:
            self.speed_combo.addItem(f"{val:g}x", val)
        self._sync_speed_combo(self._speed)
        self.speed_combo.blockSignals(False)

    def _sync_speed_combo(self, speed: float) -> None:
        best_idx = -1
        for i in range(self.speed_combo.count()):
            if abs(float(self.speed_combo.itemData(i)) - speed) < 1e-3:
                best_idx = i
                break
        if best_idx >= 0:
            self.speed_combo.blockSignals(True)
            self.speed_combo.setCurrentIndex(best_idx)
            self.speed_combo.blockSignals(False)

    def _on_speed_combo_changed(self, idx: int) -> None:
        if idx < 0:
            return
        val = self.speed_combo.itemData(idx)
        if val is not None:
            self.set_speed(float(val))

    def _on_ass_preview_button_toggled(self, checked: bool) -> None:
        self.set_ass_preview_enabled(checked)

    def _update_readout(self) -> None:
        frame_part = (
            f"F {self._current_frame} / {self._frame_count}"
            if self._frame_count > 0
            else f"F {self._current_frame}"
        )
        self.time_readout.setText(f"{_fmt_timecode(self._current_pts_ms)} | {frame_part}")
        self.seek_slider.set_position_ms(self._current_pts_ms)

    def _pts_to_frame(self, pts_ms: int) -> int:
        if self._pts_ms_list:
            idx = bisect.bisect_left(self._pts_ms_list, pts_ms)
            if idx <= 0:
                return 0
            if idx >= len(self._pts_ms_list):
                return len(self._pts_ms_list) - 1
            before = self._pts_ms_list[idx - 1]
            after = self._pts_ms_list[idx]
            return idx - 1 if abs(pts_ms - before) <= abs(after - pts_ms) else idx
        return max(0, int(round(pts_ms * self._fps / 1000.0)))

    def _frame_to_pts(self, frame_idx: int) -> int:
        frame_idx = max(0, int(frame_idx))
        if self._pts_ms_list:
            clamped = min(frame_idx, len(self._pts_ms_list) - 1)
            return int(self._pts_ms_list[clamped])
        return max(0, int(round(frame_idx * 1000.0 / max(1.0, self._fps))))

    def _mpv_is_seeking(self) -> bool:
        if self._mpv is None:
            return False
        try:
            return bool(getattr(self._mpv, "seeking", False))
        except Exception:
            return False

    def _mpv_seek_async(self, target_sec: float, *, exact: bool) -> None:
        if self._mpv is None or not self._video_path:
            return
        mode = "absolute+exact" if exact else "absolute+keyframes"
        try:
            if hasattr(self._mpv, "command_async"):
                self._mpv.command_async("seek", f"{target_sec:.6f}", mode)
            else:
                self._mpv.seek(
                    target_sec,
                    reference="absolute",
                    precision="exact" if exact else "keyframes",
                )
        except Exception:
            pass

    def _mpv_frame_step_async(self, count: int) -> bool:
        """Advance ``count`` frames forward via libmpv ``frame-step <N> seek`` without GOP rewind."""
        if self._mpv is None or not self._video_path or count <= 0:
            return False
        try:
            if hasattr(self._mpv, "command_async"):
                self._mpv.command_async("frame-step", int(count), "seek")
            else:
                self._mpv.command("frame-step", int(count), "seek")
            return True
        except Exception:
            return False

    def _flush_forward_steps(self) -> None:
        if self._pending_forward_frames <= 0:
            return
        if self._mpv_is_seeking():
            # Wait for in-flight step/seek to finish before issuing the next batch
            self._forward_step_timer.start()
            return
        count = self._pending_forward_frames
        self._pending_forward_frames = 0
        self._last_user_seek_monotonic = time.monotonic()
        if not self._mpv_frame_step_async(count):
            # Fallback to exact seek if frame-step is unsupported
            self._mpv_seek_async(self._current_pts_ms / 1000.0, exact=True)

    def _flush_exact_step_seek(self) -> None:
        if self._pending_seek_sec is None:
            return
        if self._mpv_is_seeking():
            # Inflight gate: re-check on next short tick instead of stacking seeks
            self._step_exact_timer.start()
            return
        target_sec = self._pending_seek_sec
        self._last_user_seek_monotonic = time.monotonic()
        self._mpv_seek_async(target_sec, exact=True)

    def _schedule_exact_step_seek(self, target_sec: float) -> None:
        """Coalesced exact-only seek used for backward stepping and step_ms (NEVER uses keyframes)."""
        now = time.monotonic()
        self._last_user_seek_monotonic = now
        self._pending_forward_frames = 0
        self._forward_step_timer.stop()
        self._seek_coalesce_timer.stop()
        self._pending_seek_sec = max(0.0, float(target_sec))

        is_burst = (
            self._last_step_monotonic > 0.0
            and (now - self._last_step_monotonic) < self._BURST_THRESHOLD_SEC
        )
        self._last_step_monotonic = now

        if is_burst or self._mpv_is_seeking():
            self._in_seek_burst = True
            if not self._step_exact_timer.isActive():
                self._step_exact_timer.start()
            self._seek_settle_timer.start()
        else:
            self._step_exact_timer.stop()
            self._seek_settle_timer.stop()
            self._in_seek_burst = False
            self._mpv_seek_async(self._pending_seek_sec, exact=True)

    def _schedule_mpv_seek(
        self,
        target_sec: float,
        *,
        force_keyframes: bool = False,
        force_exact_now: bool = False,
    ) -> None:
        """Schedule seek. Keyframe mode is strictly limited to wide slider-thumb scrubbing."""
        now = time.monotonic()
        self._last_user_seek_monotonic = now
        self._pending_forward_frames = 0
        self._forward_step_timer.stop()
        self._step_exact_timer.stop()
        self._pending_seek_sec = max(0.0, float(target_sec))

        if force_exact_now:
            self._seek_coalesce_timer.stop()
            self._seek_settle_timer.stop()
            self._in_seek_burst = False
            self._last_step_monotonic = now
            self._mpv_seek_async(self._pending_seek_sec, exact=True)
            return

        if force_keyframes:
            self._in_seek_burst = True
            self._last_step_monotonic = now
            if not self._seek_coalesce_timer.isActive():
                self._seek_coalesce_timer.start()
            self._seek_settle_timer.start()
        else:
            self._schedule_exact_step_seek(self._pending_seek_sec)

    def _flush_coalesced_seek(self) -> None:
        """Slider-drag-only keyframe scrub flush."""
        if self._pending_seek_sec is not None:
            self._last_user_seek_monotonic = time.monotonic()
            self._mpv_seek_async(self._pending_seek_sec, exact=False)

    def _flush_settle_seek(self) -> None:
        self._in_seek_burst = False
        if self._pending_forward_frames > 0:
            self._flush_forward_steps()
        if self._pending_seek_sec is not None:
            self._last_user_seek_monotonic = time.monotonic()
            self._mpv_seek_async(self._pending_seek_sec, exact=True)

    def _is_seek_guarded(self) -> bool:
        if (
            self._forward_step_timer.isActive()
            or self._step_exact_timer.isActive()
            or self._seek_coalesce_timer.isActive()
            or self._seek_settle_timer.isActive()
        ):
            return True
        if self._in_seek_burst or self._pending_forward_frames > 0:
            return True
        if not self._is_playing and (time.monotonic() - self._last_user_seek_monotonic) < self._SEEK_GUARD_SEC:
            return True
        if self._mpv_is_seeking():
            return True
        return False

    def configure_dual_backend(self, enabled: bool, cache_mb: int) -> None:
        """Update dual-backend paused-preview settings at runtime."""
        self._dual_backend_enabled = bool(enabled)
        self._preview_cache_mb = max(64, min(2048, int(cache_mb)))
        if not self._dual_backend_enabled:
            self._close_preview_backend()
            if self.canvas.render_mode() == "pyav":
                self._sync_mpv_to_current_and_switch()
            return
        if self._preview_backend is not None:
            self._preview_backend.set_max_cache_bytes(self._preview_cache_mb * 1024 * 1024)
        elif self._video_info.path and self._video_info.pts_ms_list and Path(self._video_info.path).is_file():
            self._init_preview_backend(self._video_info)

    def _close_preview_backend(self) -> None:
        if self._preview_backend is not None:
            try:
                self._preview_backend.close()
            except Exception:
                pass
            self._preview_backend = None

    def _init_preview_backend(self, video_info: VideoInfo) -> None:
        self._close_preview_backend()
        if (
            not self._dual_backend_enabled
            or not video_info.path
            or not video_info.pts_ms_list
            or not Path(video_info.path).is_file()
        ):
            return
        self._preview_backend = PreviewFrameBackend(
            video_info,
            max_bytes=self._preview_cache_mb * 1024 * 1024,
            on_frame_ready=self._pyav_frame_ready.emit,
        )

    def _can_use_pyav_preview(self) -> bool:
        return (
            self._dual_backend_enabled
            and not self._ass_preview_enabled
            and self._preview_backend is not None
            and not self._is_playing
        )

    def _request_pyav_frame(self, frame_idx: int, direction_hint: int = 0) -> bool:
        backend = self._preview_backend
        if backend is None:
            return False
        hit = backend.request_frame(frame_idx, direction_hint=direction_hint)
        if hit is not None:
            self.canvas.set_pyav_frame(hit)
        return True

    def _on_pyav_frame_ready(self, frame: object) -> None:
        if not isinstance(frame, YUVFrame):
            return
        if not self._can_use_pyav_preview():
            return
        self.canvas.set_pyav_frame(frame)

    def _on_mpv_frame_rendered(self) -> None:
        if self._awaiting_mpv_handoff:
            self._finish_mpv_handoff()

    def _finish_mpv_handoff(self) -> None:
        self._handoff_timer.stop()
        if self._awaiting_mpv_handoff:
            self._awaiting_mpv_handoff = False
            self.canvas.set_render_mode("mpv")

    def _sync_mpv_to_current_and_switch(self) -> None:
        self._awaiting_mpv_handoff = False
        self._handoff_timer.stop()
        if self._mpv is not None and self._video_path:
            self._mpv_seek_async(self._current_pts_ms / 1000.0, exact=True)
        self.canvas.set_render_mode("mpv")

    def _sync_from_mpv(self) -> None:
        if self._mpv is None or not self._video_path:
            return
        try:
            # Update duration from mpv if PyAV index hasn't arrived yet
            if self._duration_ms <= 0:
                dur = getattr(self._mpv, "duration", None)
                if dur is not None and float(dur) > 0:
                    self._duration_ms = int(round(float(dur) * 1000.0))
                    self.seek_slider.set_range(self._duration_ms, self._frame_count, self._fps)

            paused = bool(self._mpv.pause)
            playing = not paused
            if playing != self._is_playing:
                self._is_playing = playing
                self.play_btn.setText("暂停" if playing else "播放")
                self.playback_state_changed.emit(playing)

            # Never overwrite local frame/pts with stale mpv.time_pos when PyAV owns paused display
            if not self._is_playing and self.canvas.render_mode() == "pyav":
                return

            # Never overwrite local frame/pts with stale mpv.time_pos during or right after user seeks
            if self._is_seek_guarded():
                return

            time_pos = self._mpv.time_pos
            if time_pos is not None:
                pts_ms = max(0, int(round(float(time_pos) * 1000.0)))
                frame_idx = self._pts_to_frame(pts_ms)
                if frame_idx != self._current_frame or abs(pts_ms - self._current_pts_ms) >= 5:
                    self._current_pts_ms = pts_ms
                    self._current_frame = frame_idx
                    self._update_readout()
                    self.frame_changed.emit(frame_idx, pts_ms)
        except Exception:
            pass

    def _on_slider_clicked(self, target_ms: int) -> None:
        self.seek_to_ms(target_ms, coalesce=False)

    def _on_slider_scrubbed(self, target_ms: int) -> None:
        self.seek_to_ms(target_ms, coalesce=True)

    def _on_slider_finished(self, target_ms: int) -> None:
        self.seek_to_ms(target_ms, coalesce=False)

    def set_item_markers(self, items: list[AnchorItem]) -> None:
        """Display colored timeline ticks on the seek slider for all project items."""
        markers: list[tuple[int, int, str]] = []
        for item in items:
            if item.align_result is not None:
                ar = item.align_result
                flags = set(ar.flags)
                if "ROI_CHECK" in flags or "MOVE_SCALE" in flags or "CROSSFADE" in flags:
                    kind = "check"
                elif "FADE_IN" in flags or "FADE_OUT" in flags:
                    kind = "fade"
                else:
                    kind = "ok"
                markers.append((int(ar.start_ms), int(ar.end_ms), kind))
            elif item.rough_start_ms is not None:
                end_ms = (
                    item.rough_end_ms
                    if item.rough_end_ms is not None
                    else item.rough_start_ms + 1500
                )
                markers.append((int(item.rough_start_ms), int(end_ms), "pending"))
            else:
                markers.append((int(item.anchor_pts_ms), int(item.anchor_pts_ms + 500), "pending"))
        self.seek_slider.set_markers(markers)

    def load_video(self, path: str | Path, video_info: VideoInfo | None = None) -> bool:
        """Load a video file into libmpv (or fallback state) and bind its PTS index."""
        video_path = str(Path(path))
        self._video_path = video_path
        self._ass_track_added = False
        self._forward_step_timer.stop()
        self._step_exact_timer.stop()
        self._seek_coalesce_timer.stop()
        self._seek_settle_timer.stop()
        self._in_seek_burst = False
        self._pending_forward_frames = 0
        self._pending_seek_sec = None
        self._awaiting_mpv_handoff = False
        self._handoff_timer.stop()
        self.canvas.set_render_mode("mpv")
        self._close_preview_backend()

        if video_info is not None:
            self._video_info = video_info
            self._fps = max(1.0, float(video_info.fps or 23.976))
            self._pts_ms_list = list(video_info.pts_ms_list)
            self._frame_count = int(video_info.frame_count or len(self._pts_ms_list))
            self._duration_ms = int(video_info.duration_ms)
            if self._duration_ms <= 0 and self._pts_ms_list:
                self._duration_ms = int(self._pts_ms_list[-1])
            self.canvas.set_video_dimensions(video_info.width, video_info.height)
            self._init_preview_backend(video_info)
        else:
            self._video_info = VideoInfo(path=video_path)
            self._pts_ms_list = []
            self._frame_count = 0
            self._duration_ms = 0

        self.seek_slider.set_range(self._duration_ms, self._frame_count, self._fps)
        self._current_frame = 0
        self._current_pts_ms = self._pts_ms_list[0] if self._pts_ms_list else 0
        self._is_playing = False
        self.play_btn.setText("播放")
        self.canvas.set_status_hint(f"已加载: {Path(video_path).name}")

        if self._mpv is not None:
            try:
                self._mpv.pause = True
                self._mpv.play(video_path)
                self._mpv.speed = self._speed
            except Exception:
                pass

        self._update_readout()
        self.video_loaded.emit(video_path)
        self.frame_changed.emit(self._current_frame, self._current_pts_ms)
        return True

    def set_video_info(self, video_info: VideoInfo) -> None:
        """Update cached video metadata and PTS index after background indexing completes."""
        self._video_info = video_info
        self._fps = max(1.0, float(video_info.fps or 23.976))
        self._pts_ms_list = list(video_info.pts_ms_list)
        self._frame_count = int(video_info.frame_count or len(self._pts_ms_list))
        self._duration_ms = int(video_info.duration_ms)
        if self._duration_ms <= 0 and self._pts_ms_list:
            self._duration_ms = int(self._pts_ms_list[-1])
        self.canvas.set_video_dimensions(video_info.width, video_info.height)
        self.seek_slider.set_range(self._duration_ms, self._frame_count, self._fps)
        self._init_preview_backend(video_info)
        self._update_readout()

    def toggle_play(self) -> bool:
        """Toggle play/pause and return the new ``is_playing`` state."""
        self.set_paused(self._is_playing)
        return self._is_playing

    def set_paused(self, paused: bool) -> None:
        want_pause = bool(paused)
        if want_pause:
            self._awaiting_mpv_handoff = False
            self._handoff_timer.stop()
            was_playing = self._is_playing
            self._is_playing = False
            self.play_btn.setText("播放")
            if self._mpv is not None:
                try:
                    self._mpv.pause = True
                    if was_playing and self.canvas.render_mode() == "mpv":
                        tp = getattr(self._mpv, "time_pos", None)
                        if tp is not None:
                            pts_ms = max(0, int(round(float(tp) * 1000.0)))
                            self._current_pts_ms = pts_ms
                            self._current_frame = self._pts_to_frame(pts_ms)
                            self._update_readout()
                except Exception:
                    pass
            self.playback_state_changed.emit(False)
            return

        # Resuming playback: seamless handoff from PyAV to libmpv
        self._is_playing = True
        self.play_btn.setText("暂停")
        if self.canvas.render_mode() == "pyav":
            if self._mpv is not None and self._video_path:
                self._awaiting_mpv_handoff = True
                self._handoff_timer.start()
                self._mpv_seek_async(self._current_pts_ms / 1000.0, exact=True)
                try:
                    self._mpv.pause = False
                except Exception:
                    pass
            else:
                self.canvas.set_render_mode("mpv")
        elif self._mpv is not None:
            try:
                self._mpv.pause = False
            except Exception:
                pass
        self.playback_state_changed.emit(True)

    def set_speed(self, speed: float) -> None:
        self._speed = max(0.1, min(16.0, float(speed)))
        self._sync_speed_combo(self._speed)
        if self._mpv is not None:
            try:
                self._mpv.speed = self._speed
            except Exception:
                pass

    def get_speed(self) -> float:
        return self._speed

    def step_frames(self, delta: int) -> None:
        """Step forward or backward by ``delta`` frames smoothly without keyframe jumping."""
        delta = int(delta)
        if delta == 0:
            return
        was_paused = not self._is_playing
        self.set_paused(True)
        prev_frame = self._current_frame
        target = max(0, prev_frame + delta)
        if self._frame_count > 0:
            target = min(target, self._frame_count - 1)
        actual_delta = target - prev_frame
        pts_ms = self._frame_to_pts(target)
        self._current_frame = target
        self._current_pts_ms = pts_ms
        self._update_readout()
        self.frame_changed.emit(self._current_frame, self._current_pts_ms)

        if actual_delta == 0:
            return

        if self._can_use_pyav_preview():
            self._last_user_seek_monotonic = time.monotonic()
            self._request_pyav_frame(target, direction_hint=1 if actual_delta > 0 else -1)
            return

        now = time.monotonic()
        # Forward stepping: use fast sequential `frame-step N seek` without GOP rewind or keyframe jumps
        if actual_delta > 0 and was_paused and not self._step_exact_timer.isActive():
            self._last_user_seek_monotonic = now
            self._pending_seek_sec = pts_ms / 1000.0
            is_burst = (
                self._last_step_monotonic > 0.0
                and (now - self._last_step_monotonic) < self._BURST_THRESHOLD_SEC
            )
            self._last_step_monotonic = now

            if is_burst or self._mpv_is_seeking() or self._forward_step_timer.isActive():
                self._pending_forward_frames += actual_delta
                if not self._forward_step_timer.isActive():
                    self._forward_step_timer.start()
            else:
                if not self._mpv_frame_step_async(actual_delta):
                    self._mpv_seek_async(pts_ms / 1000.0, exact=True)
            return

        # Backward stepping or transitioning from playing: inflight-gated exact seek (NEVER keyframes)
        self._schedule_exact_step_seek(pts_ms / 1000.0)

    def step_ms(self, delta_ms: int) -> None:
        """Step forward or backward by ``delta_ms`` milliseconds using exact seeks (never keyframes)."""
        target = max(0, self._current_pts_ms + int(delta_ms))
        if self._duration_ms > 0:
            target = min(target, self._duration_ms)
        self._current_pts_ms = target
        self._current_frame = self._pts_to_frame(target)
        self._update_readout()
        self.frame_changed.emit(self._current_frame, self._current_pts_ms)
        if self._can_use_pyav_preview():
            self._last_user_seek_monotonic = time.monotonic()
            self._request_pyav_frame(self._current_frame, direction_hint=1 if delta_ms >= 0 else -1)
            return
        self._schedule_exact_step_seek(target / 1000.0)

    def seek_to_frame(self, frame_idx: int) -> None:
        prev_frame = self._current_frame
        target = max(0, int(frame_idx))
        if self._frame_count > 0:
            target = min(target, self._frame_count - 1)
        pts_ms = self._frame_to_pts(target)
        self._current_frame = target
        self._current_pts_ms = pts_ms
        self._update_readout()
        self.frame_changed.emit(self._current_frame, self._current_pts_ms)
        if self._can_use_pyav_preview():
            self._last_user_seek_monotonic = time.monotonic()
            direction = 1 if target >= prev_frame else -1
            self._request_pyav_frame(target, direction_hint=direction)
            return
        self._schedule_mpv_seek(pts_ms / 1000.0, force_exact_now=True)

    def seek_to_ms(self, pts_ms: int, *, coalesce: bool | None = False) -> None:
        prev_frame = self._current_frame
        target_ms = max(0, int(pts_ms))
        if self._duration_ms > 0:
            target_ms = min(target_ms, self._duration_ms)
        self._current_pts_ms = target_ms
        self._current_frame = self._pts_to_frame(target_ms)
        self._update_readout()
        self.frame_changed.emit(self._current_frame, self._current_pts_ms)
        if self._can_use_pyav_preview():
            self._last_user_seek_monotonic = time.monotonic()
            direction = 1 if self._current_frame >= prev_frame else -1
            self._request_pyav_frame(self._current_frame, direction_hint=direction)
            return
        if coalesce is True:
            self._schedule_mpv_seek(target_ms / 1000.0, force_keyframes=True)
        elif coalesce is False:
            self._schedule_mpv_seek(target_ms / 1000.0, force_exact_now=True)
        else:
            self._schedule_mpv_seek(target_ms / 1000.0)

    def set_roi(
        self,
        roi_norm: RoiNorm | None,
        *,
        label: str = "",
        warning: bool = False,
        emit: bool = False,
        as_draw: bool = False,
    ) -> None:
        self.canvas.set_roi_state(roi_norm, label=label, warning=warning)
        if emit:
            cur = self.canvas.get_roi_norm()
            self.roi_changed.emit(cur)
            if cur is not None:
                if as_draw:
                    self.roi_drawn.emit(cur)
                else:
                    self.roi_adjusted.emit(cur)

    def get_roi(self) -> RoiNorm | None:
        return self.canvas.get_roi_norm()

    def set_eyedropper_mode(self, enabled: bool) -> None:
        self.canvas.set_eyedropper_mode(enabled)

    def set_preview_image(self, image: QImage | None) -> None:
        self.canvas.set_preview_image(image)

    def set_ass_preview_enabled(
        self,
        enabled: bool,
        ass_path: str | Path | None = None,
    ) -> None:
        """Toggle live ASS subtitle preview via libmpv/libass ``sub_add`` / ``sub_reload``."""
        self._ass_preview_enabled = bool(enabled)
        if self.ass_preview_btn.isChecked() != self._ass_preview_enabled:
            self.ass_preview_btn.blockSignals(True)
            self.ass_preview_btn.setChecked(self._ass_preview_enabled)
            self.ass_preview_btn.blockSignals(False)

        self.canvas.set_ass_overlay_hint(self._ass_preview_enabled)

        if ass_path is not None:
            self._ass_preview_path = str(Path(ass_path))

        if self._mpv is not None:
            try:
                if self._ass_preview_enabled and self._ass_preview_path:
                    if not self._ass_track_added:
                        self._mpv.sub_add(self._ass_preview_path, "select")
                        self._ass_track_added = True
                    else:
                        self._mpv.command("sub-reload")
                    self._mpv.sub_visibility = True
                else:
                    self._mpv.sub_visibility = False
            except Exception:
                pass

        if self._ass_preview_enabled and self.canvas.render_mode() == "pyav":
            self._sync_mpv_to_current_and_switch()

        self.ass_preview_toggled.emit(self._ass_preview_enabled)

    def update_ass_preview_file(self, ass_path: str | Path) -> None:
        """Load or hot-reload a generated temporary ``.ass`` file inside libmpv."""
        self._ass_preview_path = str(Path(ass_path))
        if not self._ass_preview_enabled or self._mpv is None:
            return
        try:
            if not self._ass_track_added:
                self._mpv.sub_add(self._ass_preview_path, "select")
                self._ass_track_added = True
            else:
                self._mpv.command("sub-reload")
            self._mpv.sub_visibility = True
        except Exception:
            pass

    def current_frame(self) -> int:
        return self._current_frame

    def current_pts_ms(self) -> int:
        return self._current_pts_ms

    def shutdown(self) -> None:
        self._poll_timer.stop()
        self._forward_step_timer.stop()
        self._step_exact_timer.stop()
        self._seek_coalesce_timer.stop()
        self._seek_settle_timer.stop()
        self._handoff_timer.stop()
        self._close_preview_backend()
        if isinstance(self.canvas, _MpvGLCanvas):
            self.canvas.shutdown_gl()
        if self._mpv is not None:
            try:
                self._mpv.terminate()
            except Exception:
                pass
            self._mpv = None

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)
