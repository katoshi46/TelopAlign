"""Multi-slot keyboard & mouse-wheel input manager with focus guard and hold-to-speed."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QKeyEvent, QKeySequence, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QLineEdit,
    QPlainTextEdit,
    QTextEdit,
    QWidget,
)

from core.config import AppConfig, normalize_trigger

_MODIFIER_ONLY_KEYS: frozenset[int] = frozenset(
    {
        int(Qt.Key.Key_Control),
        int(Qt.Key.Key_Shift),
        int(Qt.Key.Key_Alt),
        int(Qt.Key.Key_AltGr),
        int(Qt.Key.Key_Meta),
        int(Qt.Key.Key_Super_L),
        int(Qt.Key.Key_Super_R),
    }
)

_QT_KEY_MAP: dict[int, str] = {
    int(Qt.Key.Key_Space): "Space",
    int(Qt.Key.Key_Left): "Left",
    int(Qt.Key.Key_Right): "Right",
    int(Qt.Key.Key_Up): "Up",
    int(Qt.Key.Key_Down): "Down",
    int(Qt.Key.Key_Return): "Return",
    int(Qt.Key.Key_Enter): "Return",
    int(Qt.Key.Key_Escape): "Escape",
    int(Qt.Key.Key_Tab): "Tab",
    int(Qt.Key.Key_Backtab): "Tab",
    int(Qt.Key.Key_Backspace): "Backspace",
    int(Qt.Key.Key_Delete): "Delete",
    int(Qt.Key.Key_Backslash): "Backslash",
    int(Qt.Key.Key_PageUp): "PageUp",
    int(Qt.Key.Key_PageDown): "PageDown",
    int(Qt.Key.Key_Home): "Home",
    int(Qt.Key.Key_End): "End",
    int(Qt.Key.Key_BracketLeft): "[",
    int(Qt.Key.Key_BracketRight): "]",
    int(Qt.Key.Key_Minus): "-",
    int(Qt.Key.Key_Equal): "=",
    int(Qt.Key.Key_Comma): ",",
    int(Qt.Key.Key_Period): ".",
    int(Qt.Key.Key_Slash): "/",
    int(Qt.Key.Key_Semicolon): ";",
    int(Qt.Key.Key_Apostrophe): "'",
    int(Qt.Key.Key_QuoteLeft): "`",
}

_TEXT_INPUT_TYPES = (
    QLineEdit,
    QPlainTextEdit,
    QTextEdit,
    QAbstractSpinBox,
)


def _extract_modifiers(mods: Qt.KeyboardModifier) -> list[str]:
    result: list[str] = []
    if mods & Qt.KeyboardModifier.ControlModifier:
        result.append("Ctrl")
    if mods & Qt.KeyboardModifier.AltModifier:
        result.append("Alt")
    if mods & Qt.KeyboardModifier.ShiftModifier:
        result.append("Shift")
    return result


def qt_key_to_token(key: int) -> str:
    """Convert a ``Qt.Key`` integer to a canonical key token (without modifiers)."""
    if key in _MODIFIER_ONLY_KEYS or key == int(Qt.Key.Key_unknown):
        return ""
    if key in _QT_KEY_MAP:
        return _QT_KEY_MAP[key]
    if int(Qt.Key.Key_A) <= key <= int(Qt.Key.Key_Z):
        return chr(key)
    if int(Qt.Key.Key_0) <= key <= int(Qt.Key.Key_9):
        return chr(key)
    if int(Qt.Key.Key_F1) <= key <= int(Qt.Key.Key_F24):
        return f"F{key - int(Qt.Key.Key_F1) + 1}"
    text = QKeySequence(key).toString(QKeySequence.SequenceFormat.PortableText)
    return normalize_trigger(text) if text else ""


def qt_key_event_to_trigger(event: QKeyEvent) -> str:
    """Convert a ``QKeyEvent`` to a canonical normalized trigger string."""
    key_token = qt_key_to_token(int(event.key()))
    if not key_token:
        return ""
    mods = _extract_modifiers(event.modifiers())
    return normalize_trigger("+".join([*mods, key_token]))


def qt_wheel_event_to_trigger(event: QWheelEvent) -> str:
    """Convert a ``QWheelEvent`` to a canonical normalized trigger string."""
    delta = event.angleDelta().y()
    if delta == 0:
        # On Windows/macOS, holding Alt can swap vertical wheel delta into x.
        delta = event.angleDelta().x()
    if delta == 0:
        return ""
    direction = "WheelUp" if delta > 0 else "WheelDown"
    mods = _extract_modifiers(event.modifiers())
    return normalize_trigger("+".join([*mods, direction]))


def qt_mouse_event_to_trigger(event: QMouseEvent) -> str:
    """Convert Middle / Back / Forward mouse button events to a normalized trigger."""
    btn = event.button()
    if btn == Qt.MouseButton.MiddleButton:
        token = "MiddleClick"
    elif btn == Qt.MouseButton.BackButton:
        token = "MouseBack"
    elif btn == Qt.MouseButton.ForwardButton:
        token = "MouseForward"
    else:
        return ""
    mods = _extract_modifiers(event.modifiers())
    return normalize_trigger("+".join([*mods, token]))


def _base_key_token(normalized_trigger: str) -> str:
    if not normalized_trigger:
        return ""
    return normalized_trigger.split("+")[-1]


def is_text_editing_widget(widget: QWidget | None) -> bool:
    """Return True if ``widget`` accepts text or numeric keyboard input."""
    if widget is None:
        return False
    if isinstance(widget, _TEXT_INPUT_TYPES):
        return True
    if isinstance(widget, QComboBox) and widget.isEditable():
        return True
    parent = widget.parentWidget()
    if isinstance(parent, _TEXT_INPUT_TYPES):
        return True
    if isinstance(parent, QComboBox) and parent.isEditable():
        return True
    return False


def is_inside_dialog(widget: QWidget | None) -> bool:
    """Return True if ``widget`` is a ``QDialog`` or lives inside one."""
    cur = widget
    while cur is not None:
        if isinstance(cur, QDialog):
            return True
        cur = cur.parentWidget()
    return False


class InputManager(QObject):
    """Routes multi-slot keyboard & mouse triggers with focus guard and hold-to-speed."""

    action_triggered = Signal(str)
    hold_speed_started = Signal(float)
    hold_speed_ended = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        parent: QObject | None = None,
        *,
        scope_widget: QWidget | None = None,
        wheel_zone_widget: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self._scope_widget = scope_widget
        self._wheel_zone_widget = wheel_zone_widget
        self._trigger_map: dict[str, list[str]] = {}
        self._hold_active: bool = False
        self._hold_base_key: str = ""
        self._hold_is_mouse: bool = False
        self.refresh_bindings()

    @property
    def is_hold_active(self) -> bool:
        return self._hold_active

    def set_scope_widget(self, widget: QWidget | None) -> None:
        """Restrict event handling to ``widget`` and its descendants when set."""
        self._scope_widget = widget

    def set_wheel_zone_widget(self, widget: QWidget | None) -> None:
        """Restrict unmodified mouse-wheel shortcuts to ``widget`` and its descendants."""
        self._wheel_zone_widget = widget

    @staticmethod
    def _is_inside_widget(watched: QObject, container: QWidget) -> bool:
        if watched is container:
            return True
        if isinstance(watched, QWidget):
            return container.isAncestorOf(watched)
        return False

    def update_config(self, config: AppConfig) -> None:
        """Apply a new ``AppConfig`` and rebuild the trigger lookup table."""
        self.config = config
        self.refresh_bindings()

    def refresh_bindings(self) -> None:
        """Rebuild reverse lookup mapping ``normalized_trigger -> [action_ids]``."""
        mapping: dict[str, list[str]] = {}
        for action_id, triggers in self.config.keymap.bindings.items():
            for raw in triggers:
                norm = normalize_trigger(raw)
                if not norm:
                    continue
                bucket = mapping.setdefault(norm, [])
                if action_id not in bucket:
                    bucket.append(action_id)
        self._trigger_map = mapping

    def resolve_actions(self, trigger: str) -> list[str]:
        """Return bound action IDs for a trigger string (normalizing first)."""
        norm = normalize_trigger(trigger)
        if not norm:
            return []
        return list(self._trigger_map.get(norm, []))

    def _belongs_to_scope(self, watched: QObject) -> bool:
        if self._scope_widget is None:
            return True
        if watched is self._scope_widget:
            return True
        if isinstance(watched, QWidget):
            return (
                watched.window() is self._scope_widget
                or self._scope_widget.isAncestorOf(watched)
            )
        return False

    def _is_modal_blocked(self, watched: QObject) -> bool:
        active_modal = QApplication.activeModalWidget()
        if isinstance(active_modal, QDialog):
            return True
        if isinstance(watched, QWidget) and is_inside_dialog(watched):
            return True
        focus_w = QApplication.focusWidget()
        if isinstance(focus_w, QWidget) and is_inside_dialog(focus_w):
            return True
        return False

    def _is_focus_guarded_for_key(self, watched: QObject) -> bool:
        focus_w = QApplication.focusWidget()
        if is_text_editing_widget(focus_w):
            return True
        if isinstance(watched, QWidget) and is_text_editing_widget(watched):
            return True
        return False

    def _release_hold(self) -> None:
        if not self._hold_active:
            return
        self._hold_active = False
        self._hold_base_key = ""
        self._hold_is_mouse = False
        self.hold_speed_ended.emit(str(self.config.playback.hold_release_action))

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        etype = event.type()

        if etype == QEvent.Type.WindowDeactivate and self._hold_active:
            if self._belongs_to_scope(watched):
                self._release_hold()
            return False

        if etype not in (
            QEvent.Type.KeyPress,
            QEvent.Type.KeyRelease,
            QEvent.Type.Wheel,
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonRelease,
        ):
            return False

        if not self._belongs_to_scope(watched):
            return False

        if self._is_modal_blocked(watched):
            return False

        if etype == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            return self._handle_key_press(watched, event)

        if etype == QEvent.Type.KeyRelease and isinstance(event, QKeyEvent):
            return self._handle_key_release(event)

        if etype == QEvent.Type.Wheel and isinstance(event, QWheelEvent):
            return self._handle_wheel(watched, event)

        if etype == QEvent.Type.MouseButtonPress and isinstance(event, QMouseEvent):
            return self._handle_mouse_press(watched, event)

        if etype == QEvent.Type.MouseButtonRelease and isinstance(event, QMouseEvent):
            return self._handle_mouse_release(event)

        return False

    def _handle_key_press(self, watched: QObject, event: QKeyEvent) -> bool:
        trigger = qt_key_event_to_trigger(event)
        if not trigger:
            return False

        # Always allow Save / Save As chords even when focus is inside a text-editing widget
        if self._is_focus_guarded_for_key(watched):
            guarded_actions = self._trigger_map.get(trigger) or []
            if "save_project" in guarded_actions or trigger == "Ctrl+S":
                self.action_triggered.emit("save_project")
                return True
            if trigger == "Ctrl+Shift+S":
                self.action_triggered.emit("save_project_as")
                return True
            return False

        actions = self._trigger_map.get(trigger)
        if not actions:
            # Built-in Undo/Redo & Save As shortcuts when focus is NOT in a text-editing widget
            if trigger == "Ctrl+Shift+S":
                self.action_triggered.emit("save_project_as")
                return True
            if trigger == "Ctrl+Z":
                self.action_triggered.emit("undo")
                return True
            if trigger in ("Ctrl+Y", "Ctrl+Shift+Z"):
                self.action_triggered.emit("redo")
                return True
            return False

        if "speed_hold" in actions:
            if event.isAutoRepeat():
                return True
            if not self._hold_active:
                self._hold_active = True
                self._hold_base_key = _base_key_token(trigger)
                self._hold_is_mouse = False
                self.hold_speed_started.emit(float(self.config.playback.hold_speed))
            return True

        for action_id in actions:
            self.action_triggered.emit(action_id)
        return True

    def _handle_key_release(self, event: QKeyEvent) -> bool:
        if not self._hold_active or self._hold_is_mouse:
            return False
        if event.isAutoRepeat():
            return True
        released_token = qt_key_to_token(int(event.key()))
        if released_token and released_token == self._hold_base_key:
            self._release_hold()
            return True
        return False

    def _handle_wheel(self, watched: QObject, event: QWheelEvent) -> bool:
        if isinstance(watched, QWidget) and is_text_editing_widget(watched):
            return False
        trigger = qt_wheel_event_to_trigger(event)
        if not trigger:
            return False
        has_modifier = "+" in trigger
        if self._wheel_zone_widget is not None and not has_modifier:
            if not self._is_inside_widget(watched, self._wheel_zone_widget):
                return False
        actions = self._trigger_map.get(trigger)
        if not actions:
            return False
        for action_id in actions:
            if action_id != "speed_hold":
                self.action_triggered.emit(action_id)
        event.accept()
        return True

    def _handle_mouse_press(self, watched: QObject, event: QMouseEvent) -> bool:
        if isinstance(watched, QWidget) and is_text_editing_widget(watched):
            return False
        trigger = qt_mouse_event_to_trigger(event)
        if not trigger:
            return False
        actions = self._trigger_map.get(trigger)
        if not actions:
            return False
        if "speed_hold" in actions:
            if not self._hold_active:
                self._hold_active = True
                self._hold_base_key = _base_key_token(trigger)
                self._hold_is_mouse = True
                self.hold_speed_started.emit(float(self.config.playback.hold_speed))
            event.accept()
            return True
        for action_id in actions:
            self.action_triggered.emit(action_id)
        event.accept()
        return True

    def _handle_mouse_release(self, event: QMouseEvent) -> bool:
        if not self._hold_active or not self._hold_is_mouse:
            return False
        trigger = qt_mouse_event_to_trigger(event)
        if trigger and _base_key_token(trigger) == self._hold_base_key:
            self._release_hold()
            event.accept()
            return True
        return False
