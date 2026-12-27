"""Application configuration, keymap normalization, conflict detection, and presets."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .models import AlignEngineName

StepMode = Literal["frames", "ms"]
HoldReleaseAction = Literal["restore", "pause"]

ACTION_LABELS: dict[str, str] = {
    "play_pause": "播放 / 暂停",
    "frame_prev": "上一帧 (-1帧)",
    "frame_next": "下一帧 (+1帧)",
    "fast_prev": "倍率快退",
    "fast_next": "倍率快进",
    "big_prev": "大跳后退",
    "big_next": "大跳前进",
    "speed_hold": "按住临时倍速",
    "speed_down": "降低倍速档位",
    "speed_up": "提高倍速档位",
    "speed_reset": "重置 1.0x 倍速",
    "confirm_enqueue": "提交本条并新建下一行",
    "copy_crop": "复制当前裁剪图",
    "toggle_ass_preview": "开关 ASS 实时预览",
    "prev_item": "上一条字幕",
    "next_item": "下一条字幕",
    "jump_item_start": "跳到当前行首帧",
    "jump_item_end": "跳到当前行尾帧",
    "save_project": "保存工程",
}

_MODIFIER_ORDER = ("Ctrl", "Alt", "Shift")

_MODIFIER_ALIASES: dict[str, str] = {
    "ctrl": "Ctrl",
    "control": "Ctrl",
    "alt": "Alt",
    "option": "Alt",
    "shift": "Shift",
}

_KEY_ALIASES: dict[str, str] = {
    "wheelup": "WheelUp",
    "wheel_up": "WheelUp",
    "scrollup": "WheelUp",
    "wheeldown": "WheelDown",
    "wheel_down": "WheelDown",
    "scrolldown": "WheelDown",
    "middleclick": "MiddleClick",
    "middle_click": "MiddleClick",
    "midclick": "MiddleClick",
    "mouseback": "MouseBack",
    "mouse_back": "MouseBack",
    "xbutton1": "MouseBack",
    "mouseforward": "MouseForward",
    "mouse_forward": "MouseForward",
    "xbutton2": "MouseForward",
    "left": "Left",
    "right": "Right",
    "up": "Up",
    "down": "Down",
    "space": "Space",
    "spacebar": "Space",
    "return": "Return",
    "enter": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "backspace": "Backspace",
    "del": "Delete",
    "delete": "Delete",
    "backslash": "Backslash",
    "\\ ": "Backslash",
    "\\": "Backslash",
    "pgup": "PageUp",
    "pageup": "PageUp",
    "pgdn": "PageDown",
    "pagedown": "PageDown",
    "home": "Home",
    "end": "End",
}


def normalize_trigger(trigger: str) -> str:
    """Canonicalize keyboard/mouse trigger string to ``Ctrl+Alt+Shift+<Key>``."""
    raw = trigger.strip()
    if not raw:
        return ""

    parts = [p.strip() for p in raw.split("+") if p.strip()]
    if not parts:
        return ""

    modifiers: set[str] = set()
    key_token: str | None = None

    for part in parts:
        lower = part.lower()
        if lower in _MODIFIER_ALIASES and key_token is None:
            modifiers.add(_MODIFIER_ALIASES[lower])
        elif lower in _MODIFIER_ALIASES and part is not parts[-1]:
            modifiers.add(_MODIFIER_ALIASES[lower])
        else:
            key_token = part

    if key_token is None:
        return ""

    lower_key = key_token.lower()
    if lower_key in _KEY_ALIASES:
        canonical_key = _KEY_ALIASES[lower_key]
    elif len(key_token) == 1:
        canonical_key = key_token.upper() if key_token.isalpha() else key_token
    elif lower_key.startswith("f") and lower_key[1:].isdigit():
        canonical_key = f"F{int(lower_key[1:])}"
    else:
        canonical_key = key_token

    ordered_mods = [m for m in _MODIFIER_ORDER if m in modifiers]
    return "+".join([*ordered_mods, canonical_key])


def find_binding_conflicts(bindings: dict[str, list[str]]) -> dict[str, list[str]]:
    """Return ``{normalized_trigger: [action_ids]}`` for triggers bound to >= 2 actions."""
    trigger_to_actions: dict[str, list[str]] = {}
    for action_id, triggers in bindings.items():
        seen_for_action: set[str] = set()
        for trigger in triggers:
            norm = normalize_trigger(trigger)
            if not norm or norm in seen_for_action:
                continue
            seen_for_action.add(norm)
            trigger_to_actions.setdefault(norm, []).append(action_id)
    return {
        trig: actions
        for trig, actions in trigger_to_actions.items()
        if len(actions) >= 2
    }


KEYMAP_PRESETS: dict[str, dict[str, list[str]]] = {
    "aegisub_default": {
        "play_pause": ["Space"],
        "frame_prev": ["Left", "WheelUp"],
        "frame_next": ["Right", "WheelDown"],
        "fast_prev": ["Alt+Left", "Alt+WheelUp"],
        "fast_next": ["Alt+Right", "Alt+WheelDown"],
        "big_prev": ["Shift+Left", "Shift+WheelUp"],
        "big_next": ["Shift+Right", "Shift+WheelDown"],
        "speed_hold": ["E"],
        "speed_down": ["["],
        "speed_up": ["]"],
        "speed_reset": ["Backslash"],
        "confirm_enqueue": ["Return", "G", "MiddleClick"],
        "copy_crop": ["Ctrl+Shift+C"],
        "toggle_ass_preview": ["P"],
        "prev_item": ["Up"],
        "next_item": ["Down"],
        "jump_item_start": ["Ctrl+1"],
        "jump_item_end": ["Ctrl+4"],
        "save_project": ["Ctrl+S"],
    },
    "one_hand_fast": {
        "play_pause": ["Space"],
        "frame_prev": ["A", "WheelUp"],
        "frame_next": ["D", "WheelDown"],
        "fast_prev": ["Alt+1", "Alt+WheelUp"],
        "fast_next": ["Alt+2", "Alt+WheelDown"],
        "big_prev": ["Q", "Shift+WheelUp"],
        "big_next": ["Shift+D", "Shift+WheelDown"],
        "speed_hold": ["W"],
        "speed_down": ["Z"],
        "speed_up": ["C"],
        "speed_reset": ["X"],
        "confirm_enqueue": ["F", "G", "MiddleClick"],
        "copy_crop": ["Ctrl+Shift+C"],
        "toggle_ass_preview": ["V"],
        "prev_item": ["Alt+Q"],
        "next_item": ["Alt+E"],
        "jump_item_start": ["Ctrl+1"],
        "jump_item_end": ["Ctrl+4"],
        "save_project": ["Ctrl+S"],
    },
}


def _default_bindings() -> dict[str, list[str]]:
    return copy.deepcopy(KEYMAP_PRESETS["aegisub_default"])


@dataclass
class PlaybackConfig:
    default_speed: float = 1.0
    speed_presets: list[float] = field(
        default_factory=lambda: [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
    )
    hold_speed: float = 3.0
    hold_release_action: HoldReleaseAction = "restore"
    dual_backend_preview: bool = True
    preview_cache_mb: int = 400

    def to_dict(self) -> dict[str, Any]:
        return {
            "default_speed": self.default_speed,
            "speed_presets": [float(s) for s in self.speed_presets],
            "hold_speed": self.hold_speed,
            "hold_release_action": self.hold_release_action,
            "dual_backend_preview": bool(self.dual_backend_preview),
            "preview_cache_mb": int(self.preview_cache_mb),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PlaybackConfig:
        if not data:
            return cls()
        presets_raw = data.get("speed_presets")
        presets = (
            [float(s) for s in presets_raw]
            if presets_raw
            else [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
        )
        cache_mb = max(64, min(2048, int(data.get("preview_cache_mb", 400))))
        return cls(
            default_speed=float(data.get("default_speed", 1.0)),
            speed_presets=presets,
            hold_speed=float(data.get("hold_speed", 3.0)),
            hold_release_action=data.get("hold_release_action", "restore"),
            dual_backend_preview=bool(data.get("dual_backend_preview", True)),
            preview_cache_mb=cache_mb,
        )


@dataclass
class StepConfig:
    fast_step_mode: StepMode = "frames"
    fast_step_frames: int = 10
    fast_step_ms: int = 500
    big_step_mode: StepMode = "frames"
    big_step_value: int = 60

    def to_dict(self) -> dict[str, Any]:
        return {
            "fast_step_mode": self.fast_step_mode,
            "fast_step_frames": self.fast_step_frames,
            "fast_step_ms": self.fast_step_ms,
            "big_step_mode": self.big_step_mode,
            "big_step_value": self.big_step_value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> StepConfig:
        if not data:
            return cls()
        return cls(
            fast_step_mode=data.get("fast_step_mode", "frames"),
            fast_step_frames=int(data.get("fast_step_frames", 10)),
            fast_step_ms=int(data.get("fast_step_ms", 500)),
            big_step_mode=data.get("big_step_mode", "frames"),
            big_step_value=int(data.get("big_step_value", 60)),
        )


@dataclass
class AlignerConfig:
    engine: AlignEngineName = "cv"
    window_sec: float = 8.0
    import_margin_sec: float = 2.0
    save_hard_samples: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "window_sec": self.window_sec,
            "import_margin_sec": self.import_margin_sec,
            "save_hard_samples": self.save_hard_samples,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AlignerConfig:
        if not data:
            return cls()
        return cls(
            engine=data.get("engine", "cv"),
            window_sec=float(data.get("window_sec", 8.0)),
            import_margin_sec=float(data.get("import_margin_sec", 2.0)),
            save_hard_samples=bool(data.get("save_hard_samples", False)),
        )


@dataclass
class KeymapConfig:
    active_preset: str = "aegisub_default"
    bindings: dict[str, list[str]] = field(default_factory=_default_bindings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_preset": self.active_preset,
            "bindings": {k: list(v) for k, v in self.bindings.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> KeymapConfig:
        if not data:
            return cls()
        active_preset = str(data.get("active_preset", "aegisub_default"))
        base_preset = KEYMAP_PRESETS.get(active_preset, KEYMAP_PRESETS["aegisub_default"])
        bindings = copy.deepcopy(base_preset)
        raw_bindings = data.get("bindings")
        if isinstance(raw_bindings, dict):
            for action_id, triggers in raw_bindings.items():
                if isinstance(triggers, list):
                    bindings[str(action_id)] = [
                        normalize_trigger(str(t)) for t in triggers if str(t).strip()
                    ]
        return cls(
            active_preset=active_preset,
            bindings=bindings,
        )


@dataclass
class PromptPreset:
    name: str
    prompt: str

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "prompt": self.prompt}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PromptPreset:
        return cls(
            name=str(data.get("name", "")).strip() or "未命名预设",
            prompt=str(data.get("prompt", "")),
        )


def _default_prompt_presets() -> list[PromptPreset]:
    return [
        PromptPreset(
            name="日综花字/吐槽",
            prompt=(
                "你是日综字幕组翻译。请识别图片中编号的日文花字/综艺吐槽字幕，"
                "翻译为地道、有综艺感且简洁的中文，保留语气词与笑点，按 `#编号: 译文` 逐行输出。"
            ),
        ),
        PromptPreset(
            name="番剧招牌/屏幕文字",
            prompt=(
                "你是动画字幕组屏字翻译。请识别图片中编号的日文/英文招牌、路牌、手机消息与标题，"
                "翻译为简洁准确的中文（无多余解释），按 `#编号: 译文` 逐行输出。"
            ),
        ),
        PromptPreset(
            name="日剧人名/职务条",
            prompt=(
                "你是日剧字幕组翻译。请识别图片中编号的人物姓名、年龄、职业或地点时间条，"
                "保持格式工整（如 `姓名 / 职务`），按 `#编号: 译文` 逐行输出。"
            ),
        ),
    ]


@dataclass
class ApiConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    active_prompt_preset: str = "日综花字/吐槽"
    prompt_presets: list[PromptPreset] = field(default_factory=_default_prompt_presets)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "api_key": self.api_key,
            "model": self.model,
            "active_prompt_preset": self.active_prompt_preset,
            "prompt_presets": [p.to_dict() for p in self.prompt_presets],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ApiConfig:
        if not data:
            return cls()
        raw_presets = data.get("prompt_presets")
        presets = (
            [PromptPreset.from_dict(p) for p in raw_presets if isinstance(p, dict)]
            if isinstance(raw_presets, list) and raw_presets
            else _default_prompt_presets()
        )
        return cls(
            base_url=str(data.get("base_url", "")),
            api_key=str(data.get("api_key", "")),
            model=str(data.get("model", "")),
            active_prompt_preset=str(
                data.get("active_prompt_preset", presets[0].name if presets else "日综花字/吐槽")
            ),
            prompt_presets=presets,
        )


@dataclass
class AutosaveConfig:
    enabled: bool = True
    interval_sec: int = 60
    max_backups: int = 10
    autosave_dir: str = "autosave"

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "interval_sec": int(self.interval_sec),
            "max_backups": int(self.max_backups),
            "autosave_dir": str(self.autosave_dir),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AutosaveConfig:
        if not data:
            return cls()
        interval = max(10, min(600, int(data.get("interval_sec", 60))))
        max_backups = max(1, min(50, int(data.get("max_backups", 10))))
        autosave_dir = str(data.get("autosave_dir", "autosave")).strip() or "autosave"
        return cls(
            enabled=bool(data.get("enabled", True)),
            interval_sec=interval,
            max_backups=max_backups,
            autosave_dir=autosave_dir,
        )


@dataclass
class AppConfig:
    playback: PlaybackConfig = field(default_factory=PlaybackConfig)
    step: StepConfig = field(default_factory=StepConfig)
    aligner: AlignerConfig = field(default_factory=AlignerConfig)
    keymap: KeymapConfig = field(default_factory=KeymapConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    autosave: AutosaveConfig = field(default_factory=AutosaveConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "playback": self.playback.to_dict(),
            "step": self.step.to_dict(),
            "aligner": self.aligner.to_dict(),
            "keymap": self.keymap.to_dict(),
            "api": self.api.to_dict(),
            "autosave": self.autosave.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AppConfig:
        if not data:
            return cls()
        return cls(
            playback=PlaybackConfig.from_dict(data.get("playback")),
            step=StepConfig.from_dict(data.get("step")),
            aligner=AlignerConfig.from_dict(data.get("aligner")),
            keymap=KeymapConfig.from_dict(data.get("keymap")),
            api=ApiConfig.from_dict(data.get("api")),
            autosave=AutosaveConfig.from_dict(data.get("autosave")),
        )


def load_config(path: str | Path = "config.json") -> AppConfig:
    """Load AppConfig from JSON file, returning defaults if missing."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        return AppConfig()
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    return AppConfig.from_dict(raw)


def save_config(cfg: AppConfig, path: str | Path = "config.json") -> None:
    """Persist AppConfig as UTF-8 JSON."""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def apply_preset(cfg: AppConfig, preset_name: str) -> AppConfig:
    """Apply a built-in keymap preset to ``cfg`` in place and return it."""
    if preset_name not in KEYMAP_PRESETS:
        raise ValueError(
            f"Unknown preset {preset_name!r}; available: {sorted(KEYMAP_PRESETS)}"
        )
    cfg.keymap.active_preset = preset_name
    cfg.keymap.bindings = copy.deepcopy(KEYMAP_PRESETS[preset_name])
    return cfg


def export_keymap_preset(cfg: AppConfig, path: str | Path) -> None:
    """Export current keymap bindings and step preferences as shareable JSON."""
    payload = {
        "name": cfg.keymap.active_preset,
        "bindings": {k: list(v) for k, v in cfg.keymap.bindings.items()},
        "step": cfg.step.to_dict(),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def import_keymap_preset(cfg: AppConfig, path: str | Path) -> AppConfig:
    """Import a shareable keymap preset JSON into ``cfg`` and return it."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_bindings = payload.get("bindings", {})
    if not isinstance(raw_bindings, dict):
        raise ValueError("Preset JSON 'bindings' must be an object.")
    merged = copy.deepcopy(cfg.keymap.bindings)
    for action_id, triggers in raw_bindings.items():
        if isinstance(triggers, list):
            merged[str(action_id)] = [
                normalize_trigger(str(t)) for t in triggers if str(t).strip()
            ]
    cfg.keymap.bindings = merged
    cfg.keymap.active_preset = str(payload.get("name", "custom"))
    if isinstance(payload.get("step"), dict):
        cfg.step = StepConfig.from_dict(payload["step"])
    return cfg
