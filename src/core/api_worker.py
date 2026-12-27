"""OpenAI-compatible BYOK multimodal VLM translation client (stdlib-only HTTP)."""

from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from .config import ApiConfig
from .exporter import DEFAULT_PROMPT_TEMPLATE, parse_translation_reply
from .models import AnchorItem

_TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
_CODE_FENCE_RE = re.compile(r"^\s*```(?:[A-Za-z0-9_-]+)?\s*\n(.*?)\n?\s*```\s*$", re.DOTALL)
_SINGLE_PREFIX_RE = re.compile(
    r"^\s*(?:(?:#|\[|【)\s*[A-Za-z0-9_-]+\s*(?:\]|】)?\s*[:：\-—–]\s*|(?:译文|翻译结果|中文译文)\s*[:：]\s*)"
)


def build_chat_endpoint(base_url: str) -> str:
    """Normalize a user-provided OpenAI-compatible ``base_url`` to ``.../chat/completions``."""
    raw = (base_url or "").strip().rstrip("/")
    if not raw:
        raise ValueError("API Base URL 不能为空")

    parsed = urllib.parse.urlparse(raw)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"无效的 API Base URL: {base_url!r}")

    path = parsed.path.rstrip("/")
    low_path = path.lower()

    if low_path.endswith("/chat/completions"):
        final_path = path
    elif not path:
        final_path = "/v1/chat/completions"
    else:
        final_path = f"{path}/chat/completions"

    return urllib.parse.urlunparse(parsed._replace(path=final_path, params="", query="", fragment=""))


def _to_rgb_pil(image: Any) -> Image.Image:
    """Convert OpenCV BGR ndarray, PIL Image, or file path to an RGB PIL Image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        with Image.open(Path(image)) as img:
            return img.convert("RGB")

    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError("图像数组为空")
    if arr.ndim == 2:
        return Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
    if arr.ndim == 3 and arr.shape[2] == 3:
        # OpenCV BGR -> RGB
        rgb = np.ascontiguousarray(arr[:, :, ::-1], dtype=np.uint8)
        return Image.fromarray(rgb, mode="RGB")
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgba = np.ascontiguousarray(arr[:, :, [2, 1, 0, 3]], dtype=np.uint8)
        return Image.fromarray(rgba, mode="RGBA").convert("RGB")
    raise ValueError(f"不支持的图像数组形状: {arr.shape}")


def encode_image_to_data_url(
    image: Any,
    max_dim: int = 1024,
    fmt: str = "PNG",
) -> str:
    """Encode an OpenCV BGR ndarray, PIL Image, or image path as a base64 data URL."""
    rgb_img = _to_rgb_pil(image)

    limit = max(32, int(max_dim))
    w, h = rgb_img.size
    if max(w, h) > limit:
        scale = float(limit) / float(max(w, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        rgb_img = rgb_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    norm_fmt = (fmt or "PNG").strip().upper()
    if norm_fmt == "JPG":
        norm_fmt = "JPEG"

    buf = io.BytesIO()
    if norm_fmt == "JPEG":
        rgb_img.save(buf, format="JPEG", quality=90)
        mime = "image/jpeg"
    else:
        rgb_img.save(buf, format="PNG")
        mime = "image/png"

    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _extract_response_text(body: dict[str, Any]) -> str:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"API 响应缺少 choices 字段: {str(body)[:240]}")

    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = message.get("content")

    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts).strip()

    raise ValueError(f"API 响应缺少文本内容: {str(body)[:240]}")


def _read_http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:
        return str(exc.reason)
    if not raw:
        return str(exc.reason)
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if err:
                return str(err)
            if data.get("message"):
                return str(data["message"])
    except json.JSONDecodeError:
        pass
    return raw[:240]


def _make_headers(api_key: str) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    key = (api_key or "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _resolve_active_prompt(api_cfg: ApiConfig, explicit_prompt: str | None = None) -> str:
    if explicit_prompt and explicit_prompt.strip():
        return explicit_prompt.strip()
    presets = getattr(api_cfg, "prompt_presets", None) or []
    active_name = getattr(api_cfg, "active_prompt_preset", "")
    for preset in presets:
        if getattr(preset, "name", "") == active_name and getattr(preset, "prompt", "").strip():
            return preset.prompt.strip()
    for preset in presets:
        if getattr(preset, "prompt", "").strip():
            return preset.prompt.strip()
    return DEFAULT_PROMPT_TEMPLATE.strip()


def _clean_single_reply(raw_text: str) -> str:
    text = (raw_text or "").strip()
    m_fence = _CODE_FENCE_RE.match(text)
    if m_fence:
        text = m_fence.group(1).strip()

    # Strip accidental leading `#001:` / `译文：` prefix on single-item replies.
    text = _SINGLE_PREFIX_RE.sub("", text).strip()

    # Unwrap matching surrounding quotes if the model quoted the translation.
    if len(text) >= 2 and (
        (text[0] == '"' and text[-1] == '"')
        or (text[0] == "“" and text[-1] == "”")
    ):
        text = text[1:-1].strip()
    return text


def test_api_connection(
    api_cfg: ApiConfig,
    timeout_sec: float = 15.0,
) -> tuple[bool, str]:
    """Send a lightweight text-only probe to verify an OpenAI-compatible API endpoint."""
    try:
        endpoint = build_chat_endpoint(api_cfg.base_url)
    except ValueError as exc:
        return False, str(exc)

    model = (api_cfg.model or "").strip()
    if not model:
        return False, "请先填写 Model 名称"

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 16,
        "temperature": 0,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers=_make_headers(api_cfg.api_key),
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=max(1.0, float(timeout_sec))) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            body = json.loads(raw)
            _extract_response_text(body)
            return True, f"连接成功 ({model})"
    except urllib.error.HTTPError as exc:
        detail = _read_http_error_detail(exc)
        if exc.code in (401, 403):
            return False, f"鉴权失败 (HTTP {exc.code}): {detail}"
        return False, f"HTTP {exc.code}: {detail}"
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        return False, f"连接失败: {exc}"
    except (json.JSONDecodeError, ValueError) as exc:
        return False, f"响应解析失败: {exc}"


test_api_connection.__test__ = False  # type: ignore[attr-defined]


class ApiTranslationWorker:
    """Concurrent BYOK OpenAI-compatible multimodal VLM translation worker."""

    def __init__(
        self,
        api_cfg: ApiConfig,
        prompt_text: str | None = None,
        max_workers: int = 3,
        timeout_sec: float = 45.0,
        max_retries: int = 2,
        retry_backoff_sec: float = 0.5,
    ) -> None:
        self.api_cfg = api_cfg
        self.prompt_text = _resolve_active_prompt(api_cfg, prompt_text)
        self.max_workers = max(1, int(max_workers))
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = max(0.0, float(retry_backoff_sec))

    def _sleep_cancelable(
        self,
        seconds: float,
        cancel_event: threading.Event | None,
    ) -> bool:
        """Sleep up to ``seconds``. Returns ``True`` if cancelled early."""
        if seconds <= 0.0:
            return bool(cancel_event and cancel_event.is_set())
        if cancel_event is not None:
            return cancel_event.wait(timeout=seconds)
        time.sleep(seconds)
        return False

    def _post_chat_completions(
        self,
        messages: list[dict[str, Any]],
        *,
        cancel_event: threading.Event | None = None,
    ) -> str:
        endpoint = build_chat_endpoint(self.api_cfg.base_url)
        model = (self.api_cfg.model or "").strip()
        if not model:
            raise ValueError("API Model 不能为空")

        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.2,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = _make_headers(self.api_cfg.api_key)

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("翻译任务已取消")

            req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                body = json.loads(raw)
                return _extract_response_text(body)
            except urllib.error.HTTPError as exc:
                detail = _read_http_error_detail(exc)
                err = RuntimeError(f"HTTP {exc.code}: {detail}")
                if exc.code not in _TRANSIENT_HTTP_CODES or attempt >= self.max_retries:
                    raise err from exc
                last_err = err
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_err = RuntimeError(f"网络错误: {exc}")
                if attempt >= self.max_retries:
                    raise last_err from exc
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"API 返回了无效 JSON: {exc}") from exc

            backoff = self.retry_backoff_sec * (2 ** attempt)
            if self._sleep_cancelable(backoff, cancel_event):
                raise RuntimeError("翻译任务已取消")

        raise last_err or RuntimeError("API 请求失败")

    def translate_single(
        self,
        item: AnchorItem,
        crop_image: Any,
        *,
        prompt_text: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Translate a single cropped screen-text image using the configured VLM."""
        effective_prompt = (
            prompt_text.strip()
            if prompt_text and prompt_text.strip()
            else self.prompt_text
        )
        data_url = encode_image_to_data_url(crop_image, max_dim=1024, fmt="PNG")
        user_text = (
            f"{effective_prompt}\n\n"
            f"当前图片编号为 #{item.id}，请仅输出这一条的中文译文，不要附加解释。"
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        raw_reply = self._post_chat_completions(messages, cancel_event=cancel_event)
        return _clean_single_reply(raw_reply)

    def translate_batch(
        self,
        items: list[AnchorItem],
        crops: dict[str, Any],
        *,
        on_item_done: Callable[[str, str], None] | None = None,
        on_item_error: Callable[[str, str], None] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Translate multiple items concurrently with bounded retries and cancellation."""
        translations: dict[str, str] = {}
        errors: dict[str, str] = {}

        total = len(items)
        if total == 0:
            return translations, errors

        completed = 0
        pending_items: list[AnchorItem] = []

        for item in items:
            if item.id not in crops or crops[item.id] is None:
                msg = "缺少裁剪图，已跳过"
                errors[item.id] = msg
                completed += 1
                if on_item_error is not None:
                    on_item_error(item.id, msg)
                if on_progress is not None:
                    on_progress(completed, total)
            else:
                pending_items.append(item)

        if not pending_items:
            return translations, errors

        if cancel_event is not None and cancel_event.is_set():
            for item in pending_items:
                msg = "已取消"
                errors[item.id] = msg
                completed += 1
                if on_item_error is not None:
                    on_item_error(item.id, msg)
                if on_progress is not None:
                    on_progress(completed, total)
            return translations, errors

        def _run_one(it: AnchorItem) -> tuple[str, str]:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("翻译任务已取消")
            text = self.translate_single(
                it,
                crops[it.id],
                cancel_event=cancel_event,
            )
            return it.id, text

        workers = min(self.max_workers, len(pending_items))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            future_to_item: dict[concurrent.futures.Future[tuple[str, str]], AnchorItem] = {}
            for item in pending_items:
                if cancel_event is not None and cancel_event.is_set():
                    msg = "已取消"
                    errors[item.id] = msg
                    completed += 1
                    if on_item_error is not None:
                        on_item_error(item.id, msg)
                    if on_progress is not None:
                        on_progress(completed, total)
                    continue
                fut = pool.submit(_run_one, item)
                future_to_item[fut] = item

            for fut in concurrent.futures.as_completed(future_to_item):
                item = future_to_item[fut]
                completed += 1
                try:
                    item_id, text = fut.result()
                except Exception as exc:
                    msg = str(exc)
                    errors[item.id] = msg
                    if on_item_error is not None:
                        on_item_error(item.id, msg)
                else:
                    translations[item_id] = text
                    if on_item_done is not None:
                        on_item_done(item_id, text)
                if on_progress is not None:
                    on_progress(completed, total)

        return translations, errors

    def translate_contact_sheet(
        self,
        items: list[AnchorItem],
        contact_sheet_image: Any,
        *,
        prompt_text: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, str]:
        """Send one stitched contact sheet image and parse numbered translations."""
        if not items:
            return {}

        effective_prompt = (
            prompt_text.strip()
            if prompt_text and prompt_text.strip()
            else self.prompt_text
        )
        ids_hint = "、".join(f"#{item.id}" for item in items)
        user_text = (
            f"{effective_prompt}\n\n"
            f"本次拼图包含编号：{ids_hint}。\n"
            "请严格按 `#编号: 中文译文` 逐行输出。"
        )
        data_url = encode_image_to_data_url(contact_sheet_image, max_dim=2048, fmt="PNG")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        raw_reply = self._post_chat_completions(messages, cancel_event=cancel_event)
        return parse_translation_reply(raw_reply, items)
