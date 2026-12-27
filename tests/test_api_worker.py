"""Unit tests for OpenAI-compatible BYOK VLM worker and portable build script."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from core.api_worker import (
    ApiTranslationWorker,
    build_chat_endpoint,
    encode_image_to_data_url,
    test_api_connection,
)
from core.config import ApiConfig, PromptPreset
from core.models import AnchorItem


class _MockOpenAIState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.paths: list[str] = []
        self.fail_status: int | None = None
        self.transient_failures_remaining: int = 0
        self.reply_text: str = "东京都涩谷区"
        self.reply_fn: Any = None
        self.delay_sec: float = 0.0


def _start_mock_server() -> tuple[ThreadingHTTPServer, str, _MockOpenAIState]:
    state = _MockOpenAIState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            payload = json.loads(raw)

            with state.lock:
                state.paths.append(self.path)
                state.requests.append(payload)
                state.headers.append(dict(self.headers.items()))
                fail_status = state.fail_status
                transient_left = state.transient_failures_remaining
                if transient_left > 0:
                    state.transient_failures_remaining -= 1
                delay = state.delay_sec
                reply_fn = state.reply_fn
                default_reply = state.reply_text

            if delay > 0:
                time.sleep(delay)

            if fail_status is not None:
                err_body = json.dumps({"error": {"message": f"Mock HTTP {fail_status}"}}).encode("utf-8")
                self.send_response(fail_status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)
                return

            if transient_left > 0:
                err_body = json.dumps({"error": {"message": "Temporary server error"}}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)
                return

            content = reply_fn(payload) if reply_fn is not None else default_reply
            resp_body = json.dumps(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                },
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", state


def test_build_chat_endpoint_variants() -> None:
    assert build_chat_endpoint("https://api.example.com/v1") == "https://api.example.com/v1/chat/completions"
    assert build_chat_endpoint("https://api.example.com/v1/") == "https://api.example.com/v1/chat/completions"
    assert (
        build_chat_endpoint("https://api.example.com/v1/chat/completions")
        == "https://api.example.com/v1/chat/completions"
    )
    assert build_chat_endpoint("https://api.example.com") == "https://api.example.com/v1/chat/completions"
    assert (
        build_chat_endpoint("https://dashscope.aliyuncs.com/compatible-mode/v1/")
        == "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    )
    assert (
        build_chat_endpoint("https://open.bigmodel.cn/api/paas/v4")
        == "https://open.bigmodel.cn/api/paas/v4/chat/completions"
    )
    with pytest.raises(ValueError):
        build_chat_endpoint("   ")
    with pytest.raises(ValueError):
        build_chat_endpoint("not-a-url")


def test_encode_image_to_data_url_bgr_pil_and_resize() -> None:
    # OpenCV BGR pure red -> must decode as RGB (255, 0, 0)
    bgr_red = np.full((60, 120, 3), (0, 0, 255), dtype=np.uint8)
    url = encode_image_to_data_url(bgr_red, max_dim=1024, fmt="PNG")
    assert url.startswith("data:image/png;base64,")
    raw_png = base64.b64decode(url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw_png)) as img:
        assert img.size == (120, 60)
        assert img.getpixel((10, 10))[:3] == (255, 0, 0)

    # PIL Image resize + JPEG format
    big_pil = Image.new("RGB", (2000, 1000), color=(20, 120, 220))
    jpeg_url = encode_image_to_data_url(big_pil, max_dim=500, fmt="JPEG")
    assert jpeg_url.startswith("data:image/jpeg;base64,")
    raw_jpg = base64.b64decode(jpeg_url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw_jpg)) as img:
        assert max(img.size) == 500
        assert img.size == (500, 250)


def test_api_connection_success_and_401() -> None:
    server, base_origin, state = _start_mock_server()
    try:
        cfg = ApiConfig(
            base_url=f"{base_origin}/v1",
            api_key="sk-test-123",
            model="qwen3-vl-flash",
        )
        ok, msg = test_api_connection(cfg, timeout_sec=5.0)
        assert ok is True
        assert "qwen3-vl-flash" in msg
        assert state.paths[-1] == "/v1/chat/completions"
        assert state.headers[-1].get("Authorization") == "Bearer sk-test-123"

        state.fail_status = 401
        ok_401, msg_401 = test_api_connection(cfg, timeout_sec=5.0)
        assert ok_401 is False
        assert "401" in msg_401
    finally:
        server.shutdown()
        server.server_close()


def test_translate_single_batch_retry_cancel_and_contact_sheet() -> None:
    server, base_origin, state = _start_mock_server()
    try:
        custom_prompt = "固定预设：请将日文花字翻成地道中文"
        cfg = ApiConfig(
            base_url=f"{base_origin}/v1",
            api_key="sk-mock",
            model="glm-4.6v",
            active_prompt_preset="测试预设",
            prompt_presets=[PromptPreset(name="测试预设", prompt=custom_prompt)],
        )
        worker = ApiTranslationWorker(cfg, max_workers=2, timeout_sec=5.0, max_retries=2, retry_backoff_sec=0.02)

        items = [
            AnchorItem(id="001"),
            AnchorItem(id="002"),
            AnchorItem(id="003"),
        ]
        crops = {
            "001": np.full((40, 100, 3), (255, 255, 255), dtype=np.uint8),
            "002": Image.new("RGB", (100, 40), color=(240, 240, 240)),
        }

        # 1. translate_single strips accidental fence & #id prefix
        state.reply_text = "```text\n#001: 东京都涩谷区\n```"
        single_out = worker.translate_single(items[0], crops["001"])
        assert single_out == "东京都涩谷区"
        last_content = state.requests[-1]["messages"][0]["content"]
        assert custom_prompt in last_content[0]["text"]
        assert last_content[1]["image_url"]["url"].startswith("data:image/png;base64,")

        # 2. translate_batch with retry on transient 500 + missing crop isolation + callbacks
        state.requests.clear()
        state.transient_failures_remaining = 1
        state.reply_fn = lambda payload: (
            "第一条译文" if "#001" in payload["messages"][0]["content"][0]["text"] else "第二条译文"
        )
        done_events: list[tuple[str, str]] = []
        error_events: list[tuple[str, str]] = []
        progress_events: list[tuple[int, int]] = []

        translations, errors = worker.translate_batch(
            items,
            crops,
            on_item_done=lambda item_id, text: done_events.append((item_id, text)),
            on_item_error=lambda item_id, err: error_events.append((item_id, err)),
            on_progress=lambda cur, total: progress_events.append((cur, total)),
        )
        assert translations == {"001": "第一条译文", "002": "第二条译文"}
        assert "003" in errors
        assert len(done_events) == 2
        assert len(error_events) == 1
        assert progress_events[-1] == (3, 3)
        # 2 successful calls + 1 retried transient 500 == 3 requests
        assert len(state.requests) == 3

        # 3. cancel_event skips pending items cleanly
        cancel_event = threading.Event()
        cancel_event.set()
        state.requests.clear()
        c_trans, c_errs = worker.translate_batch(items[:2], crops, cancel_event=cancel_event)
        assert c_trans == {}
        assert set(c_errs.keys()) == {"001", "002"}
        assert len(state.requests) == 0

        # 4. translate_contact_sheet sends fixed prompt and parses numbered reply
        state.reply_fn = None
        state.reply_text = "#001: 嘉宾正在隔壁房间观察\n#002: 三天后\n#003: 最终决战"
        sheet_img = Image.new("RGB", (600, 300), color=(30, 30, 30))
        sheet_out = worker.translate_contact_sheet(items, sheet_img)
        assert sheet_out == {
            "001": "嘉宾正在隔壁房间观察",
            "002": "三天后",
            "003": "最终决战",
        }
        sheet_payload = state.requests[-1]["messages"][0]["content"]
        assert custom_prompt in sheet_payload[0]["text"]
        assert sheet_payload[1]["image_url"]["url"].startswith("data:image/png;base64,")
    finally:
        server.shutdown()
        server.server_close()


def test_build_portable_dry_run() -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "build_portable.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--dry-run"],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    output = proc.stdout
    assert "libmpv-2.dll" in output
    assert "PySide6.QtWebEngineCore" in output
    assert "PySide6.QtQml" in output
    assert "README_使用说明.txt" in output
    assert "TelopAlign" in output
    assert "--onedir" in output
