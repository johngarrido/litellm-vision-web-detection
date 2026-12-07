"""Integration test against a real LiteLLM Proxy process using config/config.yaml."""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.conftest import EXPECTED_NORMALIZED_OUTPUT, SAMPLE_VISION_RESPONSE, VALID_PNG_BYTES, make_messages

REPO_ROOT = Path(__file__).resolve().parent.parent
MASTER_KEY = "sk-test-master"
VISION_API_KEY = "test-key"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _MockVisionState:
    def __init__(self) -> None:
        self.mode: str = "ok"
        self.last_headers: dict[str, str] = {}
        self.last_body: dict[str, Any] = {}


@pytest.fixture(scope="module")
def mock_vision_server() -> Iterator[tuple[str, _MockVisionState]]:
    state = _MockVisionState()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def do_POST(self) -> None:
            if self.path != "/v1/images:annotate":
                self.send_response(404)
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            state.last_headers = {k.lower(): v for k, v in self.headers.items()}
            state.last_body = json.loads(raw.decode("utf-8"))

            if state.mode == "rate_limit":
                payload = json.dumps(
                    {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}}
                ).encode("utf-8")
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if state.mode == "timeout":
                time.sleep(1.5)
                try:
                    self.send_response(200)
                    self.end_headers()
                except BrokenPipeError:
                    pass
                return

            payload = json.dumps(SAMPLE_VISION_RESPONSE).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    port = _free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture(scope="module")
def litellm_proxy_url(mock_vision_server: tuple[str, _MockVisionState]) -> Iterator[str]:
    mock_base_url, _ = mock_vision_server
    proxy_port = _free_port()
    config_path = REPO_ROOT / "config" / "config.yaml"

    env = os.environ.copy()
    existing_pypath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}:{existing_pypath}" if existing_pypath else str(REPO_ROOT)
    env["LITELLM_MASTER_KEY"] = MASTER_KEY
    env["VISION_API_BASE"] = mock_base_url
    env["VISION_AUTH_MODE"] = "api_key"
    env["VISION_API_KEY"] = VISION_API_KEY
    env["VISION_MAX_IMAGE_BYTES"] = "2048"
    env["VISION_TIMEOUT_SEC"] = "0.5"
    # Ensure no database connection from developer's shell interferes with isolated test proxy
    env.pop("DATABASE_URL", None)

    litellm_bin = Path(sys.executable).parent / "litellm"
    cmd = [
        str(litellm_bin),
        "--config",
        str(config_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(proxy_port),
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    base_url = f"http://127.0.0.1:{proxy_port}"
    deadline = time.monotonic() + 45.0
    ready = False
    with httpx.Client(timeout=2.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                output = proc.stdout.read() if proc.stdout else ""
                pytest.fail(f"LiteLLM proxy exited early (code {proc.returncode}):\n{output}")
            try:
                resp = client.get(f"{base_url}/health/liveliness")
                if resp.status_code == 200:
                    ready = True
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)

    if not ready:
        proc.terminate()
        output = proc.stdout.read() if proc.stdout else ""
        pytest.fail(f"Timed out waiting for LiteLLM proxy readiness:\n{output}")

    try:
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_proxy_auth_required(litellm_proxy_url: str, png_data_uri: str) -> None:
    with httpx.Client(timeout=15.0) as client:
        resp = client.post(
            f"{litellm_proxy_url}/v1/chat/completions",
            json={
                "model": "gcp-vision-web-detection",
                "messages": make_messages(png_data_uri),
            },
        )
    assert resp.status_code == 401


def test_proxy_happy_path_and_response_cost(
    litellm_proxy_url: str,
    mock_vision_server: tuple[str, _MockVisionState],
    png_data_uri: str,
) -> None:
    _, state = mock_vision_server
    state.mode = "ok"

    with httpx.Client(timeout=15.0) as client:
        resp = client.post(
            f"{litellm_proxy_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {MASTER_KEY}"},
            json={
                "model": "gcp-vision-web-detection",
                "messages": make_messages(png_data_uri),
            },
        )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert json.loads(body["choices"][0]["message"]["content"]) == EXPECTED_NORMALIZED_OUTPUT
    assert body["usage"]["prompt_tokens"] == 1
    assert body["usage"]["completion_tokens"] == 0
    assert body["usage"]["total_tokens"] == 1
    assert state.last_headers.get("x-goog-api-key") == VISION_API_KEY

    cost_header = resp.headers.get("x-litellm-response-cost")
    if cost_header is not None:
        assert float(cost_header) == pytest.approx(0.0035)


def test_proxy_error_propagation(
    litellm_proxy_url: str,
    mock_vision_server: tuple[str, _MockVisionState],
    png_data_uri: str,
) -> None:
    _, state = mock_vision_server
    headers = {"Authorization": f"Bearer {MASTER_KEY}"}

    with httpx.Client(timeout=15.0) as client:
        # 1. Invalid input (400) — missing image and SSRF URL and stream=True
        r_no_img = client.post(
            f"{litellm_proxy_url}/v1/chat/completions",
            headers=headers,
            json={"model": "gcp-vision-web-detection", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_no_img.status_code == 400

        r_stream = client.post(
            f"{litellm_proxy_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "gcp-vision-web-detection",
                "messages": make_messages(png_data_uri),
                "stream": True,
            },
        )
        assert r_stream.status_code == 400

        # 2. Oversized image (> VISION_MAX_IMAGE_BYTES=2048): handler raises CustomLLMError(413),
        #    LiteLLM maps 413 to BadRequestError (400) or preserves 413 depending on version.
        oversized_png = VALID_PNG_BYTES + (b"\x00" * 3000)
        oversized_uri = "data:image/png;base64," + base64.b64encode(oversized_png).decode("ascii")
        r_big = client.post(
            f"{litellm_proxy_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "gcp-vision-web-detection",
                "messages": make_messages(oversized_uri),
            },
        )
        assert r_big.status_code in {400, 413}
        assert "exceeds maximum allowed size" in r_big.text

        # 3. Upstream 429 -> 429
        state.mode = "rate_limit"
        r_429 = client.post(
            f"{litellm_proxy_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "gcp-vision-web-detection",
                "messages": make_messages(png_data_uri),
            },
        )
        assert r_429.status_code == 429

        # 4. Upstream timeout -> 504 (or 408 depending on LiteLLM Timeout mapping)
        state.mode = "timeout"
        r_timeout = client.post(
            f"{litellm_proxy_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": "gcp-vision-web-detection",
                "messages": make_messages(png_data_uri),
            },
        )
        assert r_timeout.status_code == 504
        state.mode = "ok"
