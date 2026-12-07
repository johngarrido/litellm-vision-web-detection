"""Opt-in end-to-end test against the real Google Cloud Vision API.

Run with:
    RUN_GCP_E2E=1 uv run pytest tests/test_e2e_gcp.py
or with an API key:
    RUN_GCP_E2E=1 VISION_API_KEY=<key> uv run pytest tests/test_e2e_gcp.py

Optionally provide a local image fixture via E2E_IMAGE_PATH=/path/to/photo.jpg.
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

import pytest

from custom_handlers.vision_web_detection import GoogleVisionWebDetectionLLM, VisionConfig
from tests.conftest import VALID_PNG_BYTES, make_messages


@pytest.mark.skipif(os.getenv("RUN_GCP_E2E") != "1", reason="E2E GCP opt-in")
async def test_e2e_real_google_cloud_vision_web_detection() -> None:
    image_path = os.getenv("E2E_IMAGE_PATH")
    if image_path:
        path = Path(image_path)
        raw = path.read_bytes()
        suffix = path.suffix.lower().lstrip(".")
        mime = "image/jpeg" if suffix in {"jpg", "jpeg"} else f"image/{suffix or 'png'}"
    else:
        raw = VALID_PNG_BYTES
        mime = "image/png"

    data_uri = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
    cfg = VisionConfig.from_env()
    handler = GoogleVisionWebDetectionLLM(config=cfg)

    t0 = time.perf_counter()
    try:
        resp = await handler.acompletion(
            model="web-detection-v1",
            messages=make_messages(data_uri),
        )
    finally:
        await handler.aclose()

    elapsed = time.perf_counter() - t0
    result = json.loads(resp.choices[0].message.content)

    assert resp.usage.prompt_tokens == 1
    assert elapsed < cfg.timeout_sec
    assert "web_entities" in result
    if image_path:
        assert len(result["web_entities"]) > 0
