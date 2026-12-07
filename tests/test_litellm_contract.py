"""LiteLLM contract & anti-shadowing upgrade gate tests."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import litellm
import pytest
from litellm.proxy.types_utils.utils import get_instance_fn
from litellm.utils import custom_llm_setup

from custom_handlers.vision_web_detection import GoogleVisionWebDetectionLLM, VisionConfig
from tests.conftest import EXPECTED_NORMALIZED_OUTPUT, SAMPLE_VISION_RESPONSE, make_messages


@pytest.fixture
async def registered_vision_provider() -> AsyncIterator[GoogleVisionWebDetectionLLM]:
    async def _mock_transport(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=SAMPLE_VISION_RESPONSE)

    cfg = VisionConfig(
        auth_mode="api_key",
        api_key="contract-test-key",
        api_base="https://vision.mock.local",
    )
    handler = GoogleVisionWebDetectionLLM(
        config=cfg,
        transport=httpx.MockTransport(_mock_transport),
    )

    previous_map = list(litellm.custom_provider_map or [])
    litellm.custom_provider_map = [
        {"provider": "gcp-vision-web", "custom_handler": handler},
    ]
    custom_llm_setup()
    try:
        yield handler
    finally:
        litellm.custom_provider_map = previous_map
        custom_llm_setup()
        await handler.aclose()


def test_anti_shadowing_get_llm_provider(registered_vision_provider: GoogleVisionWebDetectionLLM) -> None:
    model_name, custom_llm_provider, _, _ = litellm.get_llm_provider("gcp-vision-web/web-detection-v1")
    assert custom_llm_provider == "gcp-vision-web"
    assert custom_llm_provider not in {"openai", "vertex_ai", "google", "gemini"}
    assert model_name == "web-detection-v1"


async def test_acompletion_dispatch_and_cost_tracking(
    registered_vision_provider: GoogleVisionWebDetectionLLM,
    png_data_uri: str,
) -> None:
    resp = await litellm.acompletion(
        model="gcp-vision-web/web-detection-v1",
        messages=make_messages(png_data_uri),
    )

    assert json.loads(resp.choices[0].message.content) == EXPECTED_NORMALIZED_OUTPUT
    assert resp.usage.prompt_tokens == 1
    assert resp.usage.completion_tokens == 0
    assert resp.usage.total_tokens == 1

    cost = litellm.completion_cost(
        completion_response=resp,
        custom_cost_per_token={"input_cost_per_token": 0.0035, "output_cost_per_token": 0.0},
    )
    assert cost == pytest.approx(0.0035)


async def test_acompletion_stream_true_rejected_with_bad_request(
    registered_vision_provider: GoogleVisionWebDetectionLLM,
    png_data_uri: str,
) -> None:
    with pytest.raises(litellm.BadRequestError) as exc_info:
        await litellm.acompletion(
            model="gcp-vision-web/web-detection-v1",
            messages=make_messages(png_data_uri),
            stream=True,
        )
    assert exc_info.value.status_code == 400
    assert "Streaming is not supported" in str(exc_info.value)


def test_get_instance_fn_loads_handler_alongside_config_yaml() -> None:
    """Ensure LiteLLM's spec_from_file_location loader works when custom_handlers/ sits next to config.yaml."""
    repo_root = Path(__file__).resolve().parent.parent
    loaded = get_instance_fn(
        value="custom_handlers.vision_web_detection.vision_web_handler",
        config_file_path=str(repo_root / "config.yaml"),
    )
    assert callable(getattr(loaded, "acompletion", None))
    assert callable(getattr(loaded, "astreaming", None))
