"""Event-loop safety, concurrency bulkhead, and HTTP pool reuse tests."""

from __future__ import annotations

import asyncio
import time
import warnings

import httpx
import pytest
from litellm.llms.custom_llm import CustomLLMError
from litellm.types.utils import Choices, Message, ModelResponse, Usage

from custom_handlers.vision_web_detection import GoogleVisionWebDetectionLLM, VisionConfig
from tests.conftest import SAMPLE_VISION_RESPONSE, FakeCredentials, make_messages


async def test_event_loop_lag_under_50ms_with_blocking_auth_refresh(
    png_data_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """50 concurrent acompletion calls + a 250ms blocking creds.refresh must keep loop drift < 50ms."""
    # Warm up one-time lazy Pydantic schema compilation for ModelResponse before starting watchdog
    ModelResponse(
        choices=[Choices(index=0, finish_reason="stop", message=Message(role="assistant", content="{}"))],
        usage=Usage(prompt_tokens=1, completion_tokens=0, total_tokens=1),
    )

    fake_creds = FakeCredentials(expired=True, refresh_delay_sec=0.25)
    monkeypatch.setattr(
        "custom_handlers.vision_web_detection.google.auth.default",
        lambda **kwargs: (fake_creds, "proj"),
    )

    async def _fast_transport(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.01)
        return httpx.Response(200, json=SAMPLE_VISION_RESPONSE)

    cfg = VisionConfig(
        auth_mode="adc",
        api_base="https://vision.mock.local",
        max_concurrency=50,
        max_connections=50,
        queue_timeout_sec=5.0,
    )
    handler = GoogleVisionWebDetectionLLM(
        config=cfg,
        transport=httpx.MockTransport(_fast_transport),
    )

    stop_heartbeat = asyncio.Event()
    max_drift_sec = 0.0
    ticks = 0

    async def _heartbeat() -> None:
        nonlocal max_drift_sec, ticks
        interval = 0.01
        while not stop_heartbeat.is_set():
            t0 = time.perf_counter()
            await asyncio.sleep(interval)
            drift = (time.perf_counter() - t0) - interval
            if drift > max_drift_sec:
                max_drift_sec = drift
            ticks += 1

    heartbeat_task = asyncio.create_task(_heartbeat())
    try:
        # Let heartbeat warm up for a couple ticks
        await asyncio.sleep(0.03)
        responses = await asyncio.gather(
            *(
                handler.acompletion(model="web-detection-v1", messages=make_messages(png_data_uri))
                for _ in range(50)
            )
        )
    finally:
        stop_heartbeat.set()
        await heartbeat_task
        await handler.aclose()

    assert len(responses) == 50
    assert fake_creds.refresh_count == 1
    assert ticks >= 15
    assert max_drift_sec < 0.050, f"Event-loop lag exceeded 50ms: max_drift={max_drift_sec * 1000:.2f}ms"


async def test_bulkhead_semaphore_fast_fail(png_data_uri: str) -> None:
    """With concurrency=3, queue_timeout=0.1s, upstream latency=0.3s: 3 succeed, 3 fail fast (<0.2s)."""

    async def _slow_transport(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.30)
        return httpx.Response(200, json=SAMPLE_VISION_RESPONSE)

    cfg = VisionConfig(
        auth_mode="api_key",
        api_key="test-key",
        api_base="https://vision.mock.local",
        max_concurrency=3,
        queue_timeout_sec=0.10,
    )
    handler = GoogleVisionWebDetectionLLM(
        config=cfg,
        transport=httpx.MockTransport(_slow_transport),
    )

    async def _timed_call() -> tuple[str, float, int | None]:
        t0 = time.perf_counter()
        try:
            await handler.acompletion(model="web-detection-v1", messages=make_messages(png_data_uri))
            return ("ok", time.perf_counter() - t0, 200)
        except CustomLLMError as exc:
            return ("err", time.perf_counter() - t0, exc.status_code)

    try:
        results = await asyncio.gather(*(_timed_call() for _ in range(6)))
    finally:
        await handler.aclose()

    ok_results = [r for r in results if r[0] == "ok"]
    err_results = [r for r in results if r[0] == "err"]

    assert len(ok_results) == 3
    assert len(err_results) == 3
    for _, elapsed, code in err_results:
        assert code in {429, 503}
        assert elapsed < 0.20, f"Bulkhead rejection took too long: {elapsed:.3f}s"


async def test_connection_pool_reuse_and_clean_aclose(png_data_uri: str) -> None:
    """AsyncClient singleton must be reused across calls and closed cleanly without ResourceWarning."""

    async def _mock_transport(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=SAMPLE_VISION_RESPONSE)

    cfg = VisionConfig(
        auth_mode="api_key",
        api_key="test-key",
        api_base="https://vision.mock.local",
    )
    handler = GoogleVisionWebDetectionLLM(
        config=cfg,
        transport=httpx.MockTransport(_mock_transport),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        await handler.acompletion(model="web-detection-v1", messages=make_messages(png_data_uri))
        first_client_id = id(handler._async_client)
        assert handler._async_client is not None

        for _ in range(4):
            await handler.acompletion(model="web-detection-v1", messages=make_messages(png_data_uri))
            assert id(handler._async_client) == first_client_id

        await handler.aclose()
        assert handler._async_client is None

    resource_warnings = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert resource_warnings == [], f"Unexpected ResourceWarnings: {resource_warnings}"
