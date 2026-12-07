"""Unit tests for GoogleVisionWebDetectionLLM, VisionConfig, and VisionAuthProvider."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from litellm.llms.custom_llm import CustomLLMError

from custom_handlers.vision_web_detection import (
    VISION_CLOUD_SCOPE,
    GoogleVisionWebDetectionLLM,
    VisionAuthProvider,
    VisionConfig,
    extract_and_validate_image,
)
from tests.conftest import (
    EXPECTED_NORMALIZED_OUTPUT,
    SAMPLE_VISION_RESPONSE,
    VALID_GIF_BYTES,
    VALID_JPEG_BYTES,
    VALID_PNG_BYTES,
    VALID_WEBP_BYTES,
    FakeCredentials,
    make_data_uri,
    make_messages,
)


# ---------------------------------------------------------------------------
# VisionConfig.from_env fail-fast validation
# ---------------------------------------------------------------------------


def test_config_default_and_api_key_autodetect() -> None:
    assert VisionConfig.from_env({}).auth_mode == "adc"
    cfg = VisionConfig.from_env({"VISION_API_KEY": "my-key"})
    assert cfg.auth_mode == "api_key"
    assert cfg.api_key == "my-key"

    with pytest.raises(ValueError, match="VISION_AUTH_MODE"):
        VisionConfig.from_env({"VISION_AUTH_MODE": "impersonation"})


def test_config_api_key_mode_requires_api_key() -> None:
    with pytest.raises(ValueError, match="VISION_API_KEY"):
        VisionConfig.from_env({"VISION_AUTH_MODE": "api_key"})


def test_config_allow_gcs_requires_allowed_buckets() -> None:
    with pytest.raises(ValueError, match="VISION_ALLOWED_GCS_BUCKETS"):
        VisionConfig.from_env(
            {
                "VISION_AUTH_MODE": "adc",
                "VISION_ALLOW_GCS_URI": "true",
                "VISION_ALLOWED_GCS_BUCKETS": " , ",
            }
        )


def test_config_invalid_auth_mode_and_max_results() -> None:
    with pytest.raises(ValueError, match="VISION_AUTH_MODE"):
        VisionConfig.from_env({"VISION_AUTH_MODE": "magic"})

    with pytest.raises(ValueError, match="VISION_MAX_RESULTS"):
        VisionConfig.from_env({"VISION_AUTH_MODE": "adc", "VISION_MAX_RESULTS": "51"})


# ---------------------------------------------------------------------------
# Happy path: JPEG / PNG / WebP / GIF + REST mapping + Bearer & Quota headers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mime", "raw_bytes"),
    [
        ("image/jpeg", VALID_JPEG_BYTES),
        ("image/png", VALID_PNG_BYTES),
        ("image/webp", VALID_WEBP_BYTES),
        ("image/gif", VALID_GIF_BYTES),
    ],
)
async def test_happy_path_formats_and_rest_mapping(
    mime: str, raw_bytes: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_creds = FakeCredentials(initial_token="ya29.valid-token", expired=False)
    monkeypatch.setattr(
        "custom_handlers.vision_web_detection.google.auth.default",
        lambda **kwargs: (fake_creds, "proj"),
    )

    cfg = VisionConfig(
        auth_mode="adc",
        quota_project="my-quota-proj",
        api_base="https://vision.mock.local",
        max_results=12,
        include_geo_results=True,
    )
    handler = GoogleVisionWebDetectionLLM(config=cfg)
    data_uri = make_data_uri(mime, raw_bytes)
    expected_b64 = base64.b64encode(raw_bytes).decode("ascii")

    try:
        with respx.mock(assert_all_called=True) as router:
            route = router.post("https://vision.mock.local/v1/images:annotate").mock(
                return_value=httpx.Response(200, json=SAMPLE_VISION_RESPONSE)
            )
            resp = await handler.acompletion(
                model="web-detection-v1",
                messages=make_messages(data_uri),
            )

        assert route.called
        sent_req = route.calls[0].request
        assert sent_req.headers["Authorization"] == "Bearer ya29.valid-token"
        assert sent_req.headers["X-Goog-User-Project"] == "my-quota-proj"
        assert "key=" not in str(sent_req.url)

        sent_body = json.loads(sent_req.content.decode("utf-8"))
        assert sent_body == {
            "requests": [
                {
                    "image": {"content": expected_b64},
                    "features": [{"type": "WEB_DETECTION", "maxResults": 12}],
                    "imageContext": {"webDetectionParams": {"includeGeoResults": True}},
                }
            ]
        }

        parsed_content = json.loads(resp.choices[0].message.content)
        assert parsed_content == EXPECTED_NORMALIZED_OUTPUT
        assert resp.usage.prompt_tokens == 1
        assert resp.usage.completion_tokens == 0
        assert resp.usage.total_tokens == 1
    finally:
        await handler.aclose()


# ---------------------------------------------------------------------------
# Input validation & AppSec (anti-SSRF, anti-DoS, magic bytes, GCS allowlist)
# ---------------------------------------------------------------------------


async def test_rejects_missing_image() -> None:
    handler = GoogleVisionWebDetectionLLM(config=VisionConfig(auth_mode="api_key", api_key="k"))
    with pytest.raises(CustomLLMError) as exc_info:
        await handler.acompletion(
            model="web-detection-v1",
            messages=[{"role": "user", "content": "just text"}],
        )
    assert exc_info.value.status_code == 400


async def test_rejects_multiple_images(png_data_uri: str, jpeg_data_uri: str) -> None:
    handler = GoogleVisionWebDetectionLLM(config=VisionConfig(auth_mode="api_key", api_key="k"))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": png_data_uri}},
                {"type": "image_url", "image_url": {"url": jpeg_data_uri}},
            ],
        }
    ]
    with pytest.raises(CustomLLMError) as exc_info:
        await handler.acompletion(model="web-detection-v1", messages=messages)
    assert exc_info.value.status_code == 400


async def test_rejects_stream_true(png_data_uri: str) -> None:
    handler = GoogleVisionWebDetectionLLM(config=VisionConfig(auth_mode="api_key", api_key="k"))
    with pytest.raises(CustomLLMError) as exc_info:
        await handler.acompletion(
            model="web-detection-v1",
            messages=make_messages(png_data_uri),
            optional_params={"stream": True},
        )
    assert exc_info.value.status_code == 400
    assert "Streaming is not supported" in exc_info.value.message

    with pytest.raises(CustomLLMError) as stream_exc:
        handler.astreaming(model="web-detection-v1", messages=make_messages(png_data_uri))
    assert stream_exc.value.status_code == 400

    with pytest.raises(CustomLLMError) as sync_stream_exc:
        handler.streaming(model="web-detection-v1", messages=make_messages(png_data_uri))
    assert sync_stream_exc.value.status_code == 400


def test_rejects_oversized_payload_before_base64_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = VisionConfig(auth_mode="api_key", api_key="k", max_image_bytes=64)
    huge_b64 = "A" * 200  # well over ceil(64 * 4 / 3) + 4 = 90
    uri = f"data:image/png;base64,{huge_b64}"

    def _forbid_decode(*args: Any, **kwargs: Any) -> bytes:
        raise AssertionError("base64.b64decode must NOT be called for oversized payloads")

    monkeypatch.setattr(base64, "b64decode", _forbid_decode)

    with pytest.raises(CustomLLMError) as exc_info:
        extract_and_validate_image(make_messages(uri), cfg)
    assert exc_info.value.status_code == 413
    assert "exceeds maximum allowed size" in exc_info.value.message


@pytest.mark.parametrize(
    "spoofed_bytes",
    [
        b"<html><body>not a png</body></html>",
        b"plain text disguised as png",
        b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        VALID_JPEG_BYTES,  # JPEG bytes declared as image/png
    ],
)
def test_rejects_magic_bytes_mismatch(spoofed_bytes: bytes) -> None:
    cfg = VisionConfig(auth_mode="api_key", api_key="k")
    uri = make_data_uri("image/png", spoofed_bytes)
    with pytest.raises(CustomLLMError) as exc_info:
        extract_and_validate_image(make_messages(uri), cfg)
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    "blocked_uri",
    [
        "https://169.254.169.254/computeMetadata/v1/",
        "http://internal.service.local/secret.png",
        "file:///etc/passwd",
        "ftp://example.com/image.jpg",
        "gs://bucket-a/img.jpg",
    ],
)
def test_rejects_ssrf_and_disallowed_schemes(blocked_uri: str) -> None:
    cfg = VisionConfig(auth_mode="api_key", api_key="k", allow_gcs_uri=False, allow_remote_url=False)
    with pytest.raises(CustomLLMError) as exc_info:
        extract_and_validate_image(make_messages(blocked_uri), cfg)
    assert exc_info.value.status_code == 400


async def test_gcs_allowlist_and_path_traversal_protection() -> None:
    cfg = VisionConfig(
        auth_mode="api_key",
        api_key="test-key",
        api_base="https://vision.mock.local",
        allow_gcs_uri=True,
        allowed_gcs_buckets=frozenset({"bucket-ok"}),
    )

    for bad_uri in (
        "gs://outro-bucket/img.jpg",
        "gs://bucket-ok/../outro/img.jpg",
        "gs://bucket-ok/pasta/%2e%2e/outro/img.jpg",
        "gs://bucket-ok/",
        "gs://user@bucket-ok/img.jpg",
    ):
        with pytest.raises(CustomLLMError) as exc_info:
            extract_and_validate_image(make_messages(bad_uri), cfg)
        assert exc_info.value.status_code == 400, f"Expected 400 for {bad_uri}"

    handler = GoogleVisionWebDetectionLLM(config=cfg)
    try:
        with respx.mock(assert_all_called=True) as router:
            route = router.post("https://vision.mock.local/v1/images:annotate").mock(
                return_value=httpx.Response(200, json=SAMPLE_VISION_RESPONSE)
            )
            resp = await handler.acompletion(
                model="web-detection-v1",
                messages=make_messages("gs://bucket-ok/pasta/img.jpg"),
            )
        sent_body = json.loads(route.calls[0].request.content.decode("utf-8"))
        assert sent_body["requests"][0]["image"] == {"source": {"gcsImageUri": "gs://bucket-ok/pasta/img.jpg"}}
        assert resp.usage.prompt_tokens == 1
    finally:
        await handler.aclose()


# ---------------------------------------------------------------------------
# Upstream error handling & 401 single-retry
# ---------------------------------------------------------------------------


async def test_upstream_200_with_body_error_returns_502(png_data_uri: str) -> None:
    cfg = VisionConfig(auth_mode="api_key", api_key="k", api_base="https://vision.mock.local")
    handler = GoogleVisionWebDetectionLLM(config=cfg)
    try:
        with respx.mock:
            respx.post("https://vision.mock.local/v1/images:annotate").mock(
                return_value=httpx.Response(
                    200,
                    json={"responses": [{"error": {"code": 3, "message": "Bad image data."}}]},
                )
            )
            with pytest.raises(CustomLLMError) as exc_info:
                await handler.acompletion(model="web-detection-v1", messages=make_messages(png_data_uri))
        assert exc_info.value.status_code == 502
        assert "3" in exc_info.value.message
    finally:
        await handler.aclose()


async def test_upstream_429_returns_429(png_data_uri: str) -> None:
    cfg = VisionConfig(auth_mode="api_key", api_key="k", api_base="https://vision.mock.local")
    handler = GoogleVisionWebDetectionLLM(config=cfg)
    try:
        with respx.mock:
            respx.post("https://vision.mock.local/v1/images:annotate").mock(
                return_value=httpx.Response(429, json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}})
            )
            with pytest.raises(CustomLLMError) as exc_info:
                await handler.acompletion(model="web-detection-v1", messages=make_messages(png_data_uri))
        assert exc_info.value.status_code == 429
    finally:
        await handler.aclose()


async def test_upstream_timeout_returns_504(png_data_uri: str) -> None:
    cfg = VisionConfig(auth_mode="api_key", api_key="k", api_base="https://vision.mock.local")
    handler = GoogleVisionWebDetectionLLM(config=cfg)
    try:
        with respx.mock:
            respx.post("https://vision.mock.local/v1/images:annotate").mock(
                side_effect=httpx.ReadTimeout("timed out")
            )
            with pytest.raises(CustomLLMError) as exc_info:
                await handler.acompletion(model="web-detection-v1", messages=make_messages(png_data_uri))
        assert exc_info.value.status_code == 504
    finally:
        await handler.aclose()


async def test_upstream_401_triggers_single_refresh_retry(
    png_data_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_creds = FakeCredentials(initial_token="ya29.stale", expired=False)
    monkeypatch.setattr(
        "custom_handlers.vision_web_detection.google.auth.default",
        lambda **kwargs: (fake_creds, "proj"),
    )
    cfg = VisionConfig(auth_mode="adc", api_base="https://vision.mock.local")
    handler = GoogleVisionWebDetectionLLM(config=cfg)

    try:
        with respx.mock(assert_all_called=True) as router:
            route = router.post("https://vision.mock.local/v1/images:annotate").mock(
                side_effect=[
                    httpx.Response(401, json={"error": {"code": 401, "message": "Invalid Credentials"}}),
                    httpx.Response(200, json=SAMPLE_VISION_RESPONSE),
                ]
            )
            resp = await handler.acompletion(model="web-detection-v1", messages=make_messages(png_data_uri))

        assert route.call_count == 2
        assert fake_creds.refresh_count == 1
        assert route.calls[0].request.headers["Authorization"] == "Bearer ya29.stale"
        assert route.calls[1].request.headers["Authorization"] == "Bearer ya29.fake-token-1"
        assert json.loads(resp.choices[0].message.content) == EXPECTED_NORMALIZED_OUTPUT
    finally:
        await handler.aclose()


async def test_upstream_persistent_401_returns_502_after_single_retry(
    png_data_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_creds = FakeCredentials(initial_token="ya29.stale", expired=False)
    monkeypatch.setattr(
        "custom_handlers.vision_web_detection.google.auth.default",
        lambda **kwargs: (fake_creds, "proj"),
    )
    cfg = VisionConfig(auth_mode="adc", api_base="https://vision.mock.local")
    handler = GoogleVisionWebDetectionLLM(config=cfg)

    try:
        with respx.mock(assert_all_called=True) as router:
            route = router.post("https://vision.mock.local/v1/images:annotate").mock(
                return_value=httpx.Response(401, json={"error": {"code": 401, "message": "Unauthorized"}})
            )
            with pytest.raises(CustomLLMError) as exc_info:
                await handler.acompletion(model="web-detection-v1", messages=make_messages(png_data_uri))

        assert exc_info.value.status_code == 502
        assert route.call_count == 2
        assert fake_creds.refresh_count == 1
    finally:
        await handler.aclose()


# ---------------------------------------------------------------------------
# Auth cache, single-flight lock, ADC mode, api_key mode
# ---------------------------------------------------------------------------


async def test_auth_single_flight_lock_20_concurrent_expired(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_creds = FakeCredentials(expired=True, refresh_delay_sec=0.05)
    monkeypatch.setattr(
        "custom_handlers.vision_web_detection.google.auth.default",
        lambda **kwargs: (fake_creds, "proj"),
    )
    provider = VisionAuthProvider(VisionConfig(auth_mode="adc"))

    results = await asyncio.gather(*(provider.get_headers() for _ in range(20)))
    assert fake_creds.refresh_count == 1
    tokens = {tok for _, tok in results}
    assert tokens == {"ya29.fake-token-1"}


async def test_adc_mode_uses_cloud_vision_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_adc = FakeCredentials(expired=True, token_prefix="ya29.adc")
    captured_kwargs: dict[str, Any] = {}

    def _fake_default(**kwargs: Any) -> tuple[FakeCredentials, str]:
        captured_kwargs.update(kwargs)
        return fake_adc, "source-proj"

    monkeypatch.setattr(
        "custom_handlers.vision_web_detection.google.auth.default",
        _fake_default,
    )

    cfg = VisionConfig(
        auth_mode="adc",
        quota_project="my-quota-proj",
    )
    provider = VisionAuthProvider(cfg)
    headers, token = await provider.get_headers()

    assert captured_kwargs["scopes"] == [VISION_CLOUD_SCOPE]
    assert token == "ya29.adc-1"
    assert headers["Authorization"] == "Bearer ya29.adc-1"
    assert headers["X-Goog-User-Project"] == "my-quota-proj"


async def test_api_key_mode_sends_header_not_querystring(png_data_uri: str) -> None:
    secret_key = "AIzaSy-SUPER-SECRET-API-KEY-12345"
    cfg = VisionConfig(
        auth_mode="api_key",
        api_key=secret_key,
        api_base="https://vision.mock.local",
    )
    handler = GoogleVisionWebDetectionLLM(config=cfg)
    try:
        with respx.mock(assert_all_called=True) as router:
            route = router.post("https://vision.mock.local/v1/images:annotate").mock(
                return_value=httpx.Response(200, json=SAMPLE_VISION_RESPONSE)
            )
            await handler.acompletion(model="web-detection-v1", messages=make_messages(png_data_uri))

        req = route.calls[0].request
        assert req.headers["X-goog-api-key"] == secret_key
        assert "Authorization" not in req.headers
        assert secret_key not in str(req.url)
        assert req.url.query == b""
    finally:
        await handler.aclose()


# ---------------------------------------------------------------------------
# Log sanitization (no base64, no bearer token, no API key)
# ---------------------------------------------------------------------------


async def test_logs_never_contain_base64_or_secrets(
    png_data_uri: str, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_token = "ya29.SUPER_SECRET_BEARER_TOKEN_XYZ"
    secret_api_key = "AIzaSy-SUPER-SECRET-KEY-98765"
    raw_b64 = png_data_uri.split(",", 1)[1]

    fake_creds = FakeCredentials(initial_token=secret_token, expired=False)
    monkeypatch.setattr(
        "custom_handlers.vision_web_detection.google.auth.default",
        lambda **kwargs: (fake_creds, "proj"),
    )

    with caplog.at_level(logging.DEBUG, logger="litellm.custom.vision_web_detection"):
        handler_adc = GoogleVisionWebDetectionLLM(
            config=VisionConfig(auth_mode="adc", api_base="https://vision.mock.local")
        )
        handler_key = GoogleVisionWebDetectionLLM(
            config=VisionConfig(auth_mode="api_key", api_key=secret_api_key, api_base="https://vision.mock.local")
        )
        try:
            with respx.mock:
                respx.post("https://vision.mock.local/v1/images:annotate").mock(
                    return_value=httpx.Response(200, json=SAMPLE_VISION_RESPONSE)
                )
                await handler_adc.acompletion(model="web-detection-v1", messages=make_messages(png_data_uri))
                await handler_key.acompletion(model="web-detection-v1", messages=make_messages(png_data_uri))
        finally:
            await handler_adc.aclose()
            await handler_key.aclose()

    assert len(caplog.records) >= 2
    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "vision_web_detection completed" in combined_logs
    assert raw_b64 not in combined_logs
    assert secret_token not in combined_logs
    assert secret_api_key not in combined_logs


# ---------------------------------------------------------------------------
# Synchronous completion() fallback
# ---------------------------------------------------------------------------


def test_sync_completion_fallback(png_data_uri: str) -> None:
    def _sync_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-goog-api-key"] == "sync-key"
        return httpx.Response(200, json=SAMPLE_VISION_RESPONSE)

    cfg = VisionConfig(auth_mode="api_key", api_key="sync-key", api_base="https://vision.mock.local")
    handler = GoogleVisionWebDetectionLLM(config=cfg, sync_transport=httpx.MockTransport(_sync_handler))
    try:
        resp = handler.completion(model="web-detection-v1", messages=make_messages(png_data_uri))
        assert json.loads(resp.choices[0].message.content) == EXPECTED_NORMALIZED_OUTPUT
        assert resp.usage.prompt_tokens == 1
    finally:
        handler.close()
