"""Google Cloud Vision API (WEB_DETECTION) CustomLLM handler for LiteLLM Proxy.

Zero extra container dependencies: uses only Python stdlib plus packages already
shipped in the stock LiteLLM Proxy image (``litellm``, ``httpx``, ``google.auth``).
"""

import asyncio
import base64
import binascii
import importlib.util
import json
import logging
import math
import os
import re
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import google.auth
import httpx
from google.auth.transport.requests import Request as GoogleAuthRequest
from litellm.llms.custom_llm import CustomLLM, CustomLLMError
from litellm.types.utils import Choices, Message, ModelResponse, Usage

logger = logging.getLogger("litellm.custom.vision_web_detection")

VISION_CLOUD_SCOPE = "https://www.googleapis.com/auth/cloud-vision"
DEFAULT_API_BASE = "https://vision.googleapis.com"
TOKEN_REFRESH_BUFFER_SEC = 300.0
TOKEN_REFRESH_TIMEOUT_SEC = 10.0

_DATA_URI_RE = re.compile(
    r"^data:image/(jpeg|jpg|png|webp|gif);base64,(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_STREAMING_NOT_SUPPORTED_MSG = "Streaming is not supported for gcp-vision-web-detection"
_VALID_AUTH_MODES = frozenset({"adc", "api_key"})
_CANONICAL_MIME = {
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "gif": "image/gif",
}


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in {"true", "1", "yes", "on"}:
        return True
    if val in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def _parse_int(name: str, raw: str | None, default: int, *, min_val: int = 1, max_val: int | None = None) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if val < min_val or (max_val is not None and val > max_val):
        bounds = f">={min_val}" if max_val is None else f"between {min_val} and {max_val}"
        raise ValueError(f"{name} must be {bounds}")
    return val


def _parse_float(name: str, raw: str | None, default: float, *, min_val: float = 0.001) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        val = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(val) or val < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    return val


@dataclass(frozen=True)
class VisionConfig:
    """Validated runtime configuration loaded strictly from ``VISION_*`` env vars."""

    auth_mode: str = "adc"
    quota_project: str | None = None
    api_key: str | None = None
    api_base: str = DEFAULT_API_BASE
    max_results: int = 10
    include_geo_results: bool = False
    max_image_bytes: int = 10 * 1024 * 1024  # 10 MiB
    timeout_sec: float = 15.0
    max_concurrency: int = 20
    queue_timeout_sec: float = 2.0
    max_connections: int = 30
    max_keepalive_connections: int = 20
    allow_gcs_uri: bool = False
    allowed_gcs_buckets: frozenset[str] = frozenset()
    allow_remote_url: bool = False

    def __post_init__(self) -> None:
        if self.auth_mode not in _VALID_AUTH_MODES:
            raise ValueError(
                f"VISION_AUTH_MODE must be one of {sorted(_VALID_AUTH_MODES)}, got {self.auth_mode!r}"
            )
        if self.auth_mode == "api_key" and not self.api_key:
            raise ValueError("VISION_API_KEY is required when VISION_AUTH_MODE=api_key")
        if not self.api_base.startswith(("http://", "https://")):
            raise ValueError("VISION_API_BASE must start with http:// or https://")
        if not (1 <= self.max_results <= 50):
            raise ValueError("VISION_MAX_RESULTS must be between 1 and 50")
        if self.max_image_bytes < 1:
            raise ValueError("VISION_MAX_IMAGE_BYTES must be >= 1")
        if self.timeout_sec <= 0:
            raise ValueError("VISION_TIMEOUT_SEC must be > 0")
        if self.max_concurrency < 1:
            raise ValueError("VISION_MAX_CONCURRENCY must be >= 1")
        if self.queue_timeout_sec <= 0:
            raise ValueError("VISION_QUEUE_TIMEOUT_SEC must be > 0")
        if self.max_connections < 1:
            raise ValueError("VISION_MAX_CONNECTIONS must be >= 1")
        if self.allow_gcs_uri and not self.allowed_gcs_buckets:
            raise ValueError(
                "VISION_ALLOWED_GCS_BUCKETS must be non-empty when VISION_ALLOW_GCS_URI=true"
            )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "VisionConfig":
        source = os.environ if env is None else env

        api_key = (source.get("VISION_API_KEY") or "").strip() or None
        raw_auth_mode = (source.get("VISION_AUTH_MODE") or "").strip().lower()
        auth_mode = raw_auth_mode if raw_auth_mode else ("api_key" if api_key else "adc")
        quota_project = (source.get("VISION_QUOTA_PROJECT") or "").strip() or None
        api_base = (source.get("VISION_API_BASE") or DEFAULT_API_BASE).strip().rstrip("/")
        max_results = _parse_int("VISION_MAX_RESULTS", source.get("VISION_MAX_RESULTS"), 10, min_val=1, max_val=50)
        include_geo_results = _parse_bool(source.get("VISION_INCLUDE_GEO_RESULTS"), False)
        max_image_bytes = _parse_int(
            "VISION_MAX_IMAGE_BYTES", source.get("VISION_MAX_IMAGE_BYTES"), 10 * 1024 * 1024, min_val=1
        )
        timeout_sec = _parse_float("VISION_TIMEOUT_SEC", source.get("VISION_TIMEOUT_SEC"), 15.0)
        max_concurrency = _parse_int("VISION_MAX_CONCURRENCY", source.get("VISION_MAX_CONCURRENCY"), 20, min_val=1)
        queue_timeout_sec = _parse_float("VISION_QUEUE_TIMEOUT_SEC", source.get("VISION_QUEUE_TIMEOUT_SEC"), 2.0)
        max_connections = _parse_int("VISION_MAX_CONNECTIONS", source.get("VISION_MAX_CONNECTIONS"), 30, min_val=1)
        default_keepalive = min(20, max_connections)
        max_keepalive = _parse_int(
            "VISION_MAX_KEEPALIVE", source.get("VISION_MAX_KEEPALIVE"), default_keepalive, min_val=1
        )
        allow_gcs_uri = _parse_bool(source.get("VISION_ALLOW_GCS_URI"), False)
        raw_buckets = source.get("VISION_ALLOWED_GCS_BUCKETS") or ""
        allowed_buckets = frozenset(b.strip() for b in raw_buckets.split(",") if b.strip())
        allow_remote_url = _parse_bool(source.get("VISION_ALLOW_REMOTE_URL"), False)

        return cls(
            auth_mode=auth_mode,
            quota_project=quota_project,
            api_key=api_key,
            api_base=api_base,
            max_results=max_results,
            include_geo_results=include_geo_results,
            max_image_bytes=max_image_bytes,
            timeout_sec=timeout_sec,
            max_concurrency=max_concurrency,
            queue_timeout_sec=queue_timeout_sec,
            max_connections=max_connections,
            max_keepalive_connections=min(max_keepalive, max_connections),
            allow_gcs_uri=allow_gcs_uri,
            allowed_gcs_buckets=allowed_buckets,
            allow_remote_url=allow_remote_url,
        )


@dataclass(frozen=True)
class ValidatedImage:
    """Validated image representation ready for Vision REST API."""

    image_payload: dict[str, Any]
    image_bytes: int
    mime_type: str


def _matches_magic_bytes(fmt: str, raw: bytes) -> bool:
    if fmt in {"jpeg", "jpg"}:
        return raw.startswith(b"\xff\xd8\xff")
    if fmt == "png":
        return raw.startswith(b"\x89PNG\r\n\x1a\n")
    if fmt == "webp":
        return len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
    if fmt == "gif":
        return raw.startswith((b"GIF87a", b"GIF89a"))
    return False


def _validate_gcs_uri(uri: str, config: VisionConfig) -> ValidatedImage:
    if not config.allow_gcs_uri:
        raise CustomLLMError(status_code=400, message="GCS URIs (gs://) are disabled")

    parsed = urllib.parse.urlparse(uri)
    bucket = parsed.netloc
    raw_path = parsed.path

    if (
        parsed.scheme.lower() != "gs"
        or not bucket
        or "@" in bucket
        or ":" in bucket
        or parsed.query
        or parsed.fragment
        or not raw_path
        or raw_path == "/"
    ):
        raise CustomLLMError(status_code=400, message="Invalid GCS URI")

    decoded_path = urllib.parse.unquote(raw_path)
    if "\\" in raw_path or "\\" in decoded_path:
        raise CustomLLMError(status_code=400, message="Invalid GCS URI path")

    raw_segments = raw_path.split("/")
    decoded_segments = decoded_path.split("/")
    if ".." in raw_segments or ".." in decoded_segments:
        raise CustomLLMError(status_code=400, message="Path traversal is not allowed in GCS URI")

    if bucket not in config.allowed_gcs_buckets:
        raise CustomLLMError(status_code=400, message="GCS bucket is not in the allowed bucket list")

    return ValidatedImage(
        image_payload={"source": {"gcsImageUri": uri}},
        image_bytes=0,
        mime_type="application/x-gcs-uri",
    )


def _extract_image_urls(messages: Sequence[Any]) -> list[str]:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        raise CustomLLMError(status_code=400, message="messages must be a non-empty list")

    urls: list[str] = []
    for msg in reversed(messages):
        if not isinstance(msg, Mapping):
            continue
        content = msg.get("content")
        if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
            continue
        for block in reversed(content):
            if not isinstance(block, Mapping):
                continue
            if block.get("type") != "image_url":
                continue
            image_url = block.get("image_url")
            if isinstance(image_url, Mapping):
                url = image_url.get("url")
            elif isinstance(image_url, str):
                url = image_url
            else:
                url = None
            if not isinstance(url, str) or not url.strip():
                raise CustomLLMError(status_code=400, message="image_url block is missing a valid url")
            urls.append(url.strip())
    return urls


def extract_and_validate_image(messages: Sequence[Any], config: VisionConfig) -> ValidatedImage:
    """Extract and validate a single image from OpenAI Vision ``messages``.

    Rules:
    - Exactly 1 ``image_url`` block per request (1 request = 1 image = 1 prompt_token).
    - Base64 data URIs must pass pre-decode length check, base64 decode, size limit,
      and magic-bytes verification matching the declared MIME type.
    - ``gs://`` is blocked by default unless explicitly allowlisted.
    - ``http://``, ``https://`` (unless explicitly enabled) and all other schemes are blocked.
    """
    urls = _extract_image_urls(messages)
    if len(urls) == 0:
        raise CustomLLMError(status_code=400, message="No image_url content block found in messages")
    if len(urls) > 1:
        raise CustomLLMError(
            status_code=400,
            message="Multiple images per request are not supported; send exactly 1 image",
        )

    url = urls[0]
    lower_url = url.lower()

    if lower_url.startswith("data:"):
        match = _DATA_URI_RE.match(url)
        if not match:
            raise CustomLLMError(
                status_code=400,
                message="Invalid image data URI; allowed formats are jpeg, png, webp, gif with base64 encoding",
            )
        fmt = match.group(1).lower()
        b64_payload = match.group(2)

        # Pre-decode size check BEFORE calling base64.b64decode to prevent memory DoS.
        max_b64_len = math.ceil(config.max_image_bytes * 4 / 3) + 4
        if len(b64_payload) > max_b64_len:
            raise CustomLLMError(status_code=413, message="Image payload exceeds maximum allowed size")

        try:
            raw_bytes = base64.b64decode(b64_payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise CustomLLMError(status_code=400, message="Invalid base64 image payload") from exc

        if not raw_bytes:
            raise CustomLLMError(status_code=400, message="Image payload is empty")

        if len(raw_bytes) > config.max_image_bytes:
            raise CustomLLMError(status_code=413, message="Image payload exceeds maximum allowed size")

        if not _matches_magic_bytes(fmt, raw_bytes):
            raise CustomLLMError(
                status_code=400,
                message="Image bytes do not match declared MIME format",
            )

        return ValidatedImage(
            image_payload={"content": b64_payload},
            image_bytes=len(raw_bytes),
            mime_type=_CANONICAL_MIME[fmt],
        )

    if lower_url.startswith("gs://"):
        return _validate_gcs_uri(url, config)

    if lower_url.startswith(("http://", "https://")):
        if not config.allow_remote_url:
            raise CustomLLMError(status_code=400, message="Remote HTTP(S) image URLs are not allowed")
        return ValidatedImage(
            image_payload={"source": {"imageUri": url}},
            image_bytes=0,
            mime_type="application/x-remote-uri",
        )

    raise CustomLLMError(
        status_code=400,
        message="Unsupported image URI scheme; provide a base64 data:image/<format>;base64,... URI",
    )


class VisionAuthProvider:
    """Thread-safe, non-blocking GCP auth provider supporting ADC (dedicated SA) and API key."""

    def __init__(
        self,
        config: VisionConfig,
        *,
        refresh_buffer_sec: float = TOKEN_REFRESH_BUFFER_SEC,
        refresh_timeout_sec: float = TOKEN_REFRESH_TIMEOUT_SEC,
    ) -> None:
        self._config = config
        self._refresh_buffer_sec = refresh_buffer_sec
        self._refresh_timeout_sec = refresh_timeout_sec
        self._creds: Any | None = None
        self._async_lock: asyncio.Lock | None = None
        self._async_lock_loop: asyncio.AbstractEventLoop | None = None
        self._sync_lock = threading.Lock()

    def _get_async_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._async_lock is None or self._async_lock_loop is not loop:
            self._async_lock = asyncio.Lock()
            self._async_lock_loop = loop
        return self._async_lock

    def _is_token_valid(self, creds: Any | None) -> bool:
        if creds is None or not getattr(creds, "token", None):
            return False
        expiry = getattr(creds, "expiry", None)
        if expiry is None:
            return bool(getattr(creds, "valid", False))
        if isinstance(expiry, datetime):
            if expiry.tzinfo is None:
                now = datetime.now(timezone.utc).replace(tzinfo=None)
            else:
                now = datetime.now(timezone.utc)
            return (expiry - now).total_seconds() > self._refresh_buffer_sec
        return False

    def _load_credentials(self) -> Any:
        if self._config.auth_mode == "adc":
            creds, _ = google.auth.default(scopes=[VISION_CLOUD_SCOPE])
            return creds
        raise ValueError(f"Credentials not used for auth_mode={self._config.auth_mode!r}")

    def _refresh_credentials(self, creds: Any) -> str:
        creds.refresh(GoogleAuthRequest())
        token = getattr(creds, "token", None)
        if not token:
            raise RuntimeError("Credential refresh returned empty token")
        return str(token)

    def _build_headers(self, token: str | None) -> dict[str, str]:
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if self._config.auth_mode == "api_key":
            headers["X-goog-api-key"] = self._config.api_key or ""
        else:
            headers["Authorization"] = f"Bearer {token}"
        if self._config.quota_project:
            headers["X-Goog-User-Project"] = self._config.quota_project
        return headers

    async def get_headers(
        self,
        *,
        force_refresh: bool = False,
        failed_token: str | None = None,
    ) -> tuple[dict[str, str], str | None]:
        if self._config.auth_mode == "api_key":
            return self._build_headers(None), None

        # Fast path without lock
        if not force_refresh and self._is_token_valid(self._creds):
            token = str(self._creds.token)
            return self._build_headers(token), token

        # Double-checked locking with off-loop refresh via asyncio.to_thread
        lock = self._get_async_lock()
        async with lock:
            if self._creds is not None and self._is_token_valid(self._creds):
                current_token = str(self._creds.token)
                if not force_refresh or (failed_token is not None and current_token != failed_token):
                    return self._build_headers(current_token), current_token

            try:
                if self._creds is None:
                    self._creds = await asyncio.wait_for(
                        asyncio.to_thread(self._load_credentials),
                        timeout=self._refresh_timeout_sec,
                    )
                    if not force_refresh and self._is_token_valid(self._creds):
                        token = str(self._creds.token)
                        return self._build_headers(token), token

                token = await asyncio.wait_for(
                    asyncio.to_thread(self._refresh_credentials, self._creds),
                    timeout=self._refresh_timeout_sec,
                )
            except Exception as exc:
                logger.error(
                    "Vision auth token refresh failed: error_type=%s auth_mode=%s",
                    type(exc).__name__,
                    self._config.auth_mode,
                )
                raise CustomLLMError(
                    status_code=502,
                    message="Upstream Vision API authentication failed",
                ) from exc

            return self._build_headers(token), token

    def get_headers_sync(
        self,
        *,
        force_refresh: bool = False,
        failed_token: str | None = None,
    ) -> tuple[dict[str, str], str | None]:
        if self._config.auth_mode == "api_key":
            return self._build_headers(None), None

        if not force_refresh and self._is_token_valid(self._creds):
            token = str(self._creds.token)
            return self._build_headers(token), token

        with self._sync_lock:
            if self._creds is not None and self._is_token_valid(self._creds):
                current_token = str(self._creds.token)
                if not force_refresh or (failed_token is not None and current_token != failed_token):
                    return self._build_headers(current_token), current_token

            try:
                if self._creds is None:
                    self._creds = self._load_credentials()
                    if not force_refresh and self._is_token_valid(self._creds):
                        token = str(self._creds.token)
                        return self._build_headers(token), token
                token = self._refresh_credentials(self._creds)
            except Exception as exc:
                logger.error(
                    "Vision sync auth token refresh failed: error_type=%s auth_mode=%s",
                    type(exc).__name__,
                    self._config.auth_mode,
                )
                raise CustomLLMError(
                    status_code=502,
                    message="Upstream Vision API authentication failed",
                ) from exc

            return self._build_headers(token), token


def _sanitize_error_text(raw: Any, max_len: int = 200) -> str:
    text = str(raw or "").replace("\r", " ").replace("\n", " ").strip()
    if len(text) > max_len:
        text = text[:max_len] + "..."
    return text


def _normalize_web_detection(web_detection: Mapping[str, Any]) -> dict[str, Any]:
    best_guess_labels = [
        {
            "label": str(item.get("label", "")),
            "language_code": str(item.get("languageCode", "")),
        }
        for item in web_detection.get("bestGuessLabels", [])
        if isinstance(item, Mapping)
    ]

    web_entities = [
        {
            "entity_id": str(item.get("entityId", "")),
            "score": float(item.get("score", 0.0)),
            "description": str(item.get("description", "")),
        }
        for item in web_detection.get("webEntities", [])
        if isinstance(item, Mapping)
    ]

    full_matching_images = [
        {
            "url": str(item.get("url", "")),
            "score": float(item.get("score", 0.0)),
        }
        for item in web_detection.get("fullMatchingImages", [])
        if isinstance(item, Mapping)
    ]

    partial_matching_images = [
        {
            "url": str(item.get("url", "")),
            "score": float(item.get("score", 0.0)),
        }
        for item in web_detection.get("partialMatchingImages", [])
        if isinstance(item, Mapping)
    ]

    pages_with_matching_images = [
        {
            "url": str(item.get("url", "")),
            "page_title": str(item.get("pageTitle", "")),
            "full_matching_images": [
                str(img["url"])
                for img in item.get("fullMatchingImages", [])
                if isinstance(img, Mapping) and img.get("url")
            ],
            "partial_matching_images": [
                str(img["url"])
                for img in item.get("partialMatchingImages", [])
                if isinstance(img, Mapping) and img.get("url")
            ],
        }
        for item in web_detection.get("pagesWithMatchingImages", [])
        if isinstance(item, Mapping)
    ]

    visually_similar_images = [
        {
            "url": str(item.get("url", "")),
            "score": float(item.get("score", 0.0)),
        }
        for item in web_detection.get("visuallySimilarImages", [])
        if isinstance(item, Mapping)
    ]

    return {
        "best_guess_labels": best_guess_labels,
        "web_entities": web_entities,
        "full_matching_images": full_matching_images,
        "partial_matching_images": partial_matching_images,
        "pages_with_matching_images": pages_with_matching_images,
        "visually_similar_images": visually_similar_images,
    }


def _build_vision_request_body(validated: ValidatedImage, config: VisionConfig) -> dict[str, Any]:
    return {
        "requests": [
            {
                "image": validated.image_payload,
                "features": [
                    {
                        "type": "WEB_DETECTION",
                        "maxResults": config.max_results,
                    }
                ],
                "imageContext": {
                    "webDetectionParams": {
                        "includeGeoResults": config.include_geo_results,
                    }
                },
            }
        ]
    }


def _parse_vision_response(response: httpx.Response) -> dict[str, Any]:
    status = response.status_code

    if status in {401, 403}:
        raise CustomLLMError(status_code=502, message="Upstream Vision API authentication failed")

    if status == 429:
        raise CustomLLMError(status_code=429, message="Upstream Vision API rate limit exceeded")

    if status != 200:
        err_code: Any = status
        err_status = ""
        err_msg = ""
        try:
            body = response.json()
            if isinstance(body, Mapping) and isinstance(body.get("error"), Mapping):
                err = body["error"]
                err_code = err.get("code", status)
                err_status = str(err.get("status", ""))
                err_msg = _sanitize_error_text(err.get("message", ""))
        except Exception:
            pass
        if err_status == "RESOURCE_EXHAUSTED" or err_code == 8:
            raise CustomLLMError(status_code=429, message="Upstream Vision API rate limit exceeded")
        detail = f": {err_msg}" if err_msg else ""
        raise CustomLLMError(
            status_code=502,
            message=f"Upstream Vision API error (code {err_code}){detail}",
        )

    try:
        body = response.json()
    except Exception as exc:
        raise CustomLLMError(status_code=502, message="Upstream Vision API returned invalid JSON") from exc

    responses = body.get("responses") if isinstance(body, Mapping) else None
    if not isinstance(responses, list) or not responses or not isinstance(responses[0], Mapping):
        raise CustomLLMError(status_code=502, message="Upstream Vision API returned empty responses payload")

    first = responses[0]
    if "error" in first and isinstance(first["error"], Mapping):
        err = first["error"]
        err_code = err.get("code", "unknown")
        err_status = str(err.get("status", ""))
        err_msg = _sanitize_error_text(err.get("message", "Unknown Vision API error"))
        if err_code == 8 or err_status == "RESOURCE_EXHAUSTED":
            raise CustomLLMError(status_code=429, message="Upstream Vision API rate limit exceeded")
        raise CustomLLMError(
            status_code=502,
            message=f"Upstream Vision API error (code {err_code}): {err_msg}",
        )

    web_detection = first.get("webDetection")
    if not isinstance(web_detection, Mapping):
        web_detection = {}

    return _normalize_web_detection(web_detection)


def _build_model_response(
    *,
    model: str,
    model_response: ModelResponse | None,
    normalized: Mapping[str, Any],
    request_id: str,
) -> ModelResponse:
    content = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    resp = model_response if isinstance(model_response, ModelResponse) else ModelResponse()
    resp.id = f"chatcmpl-vision-{request_id}"
    resp.created = int(time.time())
    resp.model = model
    resp.object = "chat.completion"
    resp.choices = [
        Choices(
            index=0,
            finish_reason="stop",
            message=Message(role="assistant", content=content),
        )
    ]
    resp.usage = Usage(
        prompt_tokens=1,
        completion_tokens=0,
        total_tokens=1,
    )
    return resp


def _is_stream_requested(optional_params: Mapping[str, Any] | None, kwargs: Mapping[str, Any]) -> bool:
    if kwargs.get("stream") is True:
        return True
    if isinstance(optional_params, Mapping) and optional_params.get("stream") is True:
        return True
    return False


class GoogleVisionWebDetectionLLM(CustomLLM):
    """LiteLLM CustomLLM handler calling Google Cloud Vision REST API (WEB_DETECTION)."""

    def __init__(
        self,
        config: VisionConfig | None = None,
        *,
        auth_provider: VisionAuthProvider | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sync_transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__()
        self._explicit_config = config
        self._config: VisionConfig | None = config
        self._auth_provider: VisionAuthProvider | None = auth_provider
        self._transport = transport
        self._sync_transport = sync_transport

        self._async_client: httpx.AsyncClient | None = None
        self._async_client_loop: asyncio.AbstractEventLoop | None = None
        self._sync_client: httpx.Client | None = None

        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None
        self._sync_client_lock = threading.Lock()

    @staticmethod
    def _http2_enabled() -> bool:
        return importlib.util.find_spec("h2") is not None

    def _get_config(self) -> VisionConfig:
        if self._config is None:
            try:
                self._config = VisionConfig.from_env()
            except ValueError as exc:
                logger.error("Invalid Vision handler configuration: %s", exc)
                raise CustomLLMError(
                    status_code=500,
                    message=f"Vision handler configuration error: {exc}",
                ) from exc
        return self._config

    def _get_auth_provider(self, config: VisionConfig) -> VisionAuthProvider:
        if self._auth_provider is None:
            self._auth_provider = VisionAuthProvider(config)
        return self._auth_provider

    def _get_async_client(self, config: VisionConfig) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if (
            self._async_client is None
            or self._async_client.is_closed
            or self._async_client_loop is not loop
        ):
            timeout = httpx.Timeout(
                connect=5.0,
                read=config.timeout_sec,
                write=10.0,
                pool=5.0,
            )
            limits = httpx.Limits(
                max_connections=config.max_connections,
                max_keepalive_connections=config.max_keepalive_connections,
                keepalive_expiry=30.0,
            )
            client_kwargs: dict[str, Any] = {
                "timeout": timeout,
                "limits": limits,
                "http2": self._http2_enabled() if self._transport is None else False,
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            self._async_client = httpx.AsyncClient(**client_kwargs)
            self._async_client_loop = loop
        return self._async_client

    def _get_sync_client(self, config: VisionConfig) -> httpx.Client:
        with self._sync_client_lock:
            if self._sync_client is None or self._sync_client.is_closed:
                timeout = httpx.Timeout(
                    connect=5.0,
                    read=config.timeout_sec,
                    write=10.0,
                    pool=5.0,
                )
                limits = httpx.Limits(
                    max_connections=config.max_connections,
                    max_keepalive_connections=config.max_keepalive_connections,
                    keepalive_expiry=30.0,
                )
                client_kwargs: dict[str, Any] = {
                    "timeout": timeout,
                    "limits": limits,
                    "http2": self._http2_enabled() if self._sync_transport is None else False,
                }
                if self._sync_transport is not None:
                    client_kwargs["transport"] = self._sync_transport
                self._sync_client = httpx.Client(**client_kwargs)
            return self._sync_client

    def _get_semaphore(self, config: VisionConfig) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(config.max_concurrency)
            self._semaphore_loop = loop
        return self._semaphore

    async def aclose(self) -> None:
        """Close underlying HTTP connection pools cleanly."""
        if self._async_client is not None and not self._async_client.is_closed:
            await self._async_client.aclose()
        self._async_client = None
        self._async_client_loop = None

        if self._sync_client is not None and not self._sync_client.is_closed:
            self._sync_client.close()
        self._sync_client = None

    def close(self) -> None:
        """Close synchronous HTTP client cleanly."""
        if self._sync_client is not None and not self._sync_client.is_closed:
            self._sync_client.close()
        self._sync_client = None

    def astreaming(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        raise CustomLLMError(status_code=400, message=_STREAMING_NOT_SUPPORTED_MSG)

    def streaming(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        raise CustomLLMError(status_code=400, message=_STREAMING_NOT_SUPPORTED_MSG)

    async def acompletion(
        self,
        model: str,
        messages: list,
        api_base: str | None = None,
        custom_prompt_dict: dict | None = None,
        model_response: ModelResponse | None = None,
        print_verbose: Any = None,
        encoding: Any = None,
        api_key: Any = None,
        logging_obj: Any = None,
        optional_params: dict | None = None,
        acompletion: Any = None,
        litellm_params: Any = None,
        logger_fn: Any = None,
        headers: dict | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: Any = None,
        **kwargs: Any,
    ) -> ModelResponse:
        if _is_stream_requested(optional_params, kwargs):
            raise CustomLLMError(status_code=400, message=_STREAMING_NOT_SUPPORTED_MSG)

        request_id = uuid.uuid4().hex[:12]
        start = time.perf_counter()

        config = self._get_config()
        validated = extract_and_validate_image(messages, config)
        payload = _build_vision_request_body(validated, config)
        endpoint = f"{config.api_base}/v1/images:annotate"

        sem = self._get_semaphore(config)
        try:
            await asyncio.wait_for(sem.acquire(), timeout=config.queue_timeout_sec)
        except asyncio.TimeoutError as exc:
            logger.warning(
                "Vision concurrency bulkhead saturated: request_id=%s max_concurrency=%d",
                request_id,
                config.max_concurrency,
            )
            raise CustomLLMError(
                status_code=429,
                message="Vision backend concurrency limit reached",
            ) from exc

        upstream_status: int | None = None
        try:
            auth = self._get_auth_provider(config)
            http_client = self._get_async_client(config)

            req_headers, used_token = await auth.get_headers()
            try:
                response = await http_client.post(endpoint, headers=req_headers, json=payload)
            except httpx.TimeoutException as exc:
                raise CustomLLMError(status_code=504, message="Upstream Vision API timed out") from exc
            except httpx.HTTPError as exc:
                raise CustomLLMError(status_code=502, message="Upstream Vision API connection failed") from exc

            # Single retry on 401 with forced token refresh (non-API-key modes)
            if response.status_code == 401 and config.auth_mode != "api_key":
                req_headers, _ = await auth.get_headers(force_refresh=True, failed_token=used_token)
                try:
                    response = await http_client.post(endpoint, headers=req_headers, json=payload)
                except httpx.TimeoutException as exc:
                    raise CustomLLMError(status_code=504, message="Upstream Vision API timed out") from exc
                except httpx.HTTPError as exc:
                    raise CustomLLMError(status_code=502, message="Upstream Vision API connection failed") from exc

            upstream_status = response.status_code
            normalized = _parse_vision_response(response)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

            logger.info(
                "vision_web_detection completed: request_id=%s image_bytes=%d mime_type=%s "
                "latency_ms=%.2f upstream_status=%s entities_count=%d pages_count=%d",
                request_id,
                validated.image_bytes,
                validated.mime_type,
                latency_ms,
                upstream_status,
                len(normalized["web_entities"]),
                len(normalized["pages_with_matching_images"]),
            )
            return _build_model_response(
                model=model,
                model_response=model_response,
                normalized=normalized,
                request_id=request_id,
            )
        finally:
            sem.release()

    def completion(
        self,
        model: str,
        messages: list,
        api_base: str | None = None,
        custom_prompt_dict: dict | None = None,
        model_response: ModelResponse | None = None,
        print_verbose: Any = None,
        encoding: Any = None,
        api_key: Any = None,
        logging_obj: Any = None,
        optional_params: dict | None = None,
        acompletion: Any = None,
        litellm_params: Any = None,
        logger_fn: Any = None,
        headers: dict | None = None,
        timeout: float | httpx.Timeout | None = None,
        client: Any = None,
        **kwargs: Any,
    ) -> ModelResponse:
        if _is_stream_requested(optional_params, kwargs):
            raise CustomLLMError(status_code=400, message=_STREAMING_NOT_SUPPORTED_MSG)

        try:
            asyncio.get_running_loop()
            logger.warning(
                "Synchronous completion() called inside a running event loop; prefer acompletion()"
            )
        except RuntimeError:
            pass

        request_id = uuid.uuid4().hex[:12]
        start = time.perf_counter()

        config = self._get_config()
        validated = extract_and_validate_image(messages, config)
        payload = _build_vision_request_body(validated, config)
        endpoint = f"{config.api_base}/v1/images:annotate"

        auth = self._get_auth_provider(config)
        http_client = self._get_sync_client(config)

        req_headers, used_token = auth.get_headers_sync()
        try:
            response = http_client.post(endpoint, headers=req_headers, json=payload)
        except httpx.TimeoutException as exc:
            raise CustomLLMError(status_code=504, message="Upstream Vision API timed out") from exc
        except httpx.HTTPError as exc:
            raise CustomLLMError(status_code=502, message="Upstream Vision API connection failed") from exc

        if response.status_code == 401 and config.auth_mode != "api_key":
            req_headers, _ = auth.get_headers_sync(force_refresh=True, failed_token=used_token)
            try:
                response = http_client.post(endpoint, headers=req_headers, json=payload)
            except httpx.TimeoutException as exc:
                raise CustomLLMError(status_code=504, message="Upstream Vision API timed out") from exc
            except httpx.HTTPError as exc:
                raise CustomLLMError(status_code=502, message="Upstream Vision API connection failed") from exc

        normalized = _parse_vision_response(response)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        logger.info(
            "vision_web_detection completed: request_id=%s image_bytes=%d mime_type=%s "
            "latency_ms=%.2f upstream_status=%d entities_count=%d pages_count=%d",
            request_id,
            validated.image_bytes,
            validated.mime_type,
            latency_ms,
            response.status_code,
            len(normalized["web_entities"]),
            len(normalized["pages_with_matching_images"]),
        )
        return _build_model_response(
            model=model,
            model_response=model_response,
            normalized=normalized,
            request_id=request_id,
        )


vision_web_handler = GoogleVisionWebDetectionLLM()
