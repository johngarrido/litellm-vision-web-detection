"""Shared fixtures for Google Cloud Vision Web Detection CustomLLM tests."""

from __future__ import annotations

import base64
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

# Minimal valid image binaries matching real magic bytes
VALID_JPEG_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
VALID_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)
VALID_WEBP_BYTES = b"RIFF\x1a\x00\x00\x00WEBPVP8 \x0e\x00\x00\x000\x01\x00\x9d\x01*\x01\x00\x01\x00\x00\x00\x00\x00"
VALID_GIF_BYTES = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")

SAMPLE_VISION_RESPONSE: dict[str, Any] = {
    "responses": [
        {
            "webDetection": {
                "bestGuessLabels": [
                    {"label": "example product", "languageCode": "en"},
                ],
                "webEntities": [
                    {"entityId": "/m/06gmr", "score": 1.168, "description": "Example Entity"},
                    {"entityId": "/m/02abc", "score": 0.72, "description": "Secondary Entity"},
                ],
                "fullMatchingImages": [
                    {"url": "https://example.com/exact.jpg", "score": 0.91},
                ],
                "partialMatchingImages": [
                    {"url": "https://example.com/partial.jpg", "score": 0.45},
                ],
                "pagesWithMatchingImages": [
                    {
                        "url": "https://example.com/page",
                        "pageTitle": "Example Page",
                        "fullMatchingImages": [{"url": "https://example.com/exact.jpg"}],
                        "partialMatchingImages": [],
                    }
                ],
                "visuallySimilarImages": [
                    {"url": "https://example.com/similar.jpg", "score": 0.65},
                ],
            }
        }
    ]
}

EXPECTED_NORMALIZED_OUTPUT: dict[str, Any] = {
    "best_guess_labels": [
        {"label": "example product", "language_code": "en"},
    ],
    "web_entities": [
        {"entity_id": "/m/06gmr", "score": 1.168, "description": "Example Entity"},
        {"entity_id": "/m/02abc", "score": 0.72, "description": "Secondary Entity"},
    ],
    "full_matching_images": [
        {"url": "https://example.com/exact.jpg", "score": 0.91},
    ],
    "partial_matching_images": [
        {"url": "https://example.com/partial.jpg", "score": 0.45},
    ],
    "pages_with_matching_images": [
        {
            "url": "https://example.com/page",
            "page_title": "Example Page",
            "full_matching_images": ["https://example.com/exact.jpg"],
            "partial_matching_images": [],
        }
    ],
    "visually_similar_images": [
        {"url": "https://example.com/similar.jpg", "score": 0.65},
    ],
}


def make_data_uri(mime: str, raw: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def make_messages(url: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url}},
            ],
        }
    ]


class FakeCredentials:
    """Thread-safe fake Google credentials supporting blocking refresh simulation."""

    def __init__(
        self,
        *,
        initial_token: str | None = None,
        expired: bool = True,
        refresh_delay_sec: float = 0.0,
        token_prefix: str = "ya29.fake-token",
        fail_on_refresh: Exception | None = None,
    ) -> None:
        self.token: str | None = initial_token
        self.expiry: datetime | None = (
            datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=10)
            if expired
            else datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1)
        )
        self.refresh_delay_sec = refresh_delay_sec
        self.token_prefix = token_prefix
        self.fail_on_refresh = fail_on_refresh
        self.refresh_count = 0

    @property
    def valid(self) -> bool:
        return bool(self.token) and self.expiry is not None and self.expiry > datetime.now(timezone.utc).replace(
            tzinfo=None
        )

    def refresh(self, request: Any) -> None:
        if self.refresh_delay_sec > 0:
            time.sleep(self.refresh_delay_sec)
        self.refresh_count += 1
        if self.fail_on_refresh is not None:
            raise self.fail_on_refresh
        self.token = f"{self.token_prefix}-{self.refresh_count}"
        self.expiry = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1)


@pytest.fixture
def jpeg_data_uri() -> str:
    return make_data_uri("image/jpeg", VALID_JPEG_BYTES)


@pytest.fixture
def png_data_uri() -> str:
    return make_data_uri("image/png", VALID_PNG_BYTES)


@pytest.fixture
def webp_data_uri() -> str:
    return make_data_uri("image/webp", VALID_WEBP_BYTES)


@pytest.fixture
def gif_data_uri() -> str:
    return make_data_uri("image/gif", VALID_GIF_BYTES)
