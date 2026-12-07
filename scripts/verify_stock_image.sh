#!/usr/bin/env bash
# Proves that custom_handlers/vision_web_detection.py runs on an unmodified
# official LiteLLM Proxy stock image with read-only mounts (zero container rebuild).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LITELLM_IMAGE="${LITELLM_IMAGE:-docker.litellm.ai/berriai/litellm:v1.112.2}"
MASTER_KEY="sk-stock-verify-master"
API_KEY="stock-verify-vision-key"
QUOTA_PROJECT="stock-verify-quota-proj"
CONTAINER_NAME="litellm-vision-stock-verify-$$"
MOCK_PID=""
MOCK_LOG="$(mktemp)"

cleanup() {
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  if [[ -n "$MOCK_PID" ]]; then
    kill "$MOCK_PID" >/dev/null 2>&1 || true
    wait "$MOCK_PID" 2>/dev/null || true
  fi
  rm -f "$MOCK_LOG"
}
trap cleanup EXIT

echo "=== [1/4] Verifying pre-installed dependencies in stock image: $LITELLM_IMAGE ==="
DEPS_OUT="$(docker run --rm --entrypoint python "$LITELLM_IMAGE" -c \
  "import httpx, google.auth, google.auth.transport.requests; print('STOCK_DEPS_OK')")"
echo "$DEPS_OUT"
if [[ "$DEPS_OUT" != *"STOCK_DEPS_OK"* ]]; then
  echo "ERROR: Required dependencies missing from stock image" >&2
  exit 1
fi

# Pick two free ephemeral ports so we never collide with a running proxy on :4000
read -r MOCK_PORT PROXY_PORT < <(python3 - <<'PY'
import socket
socks = []
ports = []
for _ in range(2):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    ports.append(s.getsockname()[1])
    socks.append(s)
for s in socks:
    s.close()
print(ports[0], ports[1])
PY
)

echo "=== [2/4] Starting mock Vision API server on 127.0.0.1:${MOCK_PORT} ==="
python3 - "$MOCK_PORT" "$API_KEY" "$QUOTA_PROJECT" "$MOCK_LOG" <<'PY' &
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

port = int(sys.argv[1])
expected_key = sys.argv[2]
expected_proj = sys.argv[3]
log_path = sys.argv[4]


class MockVisionHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/images:annotate":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        got_key = self.headers.get("X-goog-api-key")
        got_proj = self.headers.get("X-Goog-User-Project")
        with open(log_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "path": self.path,
                    "api_key_match": got_key == expected_key,
                    "quota_project_match": got_proj == expected_proj,
                    "feature_type": body["requests"][0]["features"][0]["type"],
                    "has_content": bool(body["requests"][0]["image"].get("content")),
                },
                fh,
            )

        resp = {
            "responses": [
                {
                    "webDetection": {
                        "bestGuessLabels": [{"label": "stock test image", "languageCode": "en"}],
                        "webEntities": [
                            {"entityId": "/m/stock1", "score": 0.99, "description": "Stock Verification"}
                        ],
                        "fullMatchingImages": [{"url": "https://example.com/exact.png", "score": 0.95}],
                        "partialMatchingImages": [],
                        "pagesWithMatchingImages": [
                            {
                                "url": "https://example.com/page",
                                "pageTitle": "Stock Page",
                                "fullMatchingImages": [{"url": "https://example.com/exact.png"}],
                                "partialMatchingImages": [],
                            }
                        ],
                        "visuallySimilarImages": [{"url": "https://example.com/sim.png", "score": 0.7}],
                    }
                }
            ]
        }
        payload = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


HTTPServer(("127.0.0.1", port), MockVisionHandler).serve_forever()
PY
MOCK_PID=$!

echo "=== [3/4] Starting stock LiteLLM container on 127.0.0.1:${PROXY_PORT} (read-only mounts) ==="
docker run -d \
  --name "$CONTAINER_NAME" \
  --network host \
  -v "${REPO_ROOT}/config/config.yaml:/app/config.yaml:ro" \
  -v "${REPO_ROOT}/custom_handlers:/app/extensions/custom_handlers:ro" \
  -e PYTHONPATH="/app:/app/extensions" \
  -e LITELLM_MASTER_KEY="$MASTER_KEY" \
  -e VISION_AUTH_MODE="api_key" \
  -e VISION_API_KEY="$API_KEY" \
  -e VISION_QUOTA_PROJECT="$QUOTA_PROJECT" \
  -e VISION_API_BASE="http://127.0.0.1:${MOCK_PORT}" \
  "$LITELLM_IMAGE" \
  --config /app/config.yaml --host 127.0.0.1 --port "$PROXY_PORT" >/dev/null

READY=0
for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${PROXY_PORT}/health/liveliness" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! docker ps -q --filter "name=^${CONTAINER_NAME}$" | grep -q .; then
    echo "ERROR: Stock LiteLLM container exited prematurely:" >&2
    docker logs "$CONTAINER_NAME" >&2
    exit 1
  fi
  sleep 1
done

if [[ "$READY" -ne 1 ]]; then
  echo "ERROR: Timed out waiting for stock LiteLLM container healthcheck:" >&2
  docker logs "$CONTAINER_NAME" >&2
  exit 1
fi

echo "=== [4/4] Calling POST /v1/chat/completions on stock LiteLLM container ==="
python3 - "$PROXY_PORT" "$MASTER_KEY" "$MOCK_LOG" <<'PY'
import base64
import json
import sys
import urllib.request

proxy_port = int(sys.argv[1])
master_key = sys.argv[2]
mock_log = sys.argv[3]

# Valid 1x1 transparent PNG
png_bytes = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)
data_uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

req_body = json.dumps(
    {
        "model": "gcp-vision-web-detection",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": data_uri}}],
            }
        ],
    }
).encode("utf-8")

req = urllib.request.Request(
    f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
    data=req_body,
    headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {master_key}",
    },
    method="POST",
)

with urllib.request.urlopen(req, timeout=30) as resp:
    assert resp.status == 200, f"Expected HTTP 200, got {resp.status}"
    cost_hdr = resp.headers.get("x-litellm-response-cost")
    body = json.loads(resp.read().decode("utf-8"))

usage = body["usage"]
assert usage["prompt_tokens"] == 1, f"Unexpected usage: {usage}"
assert usage["completion_tokens"] == 0, f"Unexpected usage: {usage}"
assert usage["total_tokens"] == 1, f"Unexpected usage: {usage}"

content = json.loads(body["choices"][0]["message"]["content"])
assert content["best_guess_labels"] == [{"label": "stock test image", "language_code": "en"}]
assert content["web_entities"][0]["entity_id"] == "/m/stock1"
assert content["pages_with_matching_images"][0]["page_title"] == "Stock Page"

with open(mock_log, encoding="utf-8") as fh:
    upstream = json.load(fh)
assert upstream == {
    "path": "/v1/images:annotate",
    "api_key_match": True,
    "quota_project_match": True,
    "feature_type": "WEB_DETECTION",
    "has_content": True,
}, f"Unexpected upstream capture: {upstream}"

print(f"STOCK_IMAGE_VERIFY_OK (x-litellm-response-cost={cost_hdr})")
PY
