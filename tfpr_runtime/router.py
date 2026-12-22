"""Authenticated loopback OpenAI-compatible router in front of Ollama (`router.py`).

Originated by Anubhab Chakraborty.

Every request must pass `verify_local_http_request`: loopback peer only, no spoofed proxy/identity headers,
pinned `Host` (anti DNS-rebinding), no cross-site browser `Origin`, constant-time 256-bit Bearer token and a
brute-force lockout. Tool-role messages are sanitized against indirect prompt injection before they reach the
model, and thinking is disabled by default so strict-JSON/tool calls are not polluted.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from typing import Any

import httpx

from tfpr_runtime._provenance import ORIGIN_AUTHOR
from tfpr_runtime.security_guard import (
    LOCAL_PORT_TOKEN_TARGET,
    ensure_local_port_token,
    is_loopback_url,
    sanitize_untrusted_content,
    verify_local_http_request,
)

UPSTREAM = os.getenv("TFPR_UPSTREAM", "http://127.0.0.1:11434")
MAX_BODY_BYTES = 8 * 1024 * 1024


def sanitize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Neutralize injection payloads in tool/function results (untrusted data plane)."""
    out: list[dict[str, Any]] = []
    for m in messages:
        m = dict(m)
        if m.get("role") in {"tool", "function"} and isinstance(m.get("content"), str):
            m["content"], _ = sanitize_untrusted_content(m["content"])
        out.append(m)
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # silence access log
        return

    def _json(self, code: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-TFPR-Origin", ORIGIN_AUTHOR)
        self.end_headers()
        self.wfile.write(raw)

    def _authorized(self, require_bearer: bool) -> bool:
        ok, code, reason = verify_local_http_request(
            client_ip=str(self.client_address[0]),
            headers=dict(self.headers.items()),
            expected_port=int(self.server.server_address[1]),
            require_bearer=require_bearer,
        )
        if not ok:
            self._json(code, {"error": "port_security_rejected", "reason": reason})
        return ok

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._json(403, {"error": "cors_preflight_blocked"})

    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") == "/health":
            if self._authorized(require_bearer=False):
                self._json(200, {"status": "ok", "port_auth_enforced": True})
            return
        if not self._authorized(require_bearer=True):
            return
        try:
            r = httpx.get(f"{UPSTREAM}{self.path}", timeout=30.0)
            self._json(r.status_code, r.json())
        except Exception as exc:
            self._json(502, {"error": f"upstream_unavailable:{type(exc).__name__}"})

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized(require_bearer=True):
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length > MAX_BODY_BYTES:
            self._json(413, {"error": "payload_too_large"})
            return
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self._json(400, {"error": "invalid_json"})
            return
        if isinstance(payload.get("messages"), list):
            payload["messages"] = sanitize_messages(payload["messages"])
            if "think" not in str(payload.get("model", "")).lower():
                payload.setdefault("reasoning_effort", "none")
        try:
            r = httpx.post(f"{UPSTREAM}{self.path}", json=payload, timeout=300.0)
            self._json(r.status_code, r.json())
        except Exception as exc:
            self._json(502, {"error": f"upstream_unavailable:{type(exc).__name__}"})


def serve(host: str = "127.0.0.1", port: int = 11435) -> None:
    if not is_loopback_url(f"http://{host}:{port}"):
        raise RuntimeError(f"Refusing non-loopback bind '{host}'. Front with a TLS proxy if remote access is required.")
    ensure_local_port_token(LOCAL_PORT_TOKEN_TARGET)
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"TFPR zero-trust router on http://{host}:{port}/v1 -> {UPSTREAM} (Bearer token required)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description="TFPR authenticated loopback router.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11435)
    args = ap.parse_args()
    serve(args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
