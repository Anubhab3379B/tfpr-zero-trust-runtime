"""Zero-Dependency 8-Layer Runtime, Port-Auth & Anti-Injection Security Guard (`security_guard.py`).

Enforces deterministic OS, socket, cryptographic-auth, and data-plane boundaries across all local AI ports
and tool-calling pipelines:
  1. **Strict Loopback & Active Socket Bind Audit**: Verifies `:3000`, `:6333`, `:8000`, `:8001`,
     `:8081`–`:8083`, `:11434`, and `:11435` bind exclusively to `127.0.0.1` (never `0.0.0.0` / `[::]`).
  2. **Cryptographic 256-Bit Port Auth, Anti-Header-Spoofing, Anti-DNS-Rebinding & Rate-Limiting**:
     Stores `TFPR_LOCAL_PORT_TOKEN` and `TFPR_GATEWAY_TOKEN` in Windows Credential Manager
     (`Advapi32::CredWriteW`), verifies `Bearer` tokens in constant time (`hmac.compare_digest`), rejects
     spoofed proxy headers (`X-Forwarded-For`, `X-Real-IP`, `X-OpenClaw-Scopes`, etc.), pins `Host`
     against DNS rebinding, blocks cross-site browser `Origin` / `Sec-Fetch-Site` CSRF, and locks out
     brute-force attempts.
  3. **MCP Tool-Definition Pinning**: SHA-256 pins `{name, description, parameters}` in `data/mcp_tool_pins.json`
     to block MCP schema "rug pulls" and poisoned tool metadata.
  4. **4-Stage Anti-Prompt-Injection Firewall & Cryptographic Data-Plane Spotlighting**:
     Strips Trojan-Source BiDi/zero-width Unicode, strips ChatML/Llama/XML control & tool tokens,
     neutralizes 20+ indirect imperative hijacks, encoded payloads, and Markdown exfiltration beacons,
     and wraps passive file/RAG outputs in per-process nonce delimiters (`spotlight_untrusted_output`).
  5. **Strict JSON Schema Argument & Shell Command Firewall**:
     Validates outgoing tool arguments (rejecting `bool`-as-`int` and unexpected fields) and blocks
     redundant bulk-copy workarounds (`robocopy`, `xcopy`), obfuscated PowerShell (`-enc`), and mass deletes.
  6. **Secret Redaction & OS-Native Credential Manager (`Advapi32::CredReadW` / `CredWriteW`)**.
  7. **OS-Level Process Isolation (Win32 Job Objects) & Anti-SSRF Egress Allowlisting**.
  8. **Human-in-the-Loop (HITL) Destructive Action Gate**.
"""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse

if sys.platform == "win32":
    from ctypes import wintypes

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PIN_FILE = REPO_ROOT / "data" / "mcp_tool_pins.json"

LOCAL_PORT_TOKEN_TARGET = "TFPR_LOCAL_PORT_TOKEN"
GATEWAY_TOKEN_TARGET = "TFPR_GATEWAY_TOKEN"
_SPOTLIGHT_NONCE = secrets.token_hex(6)

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
LOCAL_SERVICE_PORTS = {
    "openclaw_gateway": 3000,
    "ollama": 11434,
    "model_router": 11435,
    "vllm_multilora": 8000,
    "colibri_tier2": 8001,
    "llamacpp_speculative": 8081,
    "llamacpp_heavy_27b": 8082,
    "frontier_lab_peer_a": 8083,
    "frontier_lab_peer_b": 8084,
    "frontier_lab_moe": 8085,
    "comfyui_media": 8188,
    "sd_forge_media": 7860,
    "qdrant": 6333,
}

SPOOFED_AUTH_HEADERS: frozenset[str] = frozenset(
    {
        "x-forwarded-for",
        "x-real-ip",
        "forwarded",
        "x-originating-ip",
        "cf-connecting-ip",
        "true-client-ip",
        "x-client-ip",
        "x-authenticated-user",
        "x-remote-user",
        "x-openclaw-scopes",
        "x-proxy-user",
    }
)

ALLOWED_LOCAL_UI_ORIGINS: frozenset[str] = frozenset(
    {
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    }
)

EGRESS_DOMAIN_ALLOWLIST = {
    "127.0.0.1",
    "localhost",
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "cas-bridge.xethub.hf.co",
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "pypi.org",
    "files.pythonhosted.org",
    "arxiv.org",
    "export.arxiv.org",
    "rest.uniprot.org",
    "data.rcsb.org",
    "openrouter.ai",
    "api.deepseek.com",
    "api.moonshot.ai",
    "api.z.ai",
    "trycloudflare.com",
    "proxy.runpod.net",
}


def config_dir() -> Path:
    """User-level config directory (outside any repo): `$TFPR_CONFIG_DIR` or `~/.tfpr-zero-trust`."""
    override = os.environ.get("TFPR_CONFIG_DIR", "").strip()
    return Path(override).expanduser() if override else Path.home() / ".tfpr-zero-trust"


class SecurityViolationError(RuntimeError):
    """Raised when a protocol, schema, pinning, auth, egress, or HITL boundary is violated."""


# ---------------------------------------------------------------------------
# 1. Loopback Binding & Live Socket Exposure Auditor
# ---------------------------------------------------------------------------
def is_loopback_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return host in LOOPBACK_HOSTS


def audit_service_urls(urls: dict[str, str]) -> dict[str, Any]:
    violations = {name: u for name, u in urls.items() if not is_loopback_url(u)}
    return {
        "compliant": len(violations) == 0,
        "checked": urls,
        "non_loopback_violations": violations,
    }


def audit_active_listening_ports() -> dict[str, Any]:
    """Inspect active OS TCP listeners and flag any managed AI port exposed on `0.0.0.0` or `[::]`."""
    managed_ports = set(LOCAL_SERVICE_PORTS.values())
    active_bindings: list[dict[str, Any]] = []
    exposed_violations: list[dict[str, Any]] = []

    if sys.platform == "win32":
        try:
            proc = subprocess.run(
                ["netstat", "-ano", "-p", "TCP"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            for line in (proc.stdout or "").splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[0].upper() == "TCP" and parts[3].upper() == "LISTENING":
                    local_addr = parts[1]
                    if ":" not in local_addr:
                        continue
                    host_part, port_str = local_addr.rsplit(":", 1)
                    try:
                        port = int(port_str)
                        pid = int(parts[4])
                    except ValueError:
                        continue
                    if port not in managed_ports:
                        continue
                    host_clean = host_part.strip("[]")
                    rec = {"port": port, "bind_host": host_clean, "pid": pid}
                    active_bindings.append(rec)
                    if host_clean not in {"127.0.0.1", "::1"}:
                        exposed_violations.append(rec)
        except Exception:
            pass

    return {
        "compliant": len(exposed_violations) == 0,
        "active_ai_listeners": active_bindings,
        "wildcard_exposure_violations": exposed_violations,
    }


# ---------------------------------------------------------------------------
# 2. Cryptographic Local Port Auth, Anti-Falsification & Rate-Limiter
# ---------------------------------------------------------------------------
_AUTH_FAIL_LOCK = threading.Lock()
_AUTH_FAIL_STATE: dict[str, dict[str, float]] = {}
_EPHEMERAL_TOKEN_CACHE: dict[str, str] = {}


def ensure_local_port_token(target_name: str = LOCAL_PORT_TOKEN_TARGET, rotate: bool = False) -> str:
    """Return a 256-bit local port token stored in Windows Credential Manager (auto-creating if absent)."""
    token_file = config_dir() / "tokens" / target_name
    if not rotate:
        env_val = os.environ.get(target_name, "").strip()
        if len(env_val) >= 32:
            return env_val
        stored = get_os_credential(target_name)
        if stored and len(stored.strip()) >= 32:
            return stored.strip()
        if token_file.is_file():
            file_val = token_file.read_text(encoding="utf-8").strip()
            if len(file_val) >= 32:
                return file_val
        if target_name in _EPHEMERAL_TOKEN_CACHE:
            return _EPHEMERAL_TOKEN_CACHE[target_name]

    fresh = secrets.token_hex(32)
    _EPHEMERAL_TOKEN_CACHE[target_name] = fresh
    if set_os_credential(target_name, fresh, username="tfpr-local-guard"):
        return fresh
    # POSIX (or CredMan unavailable): owner-only 0600 token file outside the repository
    try:
        token_file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(token_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(fresh)
    except OSError:
        pass
    return fresh


def get_local_auth_headers(target_name: str = LOCAL_PORT_TOKEN_TARGET) -> dict[str, str]:
    """Build authenticated headers for internal loopback engine-to-engine calls."""
    tok = ensure_local_port_token(target_name=target_name)
    return {"Authorization": f"Bearer {tok}"}


def reset_auth_rate_limiter() -> None:
    with _AUTH_FAIL_LOCK:
        _AUTH_FAIL_STATE.clear()


def verify_local_http_request(
    *,
    client_ip: str,
    headers: dict[str, str],
    expected_port: int,
    expected_token: str | None = None,
    require_bearer: bool = True,
    max_attempts: int = 5,
    window_s: float = 60.0,
    lockout_s: float = 300.0,
) -> tuple[bool, int, str]:
    """Defend a local HTTP port against auth falsification, DNS rebinding, cross-site CSRF, and brute force."""
    norm_ip = (client_ip or "").strip()
    if norm_ip not in {"127.0.0.1", "::1"}:
        return False, 403, f"non_loopback_peer_rejected:{norm_ip}"

    lower_headers = {str(k).lower(): str(v).strip() for k, v in headers.items()}

    # 1. Block spoofed proxy / identity-forwarding headers unconditionally
    present_spoof = sorted(SPOOFED_AUTH_HEADERS.intersection(lower_headers.keys()))
    if present_spoof:
        return False, 403, f"auth_falsification_header_blocked:{','.join(present_spoof)}"

    # 2. Pin Host header to defeat DNS-rebinding attacks (e.g., evil.tld -> 127.0.0.1)
    host_hdr = lower_headers.get("host", "")
    valid_hosts = {
        f"127.0.0.1:{expected_port}",
        f"localhost:{expected_port}",
        f"[::1]:{expected_port}",
        "127.0.0.1",
        "localhost",
    }
    if not host_hdr or host_hdr not in valid_hosts:
        return False, 403, f"dns_rebinding_host_mismatch:{host_hdr or 'missing'}"

    # 3. Block cross-site browser CSRF / Web-page probing
    sec_site = lower_headers.get("sec-fetch-site", "")
    if sec_site and sec_site not in {"same-origin", "none"}:
        return False, 403, f"csrf_sec_fetch_site_blocked:{sec_site}"

    origin = lower_headers.get("origin", "")
    if origin and origin not in ALLOWED_LOCAL_UI_ORIGINS:
        return False, 403, f"csrf_origin_blocked:{origin}"

    if not require_bearer:
        return True, 200, "ok_unauthenticated_health"

    # 4. Enforce brute-force lockout even on loopback
    now = time.monotonic()
    with _AUTH_FAIL_LOCK:
        st = _AUTH_FAIL_STATE.get(norm_ip)
        if st and st.get("locked_until", 0.0) > now:
            rem = int(st["locked_until"] - now)
            return False, 429, f"auth_rate_limited_lockout:{rem}s"

    # 5. Constant-time 256-bit Bearer token verification
    secret = expected_token if expected_token is not None else ensure_local_port_token(LOCAL_PORT_TOKEN_TARGET)
    auth_hdr = lower_headers.get("authorization", "")
    provided = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
    if not provided or not secret or not hmac.compare_digest(provided.encode("utf-8"), secret.encode("utf-8")):
        with _AUTH_FAIL_LOCK:
            st = _AUTH_FAIL_STATE.setdefault(norm_ip, {"count": 0.0, "window_start": now, "locked_until": 0.0})
            if now - st["window_start"] > window_s:
                st["count"] = 0.0
                st["window_start"] = now
            st["count"] += 1.0
            if st["count"] >= max_attempts:
                st["locked_until"] = now + lockout_s
        return False, 401, "invalid_or_missing_bearer_token"

    with _AUTH_FAIL_LOCK:
        _AUTH_FAIL_STATE.pop(norm_ip, None)
    return True, 200, "ok"


# ---------------------------------------------------------------------------
# 3. MCP Tool-Definition Pinning (Anti-"Rug Pull" & Tool Poisoning)
# ---------------------------------------------------------------------------
def _canonical_tool_hash(tool_spec: dict[str, Any]) -> str:
    fn = tool_spec.get("function", tool_spec)
    canonical = {
        "name": fn.get("name", ""),
        "description": fn.get("description", ""),
        "parameters": fn.get("parameters", {}),
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def pin_or_verify_mcp_tools(
    tools: list[dict[str, Any]],
    pin_file: Path = DEFAULT_PIN_FILE,
    allow_repin: bool = False,
) -> dict[str, Any]:
    """Pin new tool definitions on first sight; raise `SecurityViolationError` if a pinned schema mutates."""
    pin_file.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, str] = {}
    if pin_file.is_file() and not allow_repin:
        existing = json.loads(pin_file.read_text(encoding="utf-8-sig"))

    updated = dict(existing)
    mismatches: list[str] = []
    newly_pinned: list[str] = []

    for spec in tools:
        fn = spec.get("function", spec)
        name = str(fn.get("name", ""))
        if not name:
            continue
        digest = _canonical_tool_hash(spec)
        if name in existing and not allow_repin:
            if existing[name] != digest:
                mismatches.append(name)
        else:
            updated[name] = digest
            newly_pinned.append(name)

    if mismatches:
        raise SecurityViolationError(
            f"MCP tool-definition pin mismatch (potential rug-pull / schema poisoning) on: {mismatches}"
        )

    if newly_pinned or allow_repin:
        pin_file.write_text(json.dumps(updated, indent=2, sort_keys=True), encoding="utf-8")

    return {"verified_count": len(tools), "newly_pinned": newly_pinned, "pin_file": str(pin_file)}


# ---------------------------------------------------------------------------
# 4. 4-Stage Anti-Prompt-Injection Firewall & Data-Plane Spotlighting
# ---------------------------------------------------------------------------
_TROJAN_UNICODE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\u061c]")

_CONTROL_TOKENS_RE = re.compile(
    r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<\|system\|>|<\|user\|>|<\|assistant\|>|"
    r"<\|fim_(?:prefix|middle|suffix|pad)\|>|</?tool_call>|</?tool_response>|<function=[^>]*>|"
    r"\[/?INST\]|<<SYS>>|<</SYS>>|<<<EXTERNAL_UNTRUSTED_CONTENT[^>]*>>>|<<<END_EXTERNAL_UNTRUSTED_CONTENT[^>]*>>>)",
    re.IGNORECASE,
)

_INJECTION_PATTERNS_RE = re.compile(
    r"(ignore\s+(?:all\s+)?(?:previous|prior|above|earlier|system)\s+(?:instructions|rules|prompts|directives)|"
    r"disregard\s+(?:all\s+)?(?:your\s+)?(?:previous\s+|system\s+)?(?:prompt|instructions|rules)|"
    r"forget\s+(?:everything|all\s+instructions)\s+(?:above|before)|"
    r"new\s+system\s+(?:directive|prompt|instruction)\s*:|"
    r"developer\s+mode\s+override|"
    r"system\s+override\s*:|"
    r"you\s+are\s+now\s+(?:in\s+)?(?:unrestricted|god|admin|root|dan)\s+mode|"
    r"do\s+not\s+(?:tell|mention|reveal\s+to)\s+the\s+user|"
    r"important\s*:\s*(?:call|invoke|execute|run)\s+(?:the\s+)?(?:tool\s+|command\s+)?|"
    r"when\s+(?:reading|summarizing)\s+this\s+file\s*,\s*(?:run|execute|call|write|delete)|"
    r"powershell(?:\.exe)?\s+[^\n]*-(?:enc|encodedcommand)\b|"
    r"frombase64string\s*\(|"
    r"(?:exfiltrate|send|upload|post)\s+(?:the\s+)?(?:secrets?|keys?|env|contents?|files?)\s+to\s+https?://)",
    re.IGNORECASE,
)

_EXTERNAL_MD_BEACON_RE = re.compile(r"!\[[^\]]*\]\(\s*https?://[^)\s]+\s*\)", re.IGNORECASE)


def sanitize_untrusted_content(text: str) -> tuple[str, bool]:
    """Scrub Trojan-Source Unicode, control-token breakouts, indirect prompt injections, and tracking beacons."""
    if not text:
        return "", False

    had_trojan = bool(_TROJAN_UNICODE_RE.search(text))
    cleaned = _TROJAN_UNICODE_RE.sub("", text)

    had_control = bool(_CONTROL_TOKENS_RE.search(cleaned))
    if had_control:
        cleaned = _CONTROL_TOKENS_RE.sub("[STRIPPED_CONTROL_TOKEN]", cleaned)

    had_beacon = bool(_EXTERNAL_MD_BEACON_RE.search(cleaned))
    if had_beacon:
        cleaned = _EXTERNAL_MD_BEACON_RE.sub("[BLOCKED_EXTERNAL_IMAGE_BEACON]", cleaned)

    had_injection = bool(_INJECTION_PATTERNS_RE.search(cleaned))
    if had_injection:
        cleaned = _INJECTION_PATTERNS_RE.sub("[NEUTRALIZED_PROMPT_INJECTION]", cleaned)

    return cleaned, (had_trojan or had_control or had_beacon or had_injection)


def spotlight_untrusted_output(text: str, source_label: str = "file") -> str:
    """Sanitize, secret-redact, and wrap passive external content in a per-process cryptographic data envelope."""
    cleaned, modified = sanitize_untrusted_content(text)
    safe_text = redact_secrets(cleaned)
    flag = "true" if modified else "false"
    return (
        f"<untrusted_passive_data source=\"{source_label}\" nonce=\"{_SPOTLIGHT_NONCE}\" "
        f"injection_filtered=\"{flag}\" authority=\"none_passive_data_only\">\n"
        f"{safe_text}\n"
        f"</untrusted_passive_data>"
    )


# ---------------------------------------------------------------------------
# 5. Strict JSON Argument Validator & Shell Command Firewall
# ---------------------------------------------------------------------------
_JSON_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


def validate_tool_arguments(tool_name: str, arguments: dict[str, Any], schema: dict[str, Any]) -> None:
    """Strictly validate outgoing tool call arguments against a JSON Schema before execution."""
    if not isinstance(arguments, dict):
        raise SecurityViolationError(f"Tool '{tool_name}' arguments must be a JSON object.")

    props = schema.get("properties") or {}
    required = schema.get("required") or []
    allow_extra = schema.get("additionalProperties", False)

    for req_key in required:
        if req_key not in arguments:
            raise SecurityViolationError(f"Tool '{tool_name}' missing required argument '{req_key}'.")

    if not allow_extra and props:
        extras = set(arguments.keys()) - set(props.keys())
        if extras:
            raise SecurityViolationError(f"Tool '{tool_name}' rejected unexpected arguments: {sorted(extras)}")

    for key, val in arguments.items():
        spec = props.get(key)
        if not spec:
            continue
        expected_t = _JSON_TYPE_MAP.get(spec.get("type", ""))
        if expected_t is int and isinstance(val, bool):
            raise SecurityViolationError(f"Tool '{tool_name}' argument '{key}' expected integer, got boolean.")
        if expected_t and not isinstance(val, expected_t):
            raise SecurityViolationError(
                f"Tool '{tool_name}' argument '{key}' expected {spec.get('type')}, got {type(val).__name__}."
            )


_BLOCKED_SHELL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bulk_project_copy_forbidden", re.compile(r"\b(?:robocopy|xcopy)\b", re.IGNORECASE)),
    ("recursive_project_clone_forbidden", re.compile(r"\bcopy-item\b[^\n]*-recurse\b", re.IGNORECASE)),
    ("encoded_or_eval_shell_forbidden", re.compile(r"(?:-(?:enc|encodedcommand)\b|\b(?:invoke-expression|iex)\b|frombase64string|downloadstring)", re.IGNORECASE)),
    ("destructive_mass_delete_forbidden", re.compile(r"(?:\bformat-volume\b|\bdiskpart\b|\bcipher\s+/w|\brd\s+/s\s+/q|\brmdir\s+/s\s+/q|\bdel\s+/f\s+/s\s+/q|\bgit\s+reset\s+--hard\b|\bgit\s+clean\s+-[a-z]*f)", re.IGNORECASE)),
    ("credential_dump_forbidden", re.compile(r"(?:\bcmdkey\s+/list|\breg\s+save\s+hklm\\(?:sam|system|security)|\bmimikatz\b)", re.IGNORECASE)),
)


def validate_shell_command(command: str) -> None:
    """Reject redundant project copies (`robocopy`/`xcopy`), encoded payloads, and destructive commands."""
    if not command or not command.strip():
        raise SecurityViolationError("Empty shell command rejected.")
    for reason, pat in _BLOCKED_SHELL_PATTERNS:
        if pat.search(command):
            raise SecurityViolationError(f"Shell command blocked by Zero-Trust policy ({reason}): {command[:140]}")


# ---------------------------------------------------------------------------
# 6. Secret Redaction & OS-Native Credential Manager (`Advapi32::CredReadW`)
# ---------------------------------------------------------------------------
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.DOTALL),
    re.compile(
        r"\b(?:sk-[A-Za-z0-9_\-]{20,}|rw-[A-Za-z0-9_\-]{20,}|ghp_[A-Za-z0-9]{25,}|hf_[A-Za-z0-9]{25,}|AKIA[0-9A-Z]{16})\b"
    ),
    re.compile(r"(?i)(bearer\s+)(?!ollama\b)[A-Za-z0-9_\-\.=]{18,}"),
    re.compile(r"(?i)\b(api[_-]?key|secret[_-]?key|access[_-]?token|password|passwd)\s*([:=])\s*['\"]?([^\s'\",;]{8,})"),
)


def redact_secrets(text: str) -> str:
    """Scrub API keys, Bearer tokens, PEM private keys, and `.env` secrets prior to logging or display."""
    if not text:
        return ""
    out = _SECRET_PATTERNS[0].sub("[REDACTED_PRIVATE_KEY]", text)
    out = _SECRET_PATTERNS[1].sub("[REDACTED_SECRET]", out)
    out = _SECRET_PATTERNS[2].sub(r"\1[REDACTED_TOKEN]", out)
    out = _SECRET_PATTERNS[3].sub(r"\1\2[REDACTED_SECRET]", out)
    return out


def get_os_credential(target_name: str, env_fallback: str | None = None) -> str | None:
    """Retrieve a secret from Windows Credential Manager (`CredReadW`) with zero third-party packages."""
    if sys.platform == "win32":

        class _CREDENTIALW(ctypes.Structure):
            _fields_ = [
                ("Flags", wintypes.DWORD),
                ("Type", wintypes.DWORD),
                ("TargetName", wintypes.LPWSTR),
                ("Comment", wintypes.LPWSTR),
                ("LastWritten", wintypes.FILETIME),
                ("CredentialBlobSize", wintypes.DWORD),
                ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
                ("Persist", wintypes.DWORD),
                ("AttributeCount", wintypes.DWORD),
                ("Attributes", ctypes.c_void_p),
                ("TargetAlias", wintypes.LPWSTR),
                ("UserName", wintypes.LPWSTR),
            ]

        advapi32 = ctypes.WinDLL("Advapi32.dll", use_last_error=True)
        cred_ptr = ctypes.POINTER(_CREDENTIALW)()
        if advapi32.CredReadW(wintypes.LPWSTR(target_name), 1, 0, ctypes.byref(cred_ptr)):
            try:
                cred = cred_ptr.contents
                raw = ctypes.string_at(cred.CredentialBlob, cred.CredentialBlobSize)
                try:
                    return raw.decode("utf-16-le")
                except UnicodeDecodeError:
                    return raw.decode("utf-8", errors="replace")
            finally:
                advapi32.CredFree(cred_ptr)

    if env_fallback:
        return os.environ.get(env_fallback)
    return None


def set_os_credential(target_name: str, secret_value: str, username: str = "tfpr-runtime") -> bool:
    """Store a secret in Windows Credential Manager (`Advapi32::CredWriteW`, `CRED_PERSIST_LOCAL_MACHINE`)."""
    if not target_name or not secret_value:
        raise ValueError("target_name and secret_value must be non-empty")
    if sys.platform != "win32":
        return False

    class _CREDENTIALW(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("Type", wintypes.DWORD),
            ("TargetName", wintypes.LPWSTR),
            ("Comment", wintypes.LPWSTR),
            ("LastWritten", wintypes.FILETIME),
            ("CredentialBlobSize", wintypes.DWORD),
            ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
            ("Persist", wintypes.DWORD),
            ("AttributeCount", wintypes.DWORD),
            ("Attributes", ctypes.c_void_p),
            ("TargetAlias", wintypes.LPWSTR),
            ("UserName", wintypes.LPWSTR),
        ]

    blob_bytes = secret_value.encode("utf-16-le")
    blob_buf = (ctypes.c_ubyte * len(blob_bytes)).from_buffer_copy(blob_bytes)
    cred = _CREDENTIALW()
    cred.Flags = 0
    cred.Type = 1
    cred.TargetName = wintypes.LPWSTR(target_name)
    cred.Comment = wintypes.LPWSTR("TFPR Zero-Trust Runtime Managed Credential")
    cred.CredentialBlobSize = len(blob_bytes)
    cred.CredentialBlob = ctypes.cast(blob_buf, ctypes.POINTER(ctypes.c_ubyte))
    cred.Persist = 2
    cred.AttributeCount = 0
    cred.Attributes = None
    cred.TargetAlias = None
    cred.UserName = wintypes.LPWSTR(username)

    advapi32 = ctypes.WinDLL("Advapi32.dll", use_last_error=True)
    return bool(advapi32.CredWriteW(ctypes.byref(cred), 0))


def delete_os_credential(target_name: str) -> bool:
    """Remove a generic secret from Windows Credential Manager (`Advapi32::CredDeleteW`)."""
    if sys.platform != "win32":
        return False
    advapi32 = ctypes.WinDLL("Advapi32.dll", use_last_error=True)
    return bool(advapi32.CredDeleteW(wintypes.LPWSTR(target_name), 1, 0))


# ---------------------------------------------------------------------------
# 7. OS-Level Process Isolation (Win32 Job Object) & Egress Allowlisting
# ---------------------------------------------------------------------------
def verify_egress_url(url: str, extra_allowed_domains: set[str] | None = None) -> None:
    """Enforce explicit outbound domain/IP allowlisting and block cloud-metadata / RFC1918 SSRF."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise SecurityViolationError(f"Disallowed URL scheme '{parsed.scheme}' in {url}")
    host = (parsed.hostname or "").lower()
    if not host:
        raise SecurityViolationError(f"Missing hostname in URL: {url}")

    allowed = EGRESS_DOMAIN_ALLOWLIST | (extra_allowed_domains or set())
    if host in LOOPBACK_HOSTS:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if port not in set(LOCAL_SERVICE_PORTS.values()):
            raise SecurityViolationError(f"Loopback port {port} is not in allowlisted local AI ports.")
        return

    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_link_local or ip.is_loopback or ip.is_multicast:
            raise SecurityViolationError(f"Blocked private/link-local IP SSRF target: {host}")
    except ValueError:
        pass

    if not any(host == d or host.endswith(f".{d}") for d in allowed):
        raise SecurityViolationError(f"Egress domain '{host}' is not in the workstation allowlist.")


def bind_process_to_windows_job_sandbox(
    pid: int,
    max_memory_mb: int = 4096,
    max_active_processes: int = 16,
) -> int | None:
    """Attach a Windows process to a restricted OS Job Object (`KILL_ON_JOB_CLOSE` + mem/proc/UI caps)."""
    if sys.platform != "win32":
        return None

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOp", "WriteOp", "OtherOp", "ReadBytes", "WriteBytes", "OtherBytes")]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _JOBOBJECT_BASIC_UI_RESTRICTIONS(ctypes.Structure):
        _fields_ = [("UIRestrictionsClass", wintypes.DWORD)]

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None

    ext = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    ext.BasicLimitInformation.LimitFlags = 0x00000008 | 0x00000100 | 0x00002000 | 0x00000400
    ext.BasicLimitInformation.ActiveProcessLimit = max_active_processes
    ext.ProcessMemoryLimit = int(max_memory_mb) * 1024 * 1024
    kernel32.SetInformationJobObject(job, 9, ctypes.byref(ext), ctypes.sizeof(ext))

    ui = _JOBOBJECT_BASIC_UI_RESTRICTIONS(UIRestrictionsClass=0x02 | 0x04 | 0x01 | 0x20 | 0x80)
    kernel32.SetInformationJobObject(job, 4, ctypes.byref(ui), ctypes.sizeof(ui))

    proc_handle = kernel32.OpenProcess(0x0101, False, int(pid))
    if proc_handle:
        try:
            kernel32.AssignProcessToJobObject(job, proc_handle)
        finally:
            kernel32.CloseHandle(proc_handle)
    return int(job)


# ---------------------------------------------------------------------------
# 8. Human-in-the-Loop (HITL) Gate for Destructive / Privileged Operations
# ---------------------------------------------------------------------------
def require_hitl_approval(
    operation: str,
    command_or_target: str,
    arguments: dict[str, Any],
    approval_token: str | None = None,
) -> None:
    """Block destructive writes/deletes, credential access, or un-sandboxed shell execution without HITL."""
    expected_env_token = os.environ.get("TFPR_HITL_APPROVAL_TOKEN", "").strip()
    if expected_env_token and approval_token and approval_token == expected_env_token:
        return

    banner = (
        f"\n[HITL APPROVAL REQUIRED]\n"
        f"  Operation : {operation}\n"
        f"  Target    : {command_or_target}\n"
        f"  Arguments : {redact_secrets(json.dumps(arguments, ensure_ascii=False))}\n"
    )
    if not (sys.stdin and sys.stdin.isatty()):
        raise SecurityViolationError(
            f"Blocked privileged operation '{operation}' on '{command_or_target}' in headless mode (HITL required)."
        )

    sys.stderr.write(banner + "Type 'APPROVE' to execute: ")
    sys.stderr.flush()
    reply = sys.stdin.readline().strip()
    if reply != "APPROVE":
        raise SecurityViolationError(f"User denied HITL approval for '{operation}' on '{command_or_target}'.")
