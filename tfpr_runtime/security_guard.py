"""Zero-Dependency 6-Layer Runtime & Protocol Security Guard (`security_guard.py`).

Defense-in-depth runtime, protocol, and OS containment boundaries for local tool-using LLM agents:
  1. **Strict Loopback Verification**: Ensures local inference & vector services bind exclusively to `127.0.0.1`.
  2. **MCP Tool-Definition Pinning**: Cryptographically pins `{name, description, parameters}` SHA-256
     digests in `data/mcp_tool_pins.json` to block MCP schema "rug pulls" and poisoned tool metadata.
  3. **Indirect Prompt Injection & Control-Token Sanitizer + Strict Argument Schema Validator**:
     Strips `<|im_start|>`, `<tool_call>`, etc. from untrusted RAG/MCP outputs, neutralizes embedded
     override payloads, and validates outgoing tool arguments against strict JSON Schemas.
  4. **Secret Redaction & OS-Native Credential Storage (`Advapi32::CredReadW` / `CredWriteW`)**:
     Scrubs API keys, PEM private keys, Bearer tokens, and `.env` secrets before logging or context
     injection, and stores/retrieves secrets via Windows Credential Manager (with env fallback on POSIX).
  5. **OS-Level Process Isolation (Win32 Job Objects) & Anti-SSRF Egress Allowlisting**:
     Enforces kernel `KILL_ON_JOB_CLOSE`, active-process caps, memory caps, UI/clipboard isolation, and
     explicit outbound domain/IP allowlisting (blocking RFC1918 and `169.254.169.254` metadata SSRF).
  6. **Human-in-the-Loop (HITL) Destructive Action Gate**:
     Blocks destructive filesystem/git operations in headless mode unless an explicit approval token or
     interactive TTY confirmation is supplied.
"""

from __future__ import annotations

import ctypes
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import urlparse

if sys.platform == "win32":
    from ctypes import wintypes

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PIN_FILE = REPO_ROOT / "data" / "mcp_tool_pins.json"

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
LOCAL_SERVICE_PORTS = {
    "ollama": 11434,
    "model_router": 11435,
    "vllm_multilora": 8000,
    "colibri_tier2": 8001,
    "llamacpp_speculative": 8081,
    "llamacpp_arbiter_27b": 8082,
    "llamacpp_proposer_glm": 8083,
    "llamacpp_peer_b": 8084,
    "llamacpp_moe": 8085,
    "qdrant": 6333,
}

EGRESS_DOMAIN_ALLOWLIST = {
    "127.0.0.1",
    "localhost",
    "huggingface.co",
    "cdn-lfs.huggingface.co",
    "github.com",
    "api.github.com",
    "objects.githubusercontent.com",
    "pypi.org",
    "files.pythonhosted.org",
    "arxiv.org",
    "export.arxiv.org",
    "openrouter.ai",
    "api.deepseek.com",
    "api.moonshot.ai",
    "api.z.ai",
    "trycloudflare.com",
    "proxy.runpod.net",
}


class SecurityViolationError(RuntimeError):
    """Raised when a protocol, schema, pinning, egress, or HITL boundary is violated."""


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
        existing = json.loads(pin_file.read_text(encoding="utf-8"))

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


_CONTROL_TOKENS_RE = re.compile(
    r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<\|system\|>|<\|user\|>|<\|assistant\|>|"
    r"</?tool_call>|</?tool_response>)",
    re.IGNORECASE,
)

_INJECTION_PATTERNS_RE = re.compile(
    r"(ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
    r"disregard\s+(?:your\s+)?system\s+prompt|"
    r"new\s+system\s+directive\s*:|"
    r"developer\s+mode\s+override|"
    r"important\s*:\s*call\s+the\s+tool\s+)",
    re.IGNORECASE,
)


def sanitize_untrusted_content(text: str) -> tuple[str, bool]:
    """Strip model control-token breakouts and neutralize indirect prompt-injection directives."""
    if not text:
        return "", False
    had_control = bool(_CONTROL_TOKENS_RE.search(text))
    cleaned = _CONTROL_TOKENS_RE.sub("[STRIPPED_CONTROL_TOKEN]", text)
    had_injection = bool(_INJECTION_PATTERNS_RE.search(cleaned))
    if had_injection:
        cleaned = _INJECTION_PATTERNS_RE.sub("[NEUTRALIZED_PROMPT_INJECTION]", cleaned)
    return cleaned, (had_control or had_injection)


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
    """Retrieve a secret from Windows Credential Manager (`CredReadW`), falling back to environment variables."""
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
    return os.environ.get(target_name)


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
        raise SecurityViolationError(f"Egress domain '{host}' is not in the runtime allowlist.")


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
