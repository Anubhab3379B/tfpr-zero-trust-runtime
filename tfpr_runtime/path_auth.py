"""Least-privilege in-place path guard with expiring write leases (`path_auth.py`).

Originated by Anubhab Chakraborty.

Policy:
  1. Projects are inspected **in place** and are `read`-only by default. Agents never need to copy a
     project into a workspace.
  2. Writes require an explicit, time-boxed `write_lease` on a specific folder/file (never a drive root),
     or the dedicated scratch directory. Leases expire automatically.
  3. Even with a lease, secrets (`.env`, keys), executables/scripts, `.git` internals and the policy file
     itself are never writable. Every overwrite saves a SHA-256 named backup first.
  4. OS/system directories and credential/browser-profile stores are always blocked.
  5. No tool exposed to a model can edit the policy file; only the operator CLI (`tfpr-authorize`) can.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any

from tfpr_runtime.security_guard import config_dir

DRIVE_ROOT_MAX_LEN = 3  # length of a drive/filesystem root string

_BLOCKED_PREFIXES: tuple[str, ...] = (
    "c:/windows",
    "c:/program files",
    "c:/program files (x86)",
    "c:/programdata",
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/root",
    "/var/lib",
    "/usr",
    "/bin",
    "/sbin",
)
_BLOCKED_DRIVE_ROOT_DIRS: tuple[str, ...] = (
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    "$recycle.bin",
    "system volume information",
    "recovery",
)
_BLOCKED_SEGMENTS: tuple[str, ...] = (
    "/.ssh/",
    "/.gnupg/",
    "/.aws/",
    "/.kube/",
    "/.docker/config.json",
    "/appdata/local/microsoft/credentials/",
    "/appdata/roaming/microsoft/credentials/",
    "/appdata/local/microsoft/vault/",
    "/appdata/local/google/chrome/user data/",
    "/appdata/local/microsoft/edge/user data/",
    "/appdata/roaming/mozilla/firefox/profiles/",
    "/.config/google-chrome/",
    "/.mozilla/firefox/",
)
_BLOCKED_WRITE_EXTENSIONS = frozenset(
    {".exe", ".dll", ".sys", ".msi", ".scr", ".com", ".bat", ".cmd", ".ps1", ".vbs", ".sh", ".pfx", ".p12", ".pem", ".key"}
)
_BLOCKED_WRITE_NAMES = frozenset({".env", "authorized_paths.json", "mcp_tool_pins.json"})


def auth_file_path() -> Path:
    return config_dir() / "authorized_paths.json"


def scratch_dir() -> Path:
    return (config_dir() / "scratch").resolve()


def backup_dir() -> Path:
    return (config_dir() / "edit_backups").resolve()


def _norm(path: Path | str) -> str:
    s = str(path).replace("\\", "/").lower()
    return s.rstrip("/") if len(s) > DRIVE_ROOT_MAX_LEN else s


def _is_within(child: Path, parent: Path) -> bool:
    c, p = _norm(child), _norm(parent)
    return c == p or c.startswith(p.rstrip("/") + "/")


def assert_not_protected(resolved: Path) -> None:
    """Reject OS directories and credential/browser stores regardless of any grant."""
    norm = _norm(resolved)
    for prefix in _BLOCKED_PREFIXES:
        if norm == prefix or norm.startswith(prefix + "/"):
            raise ValueError(f"Access denied: '{resolved}' is a protected system path.")
    parts = [p for p in norm.split("/") if p]
    if len(parts) >= 2 and parts[0].endswith(":") and parts[1] in _BLOCKED_DRIVE_ROOT_DIRS:
        raise ValueError(f"Access denied: '{resolved}' is a protected volume system folder.")
    padded = norm + "/"
    for seg in _BLOCKED_SEGMENTS:
        if seg in padded:
            raise ValueError(f"Access denied: '{resolved}' is a protected credential/profile store.")


def _assert_safe_write_target(resolved: Path) -> None:
    name = resolved.name.lower()
    if name in _BLOCKED_WRITE_NAMES or name.startswith(".env."):
        raise ValueError(f"Write denied: '{resolved.name}' is a protected secret/policy file.")
    if resolved.suffix.lower() in _BLOCKED_WRITE_EXTENSIONS:
        raise ValueError(f"Write denied: '{resolved.suffix}' payload extension is blocked by Zero-Trust policy.")
    if ".git" in [p.lower() for p in resolved.parts]:
        raise ValueError("Write denied: direct modification inside '.git' is forbidden.")


def _lease_active(expires_at: str) -> bool:
    if not expires_at:
        return False
    try:
        dt = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
    except ValueError:
        return False
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) < dt


def load_entries(auth_file: Path | None = None) -> list[dict[str, Any]]:
    """Effective grants: scratch (write) + operator-defined `read` roots + live `write_lease` entries."""
    entries: list[dict[str, Any]] = [{"path": str(scratch_dir()), "mode": "write_scratch", "expires_at": "", "source": "scratch"}]
    target = auth_file if auth_file is not None else auth_file_path()
    if not target.is_file():
        return entries
    try:
        raw = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return entries
    items = raw.get("authorized_paths", []) if isinstance(raw, dict) else raw
    for item in items if isinstance(items, list) else []:
        try:
            if isinstance(item, str):
                item = {"path": item, "mode": "read"}
            if not isinstance(item, dict) or not str(item.get("path", "")).strip():
                continue
            p = Path(os.path.expandvars(str(item["path"]))).expanduser().resolve()
            mode = str(item.get("mode", "read")).lower().strip()
            exp = str(item.get("expires_at", "")).strip()
            if mode == "write_lease":
                eff = "write_lease" if _lease_active(exp) else "read"
            elif mode in {"write_scratch", "scratch"}:
                eff = "write_scratch"
            else:
                eff = "read"  # blanket read_write grants are intentionally not honoured
            entries.append({"path": str(p), "mode": eff, "expires_at": exp, "source": "policy_file"})
        except OSError:
            continue
    return entries


def resolve_authorized_path(raw_path: str, mode: str = "read", auth_file: Path | None = None, base_dir: Path | None = None) -> Path:
    """Resolve `raw_path` in place and enforce read-only defaults and expiring write leases."""
    cleaned = os.path.expandvars((raw_path or ".").strip().strip('"').strip("'"))
    cand = Path(cleaned).expanduser()
    resolved = cand.resolve() if cand.is_absolute() else ((base_dir or Path.cwd()) / cand).resolve()
    assert_not_protected(resolved)

    matched = {str(e["mode"]) for e in load_entries(auth_file) if _is_within(resolved, Path(e["path"]))}
    if not matched:
        raise ValueError(
            f"Access denied: '{resolved}' is outside authorized roots. Do not copy projects; ask the operator to run: "
            f'tfpr-authorize add "{resolved.parent if resolved.suffix else resolved}"'
        )
    if mode == "write":
        _assert_safe_write_target(resolved)
        if not matched & {"write_lease", "write_scratch"}:
            target_dir = resolved.parent if resolved.suffix else resolved
            raise ValueError(
                f"Write blocked: '{resolved}' is READ-ONLY in place. Show the proposed diff instead, or ask the operator to run: "
                f'tfpr-authorize grant-write "{target_dir}" --minutes 30'
            )
    return resolved


def backup_before_write(target: Path, root: Path | None = None) -> dict[str, Any] | None:
    """Save a SHA-256-named snapshot of an existing file before it is overwritten."""
    if not target.is_file():
        return None
    data = target.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    dest_root = root if root is not None else backup_dir()
    dest_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = dest_root / f"{stamp}_{sha[:12]}_{target.name}.bak"
    shutil.copy2(target, dest)
    return {"backup_path": str(dest), "original_sha256": sha, "bytes": len(data)}


def describe(auth_file: Path | None = None) -> dict[str, Any]:
    entries = load_entries(auth_file)
    return {
        "policy": "in_place_read_only_by_default_with_expiring_write_leases",
        "project_copying": "forbidden: work in place, never clone a project into another folder",
        "authorized_count": len(entries),
        "authorized_paths": [
            {"path": e["path"], "effective_mode": e["mode"], "expires_at": e.get("expires_at", ""), "source": e["source"]}
            for e in entries
        ],
        "unlock_command": 'tfpr-authorize grant-write "<project folder>" --minutes 30',
        "relock_command": "tfpr-authorize lock-all",
    }


# ---- operator-only policy mutation (used by the `tfpr-authorize` CLI; never exposed to a model) ----
def _read_doc(target: Path) -> dict[str, Any]:
    if target.is_file():
        try:
            doc = json.loads(target.read_text(encoding="utf-8-sig"))
            if isinstance(doc, dict):
                doc.setdefault("authorized_paths", [])
                return doc
        except (OSError, ValueError):
            pass
    return {"schema_version": "2.0", "authorized_paths": []}


def _write_doc(target: Path, doc: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _same(a: str, b: str) -> bool:
    return _norm(Path(a).expanduser().resolve()) == _norm(Path(b).expanduser().resolve())


def operator_add_read(path: str, auth_file: Path | None = None) -> None:
    target = auth_file or auth_file_path()
    doc = _read_doc(target)
    doc["authorized_paths"] = [e for e in doc["authorized_paths"] if not _same(e.get("path", ""), path)]
    doc["authorized_paths"].append({"path": Path(path).expanduser().resolve().as_posix(), "mode": "read"})
    _write_doc(target, doc)


def operator_grant_write(path: str, minutes: int, auth_file: Path | None = None) -> str:
    resolved = Path(path).expanduser().resolve()
    if len(resolved.as_posix().rstrip("/")) <= DRIVE_ROOT_MAX_LEN - 1 or resolved.parent == resolved:
        raise ValueError("Refusing to grant a write lease on a drive/filesystem root; name a project folder or file.")
    expires = (datetime.now(timezone.utc) + timedelta(minutes=max(1, min(int(minutes), 480)))).strftime("%Y-%m-%dT%H:%M:%SZ")
    target = auth_file or auth_file_path()
    doc = _read_doc(target)
    doc["authorized_paths"] = [e for e in doc["authorized_paths"] if not _same(e.get("path", ""), str(resolved))]
    doc["authorized_paths"].append({"path": resolved.as_posix(), "mode": "write_lease", "expires_at": expires})
    _write_doc(target, doc)
    return expires


def operator_lock_all(auth_file: Path | None = None) -> int:
    target = auth_file or auth_file_path()
    doc = _read_doc(target)
    changed = 0
    for e in doc["authorized_paths"]:
        if e.get("mode") == "write_lease":
            e["mode"] = "read"
            e.pop("expires_at", None)
            changed += 1
    _write_doc(target, doc)
    return changed


def operator_revoke(path: str, auth_file: Path | None = None) -> None:
    target = auth_file or auth_file_path()
    doc = _read_doc(target)
    doc["authorized_paths"] = [e for e in doc["authorized_paths"] if not _same(e.get("path", ""), path)]
    _write_doc(target, doc)
