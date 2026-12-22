"""In-place, least-privilege, injection-hardened workspace MCP server (`mcp_workspace_server.py`).

Originated by Anubhab Chakraborty.

Exposes list/read/search (always in place, read-only) and write/edit (only under an active write lease or in
the scratch directory). All file content returned to the model is sanitized, secret-redacted and wrapped in a
nonce-tagged passive-data envelope. Run with `python -m tfpr_runtime.mcp_workspace_server` (needs `pip install .[mcp]`).
"""

from __future__ import annotations

import json
from typing import Any

from tfpr_runtime.path_auth import backup_before_write, describe, resolve_authorized_path
from tfpr_runtime.security_guard import redact_secrets, sanitize_untrusted_content, spotlight_untrusted_output

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"}


def list_authorized_paths() -> str:
    """List authorized roots, their effective mode and any active write leases."""
    return json.dumps(describe(), ensure_ascii=False)


def list_directory(path: str = ".") -> str:
    """List a directory in place (names are sanitized; contents are passive data)."""
    target = resolve_authorized_path(path, mode="read")
    if not target.is_dir():
        return json.dumps({"error": f"Not a directory: {target}"})
    entries = []
    for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        clean, _ = sanitize_untrusted_content(item.name)
        entries.append({"name": clean, "type": "dir" if item.is_dir() else "file"})
    return json.dumps({"path": str(target), "authority": "passive_untrusted_data_only", "entries": entries}, ensure_ascii=False)


def read_file(path: str, max_chars: int = 32000, offset: int = 0) -> str:
    """Read a text file in place; output is sanitized, redacted and spotlighted."""
    target = resolve_authorized_path(path, mode="read")
    if not target.is_file():
        return json.dumps({"error": f"File not found: {target}"})
    text = target.read_text(encoding="utf-8", errors="replace")
    start = max(0, int(offset))
    window = text[start : start + max(1, min(int(max_chars), 120000))]
    return spotlight_untrusted_output(window, source_label=str(target))


def search_files(root_path: str = ".", query: str = "", glob_pattern: str = "*", max_results: int = 40) -> str:
    """Search file names or text in place under an authorized root."""
    root = resolve_authorized_path(root_path, mode="read")
    if not root.exists():
        return json.dumps({"error": f"Path not found: {root}"})
    limit = max(1, min(int(max_results), 100))
    q = query.lower().strip()
    files = [root] if root.is_file() else [p for p in root.rglob(glob_pattern) if p.is_file() and not SKIP_DIRS.intersection(p.parts)]
    hits: list[dict[str, Any]] = []
    for f in files:
        if len(hits) >= limit:
            break
        if not q:
            hits.append({"path": str(f), "size_bytes": f.stat().st_size})
        elif q in f.name.lower():
            hits.append({"path": str(f), "match": "filename"})
        else:
            try:
                if f.stat().st_size > 2 * 1024 * 1024:
                    continue
                for n, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if q in line.lower():
                        snip, flagged = sanitize_untrusted_content(line.strip()[:240])
                        hits.append({"path": str(f), "line": n, "snippet": redact_secrets(snip), "injection_filtered": flagged})
                        break
            except OSError:
                continue
    return json.dumps({"root": str(root), "authority": "passive_untrusted_data_only", "count": len(hits), "results": hits}, ensure_ascii=False)


def write_file(path: str, content: str) -> str:
    """Write a file (scratch dir or active write lease only); existing files are backed up first."""
    target = resolve_authorized_path(path, mode="write")
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = backup_before_write(target)
    target.write_text(content, encoding="utf-8")
    return json.dumps({"status": "written", "path": str(target), "bytes": len(content.encode("utf-8")), "backup": backup})


def edit_file(path: str, old_text: str, new_text: str) -> str:
    """Replace the first exact occurrence of `old_text` (requires an active write lease)."""
    target = resolve_authorized_path(path, mode="write")
    if not target.is_file():
        return json.dumps({"error": f"File not found: {target}"})
    original = target.read_text(encoding="utf-8", errors="replace")
    count = original.count(old_text)
    if count == 0:
        return json.dumps({"error": "old_text not found", "path": str(target)})
    backup = backup_before_write(target)
    target.write_text(original.replace(old_text, new_text, 1), encoding="utf-8")
    return json.dumps({"status": "edited", "path": str(target), "occurrences_found": count, "replaced": 1, "backup": backup})


TOOLS = (list_authorized_paths, list_directory, read_file, search_files, write_file, edit_file)


def build_server() -> Any:
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("tfpr-zero-trust-workspace")
    for fn in TOOLS:
        server.tool()(fn)
    return server


def main() -> int:
    build_server().run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
