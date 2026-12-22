"""Forensic-Grade Chain-of-Custody & Dual-Sink (JSONL + SQLite WAL) Tool Tracer (`tool_tracer.py`).

Records every MCP tool call, sandbox execution, router decision, and multi-model consensus pass
with cryptographic SHA-256 provenance:
1. `data/tool_traces.jsonl` — append-only JSONL for observability & fine-tuning dataset curation.
2. `data/workspace.db` -> `tool_call_traces` — tamper-evident hash-chained SQLite WAL ledger
   (`input_sha256`, `output_sha256`, `prev_chain_hash`, `chain_hash`).
3. `data/workspace.db` -> `artifact_custody_ledger` — immutable SHA-256 hash log for evidence files.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timezone
from functools import wraps
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, ParamSpec, TypeVar

from tfpr_runtime._provenance import compute_origin_genesis_hash
from tfpr_runtime.security_guard import redact_secrets

P = ParamSpec("P")
R = TypeVar("R")

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACES_JSONL_PATH = REPO_ROOT / "data" / "tool_traces.jsonl"
WORKSPACE_DB_PATH = REPO_ROOT / "data" / "workspace.db"
# Ledger genesis anchor is derived from the creator attribution (see `_provenance.py`).
GENESIS_HASH = compute_origin_genesis_hash()

_DDL = """
CREATE TABLE IF NOT EXISTS tool_call_traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    source TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT '',
    prompt TEXT NOT NULL DEFAULT '',
    tool_name TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    result_preview TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'warning', 'error')),
    latency_ms REAL NOT NULL,
    input_sha256 TEXT NOT NULL DEFAULT '',
    output_sha256 TEXT NOT NULL DEFAULT '',
    prev_chain_hash TEXT NOT NULL DEFAULT '',
    chain_hash TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_tool_traces_status_ts ON tool_call_traces(status, timestamp);
CREATE INDEX IF NOT EXISTS idx_tool_traces_tool ON tool_call_traces(tool_name);

CREATE TABLE IF NOT EXISTS artifact_custody_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    operation TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT 'tfpr-runtime'
);
CREATE INDEX IF NOT EXISTS idx_custody_sha256 ON artifact_custody_ledger(sha256);
"""


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(blk)
    return digest.hexdigest()


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_DDL)


def _compute_chain_hash(
    prev_hash: str,
    timestamp: str,
    source: str,
    tool_name: str,
    input_sha256: str,
    output_sha256: str,
) -> str:
    payload = f"{prev_hash}|{timestamp}|{source}|{tool_name}|{input_sha256}|{output_sha256}"
    return sha256_text(payload)


def _detect_error_status(result_text: str) -> str:
    stripped = result_text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                if "error" in obj and obj["error"]:
                    return "error"
                if "returncode" in obj and obj["returncode"] not in (0, None):
                    return "error"
        except Exception:
            pass
    return "ok"


def log_artifact_custody(
    artifact_path: Path,
    operation: str = "inspect",
    actor: str = "tfpr-runtime",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Hash an input/output file with SHA-256 and append an immutable chain-of-custody record."""
    target_db = db_path if db_path is not None else WORKSPACE_DB_PATH
    resolved = artifact_path.resolve()
    digest = sha256_file(resolved)
    sz = resolved.stat().st_size
    ts = datetime.now(timezone.utc).isoformat()
    target_db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(target_db), timeout=5.0)) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        _ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO artifact_custody_ledger (timestamp, artifact_path, size_bytes, sha256, operation, actor)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ts, str(resolved), sz, digest, operation, actor),
        )
        conn.commit()
    return {"timestamp": ts, "artifact_path": str(resolved), "size_bytes": sz, "sha256": digest, "operation": operation}


def record_tool_trace(
    *,
    source: str,
    tool_name: str,
    arguments: dict[str, Any] | str,
    result_text: str,
    latency_ms: float,
    status: str | None = None,
    prompt: str = "",
    model: str = "",
    jsonl_path: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    target_jsonl = jsonl_path if jsonl_path is not None else TRACES_JSONL_PATH
    target_db = db_path if db_path is not None else WORKSPACE_DB_PATH
    ts = datetime.now(timezone.utc).isoformat()
    raw_args_str = arguments if isinstance(arguments, str) else json.dumps(arguments, sort_keys=True, ensure_ascii=False)
    args_str = redact_secrets(raw_args_str)
    safe_prompt = redact_secrets(prompt[:1000])
    safe_result = redact_secrets(result_text)
    preview = safe_result[:2000]
    effective_status = status if status in {"ok", "warning", "error"} else _detect_error_status(result_text)
    in_hash = sha256_text(f"{safe_prompt}||{args_str}")
    out_hash = sha256_text(safe_result)
    prev_hash = GENESIS_HASH
    chain_hash = _compute_chain_hash(prev_hash, ts, source, tool_name, in_hash, out_hash)

    try:
        target_db.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(str(target_db), timeout=5.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            _ensure_schema(conn)
            row = conn.execute(
                "SELECT chain_hash FROM tool_call_traces WHERE chain_hash != '' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            prev_hash = row[0] if row and row[0] else GENESIS_HASH
            chain_hash = _compute_chain_hash(prev_hash, ts, source, tool_name, in_hash, out_hash)
            conn.execute(
                """
                INSERT INTO tool_call_traces
                    (timestamp, source, model, prompt, tool_name, arguments_json, result_preview,
                     status, latency_ms, input_sha256, output_sha256, prev_chain_hash, chain_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    source,
                    model,
                    safe_prompt,
                    tool_name,
                    args_str,
                    preview,
                    effective_status,
                    round(latency_ms, 2),
                    in_hash,
                    out_hash,
                    prev_hash,
                    chain_hash,
                ),
            )
            conn.commit()
    except Exception:
        pass

    entry = {
        "timestamp": ts,
        "source": source,
        "model": model,
        "prompt": safe_prompt,
        "tool_name": tool_name,
        "arguments": json.loads(args_str) if args_str.startswith("{") else args_str,
        "result_preview": preview,
        "status": effective_status,
        "latency_ms": round(latency_ms, 2),
        "input_sha256": in_hash,
        "output_sha256": out_hash,
        "prev_chain_hash": prev_hash,
        "chain_hash": chain_hash,
    }

    try:
        target_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with target_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass

    return entry


def verify_custody_chain(db_path: Path | None = None) -> dict[str, Any]:
    """Verify cryptographic SHA-256 hash-chain integrity across all recorded `tool_call_traces` rows."""
    target_db = db_path if db_path is not None else WORKSPACE_DB_PATH
    if not target_db.is_file():
        return {"verified": True, "checked_rows": 0}
    with closing(sqlite3.connect(str(target_db), timeout=5.0)) as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            """
            SELECT id, timestamp, source, tool_name, input_sha256, output_sha256, prev_chain_hash, chain_hash
            FROM tool_call_traces
            WHERE chain_hash != ''
            ORDER BY id ASC
            """
        ).fetchall()

    expected_prev = GENESIS_HASH
    for row_id, ts, source, tool_name, in_h, out_h, prev_h, chain_h in rows:
        if prev_h != expected_prev:
            return {"verified": False, "broken_at_id": row_id, "reason": "prev_chain_hash mismatch"}
        recomputed = _compute_chain_hash(prev_h, ts, source, tool_name, in_h, out_h)
        if recomputed != chain_h:
            return {"verified": False, "broken_at_id": row_id, "reason": "chain_hash tamper detected"}
        expected_prev = chain_h
    return {"verified": True, "checked_rows": len(rows), "head_chain_hash": expected_prev}


def traced_mcp_tool(source: str = "fastmcp") -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator that wraps a synchronous tool function with SHA-256 SQLite + JSONL custody tracing."""

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        @wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            t0 = time.perf_counter()
            call_args = dict(kwargs)
            if args:
                call_args["_positional"] = [str(a) for a in args]
            try:
                result = fn(*args, **kwargs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                record_tool_trace(
                    source=source,
                    tool_name=fn.__name__,
                    arguments=call_args,
                    result_text=str(result),
                    latency_ms=elapsed_ms,
                )
                return result
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                record_tool_trace(
                    source=source,
                    tool_name=fn.__name__,
                    arguments=call_args,
                    result_text=json.dumps({"error": str(exc)}),
                    latency_ms=elapsed_ms,
                    status="error",
                )
                raise

        return wrapper

    return decorator
