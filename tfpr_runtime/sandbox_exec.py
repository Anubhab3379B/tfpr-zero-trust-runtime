"""Forensic-Grade Ephemeral Sandbox Executor (`sandbox_exec.py`).

Deterministic execution oracle for verifying candidate LLM code & assertions:
- **Preferred Backend (`docker_isolated`)**: Runs untrusted Python inside an ephemeral,
  network-isolated (`--network none`), read-only rootfs (`--read-only`) Docker container with
  referenced evidence mounted strictly read-only (`:ro`).
- **Fallback Backend (`local_win32_job_sandbox` / `local_isolated_sandbox`)**: When Docker is offline,
  executes `python -I` in an empty scratch directory (`CUDA_VISIBLE_DEVICES=""`, `stdin=DEVNULL`),
  attaching a restricted Win32 Job Object on Windows (`KILL_ON_JOB_CLOSE`, `ActiveProcessLimit=16`,
  `ProcessMemoryLimit=4096MB`) and hashing referenced evidence before and after execution.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from tfpr_runtime.security_guard import bind_process_to_windows_job_sandbox
from tfpr_runtime.tool_tracer import log_artifact_custody, record_tool_trace, sha256_file

REPO_ROOT = Path(__file__).resolve().parent.parent


def is_docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        proc = subprocess.run(
            ["docker", "info"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _resolve_scoped_path(relative_path: str, workspace_root: Path = REPO_ROOT) -> Path:
    base = workspace_root.resolve()
    cand = (base / relative_path).resolve()
    cand.relative_to(base)
    return cand


def run_ephemeral_python(
    code: str,
    evidence_rel_path: str | None = None,
    workspace_root: Path = REPO_ROOT,
    docker_image: str = "python:3.12-slim",
    timeout_s: float = 20.0,
    require_docker: bool = False,
    db_path: Path | None = None,
    jsonl_path: Path | None = None,
) -> dict[str, Any]:
    """Execute a Python snippet inside an isolated container or OS-sandboxed scratch directory."""
    t0 = time.perf_counter()
    pre_hash: str | None = None
    evidence_path: Path | None = None

    trace_kwargs: dict[str, Any] = {}
    if db_path is not None:
        trace_kwargs["db_path"] = db_path
    if jsonl_path is not None:
        trace_kwargs["jsonl_path"] = jsonl_path

    if evidence_rel_path:
        evidence_path = _resolve_scoped_path(evidence_rel_path, workspace_root=workspace_root)
        if not evidence_path.exists():
            raise FileNotFoundError(f"Evidence target not found: {evidence_rel_path}")
        if evidence_path.is_file():
            custody = log_artifact_custody(
                evidence_path,
                operation="sandbox_pre_exec",
                actor="sandbox_exec",
                **({"db_path": db_path} if db_path else {}),
            )
            pre_hash = custody["sha256"]

    docker_ok = is_docker_available()
    if require_docker and not docker_ok:
        return {"status": "blocked", "reason": "Docker daemon is not running and require_docker=True."}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        script_file = tmp_dir / "analysis.py"
        script_file.write_text(code, encoding="utf-8")

        if docker_ok:
            backend = "docker_isolated"
            mount_dir = (
                evidence_path
                if (evidence_path and evidence_path.is_dir())
                else (evidence_path.parent if evidence_path else tmp_dir)
            )
            cmd = [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--read-only",
                "--cpus",
                "4",
                "--memory",
                "4g",
                "--memory-swap",
                "4g",
                "--pids-limit",
                "64",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=64m",
                "-v",
                f"{script_file}:/sandbox/analysis.py:ro",
                "-v",
                f"{mount_dir}:/evidence:ro",
                "-w",
                "/tmp",
                docker_image,
                "python3",
                "-I",
                "/sandbox/analysis.py",
            ]
            env = dict(os.environ)
        else:
            backend = "local_win32_job_sandbox" if sys.platform == "win32" else "local_isolated_sandbox"
            cmd = [sys.executable, "-I", str(script_file)]
            env = {
                "PATH": os.environ.get("PATH", ""),
                "TEMP": str(tmp_dir),
                "TMP": str(tmp_dir),
                "CUDA_VISIBLE_DEVICES": "",
                "BROWSER": "none",
                "NO_PROXY": "*",
                "PYTHONIOENCODING": "utf-8",
                "EVIDENCE_PATH": str(evidence_path) if evidence_path else "",
            }
            if sys.platform == "win32":
                env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")

        job_handle: int | None = None
        proc = subprocess.Popen(
            cmd,
            cwd=str(tmp_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            if not docker_ok and sys.platform == "win32":
                job_handle = bind_process_to_windows_job_sandbox(proc.pid, max_memory_mb=4096, max_active_processes=16)
            out_raw, err_raw = proc.communicate(timeout=timeout_s)
            timed_out = False
            proc_rc = proc.returncode
            stdout_s = (out_raw or "")[-4000:]
            stderr_s = (err_raw or "")[-4000:]
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            timed_out = True
            proc_rc = -1
            stdout_s = ""
            stderr_s = f"Timed out after {timeout_s}s"
        finally:
            if job_handle and sys.platform == "win32":
                import ctypes

                ctypes.windll.kernel32.CloseHandle(job_handle)

    post_hash: str | None = None
    integrity_intact = True
    if evidence_path and evidence_path.is_file() and pre_hash is not None:
        post_hash = sha256_file(evidence_path)
        integrity_intact = pre_hash == post_hash
        log_artifact_custody(
            evidence_path,
            operation="sandbox_post_exec",
            actor="sandbox_exec",
            **({"db_path": db_path} if db_path else {}),
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = {
        "status": "ok" if (proc_rc == 0 and not timed_out and integrity_intact) else "error",
        "backend": backend,
        "returncode": proc_rc,
        "timed_out": timed_out,
        "evidence_sha256_before": pre_hash,
        "evidence_sha256_after": post_hash,
        "evidence_integrity_intact": integrity_intact,
        "stdout": stdout_s,
        "stderr": stderr_s,
        "latency_ms": round(elapsed_ms, 2),
    }
    record_tool_trace(
        source="sandbox_exec",
        tool_name=f"ephemeral_python:{backend}",
        arguments={"evidence_rel_path": evidence_rel_path, "code_chars": len(code)},
        result_text=json.dumps(result, ensure_ascii=False),
        latency_ms=elapsed_ms,
        status="ok" if result["status"] == "ok" else "error",
        **trace_kwargs,
    )
    return result
