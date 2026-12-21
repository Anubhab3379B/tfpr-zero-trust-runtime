"""Single-Active-Engine Baton Manager (`engine_baton.py`).

Time-multiplexes three 26B–30B models from distinct pretraining lineages across a single 12 GB GPU:
  - `proposer-glm`      -> `llama-server` `:8083` (`Z.ai GLM-4.7-Flash 30B-A3B` MLA Sparse MoE)
  - `falsifier-inkling` -> `Colibrì v2.4+` `:8001` (`Thinking Machines Inkling-2-Mini 26.4B-A3.4B` + `/v1/systemone`)
  - `arbiter-27b`       -> `llama-server` `:8082` (`Alibaba Qwen3.8-27B` Dense Hybrid DeltaNet + Embedded MTP)

Key systems guarantees:
  1. **Port-Scoped PID Teardown (Windows & POSIX)**: Never kills `llama-server` by image name because
     Ollama's own internal runner shares that binary name. Resolves the exact listener PID on `:8082`,
     `:8083`, `:8001`, or `:8081` (`netstat -ano` on Windows; `lsof` / `fuser` on POSIX).
  2. **Chat + Embedding VRAM Eviction (`/api/generate` + `/api/embed`)**: Evicts both chat and BERT/embedding
     models (e.g., `bge-m3`) from Ollama (`keep_alive=0`) before loading heavy baton stages.
  3. **Co-GPU Politeness Guard**: Probes live free VRAM via `nvidia-smi`. Runs `100%` in VRAM when dedicated
     (`>= 10.1–10.3 GiB` free), or switches to `--n-cpu-moe` (for MoE) / `--fit on` (for dense) and explicit
     Colibrì `--vram` caps (omitting `--auto-tier` so explicit VRAM caps are respected) when sharing the GPU.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

import httpx

from tfpr_runtime.hardware_allocator import get_flexible_hardware_profile, probe_gpu_vram_gib
from tfpr_runtime.security_guard import is_loopback_url

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY_PATH = Path(os.getenv("TFPR_MODEL_REGISTRY", str(REPO_ROOT / "configs" / "models.example.json")))
STATE_PATH = REPO_ROOT / "data" / "engine_baton.json"
LOG_DIR = REPO_ROOT / "outputs"
OLLAMA_ROOT = os.getenv("OLLAMA_HOST_HTTP", "http://127.0.0.1:11434")

ROLES: dict[str, dict[str, Any]] = {
    "arbiter-27b": {
        "model_id": "qwen38-27b-mtp",
        "runner": "llamacpp",
        "port": 8082,
        "lineage": "qwen38_dense_deltanet_mtp",
        "full_vram_gib": 10.3,
        "is_moe": False,
    },
    "proposer-glm": {
        "model_id": "glm-47-flash-30b-a3b",
        "runner": "llamacpp",
        "port": 8083,
        "lineage": "zai_glm4_mla_moe",
        "full_vram_gib": 10.1,
        "is_moe": True,
        "moe_layers": 47,
        "moe_gib_per_layer": 0.166,
    },
    "falsifier-inkling": {
        "model_id": "inkling-2-mini-26b-a3b",
        "runner": "colibri",
        "port": 8001,
        "lineage": "thinking_machines_inkling2_loop",
        "full_vram_gib": 8.9,
        "is_moe": True,
    },
}

AUX_MANAGED_PORTS: tuple[int, ...] = (8081,)


def load_registry(registry_path: Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    return json.loads(registry_path.read_text(encoding="utf-8"))


def build_role_launch_plan(role: str, registry_path: Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    """Construct a loopback-enforced launch plan for `role` from `models.example.json`."""
    if role not in ROLES:
        raise KeyError(f"Unknown role '{role}'; valid roles: {list(ROLES)}")
    cfg = ROLES[role]
    reg = load_registry(registry_path)
    entry = next((m for m in reg.get("models", []) if m["id"] == cfg["model_id"]), None)
    if entry is None:
        raise KeyError(f"Model '{cfg['model_id']}' not found in {registry_path}")

    art = entry.get("recommended_artifact") or {}
    raw_file = art.get("file", "")
    model_path = Path(raw_file) if Path(raw_file).is_absolute() else (REPO_ROOT / raw_file)
    runner = cfg["runner"]
    rcfg = (entry.get("runners") or {}).get(runner) or {}
    port = int(rcfg.get("port", cfg["port"]))
    endpoint = f"http://127.0.0.1:{port}/v1"
    if not is_loopback_url(endpoint):
        raise RuntimeError(f"Non-loopback endpoint blocked: {endpoint}")

    if runner == "llamacpp":
        llama_bin = os.getenv("LLAMA_SERVER_BIN") or shutil.which("llama-server") or "llama-server"
        cmd = [str(llama_bin), "-m", str(model_path), "--port", str(port), *rcfg.get("flags", [])]
        mmproj = art.get("mmproj_file")
        if mmproj:
            mm_path = Path(mmproj) if Path(mmproj).is_absolute() else (REPO_ROOT / mmproj)
            if mm_path.is_file():
                cmd.extend(["--mmproj", str(mm_path)])
        return {
            "model_id": entry["id"],
            "runner": "llamacpp",
            "endpoint": endpoint,
            "model_path": str(model_path),
            "exists_on_disk": model_path.is_file(),
            "command": cmd,
        }

    if runner == "colibri":
        coli_bin = os.getenv("COLIBRI_CLI") or shutil.which("coli") or "coli"
        colibri_dir = model_path.with_suffix(".colibri")
        cmd = [str(coli_bin), "serve", "--model", str(colibri_dir), "--host", "127.0.0.1", "--port", str(port)]
        if coli_bin.endswith(".py") or (Path(coli_bin).is_file() and Path(coli_bin).suffix == ""):
            cmd = [sys.executable, *cmd]
        return {
            "model_id": entry["id"],
            "runner": "colibri",
            "endpoint": endpoint,
            "colibri_dir": str(colibri_dir),
            "gguf_source_path": str(model_path),
            "exists_on_disk": colibri_dir.exists() or model_path.is_file(),
            "env": rcfg.get("env", {"COLI_CUDA": "1"}),
            "command": cmd,
        }

    raise ValueError(f"Unsupported runner '{runner}'")


def _read_state() -> dict[str, Any]:
    if STATE_PATH.is_file():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _write_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def pid_listening_on(port: int) -> int | None:
    """Return the PID listening on TCP `<port>` (cross-platform Windows `netstat` + POSIX `lsof`)."""
    if sys.platform == "win32":
        try:
            proc = subprocess.run(
                ["netstat", "-ano", "-p", "TCP"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=6.0,
                check=False,
            )
        except Exception:
            return None
        needle = f":{port}"
        for line in (proc.stdout or "").splitlines():
            parts = line.split()
            if len(parts) >= 5 and parts[0] == "TCP" and parts[3] == "LISTENING" and parts[1].endswith(needle):
                try:
                    return int(parts[4])
                except ValueError:
                    return None
        return None

    if shutil.which("lsof"):
        try:
            proc = subprocess.run(
                ["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=4.0,
                check=False,
            )
            first = (proc.stdout or "").strip().splitlines()
            if first:
                return int(first[0].strip())
        except Exception:
            return None
    return None


def kill_pid_tree(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        proc = subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=8.0,
            check=False,
        )
        return proc.returncode == 0
    try:
        os.kill(pid, signal.SIGTERM)
        return True
    except OSError:
        return False


def stop_listener_on_port(port: int) -> str | None:
    """Stop whatever process listens on `port` (strictly port-scoped, never by binary image name)."""
    pid = pid_listening_on(port)
    if pid is None:
        return None
    return f"port{port}:stopped(pid={pid})" if kill_pid_tree(pid) else f"port{port}:kill_failed(pid={pid})"


def unload_ollama_vram(ollama_root: str = OLLAMA_ROOT) -> list[str]:
    """Evict both chat (`/api/generate`) and embedding-only (`/api/embed`, e.g. `bge-m3`) models from VRAM."""
    unloaded: list[str] = []
    try:
        ps = httpx.get(f"{ollama_root}/api/ps", timeout=1.0)
        if ps.status_code == 200:
            for m in ps.json().get("models") or []:
                name = m.get("name")
                if name:
                    r_gen = httpx.post(
                        f"{ollama_root}/api/generate",
                        json={"model": name, "keep_alive": 0},
                        timeout=4.0,
                    )
                    if r_gen.status_code >= 400:
                        httpx.post(
                            f"{ollama_root}/api/embed",
                            json={"model": name, "input": "", "keep_alive": 0},
                            timeout=4.0,
                        )
                    unloaded.append(str(name))
    except Exception:
        pass
    return unloaded


def stop_all_engines(include_aux_ports: bool = True) -> list[str]:
    actions: list[str] = []
    for role, cfg in ROLES.items():
        act = stop_listener_on_port(int(cfg["port"]))
        if act:
            actions.append(f"{role}:{act}")
    if include_aux_ports:
        for aux_port in AUX_MANAGED_PORTS:
            act = stop_listener_on_port(aux_port)
            if act:
                actions.append(f"aux:{act}")
    state = _read_state()
    state["active_role"] = None
    _write_state(state)
    return actions


def engine_files_present(role: str, registry_path: Path = DEFAULT_REGISTRY_PATH) -> bool:
    return bool(build_role_launch_plan(role, registry_path=registry_path).get("exists_on_disk"))


def all_tfpr_engines_installed(registry_path: Path = DEFAULT_REGISTRY_PATH) -> bool:
    return all(engine_files_present(r, registry_path=registry_path) for r in ROLES)


def _strip_flag_with_value(cmd: list[str], flags_to_strip: set[str]) -> list[str]:
    out: list[str] = []
    skip_next = False
    for token in cmd:
        if skip_next:
            skip_next = False
            continue
        if token in flags_to_strip:
            skip_next = True
            continue
        out.append(token)
    return out


def adapt_command_for_live_vram(
    cmd: list[str],
    runner: str,
    full_vram_gib: float,
    free_vram_gib: float,
    include_mmproj: bool = False,
    ram_budget_gib: float = 9.0,
    is_moe: bool = False,
    moe_layers: int = 47,
    moe_gib_per_layer: float = 0.166,
) -> tuple[list[str], str]:
    """Adapt CLI flags to live GPU VRAM headroom so concurrent GPU workloads never trigger WDDM thrashing."""
    adapted = list(cmd)
    if runner == "llamacpp":
        if not include_mmproj:
            adapted = _strip_flag_with_value(adapted, {"--mmproj"})
        adapted = _strip_flag_with_value(
            adapted,
            {"--parallel", "-np", "--reasoning", "-rea", "--reasoning-budget", "--n-cpu-moe", "-ncmoe"},
        )
        adapted.extend(["--parallel", "1", "--reasoning", "off", "--reasoning-budget", "0"])
        if free_vram_gib >= full_vram_gib:
            if free_vram_gib < full_vram_gib + 2.2:
                adapted = _strip_flag_with_value(adapted, {"-c", "--ctx-size"})
                adapted.extend(["-c", "8192"])
            return adapted, f"100pct_vram(free={free_vram_gib:.2f}GiB)"
        if is_moe:
            usable_vram = max(1.8, free_vram_gib - 1.1)
            spill_gib = max(0.2, full_vram_gib - usable_vram)
            n_cpu_moe = max(1, min(moe_layers, int((spill_gib / max(moe_gib_per_layer, 0.05)) + 0.999)))
            adapted = _strip_flag_with_value(adapted, {"-c", "--ctx-size"})
            adapted.extend(["--n-cpu-moe", str(n_cpu_moe), "-c", "4096"])
            return adapted, f"co_gpu_moe_offload(free={free_vram_gib:.2f}GiB,n_cpu_moe={n_cpu_moe}/{moe_layers})"
        adapted = _strip_flag_with_value(adapted, {"-ngl", "--n-gpu-layers", "-c", "--ctx-size", "--fit", "-fit"})
        adapted.extend(["--fit", "on", "--fit-target", "900", "-c", "4096"])
        return adapted, f"co_gpu_hybrid_fit(free={free_vram_gib:.2f}GiB,margin=900MiB)"

    if runner == "colibri":
        ram_int = max(6, min(11, int(round(ram_budget_gib))))
        if free_vram_gib >= full_vram_gib:
            adapted.extend(["--auto-tier", "--ctx", "8192", "--no-think"])
            return adapted, f"colibri_full_vram(free={free_vram_gib:.2f}GiB)"
        vram_cap = max(1.5, round(free_vram_gib - 0.85, 1))
        adapted.extend(["--vram", str(vram_cap), "--ram", str(ram_int), "--ctx", "8192", "--no-think"])
        return adapted, f"colibri_co_gpu_hybrid(vram_cap={vram_cap}GB,ram={ram_int}GB)"

    return adapted, "unchanged"


def _wait_ready(port: int, timeout_s: float, child_proc: subprocess.Popen[Any] | None = None) -> str | None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if child_proc is not None and child_proc.poll() is not None:
            return None
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=1.5)
            if r.status_code == 200:
                data = r.json().get("data") or []
                if data:
                    return str(data[0]["id"])
        except Exception:
            pass
        time.sleep(1.0)
    return None


def start_engine(
    role: str,
    ready_timeout_s: float = 360.0,
    include_mmproj: bool = False,
    extra_args: list[str] | None = None,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
) -> dict[str, Any]:
    """Make `role` the ONLY resident GPU inference engine (Ollama unloaded, sibling baton ports stopped)."""
    cfg = ROLES[role]
    plan = build_role_launch_plan(role, registry_path=registry_path)
    if not plan.get("exists_on_disk"):
        return {"ok": False, "role": role, "reason": f"weights not on disk for {cfg['model_id']}"}

    live = _wait_ready(int(cfg["port"]), 1.5)
    state = _read_state()
    if live and state.get("active_role") == role:
        return {
            "ok": True,
            "role": role,
            "lineage": cfg["lineage"],
            "model": live,
            "reused": True,
            "port": cfg["port"],
            "load_s": 0.0,
            "placement_mode": state.get("last_placement_mode", "reused"),
        }

    unloaded = unload_ollama_vram()
    actions = [f"ollama:unloaded({','.join(unloaded)})"] if unloaded else []
    actions += stop_all_engines(include_aux_ports=True)
    if actions:
        time.sleep(1.5)

    hw = get_flexible_hardware_profile(min_ram_gib=10.5)
    _, free_vram_gib = probe_gpu_vram_gib()

    cmd, placement_mode = adapt_command_for_live_vram(
        list(plan["command"]),
        runner=plan["runner"],
        full_vram_gib=float(cfg["full_vram_gib"]),
        free_vram_gib=free_vram_gib,
        include_mmproj=include_mmproj,
        ram_budget_gib=float(hw["cpu_ram_ceiling_gib"]),
        is_moe=bool(cfg.get("is_moe", False)),
        moe_layers=int(cfg.get("moe_layers", 47)),
        moe_gib_per_layer=float(cfg.get("moe_gib_per_layer", 0.166)),
    )
    env = dict(os.environ)
    if plan["runner"] == "llamacpp":
        cmd += ["--alias", cfg["model_id"], *(extra_args or [])]
    elif plan["runner"] == "colibri":
        for k, v in (plan.get("env") or {}).items():
            env[str(k)] = str(v)
        cmd += extra_args or []

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"engine_{role}.log"
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    served = _wait_ready(int(cfg["port"]), ready_timeout_s, child_proc=proc)
    load_s = round(time.perf_counter() - t0, 2)
    if served is None:
        kill_pid_tree(proc.pid)
        stop_listener_on_port(int(cfg["port"]))
        tail = ""
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1800:]
        except Exception:
            pass
        return {
            "ok": False,
            "role": role,
            "reason": "engine did not become ready",
            "placement_mode": placement_mode,
            "load_s": load_s,
            "log_tail": tail,
        }

    state = _read_state()
    state["active_role"] = role
    state["last_placement_mode"] = placement_mode
    state.setdefault("measured_load_s", {})[role] = load_s
    state["last_pid"] = proc.pid
    _write_state(state)
    return {
        "ok": True,
        "role": role,
        "lineage": cfg["lineage"],
        "model": served,
        "port": cfg["port"],
        "placement_mode": placement_mode,
        "load_s": load_s,
        "pid": proc.pid,
        "handoff_actions": actions,
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="TFPR single-active-engine GPU baton manager.")
    ap.add_argument("action", choices=["start", "stop-all", "status"])
    ap.add_argument("--role", choices=list(ROLES))
    ap.add_argument("--with-vision", action="store_true")
    args = ap.parse_args()
    if args.action == "start":
        if not args.role:
            ap.error("--role required for start")
        res = start_engine(args.role, include_mmproj=args.with_vision)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    if args.action == "stop-all":
        print(json.dumps(stop_all_engines(), indent=2))
        return 0
    out = {
        "all_tfpr_installed": all_tfpr_engines_installed(),
        "installed_roles": {r: engine_files_present(r) for r in ROLES},
        "state": _read_state(),
        "listening": {r: pid_listening_on(int(c["port"])) for r, c in ROLES.items()},
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
