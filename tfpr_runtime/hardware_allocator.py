"""Flexible Dynamic Hardware Allocator (`hardware_allocator.py` — Zero External Dependencies).

Probes live physical RAM, CPU cores, GPU VRAM, and active co-services (`Docker` / `WSL2` `vmmem*`)
using OS-native Win32 `GlobalMemoryStatusEx` + `tasklist` (`/proc` fallback on Linux) to compute
an elastic hardware profile:
  - **Docker / WSL2 Co-Service Guard (`10.5–11.0 GiB` ceiling)**: Whenever `vmmem` / `vmmemWSL`,
    `wslservice`, or `com.docker.backend` / `dockerd` is active concurrently on a 16 GB host, caps
    the burst RAM ceiling at `10.5–11.0 GiB` to prevent pagefile thrashing.
  - **Standalone Full Burst (`12.5 GiB` ceiling)**: Unlocks up to `12.5 GiB` on a 16 GB host when
    heavy VM co-services are stopped.
  - **Co-GPU WDDM Guard (`compute_safe_ollama_num_gpu`)**: Dynamically scales GPU layer offload when
    concurrent 3D/compute workloads share a 12 GB GPU.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from typing import Any

HEAVY_COSERVICE_PROCESSES = (
    "vmmem",
    "vmmemwsl",
    "com.docker.backend",
    "dockerd",
    "vpnkit",
)


def probe_system_ram_gib() -> tuple[float, float]:
    """Return `(total_ram_gib, available_ram_gib)` using zero-dependency OS primitives."""
    if sys.platform == "win32":

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return (
                round(stat.ullTotalPhys / (1024**3), 2),
                round(stat.ullAvailPhys / (1024**3), 2),
            )

    meminfo = "/proc/meminfo"
    if os.path.isfile(meminfo):
        vals: dict[str, int] = {}
        with open(meminfo, encoding="utf-8") as fh:
            for line in fh:
                parts = line.split(":")
                if len(parts) == 2:
                    vals[parts[0].strip()] = int(parts[1].strip().split()[0])
        total = vals.get("MemTotal", 16 * 1024 * 1024) / (1024**2)
        avail = vals.get("MemAvailable", vals.get("MemFree", 8 * 1024 * 1024)) / (1024**2)
        return round(total, 2), round(avail, 2)

    return 16.0, 10.5


def detect_heavy_co_services() -> list[str]:
    """Detect whether Docker Desktop or WSL2 (`vmmem*`) is actively running alongside the runtime."""
    found: set[str] = set()
    try:
        if sys.platform == "win32":
            proc = subprocess.run(
                ["tasklist", "/NH", "/FO", "CSV"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            low_out = (proc.stdout or "").lower()
            for marker in HEAVY_COSERVICE_PROCESSES:
                if f'"{marker}' in low_out:
                    found.add(marker)
        else:
            if os.path.exists("/proc/sys/fs/binfmt_misc/WSLInterop"):
                found.add("wsl2_guest")
            proc = subprocess.run(
                ["ps", "-eo", "comm"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            low_out = (proc.stdout or "").lower()
            for marker in ("dockerd", "containerd"):
                if marker in low_out:
                    found.add(marker)
    except Exception:
        pass
    return sorted(found)


def probe_gpu_vram_gib() -> tuple[float, float]:
    """Return `(total_vram_gib, free_vram_gib)` via `nvidia-smi` if available, else `(12.0, 10.5)`."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0].split(",")
            return round(float(first[0]) / 1024.0, 2), round(float(first[1]) / 1024.0, 2)
    except Exception:
        pass
    return 12.0, 10.5


def compute_safe_ollama_num_gpu(
    free_vram_gib: float | None = None,
    has_mmproj: bool = True,
    total_layers: int = 33,
    per_layer_gib: float = 0.175,
    wddm_safety_cushion_gib: float = 1.5,
) -> int:
    """Compute an elastic `num_gpu` layer count so Ollama avoids WDDM VRAM page-thrashing
    when a concurrent GPU workload holds part of a 12 GB GPU.
    """
    if free_vram_gib is None:
        _, free_vram_gib = probe_gpu_vram_gib()
    mmproj_overhead = 0.90 if has_mmproj else 0.0
    full_needed = (total_layers * per_layer_gib) + mmproj_overhead + 0.55
    if free_vram_gib >= full_needed + 0.35:
        return 99
    usable_for_layers = max(0.0, free_vram_gib - mmproj_overhead - wddm_safety_cushion_gib)
    return max(0, min(total_layers, int(usable_for_layers / per_layer_gib)))


def get_flexible_hardware_profile(
    min_ram_gib: float = 10.5,
    co_services_override: bool | None = None,
) -> dict[str, Any]:
    """Compute an elastic RAM + VRAM allocation that caps burst RAM when Docker/WSL2 is active."""
    total_ram, avail_ram = probe_system_ram_gib()
    total_vram, free_vram = probe_gpu_vram_gib()
    detected_co = detect_heavy_co_services()
    co_active = bool(detected_co) if co_services_override is None else bool(co_services_override)

    if co_active and total_ram <= 20.0:
        elastic_ram_gib = round(max(min_ram_gib, min(11.0, total_ram - 5.0)), 1)
    else:
        elastic_ram_gib = round(max(min_ram_gib, min(max(total_ram - 3.4, min_ram_gib), total_ram * 0.82)), 1)

    env_override = os.environ.get("TFPR_RAM_GIB", "").strip().lower().rstrip("gib").rstrip("gb")
    if env_override:
        try:
            elastic_ram_gib = max(min_ram_gib, float(env_override))
        except ValueError:
            pass

    elastic_vram_gib = round(max(8.0, min(total_vram - 1.4, total_vram * 0.88)), 1)
    cpu_cores = os.cpu_count() or 8
    lean_threads = max(2, min(4, cpu_cores // 2))
    burst_threads = max(4, min(6, cpu_cores - 2))

    quantize_buffer_mb = min(int(elastic_ram_gib * 1024), 11008 if co_active else 12800)
    resident_ram_gib = round(max(8.0, min(elastic_ram_gib, avail_ram * 0.85)), 1)
    return {
        "total_ram_gib": total_ram,
        "available_ram_gib": avail_ram,
        "co_services_active": co_active,
        "detected_co_services": detected_co,
        "cpu_ram_ceiling_gib": elastic_ram_gib,
        "cpu_ram_ceiling_str": f"{elastic_ram_gib:g}GiB",
        "cpu_ram_ceiling_mb": int(elastic_ram_gib * 1024),
        "quantize_buffer_mb": quantize_buffer_mb,
        "total_vram_gib": total_vram,
        "free_vram_gib": free_vram,
        "gpu_vram_ceiling_gib": elastic_vram_gib,
        "gpu_vram_ceiling_str": f"{elastic_vram_gib:g}GiB",
        "max_memory_map": {"0": f"{elastic_vram_gib:g}GiB", "cpu": f"{elastic_ram_gib:g}GiB"},
        "lean_threads": lean_threads,
        "burst_threads": burst_threads,
        "cpu_resident_ram_gib": resident_ram_gib,
        "cpu_resident_ram_str": f"{resident_ram_gib:g}GiB",
        "active_threads": burst_threads if resident_ram_gib >= 8.0 else lean_threads,
        "ollama_keep_alive": "15m" if resident_ram_gib >= 8.0 else "1m",
    }
