"""Tri-Lineage Falsification & Deterministic Proof Relay (`consensus_pipeline.py`).

Coordinates three decorrelated pretraining lineages across a single 12 GB GPU via `engine_baton.py`
paired with deterministic sandbox execution (`sandbox_exec.py`) and zero-generation probability gating:
  - **Stage 1 (Proposer)**: `Z.ai GLM-4.7-Flash 30B-A3B` (`:8083`) drafts candidate code + `assert` tests.
  - **Stage 2 (Deterministic Oracle)**: `simulate_and_verify_artifact()` checks AST/JSON/fence integrity
    and executes assertions inside a network-isolated Docker or Win32-Job sandbox.
  - **Stage 3 (Falsifier)**: `Thinking Machines Inkling-2-Mini 26.4B-A3.4B` (`:8001` Colibrì `/v1/systemone`)
    scores calibrated `p_grounded` & `confidence` and emits a terse cross-lineage defect ledger.
  - **Stage 4 (Judicial Arbiter)**: `Alibaba Qwen3.8-27B` + Embedded MTP (`:8082`) synthesizes the final
    repaired solution over Stages 1–3, which is re-verified in the Stage 2 sandbox before returning.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Callable
import json
import os
import re
import time
from typing import Any

import httpx

from tfpr_runtime.engine_baton import (
    all_tfpr_engines_installed,
    start_engine,
    stop_all_engines,
)
from tfpr_runtime.hardware_allocator import (
    compute_safe_ollama_num_gpu,
    get_flexible_hardware_profile,
    probe_gpu_vram_gib,
    probe_system_ram_gib,
)
from tfpr_runtime.sandbox_exec import run_ephemeral_python
from tfpr_runtime.security_guard import (
    get_os_credential,
    sanitize_untrusted_content,
    verify_egress_url,
)
from tfpr_runtime.tool_tracer import record_tool_trace

OLLAMA_API_ROOT = os.getenv("OLLAMA_HOST_HTTP", "http://127.0.0.1:11434")
SPECULATIVE_API_ROOT = os.getenv("SPECULATIVE_HOST_HTTP", "http://127.0.0.1:8081")
HEAVY_27B_API_ROOT = os.getenv("HEAVY_27B_HOST_HTTP", "http://127.0.0.1:8082")
PROPOSER_GLM_API_ROOT = os.getenv("PROPOSER_GLM_HOST_HTTP", "http://127.0.0.1:8083")
COLIBRI_API_ROOT = os.getenv("COLIBRI_HOST_HTTP", "http://127.0.0.1:8001")

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"^<think>.*", re.DOTALL | re.IGNORECASE)
_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_CODE_OR_SIM_RE = re.compile(
    r"\b(def\s+\w+|class\s+\w+|implement|algorithm|calculate|compute|prove|equation|regex|sql\b|"
    r"python\b|bug\b|fix\b|refactor|complexity|prime|matrix|cipher|hash|parse|fasta|entropy|json)\b",
    re.IGNORECASE,
)
_DEEP_ARCH_RE = re.compile(
    r"\b(architecture|trade-?off|formal\s+verification|threat\s+model|multi-hop|causal|"
    r"security\s+audit|vulnerability|bioforensic|protocol\s+design|consensus)\b",
    re.IGNORECASE,
)


def strip_thinking_trace(text: str) -> tuple[str, str]:
    """Separate `<think>...</think>` reasoning trace from the clean final answer."""
    if not text:
        return "", ""
    thoughts = "\n".join(m.group(0) for m in _THINK_BLOCK_RE.finditer(text)).strip()
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if "<think>" in cleaned.lower() and "</think>" not in cleaned.lower():
        thoughts = (thoughts + "\n" + cleaned).strip()
        cleaned = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
    return cleaned, thoughts


def list_installed_ollama_models(ollama_root: str = OLLAMA_API_ROOT) -> set[str]:
    try:
        r = httpx.get(f"{ollama_root}/api/tags", timeout=1.5)
        if r.status_code == 200:
            return {str(m["name"]) for m in (r.json().get("models") or []) if m.get("name")}
    except Exception:
        pass
    return set()


def _probe_endpoint_models(base_root: str, timeout_s: float = 0.4) -> list[str]:
    try:
        resp = httpx.get(f"{base_root}/v1/models", timeout=timeout_s)
        if resp.status_code == 200:
            return [str(m["id"]) for m in (resp.json().get("data") or []) if "id" in m]
    except Exception:
        pass
    return []


def discover_live_model_pool() -> dict[str, Any]:
    """Discover all currently online local tiers and on-disk TFPR trio weights."""
    tfpr_installed = False
    try:
        tfpr_installed = all_tfpr_engines_installed()
    except Exception:
        tfpr_installed = False
    return {
        "ollama_tier1": sorted(list_installed_ollama_models()),
        "speculative_tier1b": _probe_endpoint_models(SPECULATIVE_API_ROOT),
        "heavy_27b_tier1_5": _probe_endpoint_models(HEAVY_27B_API_ROOT),
        "proposer_glm_tier1_5": _probe_endpoint_models(PROPOSER_GLM_API_ROOT),
        "colibri_tier2": _probe_endpoint_models(COLIBRI_API_ROOT),
        "tfpr_trio_installed_on_disk": tfpr_installed,
    }


def plan_execution_topology(
    prompt: str,
    context_tokens_override: int = 0,
    mode: str = "auto",
) -> dict[str, Any]:
    """Assign draft, deterministic simulator, falsifier, and judicial arbiter roles."""
    hw = get_flexible_hardware_profile(min_ram_gib=10.5)
    pool = discover_live_model_pool()
    est_tokens = context_tokens_override or max(1, len(prompt) // 4)

    needs_sim = bool(_CODE_OR_SIM_RE.search(prompt) or "```" in prompt)
    needs_deep = bool(_DEEP_ARCH_RE.search(prompt) or est_tokens >= 8192 or mode in {"deep", "consensus", "tfpr"})

    chosen_draft = pool["ollama_tier1"][0] if pool["ollama_tier1"] else os.getenv("TFPR_DEFAULT_OLLAMA_MODEL", "qwen3.5:9b")
    draft_target = {
        "backend": "ollama",
        "endpoint": f"{OLLAMA_API_ROOT}/v1",
        "model": chosen_draft,
        "weight_tier": "Tier-1 (Resident 9B Core, 100% GPU VRAM)",
        "reasoning_effort": "none",
    }

    if pool["heavy_27b_tier1_5"]:
        arbiter_target = {
            "backend": "llamacpp_heavy_27b",
            "endpoint": f"{HEAVY_27B_API_ROOT}/v1",
            "model": pool["heavy_27b_tier1_5"][0],
            "weight_tier": "Tier-1.5 (Qwen3.8-27B Dense + MTP)",
            "reasoning_effort": "none",
        }
    elif pool["colibri_tier2"]:
        arbiter_target = {
            "backend": "colibri_tier2",
            "endpoint": f"{COLIBRI_API_ROOT}/v1",
            "model": pool["colibri_tier2"][0],
            "weight_tier": "Tier-2 (Colibrì CUDA Hybrid MoE)",
            "reasoning_effort": "none",
        }
    else:
        arbiter_target = {
            "backend": "ollama",
            "endpoint": f"{OLLAMA_API_ROOT}/v1",
            "model": draft_target["model"],
            "weight_tier": "Tier-1 Orthogonal Verification Pass (Resident 9B, 0.0s VRAM reuse)",
            "reasoning_effort": "none",
            "think": False,
        }

    topology_kind = (
        "tfpr_tri_lineage_relay"
        if mode == "tfpr"
        else (
            "fast_single_pass_verified"
            if (mode == "fast" or (mode == "auto" and not needs_deep and est_tokens <= 4096))
            else "dual_perspective_simulate_synthesize"
        )
    )

    return {
        "topology": topology_kind,
        "tfpr_trio_installed_on_disk": bool(pool.get("tfpr_trio_installed_on_disk")),
        "estimated_context_tokens": est_tokens,
        "run_deterministic_simulation": needs_sim or mode in {"consensus", "tfpr", "deep"},
        "systemone_available": bool(pool["colibri_tier2"]),
        "systemone_endpoint": f"{COLIBRI_API_ROOT}/v1/systemone" if pool["colibri_tier2"] else None,
        "draft_stage": draft_target,
        "arbiter_stage": arbiter_target,
        "hardware_headroom": {
            "free_vram_gib": hw["free_vram_gib"],
            "cpu_ram_ceiling_gib": hw["cpu_ram_ceiling_gib"],
            "co_services_active": hw["co_services_active"],
        },
        "discovered_pool": pool,
    }


def simulate_and_verify_artifact(candidate_text: str, timeout_s: float = 12.0) -> dict[str, Any]:
    """Deterministically test code blocks, truncated fences, and JSON schemas inside an isolated sandbox."""
    py_blocks = _PYTHON_FENCE_RE.findall(candidate_text)
    json_blocks = _JSON_FENCE_RE.findall(candidate_text)

    checks: list[dict[str, Any]] = []
    all_passed = True

    low_cand = candidate_text.lower()
    if not py_blocks and ("```python" in low_cand or "```py\n" in low_cand):
        all_passed = False
        checks.append(
            {
                "kind": "unclosed_code_fence",
                "index": 0,
                "ok": False,
                "error": "Truncated or unclosed ```python code fence (output hit max_tokens before completion).",
            }
        )
    if not json_blocks and "```json" in low_cand:
        all_passed = False
        checks.append(
            {
                "kind": "unclosed_code_fence",
                "index": 0,
                "ok": False,
                "error": "Truncated or unclosed ```json fence.",
            }
        )

    stripped = candidate_text.strip()
    if not json_blocks and stripped.startswith("{") and stripped.endswith("}"):
        json_blocks = [stripped]

    for idx, jraw in enumerate(json_blocks[:3]):
        try:
            parsed = json.loads(jraw)
            checks.append(
                {
                    "kind": "json_parse",
                    "index": idx,
                    "ok": True,
                    "keys": list(parsed)[:10] if isinstance(parsed, dict) else type(parsed).__name__,
                }
            )
        except Exception as exc:
            all_passed = False
            checks.append({"kind": "json_parse", "index": idx, "ok": False, "error": str(exc)})

    for idx, code in enumerate(py_blocks[:2]):
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            all_passed = False
            checks.append(
                {
                    "kind": "python_ast",
                    "index": idx,
                    "ok": False,
                    "error": f"SyntaxError line {exc.lineno}: {exc.msg}",
                }
            )
            continue

        has_blocking_call = any(
            isinstance(n, ast.Call)
            and (
                (isinstance(n.func, ast.Name) and n.func.id in {"input"})
                or (isinstance(n.func, ast.Attribute) and n.func.attr in {"serve_forever", "mainloop"})
            )
            for n in ast.walk(tree)
        )
        if has_blocking_call:
            checks.append({"kind": "python_ast", "index": idx, "ok": True, "note": "AST valid; skipped daemon loop"})
            continue

        sim_res = run_ephemeral_python(code=code, timeout_s=timeout_s)
        passed = sim_res.get("status") == "ok" and sim_res.get("returncode") == 0
        if not passed:
            all_passed = False
        checks.append(
            {
                "kind": "python_sandbox_exec",
                "index": idx,
                "ok": passed,
                "backend": sim_res.get("backend"),
                "returncode": sim_res.get("returncode"),
                "stdout": (sim_res.get("stdout") or "").strip()[:600],
                "stderr": (sim_res.get("stderr") or "").strip()[:600],
            }
        )

    return {
        "simulated": len(checks) > 0,
        "all_passed": all_passed,
        "checks_count": len(checks),
        "checks": checks,
    }


def query_colibri_systemone(
    prompt: str,
    candidate_answer: str,
    simulation_report: dict[str, Any],
    systemone_url: str = f"{COLIBRI_API_ROOT}/v1/systemone",
) -> dict[str, Any] | None:
    """Query Colibrì's zero-generation `POST /v1/systemone` endpoint for calibrated probability & confidence."""
    verify_egress_url(systemone_url)
    body = {
        "state": {
            "user_request": prompt[:1800],
            "candidate_response": candidate_answer[:2400],
            "deterministic_simulation": simulation_report,
        },
        "questions": {
            "grounded_and_non_hallucinated": {
                "type": "noul",
                "instructions": "Is the candidate response factually grounded, internally consistent, and supported by the deterministic simulation?",
            },
            "verdict": {
                "type": "choice",
                "instructions": "Choose the quality gate action for this response.",
                "criteria": {
                    "accept": "accurate, complete, and passes all deterministic checks",
                    "revise": "partially right but has fixable flaws or omissions",
                    "reject": "hallucinated, contradicts simulation, or fails requirements",
                },
            },
        },
    }
    try:
        resp = httpx.post(systemone_url, json=body, timeout=60.0)
        if resp.status_code == 200:
            answers = resp.json().get("answers") or {}
            verdict_info = answers.get("verdict") or {}
            grounded_info = answers.get("grounded_and_non_hallucinated") or {}
            return {
                "p_grounded": grounded_info.get("noul"),
                "verdict": verdict_info.get("choice"),
                "probabilities": verdict_info.get("probabilities"),
                "confidence": verdict_info.get("confidence"),
            }
    except Exception:
        pass
    return None


def _call_stage_chat(
    stage: dict[str, Any],
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 1200,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    if stage["backend"] == "ollama":
        verify_egress_url(OLLAMA_API_ROOT)
        est_msg_chars = sum(len(str(m.get("content", ""))) for m in messages)
        est_tok = max(1, est_msg_chars // 4)
        adaptive_ctx = 8192 if est_tok <= 3000 else (16384 if est_tok <= 10000 else 32768)

        num_gpu_opt = 99
        try:
            ps_r = httpx.get(f"{OLLAMA_API_ROOT}/api/ps", timeout=0.8)
            resident = {m.get("name", "") for m in (ps_r.json().get("models") or [])} if ps_r.status_code == 200 else set()
            if stage["model"] not in resident and f"{stage['model']}:latest" not in resident:
                _, free_v = probe_gpu_vram_gib()
                num_gpu_opt = compute_safe_ollama_num_gpu(free_vram_gib=free_v, has_mmproj=True)
        except Exception:
            pass

        opts: dict[str, Any] = {"temperature": temperature, "num_predict": max_tokens, "num_ctx": adaptive_ctx}
        if num_gpu_opt < 99:
            opts["num_gpu"] = num_gpu_opt

        resp = httpx.post(
            f"{OLLAMA_API_ROOT}/api/chat",
            json={
                "model": stage["model"],
                "messages": messages,
                "stream": False,
                "think": bool(stage.get("think", False)),
                "options": opts,
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message") or {}
        clean_text, inline_think = strip_thinking_trace(str(msg.get("content") or ""))
        return {
            "text": clean_text,
            "thinking_trace": (str(msg.get("thinking") or "") or inline_think)[:1500],
            "model": stage["model"],
            "backend": stage["backend"],
            "weight_tier": stage["weight_tier"],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "usage": {"prompt_tokens": data.get("prompt_eval_count"), "completion_tokens": data.get("eval_count")},
        }

    endpoint = stage["endpoint"]
    verify_egress_url(endpoint)
    headers = {"Content-Type": "application/json"}
    if stage["backend"] == "remote_api":
        token = get_os_credential(stage["credential_target"], env_fallback=stage.get("env_var"))
        if not token:
            raise RuntimeError(f"Missing credential for remote tier {stage.get('profile_id')}")
        headers["Authorization"] = f"Bearer {token}"

    body: dict[str, Any] = {
        "model": stage["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if stage.get("reasoning_effort"):
        body["reasoning_effort"] = stage["reasoning_effort"]

    resp = httpx.post(f"{endpoint}/chat/completions", headers=headers, json=body, timeout=timeout_s)
    resp.raise_for_status()
    data = resp.json()
    msg = ((data.get("choices") or [{}])[0].get("message") or {})
    raw_content = str(msg.get("content") or "")
    reasoning_field = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    clean_text, inline_think = strip_thinking_trace(raw_content)
    if not clean_text and reasoning_field:
        clean_text = reasoning_field.strip()
    return {
        "text": clean_text,
        "thinking_trace": (reasoning_field or inline_think)[:1500],
        "model": stage["model"],
        "backend": stage["backend"],
        "weight_tier": stage["weight_tier"],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "usage": data.get("usage"),
    }


def run_tfpr_relay(
    prompt: str,
    system_prompt: str = "",
    rag_retriever: Callable[[str], str] | None = None,
    max_tokens: int = 1200,
    early_exit_on_high_confidence: bool = False,
    release_vram_on_exit: bool = True,
    force_27b: bool = False,
) -> dict[str, Any]:
    """Execute the 4-stage Tri-Lineage Falsification & Deterministic Proof Relay (`TFPR`)."""
    t_start = time.perf_counter()
    rag_context = ""
    if rag_retriever is not None:
        raw_rag = rag_retriever(prompt)
        clean_rag, _ = sanitize_untrusted_content(raw_rag)
        if clean_rag.strip():
            rag_context = f"\n\n[Verified Local RAG Context]\n{clean_rag[:3000]}"

    base_sys = (
        system_prompt.strip()
        or "You are a precise, non-hallucinating engineering & research intelligence. State exact verifiable facts; when writing Python code, ensure it is self-contained and includes executable `assert` checks."
    )
    needs_code_sim = bool(_CODE_OR_SIM_RE.search(prompt) or "```" in prompt)
    baton_load_s: dict[str, float] = {}
    lineages_consulted: list[str] = []

    try:
        # Stage 1: Z.ai GLM-4.7-Flash 30B-A3B Proposer (:8083)
        s1_boot = start_engine("proposer-glm")
        if not s1_boot.get("ok"):
            raise RuntimeError(f"TFPR Stage 1 proposer-glm failed to start: {s1_boot}")
        baton_load_s["proposer-glm"] = float(s1_boot.get("load_s", 0.0))
        lineages_consulted.append(str(s1_boot.get("lineage", "zai_glm4_mla_moe")))

        proposer_hint = (
            "\nInclude a self-contained ```python``` block with deterministic `assert` checks verifying edge cases."
            if needs_code_sim
            else ""
        )
        proposer_out = _call_stage_chat(
            {
                "backend": "llamacpp_proposer_glm",
                "endpoint": f"{PROPOSER_GLM_API_ROOT}/v1",
                "model": s1_boot["model"],
                "weight_tier": f"TFPR Stage 1 Proposer (GLM-4.7-Flash 30B-A3B, {s1_boot.get('placement_mode')})",
                "reasoning_effort": "none",
            },
            messages=[
                {"role": "system", "content": base_sys},
                {"role": "user", "content": prompt + rag_context + proposer_hint},
            ],
            temperature=0.25,
            max_tokens=max_tokens,
        )

        # Stage 2: Deterministic Sandbox & Schema Oracle
        sim_report = simulate_and_verify_artifact(proposer_out["text"])

        # Stage 3: Thinking Machines Inkling-2-Mini Falsifier + Colibrì `/v1/systemone` (:8001)
        s3_boot = start_engine("falsifier-inkling")
        if not s3_boot.get("ok"):
            raise RuntimeError(f"TFPR Stage 3 falsifier-inkling failed to start: {s3_boot}")
        baton_load_s["falsifier-inkling"] = float(s3_boot.get("load_s", 0.0))
        lineages_consulted.append(str(s3_boot.get("lineage", "thinking_machines_inkling2_loop")))

        s1_score = query_colibri_systemone(
            prompt=prompt,
            candidate_answer=proposer_out["text"],
            simulation_report=sim_report,
            systemone_url=f"{COLIBRI_API_ROOT}/v1/systemone",
        )

        p_ground = float((s1_score or {}).get("p_grounded") or 0.0)
        if (
            early_exit_on_high_confidence
            and sim_report["simulated"]
            and sim_report["all_passed"]
            and (s1_score or {}).get("verdict") == "accept"
            and p_ground >= 0.82
        ):
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return {
                "final_answer": proposer_out["text"],
                "verification_receipt": {
                    "topology": "tfpr_tri_lineage_relay",
                    "early_exit_stage3": True,
                    "lineages_consulted": lineages_consulted,
                    "lineage_diversity_count": len(lineages_consulted),
                    "baton_load_timings_s": baton_load_s,
                    "draft_model": proposer_out["model"],
                    "draft_latency_ms": proposer_out["latency_ms"],
                    "falsifier_model": s3_boot["model"],
                    "arbiter_invoked": False,
                    "deterministic_simulation": sim_report,
                    "systemone_confidence": s1_score,
                    "rag_grounded": bool(rag_context),
                    "total_latency_ms": total_ms,
                },
            }

        falsifier_prompt = (
            f"Request:\n{prompt}\n\n"
            f"Candidate Draft:\n{proposer_out['text']}\n\n"
            f"Deterministic Sandbox Result:\n{json.dumps(sim_report, ensure_ascii=False)}\n"
            f"Calibrated SystemOne Score:\n{json.dumps(s1_score, ensure_ascii=False)}\n\n"
            "Act as an adversarial cross-lineage falsifier. List up to 4 concrete mathematical, logical, "
            "security, API, or edge-case defects (or state 'NO_DEFECTS_FOUND' if 100% sound). Be terse."
        )
        falsifier_out = _call_stage_chat(
            {
                "backend": "colibri_falsifier_inkling",
                "endpoint": f"{COLIBRI_API_ROOT}/v1",
                "model": s3_boot["model"],
                "weight_tier": f"TFPR Stage 3 Falsifier (Inkling-2-Mini 26.4B-A3.4B, {s3_boot.get('placement_mode')})",
                "reasoning_effort": "none",
            },
            messages=[
                {"role": "system", "content": "You are a terse, zero-sycophancy technical verifier."},
                {"role": "user", "content": falsifier_prompt},
            ],
            temperature=0.1,
            max_tokens=360,
        )

        # Stage 4: Alibaba Qwen3.8-27B Judicial Arbiter (:8082, with elastic unpaged-memory fallback)
        stop_all_engines(include_aux_ports=False)
        time.sleep(1.0)
        _, s4_free_vram = probe_gpu_vram_gib()
        _, s4_avail_ram = probe_system_ram_gib()
        can_run_dense_27b_unpaged = (
            force_27b
            or s4_free_vram >= 10.2
            or (s4_free_vram >= 6.8 and (s4_free_vram + s4_avail_ram) >= 13.5)
        )

        arbiter_prompt = (
            f"Original Request:\n{prompt}{rag_context}\n\n"
            f"--- Stage 1 Candidate (GLM-4.7-Flash-30B-A3B) ---\n{proposer_out['text']}\n\n"
            f"--- Stage 2 Deterministic Sandbox Oracle ---\n{json.dumps(sim_report, ensure_ascii=False)}\n\n"
            f"--- Stage 3 Cross-Lineage Falsifier (Inkling-2-Mini + SystemOne) ---\n"
            f"SystemOne: {json.dumps(s1_score, ensure_ascii=False)}\n"
            f"Defect Ledger: {falsifier_out['text']}\n\n"
            "Instructions:\n"
            "1. Synthesize the definitive, non-hallucinated final answer fixing every real defect flagged in Stages 2 & 3.\n"
            "2. Keep all executable code self-contained and verified.\n"
            "3. Output ONLY the clean final response for the user (never mention Stage 1/2/3/4 headers)."
        )

        if can_run_dense_27b_unpaged:
            s4_boot = start_engine("arbiter-27b")
            if not s4_boot.get("ok"):
                raise RuntimeError(f"TFPR Stage 4 arbiter-27b failed to start: {s4_boot}")
            baton_load_s["arbiter-27b"] = float(s4_boot.get("load_s", 0.0))
            lineages_consulted.append(str(s4_boot.get("lineage", "qwen38_dense_deltanet_mtp")))
            arbiter_stage_cfg = {
                "backend": "llamacpp_heavy_27b",
                "endpoint": f"{HEAVY_27B_API_ROOT}/v1",
                "model": s4_boot["model"],
                "weight_tier": f"TFPR Stage 4 Judicial Arbiter (Qwen3.8-27B + MTP, {s4_boot.get('placement_mode')})",
                "reasoning_effort": "none",
            }
        else:
            installed_ol = list_installed_ollama_models()
            ol_tag = sorted(installed_ol)[0] if installed_ol else os.getenv("TFPR_DEFAULT_OLLAMA_MODEL", "qwen3.5:9b")
            baton_load_s["arbiter-cogpu-qwen9b"] = 0.0
            lineages_consulted.append("qwen35_dense_cogpu_fallback")
            arbiter_stage_cfg = {
                "backend": "ollama",
                "endpoint": f"{OLLAMA_API_ROOT}/v1",
                "model": ol_tag,
                "weight_tier": "TFPR Stage 4 Judicial Arbiter (Qwen3.5-9B Co-GPU Unpaged Fallback)",
                "reasoning_effort": "none",
                "think": False,
            }

        arbiter_out = _call_stage_chat(
            arbiter_stage_cfg,
            messages=[
                {"role": "system", "content": base_sys},
                {"role": "user", "content": arbiter_prompt},
            ],
            temperature=0.15,
            max_tokens=max_tokens,
        )

        final_text = arbiter_out["text"].strip() or proposer_out["text"]
        repaired_sim = simulate_and_verify_artifact(final_text)
        if sim_report["simulated"] and sim_report["all_passed"] and not repaired_sim["all_passed"]:
            final_text = proposer_out["text"]
            active_sim = sim_report
        else:
            active_sim = repaired_sim if repaired_sim["simulated"] else sim_report

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        receipt = {
            "topology": "tfpr_tri_lineage_relay",
            "early_exit_stage3": False,
            "lineages_consulted": lineages_consulted,
            "lineage_diversity_count": len(lineages_consulted),
            "baton_load_timings_s": baton_load_s,
            "draft_model": proposer_out["model"],
            "draft_tier": proposer_out["weight_tier"],
            "draft_latency_ms": proposer_out["latency_ms"],
            "falsifier_model": falsifier_out["model"],
            "falsifier_latency_ms": falsifier_out["latency_ms"],
            "falsifier_defect_ledger": falsifier_out["text"][:800],
            "arbiter_invoked": True,
            "arbiter_model": arbiter_out["model"],
            "arbiter_tier": arbiter_out["weight_tier"],
            "arbiter_latency_ms": arbiter_out["latency_ms"],
            "deterministic_simulation": active_sim,
            "systemone_confidence": s1_score,
            "rag_grounded": bool(rag_context),
            "total_latency_ms": total_ms,
        }
        record_tool_trace(
            source="consensus_pipeline",
            tool_name="tfpr:tri_lineage_relay",
            arguments={
                "lineages": lineages_consulted,
                "baton_load_s": baton_load_s,
                "sim_passed": active_sim["all_passed"],
            },
            result_text=final_text[:600],
            latency_ms=total_ms,
            status="ok" if active_sim["all_passed"] else "warning",
            prompt=prompt[:500],
            model=arbiter_out["model"],
        )
        return {"final_answer": final_text, "verification_receipt": receipt}
    finally:
        if release_vram_on_exit:
            stop_all_engines(include_aux_ports=False)


def run_simulate_verify_synthesize(
    prompt: str,
    system_prompt: str = "",
    mode: str = "auto",
    rag_retriever: Callable[[str], str] | None = None,
    max_tokens: int = 1200,
    release_vram_on_exit: bool = True,
    force_27b: bool = False,
) -> dict[str, Any]:
    """Execute either the fast resident `SVS` loop or the 3-lineage `TFPR` baton relay."""
    if mode == "tfpr":
        return run_tfpr_relay(
            prompt=prompt,
            system_prompt=system_prompt,
            rag_retriever=rag_retriever,
            max_tokens=max_tokens,
            early_exit_on_high_confidence=False,
            release_vram_on_exit=release_vram_on_exit,
            force_27b=force_27b,
        )

    t_start = time.perf_counter()
    plan = plan_execution_topology(prompt=prompt, mode=mode)
    rag_context = ""
    if rag_retriever is not None:
        clean_rag, _ = sanitize_untrusted_content(rag_retriever(prompt))
        if clean_rag.strip():
            rag_context = f"\n\n[Verified Local RAG Context]\n{clean_rag[:3000]}"

    base_sys = (
        system_prompt.strip()
        or "You are a precise, non-hallucinating engineering & research intelligence. State exact verifiable facts; when writing Python code, ensure it is self-contained and executable."
    )
    draft_out = _call_stage_chat(
        plan["draft_stage"],
        messages=[{"role": "system", "content": base_sys}, {"role": "user", "content": prompt + rag_context}],
        temperature=0.2,
        max_tokens=max_tokens,
    )
    sim_report = (
        simulate_and_verify_artifact(draft_out["text"])
        if plan["run_deterministic_simulation"]
        else {"simulated": False, "all_passed": True, "checks_count": 0, "checks": []}
    )
    s1_score = (
        query_colibri_systemone(prompt, draft_out["text"], sim_report, plan["systemone_endpoint"])
        if plan["systemone_available"] and plan["systemone_endpoint"]
        else None
    )

    needs_arbiter = (
        plan["topology"] != "fast_single_pass_verified"
        or not sim_report["all_passed"]
        or (s1_score is not None and s1_score.get("verdict") in {"revise", "reject"})
    )
    arbiter_out: dict[str, Any] | None = None
    final_text = draft_out["text"]
    repaired_sim: dict[str, Any] | None = None

    if needs_arbiter:
        critic_prompt = (
            f"Original Request:\n{prompt}{rag_context}\n\n"
            f"--- Stage 1 Candidate Draft ({draft_out['model']}) ---\n{draft_out['text']}\n\n"
            f"--- Stage 2 Deterministic Sandbox & AST Verification ---\n{json.dumps(sim_report, ensure_ascii=False)}\n"
            f"--- Stage 3 Probabilistic Confidence Gate ---\n{json.dumps(s1_score) if s1_score else 'not_active'}\n\n"
            "Instructions:\n"
            "1. Audit the candidate draft for logical, mathematical, API, or edge-case hallucinations.\n"
            "2. If any deterministic check failed, fix the exact root cause shown in stdout/stderr.\n"
            "3. Output ONLY the final, clean, verified answer ready for the user."
        )
        arbiter_out = _call_stage_chat(
            plan["arbiter_stage"],
            messages=[{"role": "system", "content": base_sys}, {"role": "user", "content": critic_prompt}],
            temperature=0.15,
            max_tokens=max_tokens,
        )
        if arbiter_out["text"].strip():
            final_text = arbiter_out["text"]
            if plan["run_deterministic_simulation"]:
                repaired_sim = simulate_and_verify_artifact(final_text)
                if sim_report["simulated"] and sim_report["all_passed"] and not repaired_sim["all_passed"]:
                    final_text = draft_out["text"]

    active_sim = repaired_sim if (repaired_sim and repaired_sim["all_passed"]) else sim_report
    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    receipt = {
        "topology": plan["topology"],
        "estimated_context_tokens": plan["estimated_context_tokens"],
        "draft_model": draft_out["model"],
        "draft_tier": draft_out["weight_tier"],
        "draft_latency_ms": draft_out["latency_ms"],
        "arbiter_invoked": arbiter_out is not None,
        "arbiter_model": arbiter_out["model"] if arbiter_out else None,
        "arbiter_tier": arbiter_out["weight_tier"] if arbiter_out else None,
        "arbiter_latency_ms": arbiter_out["latency_ms"] if arbiter_out else 0.0,
        "deterministic_simulation": active_sim,
        "systemone_confidence": s1_score,
        "rag_grounded": bool(rag_context),
        "total_latency_ms": total_ms,
    }
    record_tool_trace(
        source="consensus_pipeline",
        tool_name=f"svs:{plan['topology']}",
        arguments={"mode": mode, "sim_passed": active_sim["all_passed"]},
        result_text=final_text[:600],
        latency_ms=total_ms,
        status="ok" if active_sim["all_passed"] else "warning",
        prompt=prompt[:500],
        model=receipt["arbiter_model"] or draft_out["model"],
    )
    return {"final_answer": final_text, "verification_receipt": receipt}


def main() -> int:
    parser = argparse.ArgumentParser(description="TFPR + SVS Multi-Lineage Deterministic Consensus Runtime.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--mode", default="auto", choices=["auto", "fast", "svs", "consensus", "tfpr", "deep"])
    parser.add_argument("--keep-engine-loaded", action="store_true")
    parser.add_argument("--force-27b", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    if args.plan_only:
        print(json.dumps(plan_execution_topology(args.prompt, mode=args.mode), indent=2))
        return 0

    out = run_simulate_verify_synthesize(
        prompt=args.prompt,
        mode=args.mode,
        max_tokens=args.max_tokens,
        release_vram_on_exit=not args.keep_engine_loaded,
        force_27b=args.force_27b,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
