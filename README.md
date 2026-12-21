# TFPR Zero-Trust Runtime

[![CI](https://github.com/Anubhab3379B/tfpr-zero-trust-runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/Anubhab3379B/tfpr-zero-trust-runtime/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Tri-Lineage Falsification & Deterministic Proof Relay (`TFPR`)** — a single-GPU multi-lineage LLM verification runtime pairing port-scoped VRAM baton scheduling, container/Win32-Job deterministic code execution, 6-layer zero-trust MCP security, tamper-evident SHA-256 chain-of-custody tracing, and Ampere `BF16` frozen-embedding QLoRA.

---

## Why TFPR Exists

Single-model "self-reflection" loops suffer from correlated pretraining blind spots: when a model family hallucinates an API flag, silently drops a non-coprime mathematical edge case, or drifts on noisy RAG chunks, asking the **same** weight lineage to critique itself routinely reinforces the error. Conversely, keeping three 26B–30B frontier models resident simultaneously requires `~30–64 GB` of VRAM — far beyond a single `12 GB` consumer GPU.

`tfpr-zero-trust-runtime` solves both constraints without cloud dependencies:

1. **Decorrelated Tri-Lineage Consensus on One `12 GB` GPU (`engine_baton.py` + `consensus_pipeline.py`)**: Time-multiplexes three distinct model lineages (`Z.ai GLM-4.7-Flash 30B-A3B` MLA Sparse MoE $\rightarrow$ `Thinking Machines Inkling-2-Mini 26.4B-A3.4B` Looped MoE $\rightarrow$ `Alibaba Qwen3.8-27B` Dense Hybrid DeltaNet + Embedded MTP) across a single GPU at `100%` VRAM residency per stage.
2. **Deterministic Execution + Calibrated Probability Gating (`sandbox_exec.py` + `/v1/systemone`)**: Candidate code and schemas are parsed and executed inside an ephemeral `--network none --read-only` Docker container or restricted Win32 Job Object (`KILL_ON_JOB_CLOSE`), then scored via Colibrì's zero-generation `/v1/systemone` probability gate before cross-lineage synthesis.
3. **6-Layer Zero-Trust Agent Containment (`security_guard.py` + `tool_tracer.py`)**: Enforces `127.0.0.1` loopback binding, SHA-256 MCP tool-definition pinning (anti-"rug pull"), indirect prompt-injection & control-token sanitization, strict JSON Schema argument validation, OS-native credential storage (`Advapi32::CredReadW` / `CredWriteW`), anti-SSRF egress allowlisting, HITL destructive-action gating, and a hash-chained SQLite WAL custody ledger.
4. **Ampere `BF16` Frozen-Embedding QLoRA (`ampere_bf16_qlora.py`)**: Eliminates the `+4.07 GB` (`3.789 GiB`) frozen-embedding `FP32` upcast inside `peft.prepare_model_for_kbit_training()` and Windows WDDM `cuMemSetAccess` virtual-memory faults, training `r=16` (`40.1M` param) specialist adapters on `248k`-vocab multimodal `9B` models cleanly inside `12 GB` VRAM.

---

## Architecture

```mermaid
flowchart LR
    Req["Client / Agent Request"] --> Guard["6-Layer Zero-Trust Guard (security_guard.py)"]
    Guard --> Baton["Port-Scoped GPU Baton (engine_baton.py)"]

    subgraph Relay["Single-GPU 12 GB Tri-Lineage Relay (consensus_pipeline.py)"]
        S1["Stage 1 Proposer: Z.ai GLM-4.7-Flash 30B-A3B (:8083)"]
        S2["Stage 2 Oracle: AST / JSON + Docker or Win32-Job Sandbox"]
        S3["Stage 3 Falsifier: Inkling-2-Mini 26.4B-A3.4B + SystemOne (:8001)"]
        S4["Stage 4 Arbiter: Alibaba Qwen3.8-27B + Embedded MTP (:8082)"]
        S1 --> S2 --> S3 --> S4
    end

    Baton --> Relay
    S4 --> ReSim["Post-Synthesis Sandbox Re-Verification"]
    ReSim --> Ledger["SHA-256 Hash-Chained SQLite WAL + JSONL Ledger (tool_tracer.py)"]
```

### Verified Self-Correction Sequence (RAG-Drift Catch on `12 GB` RTX 3060)

```mermaid
sequenceDiagram
    participant C as Client
    participant B as Engine Baton (12 GB GPU)
    participant G as Stage 1: GLM-4.7-Flash 30B-A3B
    participant X as Stage 2: Win32-Job Sandbox
    participant I as Stage 3: Inkling-2-Mini (SystemOne)
    participant Q as Stage 4: Qwen3.8-27B (MTP)

    C->>B: Request general non-coprime crt_pair + noisy RAG context
    B->>B: Evict Ollama chat + bge-m3 (/api/embed keep_alive=0) -> 11.44 GiB free
    B->>G: Run Stage 1 Proposer (100% VRAM, 16.27s)
    G-->>X: Candidate draft contaminated by RAG LRU-cache noise
    X-->>I: Execution report + candidate artifact
    B->>I: Swap to Colibri :8001 -> POST /v1/systemone + Falsifier (5.23s)
    I-->>B: p_grounded drops 0.944 -> 0.587 (confidence 0.302, revise 0.454) + Defect Ledger
    B->>Q: Swap to Qwen3.8-27B :8082 (100% VRAM, 11.47 GiB free, 21.41s)
    Q-->>X: Repaired general non-coprime crt_pair + 3 edge-case asserts
    X-->>C: returncode=0 (3/3 asserts verified) + SHA-256 custody receipt
```

---

## Measured Hardware Telemetry (Single NVIDIA RTX 3060 `12 GB`)

All benchmarks below were recorded on a single **NVIDIA GeForce RTX 3060 (`12.0 GiB` VRAM)**, **AMD Ryzen 7 5700X3D (`96 MB` 3D V-Cache)**, and **`16 GB` DDR4 RAM** running Windows 11 WDDM + CUDA 13:

| Subsystem / Stage | Model & Quantization | Footprint | Placement & Free VRAM | Measured Timing | Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **VRAM Pre-Eviction** | Ollama chat + `bge-m3` (`BERT`) | `~7.54 GiB` | `/api/generate` + `/api/embed` (`keep_alive=0`) | `< 1.5s` | Frees `11.44–11.47 GiB` VRAM |
| **TFPR Stage 1 (Proposer)** | `GLM-4.7-Flash 30B-A3B` (`IQ2_M`) | `9.61 GiB` | `100pct_vram` (`11.44 GiB` free) | **`16.27s`** compute (`76.40s` cold load) | Drafts candidate code + tests |
| **TFPR Stage 2 (Oracle)** | Isolated Python `-I` (`Win32 Job`) | `0 GiB` GPU | `CUDA_VISIBLE_DEVICES=""` (`4 GB` cap) | `< 0.4s` | AST, fence & `assert` check |
| **TFPR Stage 3 (Falsifier)** | `Inkling-2-Mini 26.4B-A3.4B` (`IQ2_M`) | `8.07 GiB` | Colibrì CUDA (`SystemOne` + defect ledger) | **`5.23s`** compute (`181.46s` cold load) | Flags RAG drift (`p_grounded = 0.587`, `revise = 0.454`) |
| **TFPR Stage 4 (Arbiter)** | `Qwen3.8-27B` + Embedded MTP (`IQ3_XXS`) | `9.84 GiB` | `100pct_vram` (`11.47 GiB` free, `draft-mtp`) | **`21.41s`** compute (`79.91s` cold load) | Synthesizes passing `crt_pair` (`returncode = 0`) |
| **TFPR Totals** | `30B -> 26.4B -> 27B` (`27.52 GiB` weights) | `3` Lineages | Sequential single-GPU baton | **`42.91s` active GPU compute** (`337.77s` weight-swap loads) | `100%` deterministic sandbox pass |
| **Ampere `BF16` QLoRA** | `Qwen3.5-9B` (`NF4` + `BF16` frozen embeds) | `-4.07 GB` (`-3.789 GiB`) saved | `max_split_size_mb:128` (`model.visual` evicted) | **`172.5s`** (`1` epoch, `r=16`, `40.1M` params) | `153.06 MB` adapter trained (`0` OOM) |

> **Latency Note:** Active GPU token generation + `SystemOne` scoring across all three 26B–30B models takes **`42.91s`**. On a single `12 GB` card, sequentially loading `27.52 GiB` of weights across three separate processes accounts for **`337.77s`** (`450.25s` total wall-clock including RAG retrieval and CUDA graph capture). For sub-second interactive turns, `consensus_pipeline.py --mode auto` runs the resident `9B` `SVS` loop (`0.0s` swap overhead) and reserves `--mode tfpr` for high-stakes verification.

---

## Core Engineering Highlights

### 1. Port-Scoped GPU Baton & Dual-Endpoint Ollama Eviction (`tfpr_runtime/engine_baton.py`)
* **Never Kills by Image Name:** Ollama spawns internal `llama-server` runner processes. Killing `llama-server.exe` by name corrupts resident Ollama sessions; `engine_baton.py` resolves exact listener PIDs per TCP port (`:8082`, `:8083`, `:8001`, `:8081`) via `netstat -ano` on Windows and `lsof` on POSIX.
* **Embedding VRAM Eviction:** BERT/embedding models in Ollama (such as `bge-m3`) return HTTP `400` on `POST /api/generate` and silently hold `~1.35 GiB` of VRAM. `unload_ollama_vram()` automatically falls back to `POST /api/embed` with `keep_alive: 0` so heavy `27B–30B` stages receive the full `11.4+ GiB` headroom.
* **Co-GPU WDDM Politeness:** Probes live free VRAM via `nvidia-smi`. If a concurrent 3D/compute workload is sharing the GPU, `adapt_command_for_live_vram()` automatically switches sparse MoE models to `--n-cpu-moe <N>` (keeping all 47 dense MLA attention layers in VRAM), switches dense models to `--fit on --fit-target 900`, and passes explicit `--vram` caps to Colibrì (omitting `--auto-tier` so explicit caps are never overridden).

### 2. Ampere `BF16` Frozen-Embedding QLoRA (`tfpr_runtime/ampere_bf16_qlora.py`)
For modern large-vocabulary multimodal checkpoints such as `Qwen3.5-9B` (`vocab_size = 248,320`, `hidden_size = 4,096`), calling `peft.prepare_model_for_kbit_training()` unconditionally casts every non-4bit tensor from `BF16` (`2` bytes) to `FP32` (`4` bytes):

$$\Delta \text{VRAM} = 2 \times 248{,}320 \times 4{,}096 \times (4 - 2)\text{ bytes} = 4{,}068{,}474{,}880\text{ bytes} \approx 4.07\text{ GB } (3.789\text{ GiB})$$

Combined with an unused `~0.9–1.8 GB` `model.visual` vision tower and PyTorch's `expandable_segments:True` allocator (`cuMemSetAccess` OOM under Windows WDDM), standard QLoRA scripts crash before step 1 on a `12 GB` GPU. `ampere_bf16_qlora.py` keeps frozen embeddings in native Ampere `BF16`, evicts `model.visual` from VRAM during text-only LoRA steps (leaving disk shards untouched), and uses `max_split_size_mb:128` while training LoRA `A/B` matrices in full `FP32`.

### 3. 6-Layer Zero-Trust Security & Hash-Chained Custody (`security_guard.py` + `tool_tracer.py`)
* **MCP Schema Pinning:** Hashes canonical `{name, description, parameters}` definitions with SHA-256 on first registration and raises `SecurityViolationError` if an external MCP server mutates a pinned tool schema.
* **Prompt-Injection & Schema Firewall:** Strips `<|im_start|>`, `<tool_call>`, and override directives from untrusted RAG/tool outputs, and enforces strict JSON Schema typing on outgoing tool arguments (including rejecting Python `bool` masquerading as `int`).
* **Tamper-Evident Audit Chain:** Every tool execution, sandbox run, and consensus receipt is secret-redacted and appended to an immutable SQLite WAL hash chain (`chain_hash = SHA256(prev_chain_hash | timestamp | source | tool_name | input_sha256 | output_sha256)`), verifiable offline via `verify_custody_chain()`.

---

## Repository Layout

```text
tfpr-zero-trust-runtime/
├── configs/
│   └── models.example.json          # Sanitized 3-lineage GGUF/Colibrì registry
├── tfpr_runtime/
│   ├── __init__.py
│   ├── ampere_bf16_qlora.py         # -4.07 GB (-3.789 GiB) Ampere BF16 frozen-embedding QLoRA trainer
│   ├── consensus_pipeline.py        # 4-stage TFPR tri-lineage relay + fast resident SVS loop
│   ├── engine_baton.py              # Port-scoped PID baton, /api/embed eviction & co-GPU VRAM adapter
│   ├── hardware_allocator.py        # Zero-dep Win32/POSIX RAM, VRAM & Docker/WSL2 co-service profiler
│   ├── sandbox_exec.py              # Ephemeral Docker (--network none :ro) & Win32-Job Python sandbox
│   ├── security_guard.py            # 6-layer loopback, MCP pinning, SSRF, CredMan & HITL guard
│   └── tool_tracer.py               # Dual-sink JSONL + SHA-256 hash-chained SQLite WAL custody ledger
├── tests/
│   └── test_runtime.py              # Offline cross-platform stdlib unittest suite (Windows + Linux)
├── .github/workflows/ci.yml         # Ubuntu + Windows Python 3.12 Ruff + unittest matrix
├── LICENSE                          # MIT
└── pyproject.toml
```

---

## Quickstart

### 1. Install & Run Verification Suite
```bash
pip install -e ".[dev]"
ruff check tfpr_runtime tests
python -m unittest discover -s tests -v
```

### 2. Inspect Hardware Headroom & Baton Status
```bash
python -m tfpr_runtime.engine_baton status
python -m tfpr_runtime.consensus_pipeline --prompt "Implement a general non-coprime Chinese Remainder Theorem solver crt_pair(a1, m1, a2, m2)." --mode tfpr --plan-only
```

### 3. Execute Fast SVS or Full Tri-Lineage TFPR Relay
Point `TFPR_MODEL_REGISTRY` at your local model paths (or populate `models/` matching [`configs/models.example.json`](configs/models.example.json)):

```bash
# Fast resident single-model Simulate-Verify-Synthesize (0.0s weight swap)
python -m tfpr_runtime.consensus_pipeline \
  --prompt "Write a Python function crt_pair(a1, m1, a2, m2) with edge-case asserts." \
  --mode auto

# High-rigor 3-lineage TFPR relay across :8083 -> Sandbox -> :8001 (SystemOne) -> :8082
python -m tfpr_runtime.consensus_pipeline \
  --prompt "Write a Python function crt_pair(a1, m1, a2, m2) with edge-case asserts." \
  --mode tfpr
```

### 4. Train a Specialist LoRA Adapter on a `12 GB` Ampere+ GPU
```bash
pip install -e ".[qlora]"
python -m tfpr_runtime.ampere_bf16_qlora \
  --model-dir ./models/qwen3.5-9b-hf \
  --sft-file ./data/domain_sft.jsonl \
  --adapter-dir ./outputs/lora-sec \
  --domain sec \
  --rank 16 \
  --epochs 1 \
  --lr 7.5e-5
```

---

## License

Released under the [MIT License](LICENSE).
