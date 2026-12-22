# TFPR Zero-Trust Runtime

[![CI](https://github.com/Anubhab3379B/tfpr-zero-trust-runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/Anubhab3379B/tfpr-zero-trust-runtime/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Originated and architected by [Anubhab Chakraborty](https://github.com/Anubhab3379B).**

A hardened, single-GPU local-LLM workstation blueprint:

1. **TFPR** – *Tri-Lineage Falsification & Deterministic Proof Relay*: three decorrelated model lineages verify each other on one 12 GB GPU, with a deterministic sandbox as the final oracle.
2. **8-layer zero-trust security** for local AI ports, agents and files – authenticated loopback ports, anti-spoofing / anti-DNS-rebinding / anti-CSRF, a 4-stage prompt-injection firewall, MCP tool pinning, in-place read-only file access with expiring write leases, and a tamper-evident SHA-256 custody ledger.
3. **Ampere BF16 frozen-embedding QLoRA** that saves ~4.07 GB VRAM versus `prepare_model_for_kbit_training()`.

Nothing here contains machine-specific data: all state lives in a per-user config directory (`~/.tfpr-zero-trust`, override with `TFPR_CONFIG_DIR`), secrets live in the OS credential store (or an owner-only `0600` file on POSIX), and every path is operator-supplied.

## Architecture

```mermaid
flowchart LR
    UI["Agent UI / IDE (loopback only)"] --> R["tfpr-router :11435 (Bearer + Host/Origin/spoof guard)"]
    R --> O["Ollama :11434 (daily models)"]
    R --> B["Engine baton (single active GPU engine)"]
    UI --> M["Workspace MCP server (in-place, read-only by default)"]
    M --> P["path_auth: read roots + expiring write leases + backups"]
    M --> F["Injection firewall + spotlighted passive-data envelope"]
    B --> T["TFPR relay: proposer -> sandbox -> falsifier -> arbiter"]
    T --> L["SHA-256 hash-chained custody ledger"]
```

## Quickstart (any OS)

```bash
pip install -e ".[mcp,dev]"
tfpr-setup --read-root /path/to/your/projects      # mints 256-bit tokens, audits sockets
tfpr-router                                        # authenticated loopback router on :11435
python -m tfpr_runtime.mcp_workspace_server        # in-place workspace tools for your agent
```

Point your agent UI at `configs/openclaw.example.json` (capability-named models, token auth, built-in single-root file tools disabled so all file access goes through the guarded MCP tools). Export `TFPR_LOCAL_PORT_TOKEN` from your credential store into the UI process environment; the token is never written to config files.

### File access policy (no copies, no blanket write)

```bash
tfpr-authorize list
tfpr-authorize add /path/to/project                          # read-only, in place
tfpr-authorize grant-write /path/to/project --minutes 30     # temporary lease, auto-expires
tfpr-authorize lock-all                                      # revoke every lease now
```

Agents are told to work **in place** and never clone a project. Writes are impossible without a lease; even with one, secrets (`.env`, keys), executables/scripts, `.git` internals and the policy file are blocked, and each overwrite first saves a SHA-256 named backup. `robocopy`/`xcopy`/recursive copy, encoded PowerShell, `git reset --hard` and similar commands are rejected by `validate_shell_command`.

### Port hardening

`verify_local_http_request` enforces, in order: loopback peer only → no spoofed identity/proxy headers (`X-Forwarded-For`, `X-Real-IP`, …) even with a valid token → pinned `Host` (DNS-rebinding) → no cross-site `Origin`/`Sec-Fetch-Site` → constant-time 256-bit Bearer check → brute-force lockout. `audit_active_listening_ports()` flags any managed AI port bound to a wildcard address. Remote access should go through a TLS reverse proxy or private tailnet, never a direct bind.

### Recommended model naming

Name local models by what they do so UIs stay readable:

| Tag / display name | Purpose |
| :--- | :--- |
| `qwen9b-chat-vision` – *Fast Chat, Files & Vision* | Daily driver, tool calls, screenshots |
| `qwen9b-deep-think` – *Deep Step-by-Step Reasoning* | Chain-of-thought debugging / math |
| `consensus` – *Code & Math Sandbox Verifier* | Draft → sandbox-run → repair |
| `tfpr` – *3-Model Deep Proof* | Cross-lineage anti-hallucination relay |

(`ollama cp <existing> qwen9b-chat-vision` creates an alias without duplicating weights.)

## Verified single-GPU telemetry (RTX 3060 12 GB, Ryzen 7 5700X3D, 16 GB RAM)

| Stage | Model | Footprint | Active compute |
| :--- | :--- | :--- | :--- |
| 1 Proposer | GLM-4.7-Flash 30B-A3B (IQ2_M) | 9.61 GiB | 16.27 s |
| 2 Oracle | AST/JSON + isolated sandbox | – | < 0.4 s |
| 3 Falsifier | Inkling-2-Mini 26.4B-A3.4B + SystemOne | 8.07 GiB | 5.23 s (`p_grounded` 0.944 → 0.587 on RAG drift) |
| 4 Arbiter | Qwen3.8-27B + MTP (IQ3_XXS) | 9.84 GiB | 21.41 s |

Active GPU compute totals **42.91 s**; sequential weight swaps on one card add **337.77 s** (450.25 s wall-clock). Ampere BF16 QLoRA trained a 40.1 M-parameter (153 MB, r=16) adapter in 172.5 s with 0 OOM.

## Layout

```
tfpr_runtime/  _provenance  security_guard  path_auth  mcp_workspace_server  router  cli
               engine_baton  consensus_pipeline  sandbox_exec  tool_tracer  hardware_allocator  ampere_bf16_qlora
configs/       models.example.json  openclaw.example.json  authorized_paths.example.json
tests/         test_runtime.py (28 offline tests, Windows + Linux CI)
```

## Provenance & license

MIT licensed – see [LICENSE](LICENSE) and [NOTICE](NOTICE). The creator attribution is anchored in several places: the license and `NOTICE` terms, `CITATION.cff`, the `X-TFPR-Origin` response header, and the custody-ledger genesis hash, which is derived from the attribution string (`tfpr_runtime/_provenance.py`; `verify_origin_integrity()` fails if it is altered). Redistributions must keep these notices.
