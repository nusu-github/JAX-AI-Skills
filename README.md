<div align="center">
  <img src="assets/logo.svg" width="96" height="96" alt="JAX AI Skills logo">
  <h1>JAX AI Skills</h1>
  <p><strong>Late-2026 JAX AI Stack Advisor, Architecture Reviewer &amp; Modernization Plugin</strong></p>
  <p>Built for <strong>JAX 0.12.1+</strong>, <strong>Shardy</strong>, <strong>Flax NNX</strong>, <strong>Equinox</strong>, <strong>Optax</strong>, <strong>Orbax v1</strong>, <strong>Grain</strong>, <strong>Pathways</strong>, <strong>Tokamax</strong>, <strong>Qwix</strong>, <strong>Pallas</strong>, <strong>MaxText</strong>, <strong>Tunix</strong>, and <strong>vLLM-JAX / Orbax NSE</strong>.</p>
</div>

---

## Overview

The JAX ecosystem evolved rapidly across 2025–2026: TensorFlow 2.21 entered maintenance mode, Hugging Face `transformers` v5 removed `Flax*` model classes, `JetStream` was archived, `JAXopt` reached EOL, GSPMD retired in favor of MLIR-based **Shardy**, `jax.pallas` and `jax.shard_map` moved to top-level APIs, and the `jax-ai-stack` PyPI metapackage froze at `2025.10.28` (`jax==0.8.0`).

**JAX AI Skills** keeps AI coding agents aligned with the **late-2026 JAX AI Stack** via a hub-and-spoke skill architecture, deterministic project auditing, live upstream doc retrieval, glob-enforced guardrails, and a dedicated read-only architecture reviewer.

---

## Installation

### Antigravity CLI (Recommended)

```bash
agy plugin install https://github.com/nusu-github/JAX-AI-Skills
```

### Local Clone & Strict Validation

```bash
git clone https://github.com/nusu-github/JAX-AI-Skills.git
cd JAX-AI-Skills

# Validate with Antigravity CLI
agy plugin validate --strict .

# Or run the included zero-dependency Python validator
python3 scripts/validate_plugin.py --strict .
```

### Portable Open Agent Skills (`agentskills.io`)

Each skill under `skills/` follows the open Agent Skills specification and can be copied directly into `.agents/skills/` (or `~/.agents/skills/`) for **Claude Code**, **Cursor**, **Codex**, or **Gemini CLI**:

```bash
mkdir -p .agents/skills
cp -r skills/* .agents/skills/
```

---

## Architecture: Hub-and-Spoke Design

```mermaid
flowchart LR
    Task["User Task or Repository"] --> Rules["Rules: jax-advisor-routing & jax-modern-standards"]
    Rules --> Hub["Hub: jax-advisor"]
    Hub --> Audit["audit_jax_project.py"]
    Hub --> Docs["fetch_jax_docs.py"]
    Hub --> Core["jax-core-sharding"]
    Hub --> Train["jax-training-stack"]
    Hub --> Perf["jax-kernels-perf"]
    Hub --> Serve["jax-serving-interop"]
    Agent["Agent: jax-architecture-reviewer"] --> Hub
```

---

## Included Components

### Skills (`skills/`)

| Skill | Path | Scope & Specialization |
| :--- | :--- | :--- |
| **`jax-advisor`** | [`skills/jax-advisor/SKILL.md`](skills/jax-advisor/SKILL.md) | **Hub router**: 2026 ecosystem map, need-to-stack matrix, `jax-ai-stack` packaging guardrail, JAX vs. PyTorch tradeoffs, deprecation triage, and live doc routing. |
| **`jax-core-sharding`** | [`skills/jax-core-sharding/SKILL.md`](skills/jax-core-sharding/SKILL.md) | **Core & Distributed**: Shardy auto-sharding, Explicit Sharding (`AxisType.Explicit`, `jax.typeof(x).sharding`), `jax.shard_map`, `jax.new_ref`/`jax.ref`, `hijax`, callbacks, typed PRNG keys, `Chex`/`jaxtyping`. |
| **`jax-training-stack`** | [`skills/jax-training-stack/SKILL.md`](skills/jax-training-stack/SKILL.md) | **Models & Training**: Flax NNX (`nnx.bridge`), Equinox, Optax (Muon/Shampoo/L-BFGS), Orbax v1 (OCDBT, Safetensors), Grain, Pathways, MaxText, MaxDiffusion, Bonsai, Levanter, EasyDeL, Tunix, and SciML. |
| **`jax-kernels-perf`** | [`skills/jax-kernels-perf/SKILL.md`](skills/jax-kernels-perf/SKILL.md) | **Kernels & Profiling**: Continuum of Abstraction, XProf (<1% TPU overhead), NVIDIA JAX-Toolbox, Tokamax, Qwix quantization, top-level `jax.pallas` (SparseCore/Mosaic GPU/Fuser), CuTe DSL, `jax.ffi`. |
| **`jax-serving-interop`** | [`skills/jax-serving-interop/SKILL.md`](skills/jax-serving-interop/SKILL.md) | **Export, Serving, Edge & Interop**: `jax.export` (StableHLO), `vLLM-JAX`, `SGLang-JAX`, **XLA Serving Engine (XSE / NSE)**, **Direct PJRT C API** (C++/Rust/Go), **Qwix ODML + LiteRT / LiteRT-LM**, **IREE**, Safetensors weight conversion, `torchax`, Keras 3. |

### Rules (`rules/`)

| Rule | Trigger | Purpose |
| :--- | :--- | :--- |
| [`rules/jax-modern-standards.md`](rules/jax-modern-standards.md) | `glob` (`**/*.py, **/pyproject.toml, **/requirements*.txt`) | Enforces late-2026 JAX 0.12+ idioms and guards against `jax-ai-stack` pinning, `Flax*` in `transformers` v5, `JetStream`, `JAXopt`, `flax.linen`, `dm-haiku`, `pmap`, `host_callback`, `GSPMD`, `PRNGKey`, `jax.experimental.export`, `jax2tf`, and legacy XLA custom calls. |
| [`rules/jax-advisor-routing.md`](rules/jax-advisor-routing.md) | `model_decision` | Automatically routes JAX architecture, library selection, migration, optimization, and deployment requests through `jax-advisor`, `audit_jax_project.py`, spoke skills, and live doc verification. |

### Agents (`agents/`)

| Agent | Mode | Purpose |
| :--- | :--- | :--- |
| [`agents/jax-architecture-reviewer.md`](agents/jax-architecture-reviewer.md) | Read-only (`sandbox`) | Audits dependencies, sharding, training pipelines, custom kernels, StableHLO export, and Python-free/edge serving topologies, producing a structured `Severity \| File:Line \| Rule/Category \| Current Pattern \| 2026 Recommendation \| Rationale` report. |

### CLI Scripts (`scripts/` & `skills/jax-advisor/scripts/`)

| Script | Purpose |
| :--- | :--- |
| [`skills/jax-advisor/scripts/audit_jax_project.py`](skills/jax-advisor/scripts/audit_jax_project.py) | AST + dependency manifest scanner detecting `DEPS-001..003`, `API-001..011`, and modern 2026 JAX signals with human-readable or JSON output. |
| [`skills/jax-advisor/scripts/fetch_jax_docs.py`](skills/jax-advisor/scripts/fetch_jax_docs.py) | Fetches curated AI-ready JAX 2026 docs (`/llms.txt`, `.md.txt`, StableHLO/XSE/LiteRT, upstream `AGENTS.md` / `CHANGELOG.md`, PyPI metadata) with offline `--list` and `--dry-run` modes. |
| [`scripts/validate_plugin.py`](scripts/validate_plugin.py) | Zero-dependency validator checking `plugin.json` schema rules, SVG logo geometry, `SKILL.md` frontmatter/size/link budgets, rule glob types, and agent definitions. |

---

## Quick CLI Examples

```bash
# 1. Audit an existing JAX project for deprecated APIs and stale dependencies
python3 skills/jax-advisor/scripts/audit_jax_project.py /path/to/repo --json

# 2. Enforce CI failure on errors or warnings
python3 skills/jax-advisor/scripts/audit_jax_project.py /path/to/repo --fail-on warning

# 3. Inspect curated live documentation sources (offline-safe catalog)
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --list
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --source nvidia-jax-toolbox --dry-run
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --source stablehlo-docs --dry-run
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --changelog jax --max-chars 8000
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --pypi orbax-checkpoint

# 4. Strictly validate this plugin and run unit tests
python3 scripts/validate_plugin.py --strict .
python3 -m unittest discover -s tests -v
```

---

## Why This Stays Fresh

Static LLM weights go stale on fast-moving JAX releases (monthly `jax` releases, newly promoted top-level APIs, Cloud TPU generations, and ecosystem restructurings). **JAX AI Skills** prevents drift with three safeguards:

1. **Packaging Anti-Trap**: Explicitly blocks the frozen `jax-ai-stack` (`2025.10.28`) metapackage and directs agents to pin individual modern packages (`jax>=0.12.1`, `flax>=0.12.12`, `optax>=0.2.9`, `orbax-checkpoint>=0.11.40`, `grain>=0.2.18`).
2. **Deterministic Static Auditing**: [`audit_jax_project.py`](skills/jax-advisor/scripts/audit_jax_project.py) checks AST patterns and dependency manifests locally before architectural recommendations are drafted.
3. **AI-Native Live Doc Retrieval**: [`fetch_jax_docs.py`](skills/jax-advisor/scripts/fetch_jax_docs.py) targets machine-readable upstream endpoints — NVIDIA JAX-Toolbox `/llms.txt`, Google Cloud `.md.txt` / `Accept: text/markdown`, Developer Knowledge MCP, and upstream GitHub `docs/`, `CHANGELOG.md`, and `AGENTS.md` files (such as `AI-Hypercomputer/maxtext` and `jax-ml/jax-tpu-embedding`).

---

## License

Licensed under the [Apache License 2.0](LICENSE).