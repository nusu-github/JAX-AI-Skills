<div align="center">
  <img src="assets/logo.svg" width="96" height="96" alt="JAX AI Skills logo">
  <h1>JAX AI Skills</h1>
  <p><strong>Late-2026 JAX AI Stack Advisor, Architecture Reviewer &amp; Modernization Plugin</strong></p>
  <p>Built for <strong>JAX 0.12.1+</strong>, <strong>Shardy</strong>, <strong>Flax NNX</strong>, <strong>Equinox</strong>, <strong>Optax</strong>, <strong>Orbax v1</strong>, <strong>Grain</strong>, <strong>Cloud Pathways GA</strong>, <strong>Tokamax</strong>, <strong>Qwix</strong>, <strong>Pallas</strong>, <strong>MaxText</strong>, <strong>Tunix</strong>, <strong>TPU Sync</strong>, <strong>llm-d 1.0</strong>, <strong>vLLM-JAX / XSE</strong>, and <strong>ML Drift</strong>.</p>
</div>

---

## Overview

**JAX AI Skills** keeps AI coding agents aligned with the **late-2026 JAX AI Stack** across core JAX (`0.12.1+`), **Shardy**, **Flax NNX** / **Equinox**, **Optax**, **Orbax v1**, **Grain**, **Cloud Pathways GA**, **Tokamax**, **Qwix** (including training-only **Stochastic Rounding**), **Pallas** / **CuTe DSL**, **`TPU Sync`**, **`llm-d 1.0`**, **vLLM-JAX / SGLang-JAX / XSE**, **`TorchTPU` / `torchax`**, **LiteRT (`ML Drift`)**, and **Ray on GKE + Managed XProf**.

It replaces outdated ecosystem priors (frozen `jax-ai-stack==2025.10.28`, removed `transformers` v5 `Flax*` classes, archived `JetStream`, EOL `JAXopt`, retired `GSPMD`, `flax.linen`, `dm-haiku`, `pmap`, and `jax2tf`) with current production patterns across TPU `v6e` / Ironwood / `8t` / `8i` / `8tx` / `8i Max` and NVIDIA Hopper/Blackwell fleets.

### Design Principles

- **Hub-and-Spoke Routing**: `jax-advisor` routes tasks to four focused spoke skills and curated `references/*.md` guides so agents load only the context a task requires.
- **JAX-Shaped Engineering (`J-*`)**: [`jax-engineering-principles.md`](skills/jax-advisor/references/jax-engineering-principles.md) codifies native JAX design standards (`must` soundness blockers vs. `should` defaults)—pure step math, typed PyTrees, invariant testing, async hot loops, and single canonical paths.
- **Static AST & Idiom Verification**: [`audit_jax_project.py`](skills/jax-advisor/scripts/audit_jax_project.py) checks dependency manifests and Python ASTs locally for retired packages, legacy APIs, and `@jit` anti-patterns before changes are proposed.
- **Live Upstream Doc Freshness**: [`fetch_jax_docs.py`](skills/jax-advisor/scripts/fetch_jax_docs.py) retrieves AI-ready upstream Markdown docs, `/llms.txt` indexes, GitHub `CHANGELOG.md`/`AGENTS.md` files, and live PyPI metadata on demand.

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
| **`jax-advisor`** | [`skills/jax-advisor/SKILL.md`](skills/jax-advisor/SKILL.md) | **Hub router**: Maps workloads onto the late-2026 stack, blocks `jax-ai-stack`, compares Native JAX vs. `torchax` vs. `TorchTPU`, and houses [`jax-engineering-principles.md`](skills/jax-advisor/references/jax-engineering-principles.md) (`J-*`) plus live doc routing. |
| **`jax-core-sharding`** | [`skills/jax-core-sharding/SKILL.md`](skills/jax-core-sharding/SKILL.md) | **Core & Distributed**: Covers Shardy auto-sharding, Explicit Sharding (`AxisType.Explicit`), `jax.shard_map`, Ironwood `TP=2`, batch=1 Ulysses context parallelism, `lax.fori_loop`, `jax.new_ref`, `hijax`, typed PRNGs, and `Chex`/`jaxtyping`. |
| **`jax-training-stack`** | [`skills/jax-training-stack/SKILL.md`](skills/jax-training-stack/SKILL.md) | **Models & Training**: Covers Flax NNX, Equinox, Optax, Orbax v1, Grain, Cloud Pathways GA (`JAX_PLATFORMS=proxy`, N-1 elasticity, colocated sidecars), 3-layer Goodput, MaxText/Bonsai/EasyDeL, Tunix RL, and SciML. |
| **`jax-kernels-perf`** | [`skills/jax-kernels-perf/SKILL.md`](skills/jax-kernels-perf/SKILL.md) | **Kernels & Profiling**: Guides profiling via XProf and Ray/Managed XProf, Tokamax and Qwix (training-only Stochastic Rounding, Blackwell `NVFP4`), TPU `8t`/`8i`/`8tx`/`8i Max` & Ironwood VMEM, top-level `jax.pallas`, CuTe DSL, and `jax.ffi`. |
| **`jax-serving-interop`** | [`skills/jax-serving-interop/SKILL.md`](skills/jax-serving-interop/SKILL.md) | **Serving, Edge & Interop**: Covers `jax.export` (StableHLO), `TPU Sync`, `llm-d 1.0`, `vLLM-JAX`/`SGLang-JAX`, `XSE` / Direct PJRT C API, LiteRT (`ML Drift`), IREE, Safetensors, `TorchTPU` vs. `torchax` staged porting, and Keras 3. |

### Rules (`rules/`)

| Rule | Trigger | Purpose |
| :--- | :--- | :--- |
| [`rules/jax-modern-standards.md`](rules/jax-modern-standards.md) | `glob` (`**/*.py, **/pyproject.toml, **/requirements*.txt`) | Enforces late-2026 JAX idioms, `J-*` engineering & testing hygiene ([`jax-engineering-principles.md`](skills/jax-advisor/references/jax-engineering-principles.md)), training-only Stochastic Rounding, and guards against `jax-ai-stack` and deprecated APIs (`Flax*`, `JetStream`, `JAXopt`, `pmap`, `flax.linen`, `host_callback`, `jax2tf`). |
| [`rules/jax-advisor-routing.md`](rules/jax-advisor-routing.md) | `model_decision` | Routes JAX architecture, library selection, migration, optimization, and deployment tasks through `jax-advisor`, `audit_jax_project.py`, `J-*` engineering principles, spoke skills, and live doc verification. |

### Agents (`agents/`)

| Agent | Mode | Purpose |
| :--- | :--- | :--- |
| [`agents/jax-architecture-reviewer.md`](agents/jax-architecture-reviewer.md) | Read-only (`sandbox`) | Audits dependencies, sharding, Pathways/Goodput, training-only Stochastic Rounding, multi-agent TF-to-JAX migrations, kernels/observability, serving/edge topologies, and `J-*` engineering/testing hygiene in a structured report citing `DEPS-*`, `API-*`, `IDIOM-*`, and `J-*` IDs. |

### CLI Scripts (`scripts/` & `skills/jax-advisor/scripts/`)

| Script | Purpose |
| :--- | :--- |
| [`skills/jax-advisor/scripts/audit_jax_project.py`](skills/jax-advisor/scripts/audit_jax_project.py) | AST + dependency manifest scanner detecting `DEPS-001..003`, `API-001..011`, `IDIOM-001..003`, and modern 2026 JAX signals with human-readable or JSON output. |
| [`skills/jax-advisor/scripts/fetch_jax_docs.py`](skills/jax-advisor/scripts/fetch_jax_docs.py) | Fetches curated AI-ready JAX docs (`/llms.txt`, `.md.txt`, StableHLO/XSE/LiteRT, `tpu-sync-readme`, `ml-drift-readme`, `llm-d-readme`, upstream `AGENTS.md`/`CHANGELOG.md`, PyPI metadata) with offline `--list` and `--dry-run` modes. |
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
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --source tpu-sync-readme --dry-run
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --source llm-d-readme --dry-run
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --source ml-drift-readme --dry-run
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --changelog jax --max-chars 8000
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --pypi orbax-checkpoint

# 4. Strictly validate this plugin and run unit tests (without __pycache__)
python3 scripts/validate_plugin.py --strict .
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
```

---

## Why This Stays Fresh

Static LLM weights go stale on fast-moving JAX releases (monthly `jax` releases, newly promoted top-level APIs, Cloud TPU generations, and ecosystem restructurings). **JAX AI Skills** prevents drift with three safeguards:

1. **Packaging Anti-Trap**: Explicitly blocks the frozen `jax-ai-stack` (`2025.10.28`) metapackage and directs agents to pin individual modern packages (`jax>=0.12.1`, `flax>=0.12.12`, `optax>=0.2.9`, `orbax-checkpoint>=0.11.40`, `grain>=0.2.18`).
2. **Deterministic Static Auditing**: [`audit_jax_project.py`](skills/jax-advisor/scripts/audit_jax_project.py) checks dependency manifests, deprecated APIs, and `@jit` idioms locally before architectural recommendations are drafted.
3. **AI-Native Live Doc Retrieval**: [`fetch_jax_docs.py`](skills/jax-advisor/scripts/fetch_jax_docs.py) targets machine-readable upstream endpoints — NVIDIA JAX-Toolbox `/llms.txt`, Google Cloud `.md.txt` / `Accept: text/markdown`, Developer Knowledge MCP, and upstream GitHub `README.md`, `docs/`, `CHANGELOG.md`, and `AGENTS.md` files (including `AI-Hypercomputer/maxtext`, `jax-ml/jax-tpu-embedding`, `google/tpu-sync`, `llm-d/llm-d`, and `google-ai-edge/ml-drift`).

---

## License

Licensed under the [Apache License 2.0](LICENSE).