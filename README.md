<div align="center">
  <img src="assets/logo.svg" width="96" height="96" alt="JAX AI Skills logo">
  <h1>JAX AI Skills</h1>
  <p><strong>Late-2026 JAX AI Stack Advisor, Architecture Reviewer &amp; Modernization Plugin</strong></p>
  <p>Built for <strong>JAX 0.12.2+</strong>, <strong>Shardy</strong>, <strong>Flax NNX</strong>, <strong>Equinox</strong>, <strong>Optax</strong>, <strong>Orbax v1</strong>, <strong>Grain</strong>, <strong>Cloud Pathways GA</strong>, <strong>Tokamax</strong>, <strong>Qwix</strong>, <strong>Pallas</strong>, <strong>Pyrefly &amp; Ruff</strong>, <strong>MaxText</strong>, <strong>Tunix</strong>, <strong>TPU Sync</strong>, <strong>llm-d 1.1</strong>, <strong>vLLM-JAX / XSE</strong>, <strong>TorchTPU</strong>, and <strong>ML Drift</strong>.</p>
</div>

---

## Overview

**JAX AI Skills** keeps AI coding agents aligned with the **late-2026 JAX AI Stack** across core JAX (`0.12.2+`, Python `3.12-3.14`), **Shardy**, **Flax NNX** / **Equinox**, **Optax**, **Orbax v1 (`0.12.13+`)**, **Grain (`0.2.19+`)**, **Cloud Pathways GA**, **Tokamax (`0.0.19+`)**, **Qwix (`0.1.10+`, including training-only Stochastic Rounding)**, **Pallas** / **CuTe DSL** / **`jax.executor`**, **`Pyrefly` + `Ruff` + `jaxtyping`/`beartype`**, **`TPU Sync` (`0.1.1+`)**, **`llm-d 1.1`**, **vLLM-JAX / SGLang-JAX / XSE (`xla-saved-model`)**, **`TorchTPU` (`torch_tpu`) / `torchax`**, **LiteRT `2.5+` (`ML Drift`)**, and **Ray on GKE + Managed XProf**.

It replaces outdated ecosystem priors (frozen `jax-ai-stack==2025.10.28`, archived `pytype`, deprecated `torch_xla`, removed `pallas.triton` & `transformers` v5 `Flax*` classes, archived `JetStream`, EOL `JAXopt`, retired `GSPMD`, `flax.linen`, `dm-haiku`, `pmap`, and `jax2tf`) with current production patterns across GA Cloud TPUs (`v5e`, `v5p`, `v6e` Trillium, `TPU7x` Ironwood), Preview 8th-gen TPUs (`8t` FP4 / `8i` CAE / `8tx` / `8i Max`), and NVIDIA Hopper/Blackwell fleets.

### Design Principles

- **Hub-and-Spoke Routing**: `jax-advisor` routes tasks to five focused spoke skills and curated `references/*.md` guides so agents load only the context a task requires.
- **JAX-Shaped Engineering (`J-*`)**: [`jax-engineering-principles.md`](skills/jax-advisor/references/jax-engineering-principles.md) codifies native JAX design standards (`must` soundness blockers vs. `should` defaults) -- pure step math, typed PyTrees, two-layer static + runtime type checking (`Pyrefly` + `jaxtyping`/`beartype` + `Ruff`), invariant testing, async hot loops, and single canonical paths.
- **Static AST & Idiom Verification**: [`audit_jax_project.py`](skills/jax-advisor/scripts/audit_jax_project.py) checks dependency manifests, shell/config flags, and Python ASTs locally for retired packages, legacy APIs, and `@jit` / `jaxtyping` anti-patterns before changes are proposed.
- **Live Upstream Doc Freshness**: [`fetch_jax_docs.py`](skills/jax-advisor/scripts/fetch_jax_docs.py) retrieves AI-ready upstream Markdown docs, `/llms.txt` indexes, GitHub `CHANGELOG.md` / `releases.atom` / `AGENTS.md` files, and live PyPI metadata on demand.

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

For minimal copy-pasteable `CLAUDE.md`, `.cursor/rules/jax-advisor.mdc`, `AGENTS.md`, and `GEMINI.md` routing templates when using portable `.agents/skills/` installs, see [`skills/jax-advisor/references/portable-routing-templates.md`](skills/jax-advisor/references/portable-routing-templates.md).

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
    Hub --> Test["jax-testing-debugging"]
    Agent["Agent: jax-architecture-reviewer"] --> Hub
```

---

## Included Components

### Skills (`skills/`)

| Skill | Path | Scope & Specialization |
| :--- | :--- | :--- |
| **`jax-advisor`** | [`skills/jax-advisor/SKILL.md`](skills/jax-advisor/SKILL.md) | **Hub router**: Maps workloads onto the late-2026 stack (`JAX 0.12.2+`), blocks `jax-ai-stack` & `pytype`, compares Native JAX vs. `torchax` vs. `TorchTPU` (`torch_tpu`), and houses [`jax-engineering-principles.md`](skills/jax-advisor/references/jax-engineering-principles.md) (`J-*`, `Pyrefly` + `Ruff` + `jaxtyping`) plus live doc routing. |
| **`jax-core-sharding`** | [`skills/jax-core-sharding/SKILL.md`](skills/jax-core-sharding/SKILL.md) | **Core & Distributed**: Covers Shardy auto-sharding, Explicit Sharding (`AxisType.Explicit`, `unreduced`/`reduced`, `with jax.set_mesh(mesh):`), `jax.shard_map`, first-class `jax.vjp` (`saveable_args`), `jax.fwd_and_bwd`, `jax.avals`, `compiler_options`, `memory_kind="pinned_host"` / `copy_to_host_async`, `TPU7x` `TP=2`, batch=1 Ulysses CP, `jax.new_ref`, experimental `jax.experimental.hijax.HiPrim`, `live_devices`/`thread_guard` (`3.14t`), typed PRNGs, and `Pyrefly`/`Ruff`/`jaxtyping`. |
| **`jax-training-stack`** | [`skills/jax-training-stack/SKILL.md`](skills/jax-training-stack/SKILL.md) | **Models & Training**: Covers Flax NNX (`0.12.12+`), Equinox, Optax (`0.2.9`), Orbax v1 (`0.12.13+`), Grain (`0.2.19+`), Cloud Pathways GA (`JAX_PLATFORMS=proxy`, `pathwaysutils 0.1.15+`, suspend-resume & N-1 elasticity, colocated sidecars), 3-layer Goodput, `scaling-book` Roofline/ICI math, MaxText/`jax-llm-examples`/Bonsai/EasyDeL, Tunix RL, and SciML. |
| **`jax-kernels-perf`** | [`skills/jax-kernels-perf/SKILL.md`](skills/jax-kernels-perf/SKILL.md) | **Kernels & Profiling**: Guides profiling via XProf (`2.24+`) and Ray/Managed XProf, Tokamax (`0.0.19+`) and Qwix (`0.1.10+`, `QtProvider`/`OdmlQatProvider`, training-only Stochastic Rounding, Blackwell `NVFP4`), `TPU7x` GA & 8th-gen Preview VMEM/CAE, top-level `jax.pallas` (`pallas.jax.dev`, `mosaic_gpu`), `@executor.jit` GPU Schedule Mode, CuTe DSL (`4.9+`), and `jax.ffi`. |
| **`jax-serving-interop`** | [`skills/jax-serving-interop/SKILL.md`](skills/jax-serving-interop/SKILL.md) | **Serving, Edge & Interop**: Covers `jax.export` (StableHLO), `TPU Sync` (`0.1.1+`), `llm-d 1.1`, `vLLM-JAX` (`tpu-inference`)/`SGLang-JAX`, `XSE` (`xla-saved-model`) / Direct PJRT C API, LiteRT `2.5+` (`ML Drift`), IREE, Orbax `SafetensorsLayout` (`F8_E8M0`), `TorchTPU` (`torch_tpu`) vs. `torchax` staged porting, and Keras 3. |
| **`jax-testing-debugging`** | [`skills/jax-testing-debugging/SKILL.md`](skills/jax-testing-debugging/SKILL.md) | **Testing, Debugging & Benchmarking**: Covers `pytest`/`conftest.py` virtual multi-CPU meshes (`jax_num_cpu_devices`), strict guard fixtures, `check_grads` (`x64`), `Hypothesis`, `jax.experimental.checkify`, Pallas `interpret=True` CPU CI tests, Orbax/Grain resharded resume parity, `JAX_EXPLAIN_CACHE_MISSES=1` & `eqn_count_pprof` re-trace profiling, and 5-rule microbenchmarking. |

### Rules (`rules/`)

| Rule | Trigger | Purpose |
| :--- | :--- | :--- |
| [`rules/jax-modern-standards.md`](rules/jax-modern-standards.md) | `glob` (`**/*.py, **/pyproject.toml, **/requirements*.txt`) | Compact universal `must` guardrails for dependencies (`jax>=0.12.2`, `ml-dtypes>=0.7.0`, optional `scipy`), canonical APIs, `@jit` soundness, typing/linting hygiene (`Pyrefly` + `Ruff` + `jaxtyping`), training-only Stochastic Rounding, and progressive routing to `jax-advisor` spokes. |
| [`rules/jax-advisor-routing.md`](rules/jax-advisor-routing.md) | `model_decision` | Routes JAX architecture, library selection, testing/debugging, migration, optimization, and deployment tasks through `jax-advisor` (resolving global-plugin skill paths safely), `audit_jax_project.py`, `J-*` engineering principles, spoke skills, and live doc verification. |

### Agents (`agents/`)

| Agent | Mode | Purpose |
| :--- | :--- | :--- |
| [`agents/jax-architecture-reviewer.md`](agents/jax-architecture-reviewer.md) | Read-only (`sandbox`) | Audits dependencies, typing/linting (`Pyrefly`/`Ruff`/`jaxtyping`), sharding, Pathways/Goodput, training-only Stochastic Rounding, multi-agent TF-to-JAX migrations, kernels/observability, serving/edge topologies, and `J-*` engineering/testing/benchmarking hygiene in a structured report citing `DEPS-*`, `API-*`, `IDIOM-*`, and `J-*` IDs. |

### CLI Scripts (`scripts/` & `skills/jax-advisor/scripts/`)

| Script | Purpose |
| :--- | :--- |
| [`skills/jax-advisor/scripts/audit_jax_project.py`](skills/jax-advisor/scripts/audit_jax_project.py) | AST + dependency/TOML/config scanner detecting `DEPS-001..007`, `API-001..024`, `IDIOM-001..013`, and modern late-2026 JAX / Python-free native runtime signals (including C++/CUDA/Rust/Go/CMake/Bazel) with human-readable or JSON output. |
| [`skills/jax-advisor/scripts/fetch_jax_docs.py`](skills/jax-advisor/scripts/fetch_jax_docs.py) | Fetches 37 curated AI-ready JAX doc endpoints (`/llms.txt`, `.md.txt`, `pallas-docs`, `scaling-book`, `tpu-codesign-guide`, `tpu-recipes-readme`/`gpu-recipes-readme`, `jax-whats-new`, `jax-llm-examples-readme`, `metrax-readme`, Tokamax/TransformerEngine/Warp/StableHLO/XSE/LiteRT/`litert-jax-overview`, `xla-serving-docs`, `vllm-jax-docs`, `tpu-inference-readme`, `torchtpu-readme`/`torchtpu-docs`, `tpu-sync-readme`, `ml-drift-readme`, `llm-d-readme`, `jaxtyping-faq`, upstream `AGENTS.md`/`CHANGELOG.md`/`releases.atom`, PyPI metadata) with offline `--list` and `--dry-run` modes. |
| [`scripts/validate_plugin.py`](scripts/validate_plugin.py) | Zero-dependency validator checking `.antigravity-plugin/plugin.json` / `plugin.json` schema rules, SVG logo geometry, `SKILL.md` frontmatter/size/link budgets, rule glob/size/frontmatter rules (`AGENTS.md`/`GEMINI.md`), agent definitions, and relative Markdown links. |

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
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --source pallas-docs --dry-run
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --source scaling-book --dry-run
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --source tokamax-docs --dry-run
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --source cloud-tpu-pytorch --dry-run
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --source llm-d-readme --dry-run
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --changelog jax --max-chars 8000
python3 skills/jax-advisor/scripts/fetch_jax_docs.py --pypi orbax-checkpoint

# 4. Strictly validate this plugin and run unit tests
python3 scripts/validate_plugin.py --strict .
python3 -m unittest discover -s tests -v
```

---

## Why This Stays Fresh

Static LLM weights go stale on fast-moving JAX releases (monthly `jax` releases, newly promoted top-level APIs, Cloud TPU generations, and ecosystem restructurings). **JAX AI Skills** prevents drift with three safeguards:

1. **Packaging & Typing Anti-Trap**: Explicitly blocks the frozen `jax-ai-stack` (`2025.10.28`) metapackage and archived `pytype`, directing agents to pin individual modern packages (`jax>=0.12.2` [or `jax==0.12.1` when locked to PyPI `flax==0.12.12`, `DEPS-007`], `ml-dtypes>=0.7.0`, `flax>=0.12.12`, `optax>=0.2.9`, `orbax-checkpoint>=0.12.13`, `grain>=0.2.19`, `qwix>=0.1.10`, declaring `scipy` explicitly when imported since it is optional in `0.12.2+`) alongside `Pyrefly` + `Ruff` + `jaxtyping`.
2. **Deterministic Static Auditing**: [`audit_jax_project.py`](skills/jax-advisor/scripts/audit_jax_project.py) checks dependency manifests, shell/config flags, deprecated APIs, and `@jit` / `jaxtyping` idioms locally before architectural recommendations are drafted.
3. **AI-Native Live Doc Retrieval**: [`fetch_jax_docs.py`](skills/jax-advisor/scripts/fetch_jax_docs.py) targets machine-readable upstream endpoints -- NVIDIA JAX-Toolbox `/llms.txt`, Google Cloud `.md.txt` / `Accept: text/markdown`, OpenXLA Tokamax & StableHLO docs, Developer Knowledge MCP, and upstream GitHub `README.md`, `docs/`, `CHANGELOG.md`, `releases.atom`, and `AGENTS.md` files (including `AI-Hypercomputer/maxtext`, `jax-ml/jax-tpu-embedding`, `google-pytorch/torch_tpu`, `google/tpu-sync`, `llm-d/llm-d`, and `google-ai-edge/ml-drift`).

---

## License

Licensed under the [Apache License 2.0](LICENSE).