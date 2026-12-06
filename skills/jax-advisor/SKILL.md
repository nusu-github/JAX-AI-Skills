---
name: jax-advisor
description: "Routes and advises on the late-2026 JAX AI Stack (JAX 0.12.1+, Shardy, Flax NNX, Optax, Orbax v1, Grain, Cloud Pathways GA, MaxText, Tunix, TPU Sync, llm-d 1.0, TorchTPU). Use for architecture selection, ecosystem navigation, legacy JAX/TF migration audits, JAX vs PyTorch/TorchTPU tradeoffs, or live doc lookup. Do NOT use for deep implementation; delegate to jax-core-sharding (Shardy, shard_map, Refs), jax-training-stack (NNX, Optax, Orbax, Grain, Pathways, MaxText, Tunix), jax-kernels-perf (Pallas, CuTe DSL, Tokamax, Qwix, XProf), or jax-serving-interop (vLLM-JAX, TPU Sync, llm-d, XSE, LiteRT/ML Drift, torchax/TorchTPU), and never for non-JAX/general Python tasks."
license: Apache-2.0
---

# JAX AI Stack Advisor (Late-2026 Hub)

Entry point for designing JAX AI architectures, selecting active 2026 libraries, auditing legacy JAX/Flax/TF codebases, weighing JAX vs PyTorch tradeoffs, and routing deep work to spoke skills.

## 1. Quick-Start Workflow

1. **Inspect dependencies & imports**: Check `pyproject.toml`, `requirements*.txt`, `setup.cfg`, and `jax`/`flax`/`transformers`/`optax`/`orbax` imports.
2. **Audit existing codebases**: Run `python3 scripts/audit_jax_project.py /path/to/repo --json` (`--help` for options; see [scripts/audit_jax_project.py](scripts/audit_jax_project.py) and [Migration Map](references/deprecation-migration-map.md)).
3. **Select stack & apply principles**: Match the workload in the [Need-to-Stack Routing Table](#3-need-to-stack-routing-table) (deep specs in [Stack Matrix](references/stack-selection-matrix.md)) and follow [Engineering Principles](references/jax-engineering-principles.md) (`J-*` rules).
4. **Delegate deep implementation to a spoke skill**:
   - `jax-core-sharding`: `jax.jit`, Shardy, `AxisType.Explicit`, `jax.shard_map`, `jax.new_ref`, callbacks, `HiJAX`, typed PRNGs.
   - `jax-training-stack`: Flax NNX, Equinox, Optax, Orbax v1, Grain, Cloud Pathways GA, MaxText, MaxDiffusion, Bonsai, Tunix, SciML.
   - `jax-kernels-perf`: XProf / Managed XProf, JAX-Toolbox, Tokamax, Qwix (Stochastic Rounding), `jax.pallas`, CuTe DSL, `jax.ffi`.
   - `jax-serving-interop`: `jax.export`, `TPU Sync`, `llm-d 1.0`, `vLLM-JAX`, `SGLang-JAX`, `XSE`, Direct PJRT C API, LiteRT (`ML Drift`), IREE, Safetensors, `TorchTPU` OSS / `torchax`, Keras 3.
5. **Verify fast-moving APIs & flags**: Run [scripts/fetch_jax_docs.py](scripts/fetch_jax_docs.py) (`--help`) and consult [Doc Freshness Sources](references/doc-freshness-sources.md).

## 2. Three Structural Shifts & Continuum of Abstraction

1. **Consolidated JAX AI Stack**: **TensorFlow 2.21** entered maintenance-only mode (Mar 2026); Google recommends **JAX, Keras 3, and PyTorch** for new generative AI under [jaxstack.ai](https://jaxstack.ai/) and `jax-ml/jax`.
2. **JAX 0.12.1 Compiler & Kernel Stack**: Runs on MLIR **Shardy** (retiring GSPMD and `jax_use_shardy_partitioner`), promotes `jax.pallas` and `jax.shard_map` to top-level, adds **Explicit Sharding** (`AxisType.Explicit`, `jax.typeof`) and **Mutable Refs** (`jax.new_ref`), and integrates **NVIDIA CuTe DSL** (`cutlass.jax.cutlass_call`).
3. **HF `transformers` v5 Flax Removal**: `transformers` v5 (Dec 2025) removed `Flax*` and `TF*` classes; load **Safetensors** directly into **MaxText / MaxDiffusion / Bonsai / EasyDeL / Keras 3**, or run PyTorch code via **`TorchTPU` OSS** / **`torchax`**.

Stay at the highest abstraction that meets throughput targets, dropping down only at profiler-verified bottlenecks:

| Abstraction Level | Technology Layer | Role & When to Drop Down |
| :--- | :--- | :--- |
| **High (Default)** | **JAX + XLA / Shardy** | Global array math + sharding specs; XLA fuses ops and Shardy distributes automatically. |
| **Mid (Drop-in)** | **Tokamax / Qwix** | Autotuned kernels (Attention, MoE, TopK) and regex quantization without model rewrites. |
| **Low (Hardware-Direct)** | **`jax.pallas` / CuTe DSL / `jax.ffi`** | Explicit TPU VMEM tiling, Hopper/Blackwell shared memory, or C++/CUDA FFI glue. |

## 3. Need-to-Stack Routing Table

| Workload | Recommended 2026 Stack | Target Spoke Skill | Reference |
| :--- | :--- | :--- | :--- |
| **Custom single/multi-GPU models** | `jax>=0.12.1`, `flax.nnx` or `equinox`, `optax`, `orbax-checkpoint` v1, `grain`, Shardy, `jax.random.key` | `jax-core-sharding`, `jax-training-stack` | [Matrix](references/stack-selection-matrix.md) |
| **Large LLM / VLM pretraining** | **MaxText** / **Levanter**, **Cloud Pathways GA**, **Shardy** / `AxisType.Explicit`, **Orbax v1** (OCDBT), **Grain**, Optax Muon/Shampoo, **TPU 8t** / Ironwood (`TP=2`) | `jax-training-stack`, `jax-core-sharding` | [Matrix](references/stack-selection-matrix.md) |
| **Video / image diffusion** | **MaxDiffusion** (2D Ulysses+Ring CP, Tokamax Ring Attention, SenCache/MagCache; **Ulysses CP + BF16** for `batch=1`) | `jax-training-stack`, `jax-kernels-perf` | [Matrix](references/stack-selection-matrix.md) |
| **Post-training / RL / Agentic RL** | **Tunix** (SFT, Qwix LoRA/QLoRA, GRPO/GSPO, Agentic RL), **Cloud Pathways GA**, **`TPU Sync`**, **`llm-d 1.0`** time-slicing, **GKE Agent Sandbox GA**, **OpenRL** | `jax-training-stack`, `jax-serving-interop` | [Matrix](references/stack-selection-matrix.md) |
| **Research / lightweight models** | **Bonsai** (`jax-ml/bonsai` NNX), **Equinox**, **Penzai/Treescope**, **Chex** | `jax-training-stack` | [Matrix](references/stack-selection-matrix.md) |
| **SciML / differentiable physics** | **Equinox**, **Diffrax**, **Optimistix**, **Lineax**, **jaxtyping**, **NumPyro** / **BlackJAX**, **MuJoCo MJX** / **Brax**, **NetKet**, **OTT-JAX** | `jax-training-stack`, `jax-core-sharding` | [Matrix](references/stack-selection-matrix.md) |
| **Custom kernels / quantization** | **Tokamax**, **Qwix** (`0.1.9`; training-only **Stochastic Rounding**, `NVFP4BlockScaling`), **`jax.pallas`**, **CuTe DSL**, **`jax.ffi`** | `jax-kernels-perf` | [Matrix](references/stack-selection-matrix.md) |
| **LLM production & fleet serving** | **`llm-d 1.0`** (`GKE Inference Gateway`, `DisaggregatedSet`), **`TPU Sync`**, **vLLM-JAX** / **SGLang-JAX** (or `*-TorchTPU`), **TPU 8i / `8i Max` / `8tx`** | `jax-serving-interop` | [Matrix](references/stack-selection-matrix.md) |
| **Native Python-free serving** | **`jax.export`** (StableHLO VHLO), **XLA Serving Engine (`XSE` / NSE)** + Orbax/TensorStore, **Direct PJRT C API** (C++/Rust/Go), **IREE** | `jax-serving-interop` | [Matrix](references/stack-selection-matrix.md) |
| **Edge / on-device deployment** | **Qwix ODML + `ai_edge_jax` -> LiteRT (`ML Drift`) / LiteRT-LM** + **AI Edge Portal**, or **`jax.export` -> IREE** (`.vmfb`) | `jax-serving-interop`, `jax-kernels-perf` | [Matrix](references/stack-selection-matrix.md) |
| **PyTorch / HF interop** | **`TorchTPU` OSS** (`device_map="tpu"`, `TorchTitan`, `vLLM-TorchTPU`), **`torchax`** (staged port), **Safetensors** (`Orbax v1`), **EasyDeL**, **Bonsai**, **Keras 3** | `jax-serving-interop` | [Matrix](references/stack-selection-matrix.md) |
| **Profiling & bottleneck triage** | **XProf** (<1% TPU overhead), **Ray on GKE + Managed XProf**, **NVIDIA JAX-Toolbox** (CUDA 12.9-13.x, PGLE, NVFP4) | `jax-kernels-perf` | [Freshness](references/doc-freshness-sources.md) |
| **Legacy code modernization** | `scripts/audit_jax_project.py` + **Multi-Agent TF-to-JAX Playbook** or staged `TorchTPU`/`torchax` porting | `jax-advisor`, then spoke | [Migration](references/deprecation-migration-map.md) |

## 4. Engineering Principles (`J-*` Rules)

Full definitions and runnable patterns live in [references/jax-engineering-principles.md](references/jax-engineering-principles.md):

- **Golden Rule (`must` vs `should`)**: **`must`** rules protect trace-time soundness, removed APIs, silent resharding, precision drift, and async dispatch; **`should`** rules are strong defaults adapted to profiler evidence and local context. Apply spirit over letter—never run unsolicited repo-wide rewrites during surgical bug fixes.
- **Architecture & Boundaries**: `J-JAX-SHAPED` (separate domain math from Python loops, hidden state, or global RNG), `J-SINGLE-PATH` (one canonical path; retire `nnx.bridge`/`torchax` seams), `J-FFI-BOUNDARY` (compute in JAX/core; `jax.ffi`/PJRT/XSE glue only translates buffers and status), `J-STRONG-TYPES` (typed PyTrees, outermost `@jax.jit` above `@jaxtyped`, `jax.eval_shape`, `AxisType.Explicit`).
- **Execution, Testing & Docs**: `J-DOCUMENTED-MAGIC` (comment why `XLA_FLAGS`, Pallas tiles, mesh axes, and epsilons were chosen and what breaks), `J-SANS-IO-STEP` (pure step math outside Grain/Orbax/logging I/O; test distributed logic on CPU), `J-INVARIANT-TESTS` (sharding parity, `check_grads`, `jax.export` round-trips, `assert_max_traces`—never tautologies), `J-PROFILE-FIRST` (XProf/`nsys-jax` before dropping levels), `J-ASYNC-HOTPATH` (no `.item()`, `float()`, `np.asarray()`, `block_until_ready()`, or `print()` in `@jit` loops), `J-NO-META-DOCS` & `J-CONCISE-DOCS` (end-state contracts, ~15-word lead summaries).

## 5. Critical Packaging Guardrail

**Do NOT `pip install jax-ai-stack`.** That PyPI metapackage is frozen at `2025.10.28` (`jax==0.8.0`, `flax==0.12.0`). Pin individual packages for **JAX 0.12.x** and **Orbax v1**:

```bash
pip install "jax>=0.12.1" "flax>=0.12.12" "optax>=0.2.9" "orbax-checkpoint>=0.11.40" "grain>=0.2.18"
# Optional stack packages: "qwix>=0.1.9" "google-tunix>=0.1.8"
```

## 6. Never Recommend for New Projects

Flag these immediately and route legacy code through [Migration Map](references/deprecation-migration-map.md):

- **HF `transformers` `Flax*` classes**: Removed in v5 -> Safetensors into Bonsai / MaxText / EasyDeL / Keras 3, or **`TorchTPU` OSS** / `torchax`.
- **JetStream**: Archived read-only (Feb 1, 2026) -> **vLLM-JAX** / **SGLang-JAX** with **`llm-d 1.0` + `TPU Sync`**.
- **JAXopt**: EOL -> **Optax** (`0.2.9`) or **Optimistix**.
- **Flax Linen & Haiku (`dm-haiku`)**: Maintenance mode -> **Flax NNX** (temporary `nnx.bridge`) or **Equinox**.
- **Trax / Objax / Elegy / T5X / Pax / Praxis**: Legacy -> **Flax NNX / Equinox / Keras 3** and **MaxText**.
- **`jax2tf` -> TF Serving**: Legacy detour -> **XLA Serving Engine (`XSE` / NSE) + Orbax Serialization** or **Direct PJRT C API** (server); **Qwix ODML + LiteRT (`ML Drift`)** or **IREE** (edge).
- **GSPMD & `jax_use_shardy_partitioner`**: Retired / no-op -> **Shardy** is standard.
- **`jax.experimental.host_callback`**: Removed -> `jax.debug.callback` or `jax.experimental.io_callback`.
- **Legacy `jax.pmap` & `jax.experimental.{pallas,shard_map,export}`**: Use `jax.jit` + `NamedSharding` and top-level `jax.pallas`, `jax.shard_map`, `jax.export` (never archive `compiler_ir()`).
- **`jax.random.PRNGKey` & `register_custom_call_target`**: Use `jax.random.key` and `jax.ffi` (or **CuTe DSL**).

## 7. Objective JAX vs PyTorch Adoption Rubric

Cloud TPUs no longer force PyTorch rewrites after **`TorchTPU` OSS**:

- **Native JAX**: Best when TPU vertical integration (**v6e**, **v7 Ironwood** `TP=2`, **`8t`/`8i`/`8i Max`/`8tx`**), **Cloud Pathways GA** elasticity (N-1 snapshots, colocated sidecars, 3-layer Goodput) + **Orbax v1** (OCDBT) + **Grain**, or compiler-first SciML (**Equinox**, **Diffrax**, **Optimistix**, **NumPyro**, **MJX**) drive TCO and reliability.
- **`torchax` (staged port)**: Quick TPU bring-up via **`torchax` + Pallas Attention**, profiling with **XProf** to rewrite only bottlenecks to pure JAX (or loading `.safetensors` into **MaxText / Bonsai / EasyDeL / Keras 3**).
- **`TorchTPU` OSS (100% PyTorch on TPUs) & watchouts**: Stay pure PyTorch (`device_map="tpu"`, `TorchTitan` + SimpleFSDP at 52% MFU on 8,192 Ironwood, `vLLM-TorchTPU`, `SGLang-TorchTPU`, `VeRL`, `Ray`). **Watchouts**: `transformers` v5 delivers PyTorch-first weights, and dynamic control flow or CUDA-only C++ ops iterate faster in PyTorch unless bridged via `TorchTPU` or `torchax`.

## 8. Live Documentation & Anti-Staleness Protocol

Core JAX-stack Sphinx sites lack root `llms.txt` indexes. Verify APIs, versions, and flags via [scripts/fetch_jax_docs.py](scripts/fetch_jax_docs.py) and [Doc Freshness Sources](references/doc-freshness-sources.md):

```bash
python3 scripts/fetch_jax_docs.py --help
python3 scripts/fetch_jax_docs.py --list
python3 scripts/fetch_jax_docs.py --source nvidia-jax-toolbox --dry-run
python3 scripts/fetch_jax_docs.py --changelog jax --max-chars 6000
python3 scripts/fetch_jax_docs.py --pypi orbax-checkpoint
```
