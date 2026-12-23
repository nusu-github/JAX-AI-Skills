---
name: jax-advisor
description: "Routes and advises on the late-2026 JAX AI Stack (JAX 0.12.2+, Shardy, Flax NNX, Optax, Orbax v1 0.12.13+, Grain 0.2.19+, Cloud Pathways GA, MaxText, Tunix, TPU Sync, llm-d 1.1, TorchTPU, Pyrefly, Ruff). Use for architecture selection, Roofline/scaling math, ecosystem navigation, legacy JAX/TF migration audits, JAX vs PyTorch/TorchTPU tradeoffs, typing/linting/testing setup, or live doc lookup. Do NOT use for deep implementation; delegate to jax-core-sharding (Shardy, shard_map, VJP/saveable_args, Refs), jax-training-stack (NNX, Optax, Orbax, Grain, Pathways, MaxText, Tunix, jax-llm-examples), jax-kernels-perf (Pallas, executor.jit, CuTe DSL, Tokamax, Qwix, XProf), jax-serving-interop (vLLM-JAX, TPU Sync, llm-d, XSE, LiteRT/ML Drift, torchax/TorchTPU), or jax-testing-debugging (pytest CPU meshes, checkify, Pallas interpret, re-trace profiling, benchmarking), and never for non-JAX/general Python tasks."
license: Apache-2.0
---

# JAX AI Stack Advisor (Late-2026 Hub)

Entry point for designing JAX AI architectures, selecting active 2026 libraries, configuring `Pyrefly` + `Ruff` + `jaxtyping` tooling, auditing legacy JAX/Flax/TF codebases, weighing JAX vs PyTorch tradeoffs, and routing deep work to spoke skills.

## 1. Quick-Start Workflow

1. **Inspect dependencies & imports**: Check `pyproject.toml`, `requirements*.txt`, `setup.cfg`, and `jax`/`flax`/`transformers`/`optax`/`orbax` imports.
2. **Audit existing codebases**: Run `python3 scripts/audit_jax_project.py /path/to/repo --json` from this skill directory (`--help` for options; see [scripts/audit_jax_project.py](scripts/audit_jax_project.py) and [Migration Map](references/deprecation-migration-map.md)).
3. **Select stack & apply principles**: Match the workload in the [Need-to-Stack Routing Table](#3-need-to-stack-routing-table) (deep specs in [Stack Matrix](references/stack-selection-matrix.md)) and follow [Engineering Principles](references/jax-engineering-principles.md) (`J-*` rules).
4. **Delegate deep implementation to a spoke skill**:
   - `jax-core-sharding`: `jax.jit` (`compiler_options`), Shardy, `AxisType.Explicit` (`unreduced`/`reduced`), `jax.shard_map`, `jax.vjp` (`saveable_args`), `jax.fwd_and_bwd`, `jax.avals`, `memory_kind="pinned_host"`, `copy_to_host_async`, `jax.new_ref`, experimental `hijax.HiPrim`, `live_devices`/`thread_guard` (`3.14t`), typed PRNGs, `Pyrefly`/`Ruff`/`jaxtyping`.
   - `jax-training-stack`: Flax NNX, Equinox, Optax, Orbax v1 (`0.12.13+`), Grain (`0.2.19+`), Cloud Pathways GA, MaxText, `jax-llm-examples`, `scaling-book`, MaxDiffusion, Bonsai, Tunix, SciML.
   - `jax-kernels-perf`: XProf / Managed XProf, JAX-Toolbox, Tokamax, Qwix (`0.1.10+`, Stochastic Rounding), `jax.pallas` (`pallas.jax.dev`), `@executor.jit` Schedule Mode, `dot_general_ext`, CuTe DSL, `jax.ffi`.
   - `jax-serving-interop`: `jax.export`, `TPU Sync` (`jaxlib` ABI lock), `llm-d 1.1`, `vLLM-JAX`/`vllm-torchtpu`, `SGLang-JAX`, `XSE` (`xla-saved-model`), Direct PJRT C API, LiteRT (`ML Drift`), IREE, Safetensors, `TorchTPU` (`torch_tpu`)/`torchax`, Keras 3.
   - `jax-testing-debugging`: `pytest`/`conftest.py` virtual CPU meshes (`jax_num_cpu_devices`), strict guard fixtures, `check_grads` (`x64`), `Hypothesis`, `checkify`, Pallas `interpret=True`, Orbax/Grain resume parity, `eqn_count_pprof` re-trace diagnosis, and disciplined microbenchmarking.
5. **Verify fast-moving APIs & flags**: Run [scripts/fetch_jax_docs.py](scripts/fetch_jax_docs.py) (`--help`) and check [Doc Freshness](references/doc-freshness-sources.md) and [Portable Templates](references/portable-routing-templates.md).

## 2. Three Structural Shifts & Continuum of Abstraction

1. **Consolidated JAX AI Stack**: **TensorFlow 2.21+** entered maintenance-only mode (Mar 2026); Google recommends **JAX, Keras 3, and PyTorch** for new generative AI under [jaxstack.ai](https://jaxstack.ai/) and `jax-ml/jax`.
2. **JAX 0.12.2 Compiler & Kernel Stack (Python 3.12–3.14 / `3.14t`)**: Runs on MLIR **Shardy** (retiring GSPMD/`jax_use_shardy_partitioner`), promotes `jax.pallas` (`pallas.ops` stays under `experimental`), `jax.shard_map`, `jax.export`, and `jax.executor` (`@executor.jit` GPU Schedule Mode) to top-level, removes `pallas.triton`/`jaxlib.triton`, `pmap` helpers (`device_put_sharded`/`replicated`, `PmapSharding`), and mandatory `scipy` (`ml_dtypes>=0.7.0`, TPU `eigh` >256 fix), and adds **Explicit Sharding** (`AxisType.Explicit`, `unreduced`/`reduced`), **`jax.avals`**, **`jax.vjp` (`saveable_args`)** & **`jax.fwd_and_bwd`**, `compiler_options` (`CompilerEffortLevel`), `jax_allowed_constants_max_bytes`, `pinned_host` / **`copy_to_host_async`**, **`jax.new_ref`**, **`dot_general_ext`** (no AD/`vmap`; wrap via Qwix/`custom_vjp`), `thread_guard`, and **CuTe DSL**.
3. **HF `transformers` v5 Flax Removal & `TorchTPU` OSS**: `transformers` v5 (Dec 2025) removed `Flax*` and `TF*` classes; load **Safetensors** directly into **MaxText / MaxDiffusion / Bonsai / `jax-llm-examples` / EasyDeL / Keras 3**, or run PyTorch code via **`TorchTPU` OSS (`torch_tpu`, replacing deprecated `torch_xla`)** / **`torchax`**.

Stay at the highest abstraction that meets throughput targets, dropping down only at profiler-verified bottlenecks:

| Abstraction Level | Technology Layer | Role & When to Drop Down |
| :--- | :--- | :--- |
| **High (Default)** | **JAX + XLA / Shardy** | Global array math + sharding specs; XLA fuses ops and Shardy distributes automatically. |
| **Mid (Drop-in)** | **Tokamax / Qwix** | Autotuned kernels (Attention, MoE, TopK) and regex quantization without model rewrites. |
| **Low (Hardware-Direct)** | **`jax.pallas` / `@executor.jit` / CuTe DSL / `jax.ffi`** | Explicit TPU VMEM tiling, multi-stream GPU overlap, Hopper/Blackwell shared memory, or C++/CUDA FFI. |

## 3. Need-to-Stack Routing Table

| Workload | Recommended 2026 Stack | Target Spoke Skill | Reference |
| :--- | :--- | :--- | :--- |
| **Custom single/multi-GPU models** | `jax>=0.12.2`, `flax.nnx` or `equinox`, `optax`, `orbax-checkpoint>=0.12.13`, `grain>=0.2.19`, Shardy, `jax.random.key`, `Pyrefly` + `Ruff` + `jaxtyping` | `jax-core-sharding`, `jax-training-stack` | [Matrix](references/stack-selection-matrix.md) |
| **Large LLM / VLM pretraining** | **MaxText** / **Levanter**, **`scaling-book`** + **`tpu-codesign`**, **Cloud Pathways GA**, **Shardy** / `AxisType.Explicit`, **Orbax v1** (OCDBT), **Grain**, **Metrax**, Optax Muon/Shampoo, **TPU v5p / 7x (`TP=2`)** / **TPU 8t (FP4)** | `jax-training-stack`, `jax-core-sharding` | [Matrix](references/stack-selection-matrix.md) |
| **Video / image diffusion** | **MaxDiffusion** (2D Ulysses+Ring CP, Tokamax Ring Attention, SenCache/MagCache; **Ulysses CP + BF16** for `batch=1`) | `jax-training-stack`, `jax-kernels-perf` | [Matrix](references/stack-selection-matrix.md) |
| **Post-training / RL / Agentic RL** | **Tunix** (SFT, Qwix LoRA/QLoRA, GRPO/GSPO, Agentic RL), **Cloud Pathways GA**, **`TPU Sync`**, **`llm-d 1.1`** time-slicing, **GKE Agent Sandbox GA**, **OpenRL** | `jax-training-stack`, `jax-serving-interop` | [Matrix](references/stack-selection-matrix.md) |
| **Research / pure-JAX reference models** | **Bonsai** (`jax-ml/bonsai` NNX), **`jax-llm-examples`**, **Simply**, **Gemma**, **Equinox**, **Treescope** (`penzai` archived), **Chex**, **`Pyrefly`** (or `Pyright` / `ty`) | `jax-training-stack` | [Matrix](references/stack-selection-matrix.md) |
| **SciML / differentiable physics** | **Equinox**, **Diffrax**, **Optimistix**, **Lineax**, **jaxtyping** + **Pyright**, **NumPyro** / **BlackJAX**, **MuJoCo MJX** / **Brax**, **NetKet**, **OTT-JAX** | `jax-training-stack`, `jax-core-sharding` | [Matrix](references/stack-selection-matrix.md) |
| **Custom kernels / quantization** | **Tokamax** (`0.0.19+`), **Qwix** (`0.1.10+`; `QtProvider` QAT/QT, training-only **SR**, `NVFP4`), **TransformerEngine** (`transformer_engine.jax`), **`jax.pallas`**, **`@executor.jit`**, **CuTe DSL**, **Warp** (`wp.jax_kernel`), **`jax.ffi`** | `jax-kernels-perf` | [Matrix](references/stack-selection-matrix.md) |
| **LLM production & fleet serving** | **`llm-d 1.1`** (`GKE Inference Gateway`, E/P/D `DisaggregatedSet`, multi-cluster/QoS), **`TPU Sync`** (`0.1.1+`), **vLLM-JAX** / **SGLang-JAX** (or `*-TorchTPU`), **TPU v5p/7x / 8i (CAE) / `8i Max` / `8tx`** | `jax-serving-interop` | [Matrix](references/stack-selection-matrix.md) |
| **Native Python-free serving** | **`jax.export`** (StableHLO VHLO), **XLA Serving Engine (`XSE` / `xla-saved-model`)** + Orbax/TensorStore, **Direct PJRT C API** (C++/Rust/Go), **IREE** | `jax-serving-interop` | [Matrix](references/stack-selection-matrix.md) |
| **Edge / on-device deployment** | **`jax.export` -> IREE** (`.vmfb`), or **`jax2tf` + `litert-quantizer`/`LiteRT-CLI` -> LiteRT (`ML Drift`) / LiteRT-LM** (`ai-edge-jax` not on PyPI) | `jax-serving-interop`, `jax-kernels-perf` | [Matrix](references/stack-selection-matrix.md) |
| **PyTorch / HF interop** | **`TorchTPU` OSS** (`torch_tpu`, `device_map="tpu"`, `TorchTitan`, `vLLM-TorchTPU`), **`torchax`** (staged port), **Safetensors** (`Orbax v1`), **EasyDeL**, **Bonsai**, **Keras 3 / KerasHub** | `jax-serving-interop` | [Matrix](references/stack-selection-matrix.md) |
| **Testing, JIT debugging & benchmarking** | `pytest` (`jax_num_cpu_devices=8`, strict guards), **Chex**, **Hypothesis**, `check_grads` (`x64`), **`checkify`**, Pallas `interpret=True`, `JAX_EXPLAIN_CACHE_MISSES=1`, `eqn_count_pprof` | `jax-testing-debugging` | [Principles](references/jax-engineering-principles.md) |
| **Profiling & bottleneck triage** | **XProf** (<1% TPU overhead), **Ray on GKE + Managed XProf**, **NVIDIA JAX-Toolbox** (CUDA 12.9-13.x, PGLE, NVFP4) | `jax-kernels-perf` | [Freshness](references/doc-freshness-sources.md) |
| **Legacy code modernization** | `scripts/audit_jax_project.py` + **Multi-Agent TF-to-JAX Playbook** or staged `TorchTPU`/`torchax` porting | `jax-advisor`, then spoke | [Migration](references/deprecation-migration-map.md) |

## 4. Engineering Principles (`J-*` Rules)

Full definitions and runnable patterns live in [references/jax-engineering-principles.md](references/jax-engineering-principles.md):

- **Golden Rule (`must` vs `should`)**: **`must`** rules protect trace-time soundness, removed APIs, silent resharding, precision drift, and async dispatch; **`should`** rules are strong defaults adapted to profiler evidence and local context. Apply spirit over letter—never run unsolicited repo-wide rewrites during surgical bug fixes.
- **Architecture, Types & Lint (`J-JAX-SHAPED`, `J-SINGLE-PATH`, `J-FFI-BOUNDARY`, `J-STRONG-TYPES`)**: Separate domain math from Python loops/hidden state/global RNG (keep non-branch/shape scalar `float`s traced); retire `nnx.bridge`/`torchax` seams; keep compute out of `jax.ffi`/PJRT/XSE glue; pair **`Pyrefly`** (non-SemVer; experimental `@static_jaxtyping` via `pyrefly-shape-extensions`, `from shape_extensions import static_jaxtyping`; **`Pyright`** for Equinox/SciML, **`ty`** for Astral) with **`jaxtyping` + `beartype`** (`pytest --jaxtyping-packages` or outermost `@jax.jit` above `@jaxtyped`, never `from __future__ import annotations`), **`Ruff`** (`select=["E","F","I","UP","B"]`, `ignore=["F722","E731","E741"]`, `" dim"` for 1D shapes), `jax.eval_shape`, and `AxisType.Explicit`.
- **Execution, Testing & Docs (`J-DOCUMENTED-MAGIC`, `J-SANS-IO-STEP`, `J-INVARIANT-TESTS`, `J-PROFILE-FIRST`, `J-ASYNC-HOTPATH`, `J-NO-META-DOCS`, `J-CONCISE-DOCS`)**: Document hardware/compiler constants; separate pure step math from Grain/Orbax/logging I/O and test sharding on virtual CPU meshes (`jax_num_cpu_devices`); test invariants (sharding parity, `check_grads` in `x64`, `jax.export` round-trips, `assert_max_traces`, `checkify`, Pallas `interpret=True`); profile before dropping levels; ban `.item()`/`float()`/`np.asarray()`/`block_until_ready()`/`print()` inside `@jit`; write concise end-state docs.

## 5. Critical Packaging Guardrail

**Do NOT `pip install jax-ai-stack`.** That PyPI metapackage is frozen at `2025.10.28` (`jax==0.8.0`). Pin individual packages for **JAX 0.12.2+** (Python `3.12–3.14`) and **Orbax v1 (`0.12.13+`)** — **exception (`DEPS-007`)**: PyPI `flax==0.12.12` crashes with `ImportError` (`_registry`) under `jax>=0.12.2`, so pair `flax==0.12.12` with `jax==0.12.1` + `jaxlib==0.12.1` until `flax>=0.12.13` (or `google/flax` Git `main`):

```bash
pip install "jax>=0.12.2" "ml-dtypes>=0.7.0" "flax>=0.12.12" "optax>=0.2.9" "orbax-checkpoint>=0.12.13" "grain>=0.2.19"
# With PyPI flax==0.12.12 pin "jax==0.12.1" "jaxlib==0.12.1"; optional: "qwix>=0.1.10" "google-tunix>=0.1.8" "pyrefly>=1.5" "ruff>=0.17" "jaxtyping>=0.3.11" "beartype>=0.23"
# Declare `scipy` explicitly if importing `scipy` or `jax.experimental.sparse.linalg`; xla-saved-model==0.0.13 [test] pins jax<0.12.2.
```

## 6. Never Recommend for New Projects

Flag these immediately and route legacy code through [Migration Map](references/deprecation-migration-map.md):

- **HF `transformers` `Flax*` classes**: Removed in v5 -> Safetensors into Bonsai / MaxText / `jax-llm-examples` / EasyDeL / Keras 3, or **`TorchTPU` OSS (`torch_tpu`)** / `torchax`.
- **JetStream**: Archived read-only (Feb 1, 2026) -> **vLLM-JAX** / **SGLang-JAX** with **`llm-d 1.1` + `TPU Sync`**.
- **JAXopt & `pytype`**: Both EOL / archived (`pytype` archived Mar 2026, Python `<=3.12`) -> **Optax** (`0.2.9`) / **Optimistix**, and **`Pyrefly`** (default) / **`Pyright`** / **`ty`** + **`jaxtyping`**.
- **`PyTorch/XLA` (`torch_xla`) on Cloud TPU**: Officially deprecated (Oct 2026) -> **`TorchTPU` OSS (`torch_tpu`)**, **`torchax`**, or **Native JAX**.
- **Flax Linen, Haiku (`dm-haiku`), Trax, Objax, Elegy, T5X, Pax, Praxis**: Legacy/maintenance -> **Flax NNX / Equinox / Keras 3** and **MaxText**.
- **`jax2tf` -> TF Serving**: Legacy detour -> **XLA Serving Engine (`XSE` / `xla-saved-model`) + Orbax Serialization** or **Direct PJRT C API** (server); **Qwix ODML + LiteRT (`ML Drift`)** or **IREE** (edge).
- **GSPMD & removed flags (`jax_use_shardy_partitioner`, `jax_use_simplified_jaxpr_constants`, `jax_accurate_default_erfc`)**: Retired / removed -> **Shardy** is standard; use `jax_embedded_constants_max_bytes=-1` to embed constants.
- **Removed `pallas.triton` / `jaxlib.triton` & `jax.experimental.host_callback`**: Removed in JAX 0.12.x -> **`jax.pallas.mosaic_gpu`** (or `jax_triton`) and `jax.debug.callback` / `jax.experimental.io_callback`.
- **Legacy `jax.pmap`, `device_put_sharded`/`replicated`/`PmapSharding`, `SingleDeviceSharding`, `with mesh:`, `psend`/`precv`, & `jax.experimental.{pallas,shard_map,export,thunky}`**: Use `jax.jit` + `NamedSharding` / `make_single_device_sharding`, `with jax.set_mesh(mesh):`, and top-level `jax.pallas`, `jax.shard_map`, `jax.export`, `jax.executor`.
- **`jax.random.PRNGKey`, `register_custom_call_target`, `warp.jax_experimental`, `qr(mode="full")`, high-dim `jnp.dot`, `aqtp`, `xpk`, `tpu-raiden-*`, `ai-edge-torch`, `ai-edge-quantizer`, `ai-edge-jax`**: Use `jax.random.key`, `jax.ffi`/`wp.jax_kernel`/CuTe DSL, `mode="reduced"`, `tensordot`/`matmul`, `qwix`, Cluster Toolkit, `tpu-sync-jax`, `litert-torch`, `litert-quantizer`, IREE/`jax2tf`.

## 7. Objective JAX vs PyTorch Adoption Rubric

Cloud TPUs no longer force PyTorch rewrites after **`TorchTPU` OSS (`google-pytorch/torch_tpu`)**:

- **Native JAX**: Best when TPU vertical integration (**`v5e`/`v5p`/`v6e`**, **TPU7x Ironwood** `TP=2`, **`8t`/`8i`/`8i Max`/`8tx`**), **Cloud Pathways GA** elasticity (N-1 snapshots, colocated sidecars, 3-layer Goodput) + **Orbax v1 (`0.12.13+`)** + **Grain**, or compiler-first SciML (**Equinox**, **Diffrax**, **Optimistix**, **NumPyro**, **MJX**) drive TCO and reliability.
- **`torchax` (staged port)**: Quick TPU bring-up via **`torchax` + Pallas Attention**, profiling with **XProf** to rewrite only bottlenecks to JAX (or loading `.safetensors` into **MaxText / Bonsai / EasyDeL / Keras 3**).
- **`TorchTPU` OSS (100% PyTorch on TPUs, replacing `torch_xla`)**: Stay pure PyTorch (`pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu`, `torch.device("tpu")`, `device_map="tpu"`, `TorchTitan`, `TorchRec`, `vLLM-TorchTPU`, `SGLang-TorchTPU`, `VeRL`, `Ray`, `tpu-agent-suite`) when `transformers` v5 PyTorch weights or dynamic control flow/C++ ops dominate.

## 8. Live Documentation & Anti-Staleness Protocol

Core JAX-stack Sphinx sites lack root `llms.txt` indexes. Verify APIs, versions, and flags via [scripts/fetch_jax_docs.py](scripts/fetch_jax_docs.py) and [Doc Freshness Sources](references/doc-freshness-sources.md):

```bash
python3 scripts/fetch_jax_docs.py --help
python3 scripts/fetch_jax_docs.py --list
python3 scripts/fetch_jax_docs.py --source nvidia-jax-toolbox --dry-run
python3 scripts/fetch_jax_docs.py --changelog jax --max-chars 6000
python3 scripts/fetch_jax_docs.py --pypi orbax-checkpoint
```
