---
name: jax-advisor
description: "Routes and advises on the late-2026 JAX AI Stack (JAX 0.12.1+, Shardy, Flax NNX, Optax, Orbax v1, Grain, Pallas, Tokamax, Qwix, MaxText, Tunix, vLLM-JAX). Use for architecture selection, ecosystem navigation, legacy JAX/Flax/TF migration audits, JAX vs PyTorch tradeoffs, or live doc lookup. Do NOT use for deep implementation after stack selection; delegate to jax-core-sharding (Shardy, shard_map, Refs), jax-training-stack (NNX, Optax, Orbax, Grain, MaxText, Tunix), jax-kernels-perf (Pallas, CuTe DSL, Tokamax, Qwix, XProf), or jax-serving-interop (vLLM-JAX, NSE, Safetensors, torchax), and never use for PyTorch-only or general Python tasks."
license: Apache-2.0
---

# JAX AI Stack Advisor (Late-2026 Hub)

Use this skill as the entry point for designing JAX AI architectures, selecting active 2026 libraries, auditing legacy JAX/Flax/TensorFlow codebases, weighing JAX vs PyTorch tradeoffs, and routing implementation tasks to specialized spoke skills.

## 1. Quick-Start Workflow

1. **Inspect dependencies and imports**: Check `pyproject.toml`, `requirements*.txt`, `setup.cfg`, and existing `jax` / `flax` / `transformers` / `optax` / `orbax` imports.
2. **Audit existing codebases**: Run the local static scanner (relative to this skill directory) before proposing changes:
   ```bash
   python3 scripts/audit_jax_project.py --help
   python3 scripts/audit_jax_project.py /path/to/repo --json
   ```
   See [scripts/audit_jax_project.py](scripts/audit_jax_project.py) and [references/deprecation-migration-map.md](references/deprecation-migration-map.md) for rule definitions.
3. **Select the stack**: Match the workload in the [Need-to-Stack Routing Table](#3-need-to-stack-routing-table) and deepen hardware/ecosystem evaluation with [references/stack-selection-matrix.md](references/stack-selection-matrix.md).
4. **Delegate deep implementation to a spoke skill**:
   - `jax-core-sharding`: `jax.jit`, Shardy, `NamedSharding`, `AxisType.Explicit`, `jax.shard_map`, `jax.new_ref` / `jax.ref`, callbacks, `HiJAX`, typed PRNGs.
   - `jax-training-stack`: Flax NNX, Equinox, Optax, Orbax v1, Grain, Pathways, MaxText, MaxDiffusion, Bonsai, Tunix, SciML stack.
   - `jax-kernels-perf`: XProf, NVIDIA JAX-Toolbox, Tokamax, Qwix, `jax.pallas` (Mosaic TPU/GPU, Triton, Fuser), CuTe DSL, `jax.ffi`.
   - `jax-serving-interop`: `jax.export` (StableHLO), `vLLM-JAX`, `SGLang-JAX`, XLA Serving Engine (`XSE` / NSE), direct PJRT C API (C++/Rust/Go), Qwix ODML + LiteRT/LiteRT-LM, IREE, Safetensors, `torchax`, Keras 3.
5. **Verify fast-moving APIs and flags**: Run [scripts/fetch_jax_docs.py](scripts/fetch_jax_docs.py) (`python3 scripts/fetch_jax_docs.py --help`) and consult [references/doc-freshness-sources.md](references/doc-freshness-sources.md).

## 2. Three Structural Shifts (2025-2026) & Continuum of Abstraction

1. **Official Stack Consolidated on JAX AI Stack**: In **March 2026**, **TensorFlow 2.21** entered security/bug-fix-only maintenance mode. Google recommends **JAX, Keras 3, and PyTorch** for new generative AI, organizing JAX around composable libraries under [jaxstack.ai](https://jaxstack.ai/) and the independent `jax-ml/jax` GitHub organization.
2. **JAX 0.12.x Compiler, Parallelism & Kernel Transition**: **JAX / jaxlib 0.12.1** (Nov 18, 2026; Python 3.11-3.14) runs on MLIR **Shardy** (retiring GSPMD and `jax_use_shardy_partitioner`), promotes `jax.pallas` and `jax.shard_map` to top-level, adds **Explicit Sharding** (`AxisType.Explicit`, `jax.typeof(x).sharding`) and **Mutable Refs** (`jax.new_ref` / `jax.ref`), and integrates **NVIDIA CuTe DSL** (`cutlass.jax.cutlass_call`, CUTLASS 4.4+, CUDA 12.9-13.x).
3. **HF `transformers` v5 Flax Removal**: In **December 2025**, `transformers` v5 removed all `Flax*` (and `TF*`) model classes. The JAX ecosystem shifted to direct **Safetensors** loading paired with **MaxText / MaxDiffusion**, **Bonsai** (`jax-ml/bonsai`), **torchax**, **EasyDeL**, and **Keras 3**.

Stay at the highest abstraction that meets throughput targets, dropping down only at profiler-verified bottlenecks:

| Abstraction Level | Technology Layer | Role & When to Drop Down |
| :--- | :--- | :--- |
| **High (Default)** | **JAX + XLA / Shardy** | NumPy-like global array code + sharding specs; XLA fuses ops and Shardy distributes automatically. |
| **Mid (Drop-in Acceleration)** | **Tokamax / Qwix** | Autotuned official kernels (Attention, MoE, TopK) and regex-intercepted quantization without model rewrites. |
| **Low (Hardware-Direct)** | **`jax.pallas` / CuTe DSL / `jax.ffi`** | Explicit TPU VMEM (TensorCore / SparseCore), GPU Shared Memory & tiling (Hopper/Blackwell), or C++/CUDA FFI. |

## 3. Need-to-Stack Routing Table

| Workload | Recommended 2026 Stack | Target Spoke Skill | Deep Reference |
| :--- | :--- | :--- | :--- |
| **Single-node / multi-GPU custom models** | `jax>=0.12.1`, `flax.nnx` (`0.12.12+`) or `equinox`, `optax` (`0.2.9`), `orbax-checkpoint` (`0.11.40+` v1), `grain` (`0.2.18+`), Shardy | `jax-core-sharding`, `jax-training-stack` | [references/stack-selection-matrix.md](references/stack-selection-matrix.md) |
| **Large LLM / VLM pretraining** | **MaxText** (or **Levanter**), **Pathways**, **Shardy** / `AxisType.Explicit`, **Orbax v1** (OCDBT), **Grain**, Optax Muon/Shampoo | `jax-training-stack`, `jax-core-sharding` | [references/stack-selection-matrix.md](references/stack-selection-matrix.md) |
| **Video / image diffusion** | **MaxDiffusion** (Flux.2-Klein, Wan 2.1/2.2, LTX-2, SDXL; 2D Ulysses+Ring CP, Tokamax Ring Attention, SenCache/MagCache) | `jax-training-stack`, `jax-kernels-perf` | [references/stack-selection-matrix.md](references/stack-selection-matrix.md) |
| **Post-training / RL / Agentic RL** | **Tunix** (`google-tunix>=0.1.8`: SFT, LoRA/QLoRA via Qwix, DPO, PPO, GRPO, GSPO, distillation, Agentic RL), **Pathways** | `jax-training-stack` | [references/stack-selection-matrix.md](references/stack-selection-matrix.md) |
| **Research / lightweight models** | **Bonsai** (`jax-ml/bonsai` NNX: Gemma 3, Qwen 3, Mamba-2, DINOv3), **Equinox**, **Penzai/Treescope**, **Chex** | `jax-training-stack` | [references/stack-selection-matrix.md](references/stack-selection-matrix.md) |
| **SciML / differentiable physics** | **Equinox**, **Diffrax**, **Optimistix**, **Lineax**, **jaxtyping**, **NumPyro** / **BlackJAX**, **MuJoCo MJX** / **Brax**, **NetKet**, **OTT-JAX** | `jax-training-stack`, `jax-core-sharding` | [references/stack-selection-matrix.md](references/stack-selection-matrix.md) |
| **Custom kernels / quantization** | **Tokamax**, **Qwix** (`0.1.9` PTQ/QAT/LoRA/FP8/INT4), **`jax.pallas`** (Mosaic TPU/GPU, Triton, Fuser), **CuTe DSL**, **`jax.ffi`** | `jax-kernels-perf` | [references/stack-selection-matrix.md](references/stack-selection-matrix.md) |
| **LLM production serving** | **vLLM-JAX** (`vllm-project/vllm-jax`, PagedAttention, Pallas Ragged Paged Attention) or **SGLang-JAX** | `jax-serving-interop` | [references/stack-selection-matrix.md](references/stack-selection-matrix.md) |
| **JAX export, StableHLO & Python-free native inference** | **`jax.export`** (StableHLO bytecode), **XLA Serving Engine (`XSE` / NSE)** + Orbax/TensorStore, **Direct PJRT C API** (C++/Rust/Go AOT `.pjrt` or StableHLO), **IREE** (`.vmfb`) | `jax-serving-interop` | [references/stack-selection-matrix.md](references/stack-selection-matrix.md) |
| **Edge / on-device deployment** | **Qwix ODML + `ai_edge_jax` -> LiteRT / LiteRT-LM**, or **`jax.export` (StableHLO) -> IREE** (Vulkan/Metal/RISC-V) | `jax-serving-interop`, `jax-kernels-perf` | [references/stack-selection-matrix.md](references/stack-selection-matrix.md) |
| **PyTorch / HF interop** | Direct **Safetensors** (`Orbax v1 CheckpointLayout`), **torchax**, **EasyDeL**, **Bonsai**, **Keras 3** | `jax-serving-interop` | [references/stack-selection-matrix.md](references/stack-selection-matrix.md) |
| **Profiling & bottleneck triage** | **XProf** (<1% TPU overhead: Trace, HLO Op/Graph, Memory, Roofline, Megascale), **NVIDIA JAX-Toolbox** (CUDA 12.9-13.x, PGLE, NVFP4) | `jax-kernels-perf` | [references/doc-freshness-sources.md](references/doc-freshness-sources.md) |
| **Legacy code modernization** | Run `scripts/audit_jax_project.py`, then migrate to JAX 0.12+, Shardy, Flax NNX, Optax/Optimistix, Orbax v1, `jax.export`, vLLM-JAX/XSE | `jax-advisor` first, then target spoke | [references/deprecation-migration-map.md](references/deprecation-migration-map.md) |

## 4. Critical Packaging Guardrail

**Do NOT use `pip install jax-ai-stack` for modern JAX environments.** The `jax-ai-stack` metapackage on PyPI is **frozen at `2025.10.28`** (`jax==0.8.0`, `flax==0.12.0`, `optax==0.2.6`, `grain==0.2.13`, `orbax-checkpoint==0.11.26`). Always install and pin individual libraries explicitly to reach **JAX 0.12.x (`0.12.1+`)** and **Orbax v1 (`0.11.40+`)**:

```bash
pip install "jax>=0.12.1" "flax>=0.12.12" "optax>=0.2.9" "orbax-checkpoint>=0.11.40" "grain>=0.2.18"
# Add optional stack packages explicitly: "qwix>=0.1.9" "google-tunix>=0.1.8"
```

## 5. Never Recommend for New Projects

Flag these immediately during reviews and route legacy code through [references/deprecation-migration-map.md](references/deprecation-migration-map.md):

- **HF `transformers` `Flax*` classes** (`FlaxAutoModel`, etc.): **Removed** in Transformers v5 (Dec 2025) -> load Safetensors directly with Bonsai / MaxText / EasyDeL / Keras 3, or run PyTorch code via `torchax`.
- **JetStream**: **Archived read-only** (Feb 1, 2026) -> use **vLLM-JAX** or **SGLang-JAX**.
- **JAXopt**: **EOL / unmaintained** -> use **Optax** (`0.2.9` L-BFGS/losses/projections) or **Optimistix**.
- **Flax Linen (`flax.linen`) & Haiku (`dm-haiku`)**: **Maintenance mode** -> use **Flax NNX** (`nnx.bridge` for incremental Linen migration) or **Equinox**.
- **Trax / Objax / Elegy** & **T5X / Pax / Praxis**: **Legacy / stalled** -> use **Flax NNX / Equinox / Keras 3** and **MaxText**.
- **`jax2tf` -> TF Serving**: **Legacy detour** (TF 2.21 in maintenance) -> use **XLA Serving Engine (XSE / NSE) + Orbax Serialization** or **Direct PJRT C API** (server), and **Qwix ODML + LiteRT / LiteRT-LM** or **IREE** (edge).
- **GSPMD & `jax_use_shardy_partitioner`**: **Retired / no-op** -> **Shardy** is the default partitioner.
- **`jax.experimental.host_callback`**: **Removed** -> use `jax.debug.callback` or `jax.experimental.io_callback`.
- **Legacy `jax.pmap`, `jax.experimental.pallas`, `jax.experimental.shard_map`, `jax.experimental.export`**: `pmap` unified onto `jit`+`shard_map` (0.9.2+); `jax.pallas`, `jax.shard_map`, and `jax.export` are top-level (never archive raw `jit().lower().compiler_ir()`).
- **`jax.random.PRNGKey` & legacy XLA custom calls**: Prefer typed `jax.random.key` and `jax.ffi` (or CuTe DSL on NVIDIA GPUs).

## 6. Objective JAX vs PyTorch Adoption Rubric

- **Choose JAX when**:
  - **Cloud TPU price/performance & TCO matter**: **TPU v6e (Trillium)**, **v7 Ironwood** (42.5 ExaFLOPS/Pod FP8, enhanced SparseCore), and **TPU 8t / 8i** (Apr 2026, FP4 up to 121 ExaFLOPS/Superpod, Virgo Network) deliver first-class XLA/Pallas/Shardy scaling.
  - **Mega-scale reliability & determinism are critical**: **Pathways** single-controller orchestration + **Orbax v1** (OCDBT, up to 3.5x faster save / 2x faster load vs PyTorch DCP) + **Grain** atomic iterator checkpointing enable preemption recovery and exact loss-spike replay.
  - **Compiler-first SciML & numerical research**: Pure functional `jit` / `grad` / `vmap` / `scan` compose seamlessly with **Equinox**, **Diffrax**, **Optimistix**, **NumPyro**, **BlackJAX**, and **MuJoCo MJX**.
- **Watchouts & when PyTorch (or `torchax`) fits better**:
  - **Governance & third-party model breadth**: Core JAX remains Google-anchored with fewer community model repos; **Transformers v5 Flax removal** means HF weights arrive PyTorch-first, requiring **Safetensors** loading into **MaxText / Bonsai / EasyDeL / Keras 3** or running PyTorch modules directly via **`torchax`**.
  - **Dynamic Python control flow or CUDA-only libraries**: Workloads with heavy per-step dynamic shapes/branching or deep third-party PyTorch C++ extensions remain faster to iterate in PyTorch unless compiled onto TPU/XLA through **`torchax`**.

## 7. Live Documentation & Anti-Staleness Protocol

Core JAX/Flax/Optax/Orbax/Grain/Qwix/Tunix Sphinx sites do **not** publish root `llms.txt` files. Never guess recent API signatures, PyPI versions, or TPU/GPU compiler flags from memory. Run the bundled doc fetcher and consult [references/doc-freshness-sources.md](references/doc-freshness-sources.md):

```bash
python3 scripts/fetch_jax_docs.py --help
python3 scripts/fetch_jax_docs.py --list
python3 scripts/fetch_jax_docs.py --source nvidia-jax-toolbox --dry-run
python3 scripts/fetch_jax_docs.py --changelog jax --max-chars 6000
python3 scripts/fetch_jax_docs.py --pypi orbax-checkpoint
```
