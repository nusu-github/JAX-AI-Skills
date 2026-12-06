# 2026 JAX AI Stack Selection Matrix

Detailed layer-by-layer reference for the late-2026 JAX ecosystem, hardware tradeoffs, vetted community libraries, and end-to-end reference architectures.

## 1. Packaging & Pinning Rule

Never depend on the `jax-ai-stack` PyPI metapackage (`2025.10.28`, frozen at `jax==0.8.0`, `flax==0.12.0`, `optax==0.2.6`, `grain==0.2.13`, `orbax-checkpoint==0.11.26`). Always declare explicit version floors:

```toml
# pyproject.toml (late-2026 baseline)
dependencies = [
  "jax>=0.12.1",
  "flax>=0.12.12",
  "optax>=0.2.9",
  "orbax-checkpoint>=0.11.40",
  "grain>=0.2.18",
]
```

## 2. Layer-by-Layer Official Stack (Late 2026)

### 2.1 Core & Training Foundations

| Component | Version / Status | Primary Role | Key 2026 Capabilities & Notes |
| :--- | :--- | :--- | :--- |
| **JAX / jaxlib** | `0.12.1` (Nov 18, 2026; Python 3.11-3.14) | Transformations, compiler interface, distributed arrays | **Shardy** default partitioner; top-level `jax.pallas` and `jax.shard_map`; **Explicit Sharding** (`AxisType.Explicit`, `jax.typeof(x).sharding`); **Mutable Refs** (`jax.new_ref` / `jax.ref`); typed `jax.random.key`; `jax.debug.callback` / `io_callback`; `jax.ffi`; experimental `HiJAX` (`HiType`, `HiPrim`). |
| **Flax NNX** | `flax>=0.12.12` | Official default NN framework | PyGraph object-oriented state handling ideal for LoRA, quantization, and parameter surgery; Treescope inspection; `flax.nnx.bridge` eases incremental migration from maintenance-only `flax.linen`. |
| **Optax** | `optax>=0.2.9` | Gradient processing & optimization | Declarative `optax.chain` (clipping, schedules, gradient accumulation); AdamW through **Muon** and **Shampoo**; absorbed L-BFGS, losses, and projections from retired **JAXopt**. |
| **Orbax** | `orbax-checkpoint>=0.11.40` (v1 API, arXiv:2605.23066) | Checkpointing & serialization | `orbax.checkpoint.v1`, TensorStore + **OCDBT**, async/multi-tier/emergency checkpointing; up to **3.5x faster save** and **2x faster load** vs PyTorch DCP; native **Safetensors** support via `CheckpointLayout`. |
| **Grain** | `grain>=0.2.18` (Jun 2026) | Deterministic data loading | Host-resident `MapDataset` / `IterDataset`; supports ArrayRecord, Bagz, Parquet, GCS, Prometheus telemetry; iterator state checkpoints atomically with Orbax for exact loss-spike replay/rewind. |

### 2.2 Infrastructure, Compilers, Runtimes & Hardware

- **OpenXLA & PJRT**: `JAX Graph -> StableHLO (+ Shardy) -> HLO -> LLO -> Machine Code`. PJRT plugin architecture (`pjrt_c_api.h`) abstracts Cloud TPU, NVIDIA GPU (CUDA 12.9-13.x), AMD ROCm, and Intel GPU, and enables direct Python-free C++/Rust/Go binaries.
- **StableHLO (`https://openxla.org/stablehlo`, `openxla/stablehlo`)**: Versioned MLIR opset (~100 specified ops, VHLO bytecode serialization, shape refinement, reference interpreter, `linalg`/`tosa` lowerings) providing **5-year backward / 2-year forward compatibility** for portable compiler targets (XLA, XSE, IREE, LiteRT). Combine with top-level **`jax.export`** (6-month backward / 3-week forward `jaxlib` compatibility when custom calls are present).
- **Pathways**: Google DeepMind single-controller distributed runtime managing tens to hundreds of thousands of chips across multi-pod/DCN boundaries from one Python client, providing automatic preemption recovery and Megascale XLA integration.

| Accelerator | Generation / Timeline | Peak / Key Capabilities | Best-Fit Workloads | Ecosystem Entry Point |
| :--- | :--- | :--- | :--- | :--- |
| **Cloud TPU v6e (Trillium)** | Current mainstream pod | High perf/dollar single-pod training & serving | Mid-scale pretraining, post-training, vision/diffusion, cost-sensitive serving | Cloud TPU docs + `jax>=0.12.1` + XProf |
| **Cloud TPU v7 (Ironwood)** | 2025+ | **42.5 ExaFLOPS/Pod (FP8)**, enhanced **SparseCore** | Frontier LLM/MoE pretraining, embedding/ragged workloads, RL rollouts | Pathways + MaxText / Tunix + Pallas (TensorCore/SparseCore) |
| **Cloud TPU 8t / 8i** | Announced Apr 2026 (Cloud Next) | **TPU 8t** (training-optimized) & **TPU 8i** (inference-optimized); **FP4**, up to **121 ExaFLOPS/Superpod**, **Virgo Network** | Mega-scale FP4/FP8 pretraining (`8t`) and high-throughput low-latency inference (`8i`) | Pathways + MaxText (`8t`) / vLLM-JAX or SGLang-JAX (`8i`) |
| **NVIDIA Hopper / Blackwell** | H100/H200, B200/GB200 | CUDA 12.9-13.x, FP8, Blackwell **NVFP4** training | Multi-node GPU training, PyTorch-adjacent teams, custom CUTLASS kernels | `NVIDIA/JAX-Toolbox`, CuTe DSL, Tokamax, Qwix |

### 2.3 Performance, Kernels, Quantization & Profiling

| Component | Abstraction Level | Primary Use Cases | Key Features |
| :--- | :--- | :--- | :--- |
| **XProf** (`openxla.org/xprof`) | Measurement (Always First) | Bottleneck discovery, memory/comms analysis | TPU hardware hooks with **< 1% overhead**; Trace Viewer, HLO Op Profile, Memory Viewer, Roofline Analysis, HLO Graph Viewer, Megascale stats. |
| **Tokamax** (`openxla/tokamax`) | Mid (Drop-in Kernels) | Attention, MoE, TopK bottlenecks | JAX/Pallas SOTA kernels: MoE Grouped MatMul, Token Scatter/Gather, Paged/Splash/Ring Attention, MLA, Gated DeltaNet, TopK, autotuning, regression suite; also exposes select PyTorch TPU APIs. |
| **Qwix** (`google/qwix`, `0.1.9`) | Mid (Op Interception) | Quantization without rewriting models | Regex `QuantizationRule` interception; PTQ, QAT (Fake Quant), LoRA/QLoRA, ODML (LiteRT); `int4`, `int8`, native `fp8`, `nf4`; auto-dispatches to Tokamax quantized kernels. *(Note: real-quantized backward-pass QT derives from AQT heritage.)* |
| **Pallas** (`jax.pallas`) | Low (Hardware-Direct) | Custom fused TPU/GPU kernels | Top-level in JAX 0.12.1; Mosaic TPU (TensorCore + SparseCore), Mosaic GPU / Triton, plus **Fuser API** to fuse surrounding ops into custom kernels. |
| **NVIDIA CuTe DSL** | Low (GPU-Direct) | Blackwell/Hopper custom kernels | `nvidia-cutlass-dsl` (CUTLASS 4.4+, CUDA 12.9-13.x); `cutlass.jax.cutlass_call` composes directly with `@jax.jit`, `jax.shard_map`, and `jax.export`. |
| **`jax.ffi`** | Low (External C++/CUDA) | Existing C++/CUDA kernel integration | Standard foreign-function interface replacing legacy XLA custom call registration. |

### 2.4 Official Application Frameworks

| Domain | Framework | Highlights |
| :--- | :--- | :--- |
| **LLM / VLM Pretraining** | **MaxText** (`AI-Hypercomputer/maxtext`) | Pure Python/JAX reference; Gemma 4 (26B MoE / 31B Dense), DeepSeek-V3 (Engram / mHC), Qwen3 / 3.8, Kimi-K2, Llama; Muon/MuonClip, NVFP4 (Blackwell), `lm-eval`, Tunix integration. |
| **Image & Video Diffusion** | **MaxDiffusion** (`AI-Hypercomputer/maxdiffusion`) | Flux / Flux.2-Klein, Wan 2.1 / Wan 2.2 (27B Dual-Expert DiT), LTX-2 Video, SDXL; 2D Ulysses+Ring context parallelism, Tokamax Ring Attention, SenCache/MagCache. |
| **Lightweight Research Models** | **Bonsai** (`jax-ml/bonsai`) | Hackable Flax NNX implementations (Gemma 3, Qwen 3, Mamba-2, DINOv3); primary research alternative after HF `transformers` v5 dropped Flax. |
| **Post-Training & RL** | **Tunix** (`google-tunix>=0.1.8`) | Decouples RL algorithms from Pathways infra; SFT, LoRA/QLoRA (Qwix), DPO, PPO, **GRPO, GSPO**, distillation, **Agentic RL** (multi-turn environments, tool use, async rollouts), Gemma 4, Splash Attention, MoE. |
| **LLM Serving** | **vLLM-JAX** / **SGLang-JAX** | `vllm-project/vllm-jax` (split Oct 2026 from `tpu-inference` alongside `vllm-torchtpu`) provides vLLM CLI/API, PagedAttention, Continuous Batching, Pallas Ragged Paged Attention; `sgl-project/sglang-jax` provides LMSYS-led JAX/TPU serving. *(JetStream archived Feb 1, 2026.)* |
| **Non-LLM / Unary Python-Free Serving** | **XLA Serving Engine (`XSE` / NSE) + Orbax Serialization** | `openxla/xla-serving` (open-sourced Nov 2026; evolved from Neptune Serving Engine): `xla-saved-model` exports **StableHLO** + **TensorStore** for Python-free C++ PJRT servers with dynamic batching and AOT. For standalone C++/Rust/Go binaries, use **Direct PJRT C API** (AOT `.pjrt` or StableHLO `PJRT_Client_Compile`). |
| **Edge / On-Device** | **Qwix ODML + LiteRT / LiteRT-LM**, **IREE** | Mobile/NPU/Web quantized `.tflite` via `ai_edge_jax` (**LiteRT / LiteRT-LM**), or `jax.export` StableHLO -> `iree-compile` `.vmfb` + C `iree-runtime` (**IREE**) for Vulkan/Metal/RISC-V. |

## 3. Vetted Active External Ecosystem (`awesome-jax` Verified)

| Category | Library | Recommended When |
| :--- | :--- | :--- |
| **SciML & Pure Functional NN** | **Equinox** (`patrick-kidger/equinox`) | Preferred alongside Flax NNX when callable PyTree modules and strict functional purity fit best (dominant in SciML and custom research). |
| **Differential Equations** | **Diffrax** | ODE, SDE, and CDE solvers inside `jit` / `grad` / `vmap`. |
| **Nonlinear & Linear Solvers** | **Optimistix**, **Lineax** | Root finding, least squares, nonlinear optimization, implicit differentiation (replaces EOL JAXopt), and linear solvers. |
| **Type & Shape Safety** | **jaxtyping** | Runtime and static shape/dtype array annotations (`Float[Array, "batch seq"]`). |
| **Open Science LLM** | **Levanter** (`marin-community/levanter`), **EasyDeL** | Named-tensor distributed LLM training via Haliax (**Levanter**); HF-compatible checkpoint ecosystem with Flax NNX training/serving (**EasyDeL**). |
| **Visualization & Testing** | **Penzai / Treescope**, **Chex** | Interactive tensor/PyTree inspection and surgery (**Penzai / Treescope**); unit-test assertions, fake devices, and dataclass checks (**Chex**). |
| **Multi-Backend & PyTorch Interop** | **Keras 3**, **torchax** | Cross-framework multi-host `keras.distribution` on JAX (**Keras 3**); running PyTorch model definitions on JAX/TPU with minimal edits (**torchax**). |
| **Probabilistic Programming** | **NumPyro**, **BlackJAX** | MCMC/HMC/VI Bayesian inference and composable sampling algorithms. |
| **Physics & Robotics RL** | **MuJoCo MJX**, **Brax** | Hardware-accelerated differentiable rigid-body simulation and massive parallel RL rollouts. |
| **Domain Physics & Geometry** | **NetKet**, **OTT-JAX** | Neural quantum states and computational optimal transport. |

## 4. Four End-to-End Reference Architectures

### Architecture A: Frontier LLM Pretraining & Agentic Post-Training (Cloud TPU)
- **Compute**: Cloud **TPU v7 Ironwood** or **TPU 8t** (training) + **TPU 8i** (inference), orchestrated by **Pathways**.
- **Training & Data**: **MaxText** -> **Grain** (`IterDataset` with GCS/ArrayRecord + atomic iterator checkpointing) -> **Optax** (`Muon` / `AdamW`) -> **Orbax v1** (async multi-tier OCDBT).
- **Post-Training**: **Tunix** (SFT, LoRA/QLoRA via **Qwix**, GRPO/GSPO, Agentic RL async rollouts).
- **Optimization & Serving**: Profile with **XProf** (<1% overhead) -> accelerate bottlenecks via **Tokamax** / `jax.pallas` -> serve via **vLLM-JAX** or **SGLang-JAX**.

### Architecture B: Multi-Node GPU Custom Model Training (NVIDIA Hopper / Blackwell)
- **Environment**: `NVIDIA/JAX-Toolbox` container (CUDA 12.9-13.x, NCCL, PGLE).
- **Model & Sharding**: **Flax NNX** (or **Equinox**) + **Shardy** with **Explicit Sharding** (`AxisType.Explicit`) and `jax.shard_map` where manual collectives are required; **Optax** + **Orbax v1** + **Grain**.
- **Kernels & Precision**: **Qwix** (`fp8` / **NVFP4** on Blackwell) -> **Tokamax** (Attention / MoE) -> **NVIDIA CuTe DSL** (`cutlass.jax.cutlass_call`) or **`jax.ffi`** for custom GPU kernels.

### Architecture C: SciML, Differentiable Simulation & Python-Free Unary Serving
- **Model & Solvers**: **Equinox** + **Diffrax** (ODE/SDE/CDE) + **Optimistix** + **Lineax** + **jaxtyping** (or **NumPyro** / **BlackJAX** / **MuJoCo MJX**).
- **Verification**: **Chex** test suites (`assert_trees_all_close`, fake multi-device meshes) + **Treescope** structure visualization.
- **Deployment**: Export deterministic inference graph via `jax.export` / **Orbax Serialization** (**StableHLO** + **TensorStore**) into **XLA Serving Engine (`XSE` / NSE)** for Python-free C++ serving, or compile directly for standalone C++/Rust/Go **Direct PJRT C API** runtimes.

### Architecture D: Post-Transformers-v5 Open-Weights Adaptation & Edge
- **Path 1 (Native JAX)**: Download **Safetensors** weights -> load via **Orbax v1** `CheckpointLayout` into **Bonsai**, **EasyDeL**, **MaxText**, or **Keras 3** (verifying Linear transpose and QKV/RoPE conventions).
- **Path 2 (Zero-Rewrite PyTorch)**: Run upstream PyTorch HF model code on TPU/JAX via **`torchax`**.
- **Quantization & Edge**: Apply **Qwix** PTQ / QAT / QLoRA -> deploy server-side with **vLLM-JAX** / **XSE (NSE)**, on mobile/NPU/Web with **Qwix ODML + LiteRT / LiteRT-LM**, or on Vulkan/Metal/RISC-V with **StableHLO -> IREE**.
