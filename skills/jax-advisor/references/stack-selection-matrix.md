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
- **Cloud Pathways GA (Nov 2026 — GKE GA + Cluster Director Slurm Preview)**: Built on open-source **IFRT**; set **`JAX_PLATFORMS=proxy`** with **`pathwaysutils`** so a single Python JAX client orchestrates multi-slice fleets past 1M TPU chips. Supports async XLA HLO dispatch (clean MPMD / disaggregated / RL loops), **persistent GCS compilation caching**, **colocated Python sidecars** (shared-memory Grain data loading & Orbax checkpointing on TPU hosts), **elastic N-1 resharding** via host-memory snapshots on hardware failures, Interactive Mode, and Shared Pathways Service.
- **3-Layer Goodput, AI Storage & Fleet Observability**: Superpod reliability targets **cube availability (64 TPUs + OCS)** across (1) Infrastructure (healthy cubes + OCS reconfiguration), (2) Framework (**JAX + Pathways** hot-swap / N-1 elasticity), and (3) Application (**Orbax v1** auto/multi-tier checkpoints). Storage pairs **Cloud Storage Rapid** (`Rapid Bucket` + `Rapid Cache`) with **Managed Lustre (GA)** (125-1000 MB/s per TiB, up to 8 PB; **TPUDirect Storage** on `TPU 8t`). On GKE, **Ray 2.56/2.58 + KubeRay 1.8 (`RayNodeEventForwarder`)** forward Pod/host events to Cloud Logging and capture on-demand XLA traces directly in **GKE ML Diagnostics Managed XProf** without local TensorBoard.

| Accelerator | Generation / Timeline | Peak / Key Capabilities | Best-Fit Workloads | Ecosystem Entry Point |
| :--- | :--- | :--- | :--- | :--- |
| **Cloud TPU v6e (Trillium)** | Current mainstream pod | High perf/dollar single-pod training & serving | Mid-scale pretraining, post-training, vision/diffusion, cost-sensitive serving | Cloud TPU docs + `jax>=0.12.1` + XProf |
| **Cloud TPU v7 (Ironwood / v7x)** | 2025+ | **42.5 ExaFLOPS/Pod (FP8)**, native **FP8 MXU**, enhanced **SparseCore**; tune dual-chiplet die-to-die link with **`TP=2`** + Tokamax + VMEM pipelining | Frontier LLM/MoE pretraining, embedding/ragged ops, RL rollouts | Cloud Pathways GA + MaxText / Tunix + Pallas |
| **Cloud TPU 8t** | Apr 2026 (pretraining) | 3D Torus up to 9,600 chips / 2 PB shared HBM; **216 GB HBM**, **128 MB VMEM**, **12.6 PFLOPs FP4**, **6,528 GB/s HBM BW**, SparseCore, **Virgo Network** (up to 4x DCN BW; >134k chips, 47 Pb/s bisectional BW), **TPUDirect RDMA & Storage** (10x faster vs Ironwood to Lustre 10T), Arm **Axion** CPUs; **2.7x training perf/dollar** vs Ironwood | Mega-scale FP4/FP8 pretraining (`121 ExaFLOPS/Superpod` class) | Cloud Pathways GA + MaxText (`TPU 8t`) |
| **Cloud TPU 8i** | Apr 2026 (serving) | **Boardfly** topology (1,152 chips/Pod); **288 GB HBM**, **384 MB SRAM (VMEM)** (3x prior gen for on-silicon KV cache), **8,601 GB/s HBM BW** (~1.3x 8t), **10.1 PFLOPs FP4**, **CAE** (Pallas/Mosaic support); **80% better inference perf/dollar** vs Ironwood | High-throughput, low-latency serving & reasoning | `llm-d 1.0` + `TPU Sync` + vLLM-JAX / SGLang-JAX |
| **Cloud TPU 8tx** | Nov 2026 (confidential) | 8th-gen **confidential computing** TPU co-engineered with **5th Gen AMD EPYC** host CPUs | Hardware-isolated sensitive training & inference | Cloud Pathways GA / `llm-d 1.0` / XSE |
| **Cloud TPU 8i Max** | Nov 2026 (ultra-context) | Dual **`TPU 8i`** chips on one package — **2x compute, 2x SRAM, 2x HBM BW** of TPU 8i in the same rack footprint | Massive context windows & dense multi-agent inference | `llm-d 1.0` + `TPU Sync` + vLLM-JAX / SGLang-JAX |
| **NVIDIA Hopper / Blackwell** | H100/H200, B200/GB200 / A4X | CUDA 12.9-13.x, FP8, Blackwell **NVFP4** (`NVFP4BlockScaling` w/ backward Stochastic Rounding) | Multi-node GPU training, PyTorch-adjacent teams, custom CUTLASS kernels | `NVIDIA/JAX-Toolbox`, CuTe DSL, Tokamax, Qwix |

### 2.3 Performance, Kernels, Quantization & Profiling

| Component | Abstraction Level | Primary Use Cases | Key Features |
| :--- | :--- | :--- | :--- |
| **XProf** (`openxla.org/xprof`) | Measurement (Always First) | Bottleneck discovery, memory/comms analysis | TPU hardware hooks with **< 1% overhead**; Trace Viewer, HLO Op/Graph, Memory, Roofline, Megascale; **GKE ML Diagnostics Managed XProf** enables on-demand Ray on GKE profiling with shareable links. |
| **Tokamax** (`openxla/tokamax`) | Mid (Drop-in Kernels) | Attention, MoE, TopK bottlenecks | JAX/Pallas SOTA kernels: MoE Grouped MatMul, Token Scatter/Gather, Paged/Splash/Ring Attention, MLA, Gated DeltaNet, TopK, autotuning, regression suite; also exposes select PyTorch TPU APIs. |
| **Qwix** (`google/qwix`, `0.1.9`) | Mid (Op Interception) | Quantization without rewriting models | Regex `QuantizationRule` interception; PTQ, QAT (Fake Quant), LoRA/QLoRA, ODML (LiteRT); `int4`, `int8`, native `fp8`, `nf4`; **Stochastic Rounding (SR)** (TPU MXU HW SR / Blackwell `NVFP4BlockScaling` backward SR — **training-only**; use deterministic **RTN** at inference, seed with `jax.random.key`, triage vanishing vs exploding grad norms). |
| **Pallas** (`jax.pallas`) | Low (Hardware-Direct) | Custom fused TPU/GPU kernels | Top-level in JAX 0.12.1; Mosaic TPU (TensorCore + SparseCore), Mosaic GPU / Triton, plus **Fuser API** to fuse surrounding ops into custom kernels. |
| **NVIDIA CuTe DSL** | Low (GPU-Direct) | Blackwell/Hopper custom kernels | `nvidia-cutlass-dsl` (CUTLASS 4.4+, CUDA 12.9-13.x); `cutlass.jax.cutlass_call` composes directly with `@jax.jit`, `jax.shard_map`, and `jax.export`. |
| **`jax.ffi`** | Low (External C++/CUDA) | Existing C++/CUDA kernel integration | Standard foreign-function interface replacing legacy XLA custom call registration. |

### 2.4 Official Application Frameworks & Serving Stack

| Domain | Framework | Highlights |
| :--- | :--- | :--- |
| **LLM / VLM Pretraining** | **MaxText** (`AI-Hypercomputer/maxtext`) | Pure Python/JAX reference; Gemma 4 (26B MoE / 31B Dense), DeepSeek-V3 (Engram / mHC), Qwen3 / 3.8, Kimi-K2, Llama; Muon/MuonClip, NVFP4 (Blackwell), `lm-eval`, Tunix integration. |
| **Image & Video Diffusion** | **MaxDiffusion** (`AI-Hypercomputer/maxdiffusion`) | Flux / Flux.2-Klein, Wan 2.1 / Wan 2.2 (27B Dual-Expert DiT), LTX-2 Video, SDXL; 2D Ulysses+Ring context parallelism, Tokamax Ring Attention, SenCache/MagCache. |
| **Lightweight Research Models** | **Bonsai** (`jax-ml/bonsai`) | Hackable Flax NNX implementations (Gemma 3, Qwen 3, Mamba-2, DINOv3); primary research alternative after HF `transformers` v5 dropped Flax. |
| **Post-Training & RL** | **Tunix** (`google-tunix>=0.1.8`), **OpenRL**, **GKE Agent Sandbox GA** | Decouples RL algorithms from Pathways infra; SFT, LoRA/QLoRA (Qwix), DPO, PPO, **GRPO, GSPO**, distillation, **Agentic RL** (paired with **GKE Agent Sandbox GA** + **OpenRL** CNCF Sandbox & `llm-d` time-slicing), Gemma 4, Splash Attention, MoE. |
| **LLM Serving Engines** | **vLLM-JAX** / **SGLang-JAX** | `vllm-project/vllm-jax` (split Oct 2026 from `tpu-inference` alongside `vllm-torchtpu`) provides vLLM CLI/API, PagedAttention, Continuous Batching, Pallas Ragged Paged Attention; `sgl-project/sglang-jax` provides LMSYS-led JAX/TPU serving. *(JetStream archived Feb 1, 2026.)* |
| **Distributed Serving Control Plane** | **`llm-d 1.0`** (`llm-d/llm-d`, CNCF Sandbox, Oct 2026) | Kubernetes-native control plane across GPUs & TPUs (vLLM / SGLang): `GKE Inference Gateway` prefix/session-aware routing (**>85% median TTFT cut, 2.4x throughput** on Ironwood), **`DisaggregatedSet`** (Prefill/Decode/Encode pools on `LeaderWorkerSet`), `llm-d-async-processor`, multi-tier KV offload (`TPU Sync` / `OffloadingConnector` / `HiCache`), and **RL cooperative time-slicing** (~40% -> >70% duty cycle). |
| **KV-Cache Tiering & RL Transfer** | **`TPU Sync`** (`google/tpu-sync`, Apache-2.0, Nov 2026) | Native C++ library (`tpu-sync-jax`, `tpu-sync-torch`) using lock-free `PJRT_RawBuffer` aliases **outside XLA** (zero XLA compilation in data path) with async DMA/DCN overlap: up to **223 GB/s** PCIe Gen5 on Ironwood, **~192 Gbps** single NIC / **~350 Gbps** dual NICs, **>90% KV transfer latency cut** (Qwen3 235B ~230 ms, 60-90% TTFT cut); HBM <-> Host DRAM <-> SSD <-> Managed Lustre & RL weight sync. |
| **Non-LLM / Unary Python-Free Serving** | **XLA Serving Engine (`XSE` / NSE) + Orbax Serialization** | `openxla/xla-serving` (open-sourced Nov 2026; evolved from Neptune Serving Engine): `xla-saved-model` exports **StableHLO** + **TensorStore** for Python-free C++ PJRT servers with dynamic batching and AOT. For standalone C++/Rust/Go binaries, use **Direct PJRT C API** (AOT `.pjrt` or StableHLO `PJRT_Client_Compile`). |
| **Edge / On-Device** | **Qwix ODML + LiteRT (`ML Drift`) / LiteRT-LM**, **IREE** | Mobile/NPU/Web quantized `.tflite` via `ai_edge_jax` (**LiteRT / LiteRT-LM**), using **`ML Drift`** (`google-ai-edge/ml-drift`, Oct 2026 — open-source GPU compute engine replacing legacy TFLite GPU delegates across OpenGL ES, OpenCL, Metal, WebGPU with 5D tensors & GenAI) + **Google AI Edge Portal** benchmarking; or StableHLO -> **IREE** (`.vmfb`). |

## 3. Vetted Active External Ecosystem (`awesome-jax` Verified)

| Category | Library | Recommended When |
| :--- | :--- | :--- |
| **SciML & Pure Functional NN** | **Equinox** (`patrick-kidger/equinox`) | Preferred alongside Flax NNX when callable PyTree modules and strict functional purity fit best (dominant in SciML and custom research). |
| **Differential Equations** | **Diffrax** | ODE, SDE, and CDE solvers inside `jit` / `grad` / `vmap`. |
| **Nonlinear & Linear Solvers** | **Optimistix**, **Lineax** | Root finding, least squares, nonlinear optimization, implicit differentiation (replaces EOL JAXopt), and linear solvers. |
| **Type & Shape Safety** | **jaxtyping** | Runtime and static shape/dtype array annotations (`Float[Array, "batch seq"]`). |
| **Open Science LLM** | **Levanter** (`marin-community/levanter`), **EasyDeL** | Named-tensor distributed LLM training via Haliax (**Levanter**); HF-compatible checkpoint ecosystem with Flax NNX training/serving (**EasyDeL**). |
| **Visualization & Testing** | **Penzai / Treescope**, **Chex** | Interactive tensor/PyTree inspection and surgery (**Penzai / Treescope**); unit-test assertions, fake devices, and dataclass checks (**Chex**). |
| **Multi-Backend & PyTorch Interop** | **Keras 3**, **`torchax`**, **`TorchTPU` OSS** | Cross-framework multi-host `keras.distribution` (**Keras 3**); staged PyTorch-to-JAX porting (**`torchax`**); or staying 100% PyTorch on TPUs via **`TorchTPU` OSS** (`device_map="tpu"`, `TorchTitan` + SimpleFSDP 52% MFU on 8,192 Ironwood, `vLLM-TorchTPU`, `SGLang-TorchTPU`, `VeRL`, `Ray`). |
| **Probabilistic Programming** | **NumPyro**, **BlackJAX** | MCMC/HMC/VI Bayesian inference and composable sampling algorithms. |
| **Physics & Robotics RL** | **MuJoCo MJX**, **Brax** | Hardware-accelerated differentiable rigid-body simulation and massive parallel RL rollouts. |
| **Domain Physics & Geometry** | **NetKet**, **OTT-JAX** | Neural quantum states and computational optimal transport. |

## 4. Four End-to-End Reference Architectures

### Architecture A: Frontier LLM Pretraining & Agentic Post-Training (Cloud TPU)
- **Compute & Orchestration**: Cloud **TPU v7 Ironwood** (`TP=2` dual-chiplet) or **TPU 8t** (`TPUDirect RDMA` & `TPUDirect Storage`, Virgo Network) for training + **TPU 8i / `TPU 8i Max`** (or **`TPU 8tx`** for confidential workloads) for serving, orchestrated by **Cloud Pathways GA** (`JAX_PLATFORMS=proxy`, `pathwaysutils`, persistent GCS compile cache, colocated Grain/Orbax sidecars, elastic N-1 snapshots, 3-layer Goodput).
- **Training & Storage**: **MaxText** -> **Grain** (`IterDataset` + atomic iterator checkpointing) -> **Optax** (`Muon` / `AdamW`) -> **Orbax v1** (OCDBT) backed by **Cloud Storage Rapid** (`Rapid Bucket` + `Rapid Cache`) and **Managed Lustre GA**.
- **Post-Training & RL**: **Tunix** (SFT, LoRA/QLoRA via **Qwix** with training-only Stochastic Rounding, GRPO/GSPO, Agentic RL) + **GKE Agent Sandbox GA** + **OpenRL** + **`tpu-sync-jax`** RL weight transfers + **`llm-d 1.0`** cooperative time-slicing (~40% -> >70% duty cycle).
- **Profiling & Fleet Serving**: Profile live workers via **Ray on GKE + Managed XProf** -> optimize kernels with **Tokamax** / `jax.pallas` -> serve across clusters with **`llm-d 1.0`** (`GKE Inference Gateway`, `DisaggregatedSet`) + **`TPU Sync`** + **vLLM-JAX** / **SGLang-JAX**.

### Architecture B: Multi-Node GPU Custom Model Training (NVIDIA Hopper / Blackwell)
- **Environment**: `NVIDIA/JAX-Toolbox` container (CUDA 12.9-13.x, NCCL, PGLE).
- **Model & Sharding**: **Flax NNX** (or **Equinox**) + **Shardy** with **Explicit Sharding** (`AxisType.Explicit`) and `jax.shard_map` where manual collectives are required; **Optax** + **Orbax v1** + **Grain**.
- **Kernels & Precision**: **Qwix** (`fp8` / Blackwell **NVFP4** `NVFP4BlockScaling` w/ training-only SR) -> **Tokamax** (Attention / MoE) -> **NVIDIA CuTe DSL** (`cutlass.jax.cutlass_call`) or **`jax.ffi`** for custom GPU kernels.

### Architecture C: SciML, Differentiable Simulation & Python-Free Unary Serving
- **Model & Solvers**: **Equinox** + **Diffrax** (ODE/SDE/CDE) + **Optimistix** + **Lineax** + **jaxtyping** (or **NumPyro** / **BlackJAX** / **MuJoCo MJX**).
- **Verification & Profiling**: **Chex** test suites (`assert_trees_all_close`, fake multi-device meshes) + **Treescope** visualization + **XProf / Managed XProf** trace analysis.
- **Deployment**: Export deterministic inference graph via `jax.export` / **Orbax Serialization** (**StableHLO** + **TensorStore**) into **XLA Serving Engine (`XSE` / NSE)** (including hardware-isolated **`TPU 8tx`** targets) or standalone C++/Rust/Go **Direct PJRT C API** runtimes.

### Architecture D: Post-Transformers-v5 Open-Weights Adaptation & Edge
- **Path 1 (Native JAX)**: Load **Safetensors** via **Orbax v1** `CheckpointLayout` into **Bonsai**, **EasyDeL**, **MaxText**, or **Keras 3** (verifying Linear transpose and QKV/RoPE conventions).
- **Path 2 (100% PyTorch via `TorchTPU` OSS vs Staged `torchax` Port)**: Stay pure PyTorch on TPUs via **`TorchTPU`** (`device_map="tpu"`, `vLLM-TorchTPU`, `SGLang-TorchTPU`), or run quickly via **`torchax` + Pallas Attention**, profile with **XProf**, and selectively rewrite latency bottlenecks into pure JAX (using Ulysses CP + native BF16 + persistent XLA cache for `batch=1` streaming).
- **Quantization, Fleet Serving & Edge**: Apply **Qwix** PTQ / QAT / QLoRA (deterministic **RTN** at inference) -> deploy server-side with **`llm-d 1.0` + `TPU Sync`** + **vLLM-JAX / SGLang-JAX / XSE**, on mobile/NPU/Web with **Qwix ODML + LiteRT (`ML Drift` GPU engine) / LiteRT-LM** + **Google AI Edge Portal**, or on Vulkan/Metal/RISC-V with **StableHLO -> IREE**.
