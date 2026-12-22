# 2026 JAX AI Stack Selection Matrix

Detailed layer-by-layer reference for the late-2026 JAX ecosystem, hardware tradeoffs, vetted community libraries, and end-to-end reference architectures.

## 1. Packaging & Pinning Rule

Never depend on the `jax-ai-stack` PyPI metapackage (`2025.10.28`, frozen at `jax==0.8.0`, `flax==0.12.0`, `optax==0.2.6`, `grain==0.2.13`, `orbax-checkpoint==0.11.26`). Always declare explicit version floors:

```toml
# pyproject.toml (late-2026 baseline; Python 3.12-3.14)
dependencies = [
  "jax>=0.12.2",
  "flax>=0.12.12",
  "optax>=0.2.9",
  "orbax-checkpoint>=0.12.13",
  "grain>=0.2.19",
]
```

## 2. Layer-by-Layer Official Stack (Late 2026)

### 2.1 Core & Training Foundations

| Component | Version / Status | Primary Role | Key 2026 Capabilities & Notes |
| :--- | :--- | :--- | :--- |
| **JAX / jaxlib** | `0.12.2` (Dec 21, 2026; Python 3.12-3.14, `numpy>=2.3`, `ml_dtypes>=0.7.0`) | Transformations, compiler interface, distributed arrays | **Shardy** default partitioner; top-level `jax.pallas`, `jax.shard_map`, `jax.export`, and `jax.executor`; **Explicit Sharding** (`AxisType.Explicit`, `unreduced`/`reduced` sharding-AD duality); **First-Class VJP PyTrees** (`jax.vjp(..., saveable_args=...)`); per-function `compiler_options` (`CompilerEffortLevel`); `NamedSharding(..., memory_kind="pinned_host")` offloading; **Mutable Refs** (`jax.new_ref(..., grad=..., reread=...)`); `HiPrim` unified custom derivatives; `jax.lax.dot_general_ext` (`BlockScaling`, `StructuredSparsity`); `jax.execution_options`; `jax.live_devices()` / `jax.thread_guard`; 64-bit ILP64 LAPACK (`scipy` optional); Pallas Triton & C++ `pmap` helpers removed. |
| **Flax NNX** | `flax>=0.12.12` (Python 3.12+) | Official default NN framework | PyGraph object-oriented state handling ideal for LoRA, quantization, and parameter surgery; Treescope inspection; `flax.nnx.bridge` eases incremental migration from maintenance-only `flax.linen`. |
| **Optax** | `optax>=0.2.9` | Gradient processing & optimization | Declarative `optax.chain` (clipping, schedules, gradient accumulation); AdamW through **Muon** and **Shampoo**; trace-time subnormal `eps` guard; absorbed L-BFGS, losses, and projections from retired **JAXopt**. |
| **Orbax** | `orbax-checkpoint>=0.12.13` (v1 API, arXiv:2605.23066) | Checkpointing & serialization | `orbax.checkpoint.v1`, TensorStore + **OCDBT** (3.5x faster save / 2x faster load vs PyTorch DCP), `ContinuousCheckpointingPolicy()` default, `CompressionPreset`, `v1.training.pathways.Snapshotter`, Zarr v3, slice-0-down elastic Pathways colocated saves, and fast header-cached **Safetensors** (`F8_E8M0` block scales) via `CheckpointLayout`. |
| **Grain** | `grain>=0.2.19` (Nov 2026) | Deterministic data loading | Host-resident `MapDataset` / `IterDataset`; supports ArrayRecord, Bagz, Parquet, GCS, Prometheus telemetry; iterator state checkpoints atomically with Orbax for exact loss-spike replay/rewind. |

### 2.2 Infrastructure, Compilers, Runtimes & Hardware

- **OpenXLA & PJRT**: `JAX Graph -> StableHLO (+ Shardy) -> HLO -> LLO -> Machine Code`. PJRT plugin architecture (`pjrt_c_api.h`) abstracts Cloud TPU, NVIDIA GPU (CUDA 12.9-13.x; `jax[cuda13]` default for Ampere+), AMD ROCm, and Intel GPU, and enables direct Python-free C++/Rust/Go binaries.
- **StableHLO (`https://openxla.org/stablehlo`, `openxla/stablehlo`)**: Versioned MLIR opset (~100 specified ops, VHLO bytecode serialization, shape refinement, reference interpreter, `linalg`/`tosa` lowerings) providing **5-year backward / 2-year forward compatibility** for portable compiler targets (XLA, XSE, IREE, LiteRT). Combine with top-level **`jax.export`** (6-month backward / 3-week forward `jaxlib` compatibility when custom calls are present).
- **Cloud Pathways GA (Nov 2026 — GKE GA + Cluster Director Slurm Preview)**: Built on open-source **IFRT**; set **`JAX_PLATFORMS=proxy`** with **`pathwaysutils` (`0.1.15+`)** so a single Python JAX client orchestrates multi-slice fleets past 1M TPU chips. Supports async XLA HLO dispatch (clean MPMD / disaggregated / RL loops), **persistent GCS compilation caching**, **colocated Python sidecars** (shared-memory Grain data loading & Orbax checkpointing on TPU hosts), **elastic N-1 resharding** via host-memory snapshots on hardware failures, suspend-resume, Interactive Mode, and Shared Pathways Service.
- **3-Layer Goodput, AI Storage & Fleet Observability**: Superpod reliability targets **cube availability (64 TPUs + OCS)** across (1) Infrastructure (healthy cubes + OCS reconfiguration), (2) Framework (**JAX + Pathways** hot-swap / N-1 elasticity), and (3) Application (**Orbax v1** auto/multi-tier checkpoints). Storage pairs **Cloud Storage Rapid** (`Rapid Bucket` + `Rapid Cache`) with **Managed Lustre (GA)** (125-1000 MB/s per TiB, up to 8 PB; **TPUDirect Storage** on `TPU 8t`). On GKE, **Ray 2.56/2.58 + KubeRay 1.8 (`RayNodeEventForwarder`)** forward Pod/host events to Cloud Logging and capture on-demand XLA traces directly in **GKE ML Diagnostics Managed XProf** without local TensorBoard.

| Accelerator | Generation / Availability | Peak / Key Capabilities | Best-Fit Workloads | Ecosystem Entry Point |
| :--- | :--- | :--- | :--- | :--- |
| **Cloud TPU v5e & v6e (Trillium)** | **GA** (Compute Engine converged VM/MIG APIs GA 2026) | High perf/dollar single-pod training & serving | Mid-scale pretraining, post-training, vision/diffusion, cost-sensitive serving | Cloud TPU docs + `jax>=0.12.2` + XProf |
| **Cloud TPU v7 (Ironwood / `TPU7x`)** | **GA** (Mar 31, 2026) | **42.5 ExaFLOPS/Pod (FP8)**, native **FP8 MXU**, enhanced **SparseCore**; tune dual-chiplet die-to-die link with **`TP=2`** + Tokamax + VMEM pipelining | Frontier LLM/MoE pretraining, embedding/ragged ops, RL rollouts | Cloud Pathways GA + MaxText / Tunix + Pallas |
| **Cloud TPU 8t** | Announced Apr 2026 (**Preview / Coming Soon**) | 3D Torus up to 9,600 chips / 2 PB shared HBM; **216 GB HBM**, **128 MB VMEM**, **12.6 PFLOPs FP4**, **6,528 GB/s HBM BW**, SparseCore, **Virgo Network** (up to 4x DCN BW; >134k chips, 47 Pb/s bisectional BW), **TPUDirect RDMA & Storage** (10x faster vs Ironwood to Lustre 10T), Arm **Axion** CPUs; **2.7x training perf/dollar** vs Ironwood | Mega-scale FP4/FP8 pretraining (`121 ExaFLOPS/Superpod` class) | Cloud Pathways GA + MaxText (`TPU 8t`) |
| **Cloud TPU 8i** | Announced Apr 2026 (**Preview / Coming Soon**) | **Boardfly** topology (1,152 chips/Pod); **288 GB HBM**, **384 MB SRAM (VMEM)** (3x prior gen for on-silicon KV cache), **8,601 GB/s HBM BW** (~1.3x 8t), **10.1 PFLOPs FP4**, **CAE** (Pallas/Mosaic support); **80% better inference perf/dollar** vs Ironwood | High-throughput, low-latency serving & reasoning | `llm-d 1.1` + `TPU Sync` + vLLM-JAX / SGLang-JAX |
| **Cloud TPU 8tx** | Announced Nov 2026 (**Preview / Coming Soon**) | 8th-gen **confidential computing** TPU co-engineered with **5th Gen AMD EPYC** host CPUs | Hardware-isolated sensitive training & inference | Cloud Pathways GA / `llm-d 1.1` / XSE |
| **Cloud TPU 8i Max** | Announced Nov 2026 (**Preview / Coming Soon**) | Dual **`TPU 8i`** chips on one package — **2x compute, 2x SRAM, 2x HBM BW** of TPU 8i in the same rack footprint | Massive context windows & dense multi-agent inference | `llm-d 1.1` + `TPU Sync` + vLLM-JAX / SGLang-JAX |
| **NVIDIA Hopper / Blackwell** | **GA** (H100/H200, B200/GB200/GB300 / A4X) | CUDA 12.9-13.x (`jax[cuda13]`), FP8, Blackwell **NVFP4** (`NVFP4BlockScaling` w/ backward Stochastic Rounding) | Multi-node GPU training, PyTorch-adjacent teams, custom CUTLASS kernels | `NVIDIA/JAX-Toolbox`, CuTe DSL (`4.9+`), Tokamax, Qwix |

### 2.3 Performance, Kernels, Quantization & Profiling

| Component | Abstraction Level | Primary Use Cases | Key Features |
| :--- | :--- | :--- | :--- |
| **XProf** (`openxla.org/xprof`, `2.24+`) | Measurement (Always First) | Bottleneck discovery, memory/comms analysis | TPU hardware hooks with **< 1% overhead**; Trace Viewer, HLO Op/Graph, Memory, Roofline, Megascale; **GKE ML Diagnostics Managed XProf** enables on-demand Ray on GKE profiling with shareable links. |
| **Tokamax** (`openxla/tokamax`, `0.0.19+`) | Mid (Drop-in Kernels) | Attention, MoE, TopK bottlenecks | Docs at `openxla.org/tokamax`: MoE Grouped MatMul, Token Scatter/Gather, Paged/Splash/Ring Attention, MLA, Gated DeltaNet, TopK, autotuning, regression suite; also exposes select PyTorch TPU APIs. |
| **Qwix** (`google/qwix`, `0.1.10+`) | Mid (Op Interception) | Quantization without rewriting models | Regex `QuantizationRule` interception; PTQ, XLA `QtProvider` (**QAT** w/ real quantized fwd + float STE bwd; **QT** w/ `QtRule(bwd_qtype=...)` quantized fwd+bwd), LoRA/QLoRA, and ODML (`OdmlQatProvider` FakeQuant -> LiteRT); `int4`, `int8`, native `fp8`, `nf4`; **Stochastic Rounding (SR)** (training-only; deterministic **RTN** at inference). |
| **Pallas** (`jax.pallas`, `pallas.jax.dev`) & **`jax.executor`** | Low (Hardware-Direct) | Custom fused TPU/GPU kernels & GPU Schedule Mode | Top-level `jax.pallas`: Mosaic TPU (TensorCore + SparseCore), **Mosaic GPU** (`pallas.triton` removed in JAX 0.12.2), **Fuser API**, CPU CI `interpret=True` + `enable_debug_checks`; **`@executor.jit` Schedule Mode** runs explicit multi-stream `async_start`/`async_done`, `collective_group` NCCL collectives, and `call_jax`/`ptx_kernel`/`custom_call` inside `@jax.shard_map`. |
| **NVIDIA CuTe DSL** | Low (GPU-Direct) | Blackwell/Hopper custom kernels | `nvidia-cutlass-dsl` (`4.9+`, CUTLASS 4.4+, CUDA 12.9-13.x); `cutlass.jax.cutlass_call` composes directly with `@jax.jit`, `jax.shard_map`, and `jax.export`. |
| **`jax.ffi`** | Low (External C++/CUDA) | Existing C++/CUDA kernel integration | Standard foreign-function interface (`float8_e5m3fnu` added in 0.12.2) replacing legacy XLA custom call registration. |

### 2.4 Official Application Frameworks & Serving Stack

| Domain | Framework | Highlights |
| :--- | :--- | :--- |
| **LLM / VLM Pretraining & Scaling** | **MaxText** (`AI-Hypercomputer/maxtext`), **`scaling-book`** (`jax-ml/scaling-book`) | **MaxText**: pure Python/JAX reference for Gemma 4 (26B MoE / 31B Dense), DeepSeek-V3 (Engram / mHC), Qwen3 / 3.8, Kimi-K2/K3, Olmo MoE, Llama; Muon/MuonClip, NVFP4 (Blackwell), 4 context-parallel strategies, `lm-eval`, Tunix integration. **`scaling-book`** (`https://jax-ml.github.io/scaling-book/`): DeepMind Roofline, ICI/DCN collective math, and FSDP/TP/PP/EP sizing textbook. |
| **Image & Video Diffusion** | **MaxDiffusion** (`AI-Hypercomputer/maxdiffusion`) | Flux / Flux.2-Klein, Wan 2.1 / Wan 2.2 (27B Dual-Expert DiT), LTX-2 Video, SDXL; 2D Ulysses+Ring context parallelism, Tokamax Ring Attention, SenCache/MagCache. |
| **Research & Pure-JAX Reference Models** | **Bonsai** (`jax-ml/bonsai`), **`jax-llm-examples`** (`jax-ml/jax-llm-examples`) | **Bonsai**: hackable Flax NNX implementations (Gemma 3, Qwen 3, Mamba-2, DINOv3). **`jax-llm-examples`**: self-contained, dependency-light, high-MFU pure-JAX implementations (explicit `@jax.shard_map` + Pallas/Tokamax kernels) for **Gemma 4, DeepSeek R1, Llama 4, Qwen 3, Kimi K2, OpenAI GPT-OSS, and Nemotron 3 Nano**. |
| **Post-Training & RL** | **Tunix** (`google-tunix>=0.1.8`), **OpenRL**, **GKE Agent Sandbox GA** | Decouples RL algorithms from Pathways infra; SFT, LoRA/QLoRA (Qwix), DPO, PPO, **GRPO, GSPO**, distillation, **Agentic RL** (paired with **GKE Agent Sandbox GA** + **OpenRL** CNCF Sandbox & `llm-d` time-slicing), Gemma 4, Splash Attention, MoE. |
| **LLM Serving Engines** | **vLLM-JAX** / **SGLang-JAX** | `vllm-project/vllm-jax` (active code/PRs in `vllm-project/tpu-inference`, `vllm-tpu>=0.35.0`, alongside `vllm-torchtpu`) provides vLLM CLI/API, PagedAttention, Pallas Ragged Paged Attention; `sgl-project/sglang-jax` provides LMSYS-led JAX/TPU serving. *(JetStream archived Feb 1, 2026.)* |
| **Distributed Serving Control Plane** | **`llm-d 1.1`** (`llm-d/llm-d`, CNCF Sandbox, Dec 2026) | Kubernetes-native control plane across GPUs & TPUs (vLLM / SGLang): `GKE Inference Gateway` prefix/session routing (**>85% median TTFT cut, 2.4x throughput**), upstream gRPC E/P/D **`DisaggregatedSet`**, `prefix-cache-aware-admitter` & `qos-contract` fairness, `p2p-syncer`, graduated token-aware + uncached-concurrency P/D autoscaling, Multi-Cluster Hub Routing, Agent Substrate / ThunderAgent, and **RL cooperative time-slicing** (~40% -> >70% duty cycle). |
| **KV-Cache Tiering & RL Transfer** | **`TPU Sync`** (`google/tpu-sync`, `0.1.1+`, Apache-2.0) | Native C++ library (`tpu-sync-jax`, `tpu-sync-torch`) using lock-free `PJRT_RawBuffer` aliases **outside XLA** with async DMA/DCN overlap: up to **223 GB/s** PCIe Gen5 on Ironwood, **~192 Gbps** 1x / **~350 Gbps** 2x NIC, **>90% KV transfer latency cut** (Qwen3 235B ~230 ms); HBM <-> Host DRAM <-> SSD <-> Managed Lustre & RL weight sync. |
| **Non-LLM / Unary Python-Free Serving** | **XLA Serving Engine (`XSE`) + `xla-saved-model`**, **Direct PJRT C API**, **IREE** | **`XSE`** (`openxla/xla-serving` + `xla-saved-model` `0.0.13`, note test-extra `jax<0.12.2` cap): C++ PJRT container w/ dynamic batching & multi-host TPU/GPU (*heavy server image*). **Direct PJRT C API**: exact XLA/Pallas parity on TPU/CUDA/ROCm (*100s of MB plugin `.so`*). **IREE** (`iree-compile` + `iree-runtime`): **sub-MB to few-MB pure-C runtime**, cross-vendor Vulkan/Metal/ROCm/CPU single-binary AOT & static linking (*no TPU or opaque `jaxlib`/Pallas custom calls*). |
| **Edge, Desktop Client & On-Device** | **Qwix ODML + LiteRT (`ML Drift`) / LiteRT-LM**, **IREE** | **LiteRT `2.5+` / LiteRT-LM**: turnkey Android/iOS/Web (`LiteRT.js`), **`ML Drift`** GPU (GLES/OpenCL/Metal/WebGPU), smartphone vendor NPU delegates, Qwix ODML INT4/INT8, AI Edge Portal (*`.tflite` lowering can reject FFT/STFT, complex `scan`, or SciML ops*). **IREE** (`.vmfb` / static `.a`): native StableHLO fidelity (FFT/scan/SciML), CUDA-free desktop/edge GPUs & bare-metal (*fewer turnkey mobile SoC NPU delegates*). |

## 3. Vetted Active External Ecosystem (`awesome-jax` Verified)

| Category | Library | Recommended When |
| :--- | :--- | :--- |
| **SciML & Pure Functional NN** | **Equinox** (`patrick-kidger/equinox`, `0.13.8+`) | Preferred alongside Flax NNX when callable PyTree modules and strict functional purity fit best (dominant in SciML and custom research). |
| **Differential Equations** | **Diffrax** (`0.7.2+`) | ODE, SDE, and CDE solvers inside `jit` / `grad` / `vmap`. |
| **Nonlinear & Linear Solvers** | **Optimistix**, **Lineax** | Root finding, least squares, nonlinear optimization, implicit differentiation (replaces EOL JAXopt), and linear solvers. |
| **Type, Shape & Lint Tooling** | **`Pyrefly`** (default), **`Pyright`** / **`ty`**, **`jaxtyping`** + **`beartype`**, **`Ruff`** | Default to **`Pyrefly`** (`[tool.pyrefly]`, upstream across `jax`/`flax`/`optax`/`qwix` + `@static_jaxtyping`); use **`Pyright`** for Equinox/SciML or **`ty`** (`1.5+`) for all-Astral `uv`+`ruff`+`ty` / CI baselines (never archived `pytype`). Pair with **`jaxtyping` + `beartype`** (`pytest --jaxtyping-packages`) and **`Ruff`** (`ignore=["F722","E731","E741"]`, `B023` on, `" dim"` for 1D shapes, no `FA`). |
| **Open Science LLM** | **Levanter** (`marin-community/levanter`), **EasyDeL** | Named-tensor distributed LLM training via Haliax (**Levanter**); HF-compatible checkpoint ecosystem with Flax NNX training/serving (**EasyDeL**). |
| **Visualization, Invariant & Runtime Testing** | **Penzai / Treescope** (`0.1.11+`), **Chex** (`0.1.92+`), **Hypothesis**, **`jax.experimental.checkify`** | Interactive tensor/PyTree inspection (**Penzai / Treescope**); virtual multi-CPU meshes (`jax_num_cpu_devices`), `@chex.all_variants` / `assert_max_traces` (**Chex**), property-based shape/algebraic tests (**Hypothesis**), functional JIT runtime assertions (**`checkify`**), and CPU Pallas testing (`interpret=True`). |
| **Multi-Backend & PyTorch Interop** | **Keras 3**, **`torchax`** (`0.0.13+`), **`TorchTPU` OSS** (`torch_tpu 0.3+`) | Cross-framework multi-host `keras.distribution` (**Keras 3**); staged PyTorch-to-JAX porting (**`torchax`**); or staying 100% PyTorch on TPUs via **`TorchTPU` OSS** (`google-pytorch/torch_tpu`, replacing deprecated `torch_xla`). |
| **Probabilistic Programming** | **NumPyro**, **BlackJAX** | MCMC/HMC/VI Bayesian inference and composable sampling algorithms. |
| **Physics & Robotics RL** | **MuJoCo MJX**, **Brax** | Hardware-accelerated differentiable rigid-body simulation and massive parallel RL rollouts. |
| **Domain Physics & Geometry** | **NetKet**, **OTT-JAX** | Neural quantum states and computational optimal transport. |

## 4. Four End-to-End Reference Architectures

### Architecture A: Frontier LLM Pretraining & Agentic Post-Training (Cloud TPU)
- **Compute & Orchestration**: Cloud **TPU7x Ironwood** (`TP=2` dual-chiplet, GA) or **TPU 8t** (`TPUDirect RDMA` & `TPUDirect Storage`, Virgo Network) for training + **TPU7x / TPU 8i / `TPU 8i Max`** (or **`TPU 8tx`** for confidential workloads) for serving, orchestrated by **Cloud Pathways GA** (`JAX_PLATFORMS=proxy`, `pathwaysutils`, persistent GCS compile cache, colocated Grain/Orbax sidecars, elastic N-1 snapshots, 3-layer Goodput).
- **Training & Storage**: **MaxText** -> **Grain (`0.2.19+`)** (`IterDataset` + atomic iterator checkpointing) -> **Optax** (`Muon` / `AdamW`) -> **Orbax v1 (`0.12.13+`)** (OCDBT) backed by **Cloud Storage Rapid** (`Rapid Bucket` + `Rapid Cache`) and **Managed Lustre GA**.
- **Post-Training & RL**: **Tunix** (SFT, LoRA/QLoRA via **Qwix `0.1.10+`** with training-only Stochastic Rounding, GRPO/GSPO, Agentic RL) + **GKE Agent Sandbox GA** + **OpenRL** + **`tpu-sync-jax`** RL weight transfers + **`llm-d 1.1`** cooperative time-slicing (~40% -> >70% duty cycle).
- **Profiling & Fleet Serving**: Profile live workers via **Ray on GKE + Managed XProf** -> optimize kernels with **Tokamax** / `jax.pallas` -> serve across clusters with **`llm-d 1.1`** (`GKE Inference Gateway`, E/P/D `DisaggregatedSet`) + **`TPU Sync`** + **vLLM-JAX** / **SGLang-JAX**.

### Architecture B: Multi-Node GPU Custom Model Training (NVIDIA Hopper / Blackwell)
- **Environment & Tooling**: `NVIDIA/JAX-Toolbox` container (CUDA 12.9-13.x, `jax[cuda13]`, NCCL, PGLE) + **`Pyrefly`** (or `ty`) + **`Ruff`** + **`jaxtyping` / `beartype`**.
- **Model & Sharding**: **Flax NNX** (or **Equinox**) + **Shardy** with **Explicit Sharding** (`AxisType.Explicit`) and `jax.shard_map` where manual collectives are required; **Optax** + **Orbax v1 (`0.12.13+`)** + **Grain (`0.2.19+`)**.
- **Kernels & Precision**: **Qwix** (`fp8` / Blackwell **NVFP4** `NVFP4BlockScaling` w/ training-only SR) -> **Tokamax** (Attention / MoE) -> **NVIDIA CuTe DSL (`4.9+`)** (`cutlass.jax.cutlass_call`), **`jax.pallas.mosaic_gpu`**, or **`jax.ffi`**.

### Architecture C: SciML, Differentiable Simulation & Python-Free Unary Serving
- **Model & Solvers**: **Equinox** + **Diffrax** (ODE/SDE/CDE) + **Optimistix** + **Lineax** + **jaxtyping** + **Pyright** (or **NumPyro** / **BlackJAX** / **MuJoCo MJX**).
- **Verification & Profiling**: **Chex** test suites (`assert_trees_all_close`, fake multi-device meshes) + `pytest --jaxtyping-packages` + **Treescope** visualization + **XProf / Managed XProf** trace analysis.
- **Deployment**: Export deterministic **StableHLO** via `jax.export` -> choose **XSE (`xla-saved-model`)** for batched TPU/GPU microservices, **Direct PJRT C API** for server binaries needing 100% XLA/custom-call parity, or **IREE** (`.vmfb` / static C lib) for lightweight sub-10MB single-file or cross-vendor GPU/CPU distribution of ODE/FFT-heavy graphs.

### Architecture D: Post-Transformers-v5 Open-Weights Adaptation & Edge
- **Path 1 (Native JAX)**: Load **Safetensors** via **Orbax v1** `CheckpointLayout` into **Bonsai**, **EasyDeL**, **MaxText**, or **Keras 3** (verifying Linear transpose and QKV/RoPE conventions).
- **Path 2 (100% PyTorch via `TorchTPU` OSS vs Staged `torchax` Port)**: Stay pure PyTorch on TPUs via **`TorchTPU` (`torch_tpu`)** (`device_map="tpu"`, `vLLM-TorchTPU`, `SGLang-TorchTPU`), or run quickly via **`torchax` + Pallas Attention**, profile with **XProf**, and selectively rewrite latency bottlenecks into pure JAX (using Ulysses CP + native BF16 + persistent XLA cache for `batch=1` streaming).
- **Quantization, Fleet Serving & Edge**: Apply **Qwix** PTQ / QAT / QLoRA (deterministic **RTN** at inference) -> deploy server-side with **`llm-d 1.1` + `TPU Sync`** + **vLLM-JAX / SGLang-JAX / XSE**, on mobile NPUs & browser GPUs with **Qwix ODML + LiteRT (`ML Drift`) / LiteRT-LM** + **Google AI Edge Portal**, or as lightweight cross-vendor Vulkan/Metal/ROCm/static binaries (and on graphs hitting `.tflite` op limits) with **StableHLO -> IREE**.
