# Pretraining, Post-Training, Pathways & SciML Frameworks

Reference for large-scale distributed runtimes, official JAX foundation-model suites, LLM post-training/RL, and scientific computing / domain libraries in 2026.

---

## 1. Cloud Pathways (GA) & 3-Layer Cluster Reliability

**Cloud Pathways** (GA on GKE Nov 9, 2026; **Cluster Director Slurm** Preview) is Google's distributed runtime built on open-source **IFRT** (Interim Framework Runtime) for scaling single-controller JAX across multi-slice / multi-pod Cloud TPUs (GA on **`TPU v5e`**, **`TPU v5p`**, **`v6e` Trillium**, and **`TPU7x` Ironwood**; Preview 8th-gen SKUs: **`TPU 8t`** training with native **FP4** + SparseCore, **`TPU 8i`** inference where **SparseCore is retired and replaced by CAE** [Collectives Acceleration Engine] + FP4, plus **`8tx`** / **`8i Max`**):

### 1.1 Concrete Runtime Configuration & Capabilities

```bash
# Route single-controller JAX client through Cloud Pathways proxy + persistent GCS cache
export JAX_PLATFORMS=proxy
export JAX_ENABLE_COMPILATION_CACHE=yes
export JAX_COMPILATION_CACHE_DIR="gs://<bucket>/xla-compile-cache"
```

- **Client Ergonomics (`JAX_PLATFORMS=proxy` + `pathwaysutils 0.1.15+`)**: One Python controller client drives multi-slice topologies over Data Center Networks (DCN) and intra-pod ICI via **Megascale XLA** async HLO dispatch, supporting heterogeneous MPMD, disaggregated serving, and RL training/rollout loops cleanly.
- **Persistent GCS Compilation Caching**: Shares compiled XLA executables across slices and restarts via Cloud Storage (`JAX_COMPILATION_CACHE_DIR`), eliminating multi-minute cold recompilation stalls (JAX `0.12.2` fixed multi-process CPU cache keys and Python 3.14 `compression.zstd`).
- **Colocated Python Sidecars**: Client-side colocated Python sidecars (with **shared-memory** support) run **Grain** data loading and **Orbax** checkpointing (`orbax-checkpoint>=0.12.13`, including slice-0-down colocated save resilience and `v1.training.pathways.Snapshotter`) directly on TPU hosts without serializing payloads back through the coordinator process.
- **Suspend-Resume & Elastic Training (`N-1` Slices)**: `pathwaysutils` (`0.1.15+`) supports fast job suspend-resume and maintains host-memory snapshots to dynamically reshard training down to **`N-1` slices** upon hardware faults without crashing the Python client.
- **Interactive Mode & Shared Pathways Service**: Run interactive notebook/terminal multi-slice debugging or share elastic on-demand TPU slice pools across multiple users and jobs.

### 1.2 3-Layer Cluster-Level Reliability & Goodput Model

At superpod scale, shift reliability engineering from single-chip MTBF to **cube availability (64-TPU Cubes + Optical Circuit Switches / OCS)** across three coordinated layers:

| Layer | Mechanism | Goodput Role |
| :--- | :--- | :--- |
| **1. Infrastructure** | **64-TPU Cubes + OCS, Cluster Toolkit & `CHS`** | Provision fleets declaratively with **`GoogleCloudPlatform/cluster-toolkit`** (replacing archived **`XPK`**, `AI-Hypercomputer/xpk`), validate pre-flight node/ICI health non-destructively with **`GoogleCloudPlatform/cluster-health-scanner` (`CHS`)** (`bill_of_health.json`), and route around unhealthy cubes via OCS reconfiguration. |
| **2. Framework** | **JAX + Cloud Pathways** | Live hot-swap, suspend-resume, and **elastic `N-1` slice resharding** from host-memory snapshots keep training advancing. |
| **3. Application** | **Orbax + Grain + `ml-goodput-measurement`** | **Orbax** continuous/multi-tier/emergency checkpointing (`0.12.13+`) + atomic **Grain** (`0.2.19+`) iterator offsets + **`ml-goodput-measurement`** timeline telemetry. |

Instrument training loops with **`ml-goodput-measurement` (`pip install "ml-goodput-measurement>=0.3.0"`)** to attribute wall-clock time across productive Goodput vs. Badput causes (startup, XLA compile, data stall, checkpoint I/O, wasted disruption steps), and consult **`AI-Hypercomputer/tpu-recipes`** (Ironwood, Trillium, v5p, v5e) and **`AI-Hypercomputer/gpu-recipes`** (A4X/GB200, A4/B200, A3 Ultra) for validated baseline configs:

```python
from ml_goodput_measurement import goodput

recorder = goodput.GoodputRecorder(job_name="maxtext-ironwood-run", logger_name="goodput_log", logging_enabled=True)
recorder.record_job_start_time()
recorder.record_tpu_init_start_time()
# ... initialize jax.devices() / Pathways ...
recorder.record_tpu_init_end_time()
# Inside training loop: recorder.record_step_start_time(step)
```

### 1.3 High-Speed AI Storage Tiers

- **Cloud Storage Rapid (`Rapid Bucket` + `Rapid Cache`)**: Formerly Anywhere Cache; provides zonal NVMe/memory-backed read/write acceleration for GCS training datasets and async Orbax checkpoints.
- **Google Cloud Managed Lustre (GA)**: Managed parallel POSIX filesystem delivering **125-1000 MB/s per TiB** (up to **8 PB**) for high-concurrency checkpoint bursts and staging.
- **TPUDirect RDMA & TPUDirect Storage (8th-gen `TPU 8t` Preview)**: **TPUDirect RDMA** streams directly `HBM <-> NIC` bypassing host CPU/DRAM; **TPUDirect Storage** performs direct DMA from TPU HBM to **Managed Lustre 10T**.

---

## 2. Large-Scale Pretraining & Foundation Models

### MaxText (`AI-Hypercomputer/maxtext`) - LLM/VLM Pretraining

MaxText is the official pure Python/JAX LLM pretraining reference (replacing legacy **T5X**, **PaxML**, and **Praxis**):
- **Supported flagship architectures**: **Gemma 4** (26B MoE / 31B Dense), **DeepSeek-V3** (Engram / mHC), **Qwen3 / 3.8**, **Olmo MoE**, **Kimi-K2 / Kimi-K3**, and **Llama** families.
- **Parallelism, optimizers & numerics**: Four composable context-parallelism strategies (Ring, Ulysses, 2D Ring+Ulysses, and Load-Balanced CP), built-in **Muon / MuonClip** optimizers, **NVFP4** training support for NVIDIA Blackwell GPUs, FP8 recipes for `TPU7x` Ironwood / Hopper, and Tokamax (`0.0.19+`) kernels.
- **Ecosystem loop**: Includes an `lm-eval` evaluation harness and direct handoff to **Tunix** for post-training and **vLLM-JAX** (`vllm-project/tpu-inference` -> `vllm-project/vllm-jax`) / **SGLang-JAX** for serving.
- **Built-in agent guidance**: Always inspect `AGENTS.md` and `.agents/skills/` inside `AI-Hypercomputer/maxtext` before editing MaxText configs or custom layers.

### MaxDiffusion (`AI-Hypercomputer/maxdiffusion`) - Image & Video DiT

Official JAX reference for large-scale diffusion training and inference:
- **Architectures**: **Flux / Flux.2-Klein**, **Wan 2.1 / Wan 2.2** (27B Dual-Expert DiT), **LTX-2 Video**, and **SDXL**.
- **Scaling & speed**: **2D Ulysses + Ring Context Parallelism**, **Tokamax Ring Attention**, and **SenCache / MagCache** accelerated inference caching.
- **Continuous `batch=1` Video / World-Model Streaming Rules**:
  - Use **Ulysses Context Parallelism** (`lax.all_to_all` head/sequence transpose) rather than TP (skinny `batch=1` GEMMs underutilize MXUs) or Ring Attention (sequential hop latency on short chunks).
  - **Ban FP8** on continuous `batch=1` video/world-model streaming rollouts; keep **native BF16** to prevent cross-chunk quantization drift across rollout chunks, and enable `JAX_COMPILATION_CACHE_DIR` for fast worker restarts.
- **Video Diffusion Engineering Lessons**:
  - Benchmark MFU directly against **MaxText** as a concrete baseline rather than guessing target utilization.
  - Wrap stacked transformer/denoising blocks in **`jax.lax.fori_loop`** to shrink XLA compile times and peak HBM overhead.
  - Unit-test sharding logic via **virtual multi-CPU devices** (`jax.config.update("jax_num_cpu_devices", 8)`) before reserving TPU slices.

### Roofline Math (`jax-ml/scaling-book`) & TPU Co-Design (`AI-Hypercomputer/tpu-codesign`)

1. **Roofline & Parallelism Math (`jax-ml/scaling-book`)**: Before locking in mesh dimensions (`FSDP`, `TP`, `EP`, `CP`, `PP`) for a multi-slice run, derive compute-vs-communication Roofline bounds using **"How To Scale Your Model"** (`https://jax-ml.github.io/scaling-book/`).
2. **Hardware-Grounded Model Co-Design (`AI-Hypercomputer/tpu-codesign`, `ai-hypercomputer.github.io/tpu-codesign/`)**: Apply Google Cloud's 13 TPU7x (Ironwood) & v6e (Trillium) principles (`fetch_jax_docs.py --source tpu-codesign-guide`):
   - **Shape rules (always adopt)**: Pad/align contracting & hidden dimensions to **multiples of 256** (MXU tiling), design for single-plan parallelism divisibility, and use static buffer shapes with SMEM dynamic-extent prefetching.
   - **Architecture & numerics**: Prefer **LatentMoE** (compress token activations before cross-chip dispatch) + **Large Shared Expert** to mask routing imbalance, keep **FP8 quantization block sizes >= 512**, adopt **Hybrid Attention** (interleaving local/linear attention with global KV layers) to defeat the decode HBM bandwidth wall, and minimize exposed VPU elementwise overhead.
   - **Systems execution**: Pair **`TP=2`** on Ironwood dual-chiplets with explicit Pallas **VMEM pipelining** (and account for Trillium `v6e`'s 32 GB HBM ceiling when sizing batch/KV tiles).

### `jax-llm-examples`, Bonsai, Simply, Gemma, SparseCore Embeddings & Recommenders

After Hugging Face `transformers` v5 (Dec 2025) removed all `Flax*` model classes, use these native JAX alternatives:

| Framework | Strengths & Ideal Use Case |
| :--- | :--- |
| **`jax-llm-examples` (`jax-ml/jax-llm-examples`)** | Official `jax-ml` minimal yet high-performance pure-JAX LLM implementations (**Gemma 4**, **DeepSeek R1**, **Llama 4 / 3**, **Qwen 3**, **Kimi K2**, **OpenAI GPT-OSS**, **NVIDIA Nemotron 3 Nano**) with multi-host TPU scripts. |
| **Bonsai (`jax-ml/bonsai`)** | Official `jax-ml` lightweight, hackable **Flax NNX** model collection (**Gemma 3**, **Qwen 3**, **Mamba-2**, **DINOv3**). Ideal educational/research starting point for custom NNX architectures. |
| **Simply (`google-deepmind/simply`)** | Minimal, self-contained JAX codebase for frontier LLM/RL research iteration by humans and AI agents (includes `Amplio` long-horizon research harness). *Install from GitHub (`pip install -e .`); PyPI `simply` (`0.1.0.dev1`, 2016) is an unrelated package.* |
| **Gemma (`google-deepmind/gemma`, `gemma>=4.0.1`)** | Official DeepMind JAX library (`pip install gemma`) for Gemma multimodal inference, SFT, and LoRA research (backed by **Kauldron** `kauldron>=1.4.4`; note Kauldron pulls heavier `tensorflow-cpu`/`xmanager` deps than standalone NNX). |
| **Levanter (`marin-community/levanter`)** | Built on **Haliax** named-axis tensors for bug-free sharding & tensor contractions; battle-tested for reproducible open-science LLM pretraining. |
| **EasyDeL (`erfanzar/EasyDeL`)** | Tight Hugging Face Safetensors checkpoint compatibility with JAX/Flax NNX training, post-training, and serving utilities. |
| **Keras 3 + KerasHub (`keras-hub>=0.34.1`)** | Multi-backend pretrained models + PEFT (`KERAS_BACKEND=jax`, `keras.distribution`) sharing one codebase across JAX, PyTorch, and TF. |
| **`jax-tpu-embedding` (`0.2.0+`), RecML & Rax** | **`jax-tpu-embedding`** (`SPAX` v2 API) accelerates massive irregular embedding tables on TPU `v5p`/`v6e`/`TPU7x`/`8t` SparseCores (*not* `TPU 8i` CAE); **`AI-Hypercomputer/RecML`** provides HSTU/DLRM v2/SASRec recommender architectures (*check pinned legacy deps*); **`google/rax` (`0.4+`)** supplies pure-JAX Learning-to-Rank losses and NDCG/MRR metrics. |

---

## 3. Tunix (`google-tunix 0.1.8+`) & RL Fleet Scaling

**Tunix** (`pip install google-tunix`, `github.com/google/tunix`) is Google's white-box, JAX-native post-training library that decouples RL algorithms from distributed infra (single-node GPU/TPU through multi-pod Cloud Pathways):

- **Algorithms**:
  - **SFT & PEFT**: Full fine-tuning, **LoRA / QLoRA** (powered by **Qwix** regex quantization interception).
  - **Preference & Distillation**: **DPO** (`DPOLearner`), knowledge distillation.
  - **RL Alignment & Reasoning**: **PPO** (`PPOLearner`), critic-free **GRPO** (`GRPOLearner`), and **GSPO** (`loss_algo="gspo-token"` for token-level advantage stability in multi-turn RL).
- **Agentic RL**: Designed for multi-turn tool-using agents (code execution, search, DB queries) without stalling accelerators:
  - **Asynchronous rollouts** decouple TPU/GPU trainer execution from host-side environment/tool latency.
  - **Barrier-free trajectory batching** continuously packs variable-length rollouts to the trainer.
  - **Rollout engines & kernels**: Integrates with **vLLM-JAX** / **SGLang-JAX**, **Gemma 4**, **Splash Attention**, and MoE kernels.

```python
# Conceptual Tunix GRPO/GSPO setup pattern (verify exact config fields via live docs):
# pip install "google-tunix>=0.1.8"
from tunix.rl.grpo.grpo_learner import GRPOConfig, GRPOLearner

grpo_config = GRPOConfig(
    num_generations=8,
    loss_algo="gspo-token",  # or "grpo" for sequence-level advantage
    beta=0.04,
)
# Pair with Qwix LoRA/QLoRA model wrapping + reward_fns + Cloud Pathways or single-host mesh
```

### 3.1 RL Infrastructure Scaling (`tpu-sync-jax`, `llm-d 1.1`, Sandboxes, OpenRL)

| Component | Role in RL Fleet | Key Impact / Pattern |
| :--- | :--- | :--- |
| **`tpu-sync-jax` (`0.1.1+`, `google/tpu-sync`)** | Native C++ weight sync & KV tiering outside XLA | Lock-free `PJRT_RawBuffer` aliases sync trainer -> sampler weights over async DMA/DCN with **automatic tile-aware strided resharding** (`~200 GB/s` bidirectional PCIe bandwidth). Validated on **`Cloud TPU v6e`** and **`TPU7x` only**. **ABI & Supply-Chain Warning**: Its C++ extension compiles against specific `jaxlib` headers (`versions.bzl` covers `0.10.0`-`0.12.0`; `0.12.2` not yet listed) — a `jaxlib` mismatch does not fail import and causes **delayed memory corruption**. Never install retired/unmanaged `tpu-raiden-jax` / `tpu-raiden-torch` or mix public PyPI with private `--extra-index-url`. |
| **`llm-d 1.1` Cooperative Time-Slicing (CNCF Sandbox, Dec 2026)** | Interleave async inference into RL idle gaps | Runs priority-gated inference (`llm-d-async-processor` + QoS admission) during rollout/weight-sync stalls to raise RL fleet utilization without hurting convergence. |
| **GKE Agent Sandbox (GA) + RL SDK** | Isolated tool/code execution for Agentic RL | Sandboxes untrusted agent tool calls at scale via an RL orchestration SDK decoupled from accelerator pods. |
| **OpenRL (CNCF Sandbox)** | Standardized RL environment & agent interfaces | Portable environment/orchestration contracts across heterogeneous training and rollout backends. |

---

## 4. Scientific ML (SciML), Probabilistic Programming & Domain Stacks

### Patrick Kidger SciML Suite (Pure Functional JAX)

Use **Equinox** + **jaxtyping** + **beartype** (`pytest --jaxtyping-packages`) as the foundation, pairing static checks with **`Pyright` / `basedpyright`** (`[tool.pyright]` `reportIncompatibleVariableOverride = false`) + **`Ruff`** (`ignore = ["F722", "E731", "E741"]`) and the three specialized solvers (prefer **Optimistix** / **Optax** over retired **JAXopt**):

| Library | Role | Key Highlights |
| :--- | :--- | :--- |
| **Diffrax** | Differential equations | GPU/TPU-parallel ODE, SDE, and CDE solvers (`Tsit5`, `Kvaerno5`, `Dopri5`), `SaveAt`, adaptive step sizing, and continuous-time / discretize-then-optimize adjoints. |
| **Optimistix** | Nonlinear optimization | Nonlinear least squares (`LevenbergMarquardt`, `GaussNewton`), root finding (`Newton`, `Broyden`), minimization (`BFGS`, `LBFGS`), and **implicit differentiation** (`implicit_jvp`/`vjp`). |
| **Lineax** | Linear systems & operators | Matrix-free linear operators (`lx.MatrixLinearOperator`, `lx.FunctionLinearOperator`) with LU, Cholesky, QR, SVD, CG, GMRES, and BiCGStab. |
| **Quax (`nstarman/quax`, `0.4.7+`)** | Custom array multiple dispatch | `@quax.quaxify` runs standard JAX programs over custom array-like PyTrees (structured/symbolic matrices, physical units, function-level LoRA). |
| **Interpax (`f0uriest/interpax`, `0.3.16+`)** | Differentiable interpolation | JIT/AD-compatible 1D-3D cubic/monotonic splines, Fourier, and RBF interpolation. |
| **Sympy2jax (`patrick-kidger/sympy2jax`, `0.0.8+`)** | Symbolic-to-JAX modules | Compiles SymPy expressions into trainable `eqx.Module` PyTrees (*verify Python `>=3.12` wheel metadata constraints in isolated envs*). |

```python
import diffrax
import jax
import jax.numpy as jnp

def vector_field(t, y, args):
  return -args * y

term = diffrax.ODETerm(vector_field)
solver = diffrax.Tsit5()
sol = diffrax.diffeqsolve(
    term,
    solver,
    t0=0.0,
    t1=5.0,
    dt0=0.05,
    y0=jnp.array([1.0, 2.0]),
    args=0.5,
    saveat=diffrax.SaveAt(ts=jnp.linspace(0.0, 5.0, 11)),
)
```

### Domain De-Facto Standards

- **Probabilistic Programming, Distributions & Bayesian Inference**:
  - **NumPyro** & **BlackJAX**: Probabilistic modeling DSL (`numpyro`) and composable pure-functional MCMC/HMC/SMC kernels (`blackjax`) under `jax.jit` and `jax.vmap`.
  - **Distrax (`distrax>=0.1.9`)** & **Bayeux (`bayeux-ml>=0.1.15`)**: Lightweight JAX probability distributions and bijectors (**Distrax**), and unified multi-backend Bayesian inference across NumPyro/BlackJAX/Optax (**Bayeux** — *install `bayeux-ml` on PyPI, never unrelated `bayeux`*).
- **Physics, Robotics Reinforcement Learning & Tree Search**:
  - **MuJoCo MJX (`mujoco-mjx>=4.2`)**, **`mujoco_warp` (`mujoco-warp>=4.2`)**, **MuJoCo Playground (`playground>=1.1`)**, & **Brax**: Use **MJX** for pure-XLA/TPU `vmap` rigid-body physics, **`mujoco_warp`** (DeepMind + NVIDIA Newton) and **MuJoCo Playground** for high-throughput NVIDIA GPU Warp sim-to-real robotics tasks, and **Brax** for fast parallel RL baselines.
  - **Mctx (`mctx>=0.0.71`)** & **RLax (`rlax>=0.1.9`)**: Vectorized, JIT-compiled Monte Carlo Tree Search (**Mctx**, AlphaZero/MuZero/inference-time search) and classical non-LLM RL value/policy building blocks (**RLax**; always use **Tunix** for LLM post-training and Agentic RL).
- **Quantum, Fusion, Geometry & Archived Research Notes**:
  - **NetKet** (neural quantum states & VMC), **OTT-JAX** (differentiable optimal transport), and **TORAX (`torax>=2.0.0`, `google-deepmind/torax`)** (differentiable 1D tokamak plasma transport in Equinox+JAX; *note `torax` still carries a transitive `jaxopt` dependency*).
  - **Archived / Unmaintained Caveats**: Use standalone **`treescope` (`0.1.11+`)** for notebook PyTree visualization (`google-deepmind/penzai` is archived); implement GNNs in NNX/Equinox (`google-deepmind/jraph` is archived); use `jax.tree` / `optax.tree` (`google/tree-math` is archived); and prefer **JAX-Fluids / PhiFlow / Exponax** over unmaintained `google/jax-cfd`.
