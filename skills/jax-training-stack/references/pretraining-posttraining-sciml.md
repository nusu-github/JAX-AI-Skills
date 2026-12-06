# Pretraining, Post-Training, Pathways & SciML Frameworks

Reference for large-scale distributed runtimes, official JAX foundation-model suites, LLM post-training/RL, and scientific computing / domain libraries in 2026.

---

## 1. Pathways: Multi-Pod / DCN Single-Controller Runtime

**Pathways** is Google DeepMind's distributed runtime for scaling JAX across tens to hundreds of thousands of Cloud TPUs (v6e Trillium, v7 Ironwood, TPU 8t) over multi-pod Data Center Networks (DCN):
- **Single-controller ergonomics**: Run one Python controller process driving multi-slice/multi-pod topologies instead of managing SPMD multi-host Python scripts manually.
- **Megascale XLA integration**: Overlap cross-pod DCN collectives with intra-pod ICI compute and compiler-scheduled pipelining.
- **Resiliency**: Built-in slice/host preemption recovery paired with Orbax multi-tier / emergency checkpointing keeps goodput high at extreme chip counts.

---

## 2. Large-Scale Pretraining & Foundation Models

### MaxText (`AI-Hypercomputer/maxtext`) - LLM/VLM Pretraining

MaxText is the official pure Python/JAX LLM pretraining reference (replacing legacy **T5X**, **PaxML**, and **Praxis**):
- **Supported flagship architectures**: **Gemma 4** (26B MoE / 31B Dense), **DeepSeek-V3** (Engram / mHC), **Qwen3 / 3.8**, **Kimi-K2**, and **Llama** families.
- **Optimizers & numerics**: Built-in **Muon / MuonClip** optimizers, **NVFP4** training support for NVIDIA Blackwell GPUs, FP8 recipes for TPU v7 Ironwood / Hopper, and Tokamax kernels.
- **Ecosystem loop**: Includes an `lm-eval` evaluation harness and direct handoff to **Tunix** for post-training and **vLLM-JAX** / **SGLang-JAX** for serving.
- **Built-in agent guidance**: Always inspect `AGENTS.md` and `.agents/skills/` inside `AI-Hypercomputer/maxtext` before editing MaxText configs or custom layers.

### MaxDiffusion (`AI-Hypercomputer/maxdiffusion`) - Image & Video DiT

Official JAX reference for large-scale diffusion training and inference:
- **Architectures**: **Flux / Flux.2-Klein**, **Wan 2.1 / Wan 2.2** (27B Dual-Expert DiT), **LTX-2 Video**, and **SDXL**.
- **Scaling & speed**: **2D Ulysses + Ring Context Parallelism**, **Tokamax Ring Attention**, and **SenCache / MagCache** accelerated inference caching.

### Bonsai, Levanter & EasyDeL (Research & Open-Science LLMs)

After Hugging Face `transformers` v5 (Dec 2025) removed all `Flax*` model classes, use these native JAX alternatives:

| Framework | Strengths & Ideal Use Case |
| :--- | :--- |
| **Bonsai (`jax-ml/bonsai`)** | Official `jax-ml` lightweight, hackable **Flax NNX** model collection (**Gemma 3**, **Qwen 3**, **Mamba-2**, **DINOv3**). Default starting point for small-to-medium research and custom architectures. |
| **Levanter (`marin-community/levanter`)** | Built on **Haliax** named-axis tensors for bug-free sharding & tensor contractions; battle-tested for reproducible open-science LLM pretraining. |
| **EasyDeL (`erfanzar/EasyDeL`)** | Tight Hugging Face Safetensors checkpoint compatibility with JAX/Flax NNX training, post-training, and serving utilities. |
| **Keras 3 (`keras.distribution`)** | Multi-backend framework (`KERAS_BACKEND=jax`) when sharing code across JAX, PyTorch, and NumPy with concise data/model parallel distribution APIs. |

---

## 3. Tunix (`google-tunix 0.1.8+`) - LLM Post-Training & Agentic RL

**Tunix** (`pip install google-tunix`, `github.com/google/tunix`) is Google's white-box, JAX-native post-training library that decouples RL algorithms from distributed infra (single-node GPU/TPU through multi-pod Pathways):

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
# Pair with Qwix LoRA/QLoRA model wrapping + reward_fns + Pathways or single-host mesh
```

---

## 4. Scientific ML (SciML), Probabilistic Programming & Domain Stacks

### Patrick Kidger SciML Suite (Pure Functional JAX)

Use **Equinox** + **jaxtyping** as the foundation, pairing with the three specialized solvers (prefer **Optimistix** / **Optax** over retired **JAXopt**):

| Library | Role | Key Highlights |
| :--- | :--- | :--- |
| **Diffrax** | Differential equations | GPU/TPU-parallel ODE, SDE, and CDE solvers (`Tsit5`, `Kvaerno5`, `Dopri5`), `SaveAt`, adaptive step sizing, and continuous-time / discretize-then-optimize adjoints. |
| **Optimistix** | Nonlinear optimization | Nonlinear least squares (`LevenbergMarquardt`, `GaussNewton`), root finding (`Newton`, `Broyden`), minimization (`BFGS`, `LBFGS`), and **implicit differentiation** (`implicit_jvp`/`vjp`). |
| **Lineax** | Linear systems & operators | Matrix-free linear operators (`lx.MatrixLinearOperator`, `lx.FunctionLinearOperator`) with LU, Cholesky, QR, SVD, CG, GMRES, and BiCGStab. |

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

- **Probabilistic Programming & Bayesian Inference**:
  - **NumPyro**: Probabilistic modeling DSL with JAX-compiled NUTS/HMC, SVI, and effect handlers.
  - **BlackJAX**: Composable, pure-functional MCMC / SMC / nested sampling kernels (`blackjax.nuts`, `blackjax.hmc`) for custom inference loops under `jax.jit` and `jax.vmap`.
- **Physics & Robotics Reinforcement Learning**:
  - **MuJoCo MJX** & **Brax**: Massively parallel, hardware-accelerated rigid-body physics (`vmap` over thousands of environments on a single GPU/TPU) for zero-copy RL rollouts.
- **Quantum Many-Body Physics**: **NetKet** (Variational Monte Carlo, neural quantum states, QGT/SR solvers).
- **Optimal Transport & Geometry**: **OTT-JAX** (differentiable Sinkhorn, Gromov-Wasserstein, Wasserstein barycenters).
