---
name: jax-training-stack
description: "Guides 2026 JAX AI Stack training workflows across Flax NNX (0.12.12+), Equinox, Optax (0.2.9), Orbax v1 (0.11.40+), Grain (0.2.18+), Pathways, MaxText, MaxDiffusion, Bonsai, Tunix (0.1.8+), and SciML (Diffrax, Optimistix, Lineax). Use when authoring models, optimizers, checkpoints, data pipelines, or pretraining/RL/SciML jobs. Do not use for stack selection or audits (use jax-advisor), Shardy/shard_map/Refs (use jax-core-sharding), Pallas/Tokamax/Qwix/XProf (use jax-kernels-perf), or vLLM-JAX/NSE/Safetensors/torchax (use jax-serving-interop)."
license: Apache-2.0
---

# JAX Training Stack (2026 Modern Workflows)

Use this skill to design and implement model authoring, optimization, checkpointing, deterministic data pipelines, large-scale pretraining, post-training/RL, and SciML in JAX `0.12.1+`.

- Core training libraries (Flax NNX, Equinox, Optax, Orbax v1, Grain): [Flax NNX, Optax, Orbax & Grain](references/flax-nnx-optax-orbax-grain.md)
- Large-scale & domain frameworks (Pathways, MaxText, MaxDiffusion, Bonsai, Tunix, SciML): [Pretraining, Post-Training & SciML](references/pretraining-posttraining-sciml.md)

## 1. Critical Packaging Guardrail

- **Do NOT install `jax-ai-stack` metapackage** for new projects: PyPI `jax-ai-stack` is frozen at `2025.10.28` (`jax==0.8.0`, `flax==0.12.0`, `optax==0.2.6`, `grain==0.2.13`, `orbax-checkpoint==0.11.26`).
- **Always pin individual packages explicitly** in `pyproject.toml` or `requirements.txt` to target **JAX `0.12.1+`** and **Orbax v1 (`0.11.40+`)**:

```toml
dependencies = [
  "jax>=0.12.1",
  "flax>=0.12.12",
  "optax>=0.2.9",
  "orbax-checkpoint>=0.11.40",
  "grain>=0.2.18",
]
```

## 2. Model Authoring & Framework Decision Tree

1. **Custom Deep Learning, CV, Multimodal, or Foundation Models (Official Default):**
   Use **Flax NNX (`flax.nnx`, `0.12.12+`)**. PyGraph reference semantics enable Pythonic state (`nnx.Param`, `nnx.Rngs`), model surgery (LoRA/quantization), Treescope inspection, and incremental Linen migration via `nnx.bridge`. Never choose `flax.linen` or `dm-haiku` for new projects.
2. **Pure Functional PyTree Models, Physics-Informed ML, or SciML:**
   Use **Equinox (`equinox`)** -- the co-equal de facto standard alongside Flax NNX, integrating seamlessly with **Diffrax** (ODE/SDE/CDE), **Optimistix** (nonlinear optimization/implicit diff), **Lineax** (linear solvers), and **jaxtyping**.
3. **Production LLM Pretraining or Diffusion Pretraining (Skip Custom Boilerplate):**
   - **MaxText**: Pure Python/JAX LLM pretraining (Gemma 4 26B MoE/31B Dense, DeepSeek-V3 Engram/mHC, Qwen3/3.8, Kimi-K2, Llama, Muon/MuonClip, Blackwell NVFP4). Replaces legacy T5X/PaxML/Praxis.
   - **MaxDiffusion**: Flux/Flux.2-Klein, Wan 2.1/2.2 27B Dual-Expert DiT, LTX-2 Video, SDXL with 2D Ulysses+Ring CP and Tokamax Ring Attention.
4. **Lightweight Research Models (Post-Transformers-v5):**
   Hugging Face `transformers` v5 (Dec 2025) removed all `Flax*` classes. Use **Bonsai (`jax-ml/bonsai`)** (NNX Gemma 3, Qwen 3, Mamba-2, DINOv3), **Levanter (`marin-community/levanter`)** (Haliax named axes), or **EasyDeL**.
5. **LLM Post-Training, Reasoning & Agentic RL:**
   Use **Tunix (`google-tunix 0.1.8+`)**: SFT, LoRA/QLoRA (Qwix), DPO, PPO, GRPO, GSPO, distillation, and multi-turn Agentic RL with async rollouts.

## 3. Core 2026 Training Stack Summary

| Layer | Library (2026 Pin) | Modern Default Pattern |
| :--- | :--- | :--- |
| **Model & State** | **Flax NNX (`0.12.12+`)** or **Equinox** | `nnx.Module` + `nnx.List`/`nnx.Dict` + `nnx.Optimizer(model, tx, wrt=nnx.Param)` + `optimizer.update(model, grads)` |
| **Optimization** | **Optax (`0.2.9`)** | `optax.chain` (grad clip, schedules, `MultiSteps` accum); `optax.contrib.muon` / Shampoo; `optax.lbfgs` (absorbed from EOL `JAXopt`) |
| **Checkpointing** | **Orbax v1 (`orbax-checkpoint 0.11.40+`)** | `orbax.checkpoint.v1` (`arXiv:2605.23066`): `training.Checkpointer`, TensorStore + OCDBT (3.5x faster save / 2x faster load vs PyTorch DCP), async/emergency saves, `CheckpointLayout.SAFETENSORS` |
| **Data Pipeline** | **Grain (`0.2.18+`)** | `MapDataset` (lazy random access, global shuffle) -> `.to_iter_dataset()` -> `.batch()`; ArrayRecord/Bagz/Parquet/GCS; Prometheus telemetry; atomic Orbax checkpointing |
| **Multi-Pod Runtime** | **Pathways** | Single-controller Python client across multi-pod/DCN chips, Megascale XLA, automatic preemption recovery |

### Canonical Flax NNX + Optax + Orbax v1 + Grain Step

```python
import flax.nnx as nnx
import grain
import jax
import jax.numpy as jnp
import optax
from orbax.checkpoint import v1 as ocp

class Block(nnx.Module):
  def __init__(self, dim: int, rngs: nnx.Rngs):
    self.layers = nnx.List([nnx.Linear(dim, dim, rngs=rngs), nnx.Linear(dim, dim, rngs=rngs)])

  def __call__(self, x):
    proj_in, proj_out = self.layers
    return proj_out(nnx.gelu(proj_in(x)))

model = Block(128, rngs=nnx.Rngs(0))
tx = optax.chain(optax.clip_by_global_norm(1.0), optax.contrib.muon(learning_rate=3e-4))
optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)  # Flax 0.12+ requires wrt=

@nnx.jit
def train_step(model, optimizer, x, y):
  def loss_fn(m):
    return jnp.mean((m(x) - y) ** 2)

  loss, grads = nnx.value_and_grad(loss_fn)(model)
  optimizer.update(model, grads)  # Flax 0.12+ passes both model and grads
  return loss

# Deterministic Grain pipeline + Orbax v1 sequence-of-steps checkpointer
ds_iter = iter(grain.MapDataset.range(1000).seed(0).shuffle().to_iter_dataset().batch(32))
ckptr = ocp.training.Checkpointer("/tmp/run_ckpts")
```

## 4. Anti-Pattern Checklist

- **Never** use `pip install jax-ai-stack` for JAX 0.12+ projects (pinned to frozen `2025.10.28` / `jax==0.8.0`).
- **Never** start new code on `flax.linen`, `dm-haiku`, `jaxopt` (EOL), `T5X`, `PaxML`/`Praxis`, `Trax`, `Objax`, or `Elegy`.
- **Never** store NNX submodules in plain Python `list` or `dict` on Flax `0.12+`; wrap them in `nnx.List([...])` and `nnx.Dict({...})` so PyGraph traversal tracks parameters.
- **Never** omit `wrt=` in `nnx.Optimizer(...)` or `model` in `optimizer.update(model, grads)` on Flax `0.12+`.
- **Never** load distributed checkpoints without an `abstract_state` contract when topology/sharding or dtype changes across runs.
- **Never** leave the data loader uncheckpointed in long runs; checkpoint Grain's `DatasetIterator` atomically with Orbax so crashes or loss spikes rewind to the exact sample.
