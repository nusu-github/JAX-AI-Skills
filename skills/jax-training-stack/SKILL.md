---
name: jax-training-stack
description: "Guides 2026 JAX AI Stack training workflows across Flax NNX (0.12.12+), Equinox, Optax (0.2.9), Orbax v1 (0.12.13+), Grain (0.2.19+), Cloud Pathways GA, MaxText, MaxDiffusion, Bonsai, Tunix (0.1.8+), and SciML (Diffrax, Optimistix, Lineax). Use when authoring models, optimizers, checkpoints, data pipelines, or pretraining/RL/SciML jobs. Do not use for stack selection or audits (use jax-advisor), Shardy/shard_map/Refs (use jax-core-sharding), Pallas/Tokamax/Qwix/XProf (use jax-kernels-perf), or vLLM-JAX/XSE/Safetensors/TorchTPU (use jax-serving-interop)."
license: Apache-2.0
---

# JAX Training Stack (2026 Modern Workflows)

Use this skill to design and implement model authoring, optimization, checkpointing, deterministic data pipelines, large-scale pretraining, post-training/RL, and SciML in JAX `0.12.2+` (Python `3.12-3.14`).

- Core training libraries (Flax NNX, Equinox, Optax, Orbax v1, Grain): [Flax NNX, Optax, Orbax & Grain](references/flax-nnx-optax-orbax-grain.md)
- Large-scale & domain frameworks (Cloud Pathways GA, 3-Layer Goodput, MaxText, MaxDiffusion, Bonsai, Tunix, RL Scaling, SciML): [Pretraining, Post-Training & SciML](references/pretraining-posttraining-sciml.md)

## 1. Critical Packaging Guardrail

- **Do NOT install `jax-ai-stack` metapackage** for new projects: PyPI `jax-ai-stack` is frozen at `2025.10.28` (`jax==0.8.0`, `flax==0.12.0`, `optax==0.2.6`, `grain==0.2.13`, `orbax-checkpoint==0.11.26`).
- **Always pin individual packages explicitly** in `pyproject.toml` or `requirements.txt` to target **JAX `0.12.2+`** and **Orbax v1 (`0.12.13+`)** (**PyPI `flax==0.12.12` compatibility note, `DEPS-007`**: PyPI `flax==0.12.12` imports `jax._src.tree_util._registry`, which was removed in `jax 0.12.2` and raises `ImportError` on `from flax import nnx`; pair locked PyPI `flax==0.12.12` with `jax==0.12.1` + `jaxlib==0.12.1`, or install `flax>=0.12.13` / `google/flax` Git `main` when using `jax>=0.12.2`):

```toml
dependencies = [
  "jax>=0.12.2",             # fixes TPU eigh (>256 rows), requires ml_dtypes>=0.7.0; pin jax==0.12.1 if locked to PyPI flax==0.12.12
  "flax>=0.12.12",
  "optax>=0.2.9",
  "orbax-checkpoint>=0.12.13",
  "grain>=0.2.19",
  # "google-metrax>=0.2.4",  # standardized JIT/sharding-safe evaluation metrics (metrax.nnx)
  # "scipy>=1.14",           # optional in 0.12.2; declare explicitly if importing scipy or jax.experimental.sparse.linalg
]
```

## 2. Model Authoring & Framework Decision Tree

1. **Custom Deep Learning, CV, Multimodal, or Foundation Models (Official Default):**
   Use **Flax NNX (`flax.nnx`, `0.12.12+`)**. PyGraph reference semantics enable Pythonic state (`nnx.Param`, `nnx.Rngs`), model surgery (LoRA/quantization), Treescope inspection, and incremental Linen migration via `nnx.bridge`. Pair with **`Pyrefly`** (`[tool.pyrefly]`) + **`Ruff`**. Never choose `flax.linen` or `dm-haiku` for new projects.
2. **Pure Functional PyTree Models, Physics-Informed ML, or SciML:**
   Use **Equinox (`equinox`)** -- the co-equal de facto standard alongside Flax NNX, integrating seamlessly with **Diffrax** (ODE/SDE/CDE), **Optimistix** (nonlinear optimization/implicit diff), **Lineax** (linear solvers), **jaxtyping**, and **`Pyright` / `basedpyright`**.
3. **Production LLM Pretraining or Diffusion Pretraining (Skip Custom Boilerplate):**
   - **MaxText**: Pure Python/JAX LLM pretraining (Gemma 4 26B MoE/31B Dense, DeepSeek-V3 Engram/mHC, Qwen3/3.8, Olmo MoE, Kimi-K2/K3, Llama, 4 context-parallel strategies, Muon/MuonClip, Blackwell `te_nvfp4`). Replaces legacy T5X/PaxML/Praxis. Size Roofline & ICI/DCN communication bounds with **`jax-ml/scaling-book`** and hardware-aligned architecture rules (256-dim alignment, LatentMoE, FP8 block>=512) with **`AI-Hypercomputer/tpu-codesign`**.
   - **MaxDiffusion**: Flux/Flux.2-Klein, Wan 2.1/2.2 27B Dual-Expert DiT, LTX-2 Video, SDXL with 2D Ulysses+Ring CP and Tokamax Ring Attention. For **continuous `batch=1` video/world-model streaming**, use **Ulysses CP** (outperforms TP/Ring on per-step latency) with **native BF16 — ban FP8** to prevent cross-chunk quantization drift. Unit-test sharding on virtual multi-CPU devices (`jax_num_cpu_devices`, see `jax-testing-debugging`), wrap repeated blocks in `lax.fori_loop`, and benchmark MFU against **MaxText**.
4. **Minimal & Research LLM Implementations (Post-Transformers-v5):**
   Hugging Face `transformers` v5 (Dec 2025) removed all `Flax*` classes. Use **`jax-ml/jax-llm-examples`** (high-performance pure-JAX Gemma 4, DeepSeek R1, Llama 4, Qwen 3, Kimi K2, OpenAI GPT-OSS, Nemotron 3 Nano), **Bonsai (`jax-ml/bonsai`)** (lightweight NNX Gemma 3, Qwen 3, Mamba-2, DINOv3), **Simply (`google-deepmind/simply`)** (minimal self-contained LLM/RL research + `Amplio` agent harness; install from GitHub, not unrelated PyPI `simply`), **Gemma (`gemma>=4.0.1`)**, **Levanter (`marin-community/levanter`)**, or **EasyDeL**.
5. **LLM Post-Training, Reasoning & Agentic RL:**
   Use **Tunix (`google-tunix 0.1.8+`)**: SFT, LoRA/QLoRA (Qwix), DPO, PPO, GRPO, GSPO, distillation, and multi-turn Agentic RL with async rollouts. Scale RL fleets with **`tpu-sync-jax` (`0.1.1+`)** (validated on `Cloud TPU v6e` and `TPU7x`; strictly match `jaxlib` header ABI), **`llm-d 1.1`** cooperative time-slicing, **GKE Agent Sandbox (GA)** + RL SDK, and **OpenRL (CNCF Sandbox)**.

## 3. Core 2026 Training Stack Summary

| Layer | Library (2026 Pin) | Modern Default Pattern |
| :--- | :--- | :--- |
| **Model & State** | **Flax NNX (`0.12.12+`)** or **Equinox** | `nnx.Module` + `nnx.List`/`nnx.Dict` + `nnx.Optimizer(model, tx, wrt=nnx.Param)` + `optimizer.update(model, grads)` |
| **Optimization** | **Optax (`0.2.9`)** | `optax.chain` (grad clip, schedules, `MultiSteps` accum); `optax.contrib.muon` / Shampoo; `optax.lbfgs` (absorbed from EOL `JAXopt`; rejects subnormal `eps` at trace time) |
| **Checkpointing** | **Orbax v1 (`orbax-checkpoint 0.12.13+`)** | `orbax.checkpoint.v1` (`ocp.save` / `ocp.load`, replacing deprecated `save_pytree`/`load_pytree`): `training.Checkpointer` (`ContinuousCheckpointingPolicy()` default), TensorStore + OCDBT / Zarr v3, `CompressionPreset`, `v1.training.pathways.Snapshotter`, `SafetensorsLayout` (`F8_E8M0` scales) |
| **Data Pipeline & Eval** | **Grain (`0.2.19+`)** & **Metrax (`google-metrax 0.2.4+`)** | `MapDataset` (`ArrayRecord` / `Bagz` / Parquet / GCS) -> `.to_iter_dataset()` -> `.batch()`; atomic Orbax checkpointing; standard distributed eval metrics via `metrax.nnx` |
| **Multi-Pod Runtime & Goodput** | **Cloud Pathways (GA)** & **`ml-goodput-measurement` (`0.3.0+`)** | IFRT + `JAX_PLATFORMS=proxy` + `pathwaysutils` (`0.1.15+`), persistent GCS compile cache, colocated Grain/Orbax sidecars, suspend-resume & N-1 elastic snapshots, `GoodputRecorder`, Cluster Toolkit (replaces archived `XPK`); **Cloud Storage Rapid**, **Managed Lustre GA**, **TPUDirect** |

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

- **Pure Step, Validation Hygiene & Async Hot Loop (`J-SANS-IO-STEP`, `J-ASYNC-HOTPATH`)**: Keep `train_step` and `eval_step` hoisted at module scope (`IDIOM-005` — never nest `@jax.jit` inside `evaluate()`), wrap sharded validation loops in `with jax.set_mesh(mesh):` under `AxisType.Explicit` (padding or masking trailing validation batches rather than `drop_remainder=False` ragged shapes), and accumulate eval metrics on device via **`Metrax` (`google-metrax`)** before a single end-of-eval `jax.device_get`. Never default training loops to `collect_history=True` per-micro-step `jax.device_get` / `float()` syncs (`IDIOM-006`); host-read scalars only every `log_interval_steps`. When CI enables `jax.numpy_dtype_promotion("strict")`, wrap `tx.update(...)` / `optimizer.update(...)` in `with jax.numpy_dtype_promotion("standard"):` because `optax.scale_by_adam` computes `decay ** count` (`float ** int32`).
- **Single Migration Path (`J-SINGLE-PATH`)**: Retire `nnx.bridge` seams and duplicate wrappers once Linen modules finish migrating (see [jax-engineering-principles.md](../jax-advisor/references/jax-engineering-principles.md)).

### Cloud Pathways GA, 3-Layer Goodput & RL Fleet Scaling

```bash
# Single-controller Cloud Pathways GA runtime + persistent GCS XLA cache
export JAX_PLATFORMS=proxy
export JAX_ENABLE_COMPILATION_CACHE=yes
export JAX_COMPILATION_CACHE_DIR="gs://<bucket>/xla-compile-cache"
# Client uses `pathwaysutils` (0.1.15+) with colocated Python sidecars (Grain/Orbax via shared memory)
```

- **3-Layer Cluster-Level Goodput**: Shift from single-chip MTBF to **64-TPU Cube + OCS** availability (GA `v5e`, `v5p`, `v6e`, `TPU7x`; Preview `TPU 8t` adds native FP4 + SparseCore while `TPU 8i` retires SparseCore for CAE): (1) **Infrastructure** (healthy cubes + OCS reconfiguration), (2) **Framework** (JAX + Pathways hot-swap, suspend-resume & **N-1 slice** elastic resharding from host-memory snapshots without crashing the client), (3) **Application** (Orbax `0.12.13+` continuous/multi-tier checkpointing + atomic Grain `0.2.19+` replay).
- **RL Fleet Efficiency & ABI Safety**: Use **`tpu-sync-jax` (`0.1.1+`)** for lock-free DMA/DCN trainer-to-sampler weight sync (validated on `Cloud TPU v6e` and `TPU7x` only; its C++ extension must strictly match installed `jaxlib` headers to avoid silent delayed memory corruption — never use retired `tpu-raiden-jax`/`tpu-raiden-torch` or mix public PyPI with private `--extra-index-url`) and **`llm-d 1.1` cooperative time-slicing** to interleave inference into RL idle gaps.

## 4. Anti-Pattern Checklist

- **Never** use `pip install jax-ai-stack` for JAX 0.12+ projects (pinned to frozen `2025.10.28` / `jax==0.8.0`), install retired `tpu-raiden-jax`/`tpu-raiden-torch`, or omit `scipy` from dependencies when importing `scipy` / `jax.experimental.sparse.linalg` on `0.12.2+`.
- **Never** start new code on `flax.linen`, `dm-haiku`, `jaxopt` (EOL), `aqtp`/`aqt` (EOL -> `qwix`), `pytype` (archived -> `Pyrefly`/`Pyright`/`ty` + `Ruff`), `xpk` (archived -> Cluster Toolkit), `penzai`/`jraph`/`tree-math` (archived -> `treescope`, NNX/Equinox, `jax.tree`), `T5X`, `PaxML`/`Praxis`, `Trax`, `Objax`, or `Elegy`.
- **Never** store NNX submodules in plain Python `list` or `dict` on Flax `0.12+`; wrap them in `nnx.List([...])` and `nnx.Dict({...})` so PyGraph traversal tracks parameters.
- **Never** omit `wrt=` in `nnx.Optimizer(...)` or `model` in `optimizer.update(model, grads)` on Flax `0.12+`.
- **Never** mix Grain/Orbax/telemetry I/O or per-step `.item()`/`print()` syncs inside compiled `train_step` (`J-SANS-IO-STEP`, `J-ASYNC-HOTPATH`), or keep permanent `nnx.bridge` dual wrappers after migration (`J-SINGLE-PATH`).
- **Never** enable FP8 on continuous `batch=1` video/world-model streaming rollouts (use Ulysses CP + native BF16), or load distributed checkpoints without an `abstract_state` contract when topology/sharding or dtype changes.
- **Never** leave the data loader uncheckpointed in long runs; checkpoint Grain's `DatasetIterator` atomically with Orbax so crashes or loss spikes rewind to the exact sample.
- **Never** allocate multi-slice TPUs without persistent GCS compilation caching (`JAX_COMPILATION_CACHE_DIR`), a virtual multi-CPU sharding test (`jax_num_cpu_devices`, plus `lax.fori_loop` for repeated blocks), or strict `jaxlib` ABI matching for `tpu-sync-jax`.
