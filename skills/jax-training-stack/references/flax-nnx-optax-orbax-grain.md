# Flax NNX, Equinox, Optax, Orbax v1 & Grain Reference

Deep implementation guide for the late-2026 core JAX training stack (JAX `0.12.2+`, Python `3.12-3.14`).

---

## 1. Packaging: Explicit Pinning Over `jax-ai-stack`

The `jax-ai-stack` metapackage on PyPI is frozen at **`2025.10.28`** (`jax==0.8.0`, `flax==0.12.0`, `optax==0.2.6`, `grain==0.2.13`, `orbax-checkpoint==0.11.26`). Always declare explicit version floors instead (`jax[cuda13]` is the recommended default extra for NVIDIA GPUs; `jax>=0.12.2` requires `ml_dtypes>=0.7.0` and fixes TPU `eigh` (>256 rows) silent wrong eigenvalues/hangs; **PyPI `flax==0.12.12` note [`DEPS-007`]**: PyPI `flax==0.12.12` imports removed `jax._src.tree_util._registry` and crashes on `from flax import nnx` under `jax>=0.12.2`, so pair locked PyPI `flax==0.12.12` with `jax==0.12.1` + `jaxlib==0.12.1` until `flax>=0.12.13` or install `google/flax` Git `main`; `scipy` is optional in `0.12.2+` — declare `scipy` explicitly if importing `scipy` or `jax.experimental.sparse.linalg`):

```toml
# pyproject.toml (Python >=3.12; CUDA 13.x GPU or Cloud TPU extras)
[project]
requires-python = ">=3.12"
dependencies = [
  "jax[cuda13]>=0.12.2",       # or jax[tpu]>=0.12.2 (pin ==0.12.1 if locked to PyPI flax==0.12.12)
  "flax>=0.12.12",
  "optax>=0.2.9",
  "orbax-checkpoint>=0.12.13",
  "grain>=0.2.19",
  # "google-metrax>=0.2.4",    # standardized JIT & Explicit-Sharding evaluation metrics
  # "scipy>=1.14",             # only needed if importing scipy or jax.experimental.sparse.linalg
]
```

---

## 2. Flax NNX (`0.12.12+`) Patterns & Model Surgery

Flax NNX (`flax.nnx`) models neural networks as Python reference **PyGraphs** rather than pure stateless dictionaries. Key rules for `0.12.12+`:
- **Submodule containers**: Wrap lists and dicts of modules in `nnx.List([...])` and `nnx.Dict({...})` (plain Python lists/dicts raise errors in `0.12+`).
- **Explicit Optimizer API**: Pass `wrt=nnx.Param` (or another filter) to `nnx.Optimizer(model, tx, wrt=...)`, and pass both `model` and `grads` to `optimizer.update(model, grads)`.
- **Sharding & Visualization**: Attach partition metadata with `nnx.with_partitioning` on initializers/variables (replaces Linen `nn.with_partitioning`) and inspect graphs/arrays visually via **Treescope** (`treescope.show(model)`).

### Functional Boundary, `eval_shape` & LoRA Surgery

Use `nnx.split` / `nnx.merge` / `nnx.update` at functional JAX boundaries, and `nnx.eval_shape` to construct abstract models without HBM allocation before loading checkpoints or applying LoRA surgery:

```python
import flax.nnx as nnx
import jax

# 1. Abstract model creation (zero memory allocation)
abstract_model = nnx.eval_shape(lambda: MyTransformer(rngs=nnx.Rngs(0)))
graphdef, abstract_state = nnx.split(abstract_model)

# 2. Pythonic LoRA surgery on existing nnx.Linear layers
def inject_lora(module: nnx.Module, rank: int, rngs: nnx.Rngs):
  for path, child in list(nnx.iter_graph(module)):
    if isinstance(child, nnx.Linear) and path:
      parent = module
      for key in path[:-1]:
        parent = parent[key] if isinstance(parent, (nnx.List, nnx.Dict, list, dict)) else getattr(parent, key)
      lora_layer = nnx.LoRA(
          in_features=child.in_features,
          lora_rank=rank,
          out_features=child.out_features,
          base_module=child,
          rngs=rngs,
      )
      attr = path[-1]
      if isinstance(parent, (nnx.List, nnx.Dict, list, dict)):
        parent[attr] = lora_layer
      else:
        setattr(parent, attr, lora_layer)

# 3. Selective gradient & optimizer filter for LoRA-only fine-tuning:
lora_filter = nnx.LoRAParam
tx_lora = optax.adamw(1e-4)
lora_opt = nnx.Optimizer(model, tx_lora, wrt=lora_filter)

@nnx.jit
def lora_step(model, lora_opt, batch):
  def loss_fn(m):
    return compute_loss(m, batch)

  diff_state = nnx.DiffState(0, lora_filter)
  loss, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(model)
  lora_opt.update(model, grads)
  return loss
```

### Incremental Linen -> NNX Migration (`nnx.bridge`)

Never start new code in `flax.linen` or `dm-haiku` (both in maintenance mode). Migrate legacy Linen modules gradually via `nnx.bridge`:

```python
# Wrap a legacy Linen module inside a modern NNX model:
legacy_linen = LegacyEncoder(features=256)
nnx_wrapped = nnx.bridge.ToNNX(legacy_linen, rngs=nnx.Rngs(0)).lazy_init(sample_x)

# Or wrap a new NNX submodule inside a legacy Linen parent with nnx.bridge.ToLinen(...)
```

### Standard JAX Evaluation Metrics: `Metrax` (`google-metrax 0.2.4+`, `google/metrax`)

Use **Metrax** (`pip install "google-metrax>=0.2.4"`) for standardized, JIT- and sharding-compatible evaluation metrics across classification, regression, ranking/recommendation, and NLP/LLMs (`Accuracy`, `AUCPR`, `AUCROC`, `RMSE`, `NDCG`, `Perplexity`, `BLEU`, `ROUGE`). Metrax exposes both a stateless functional `clu`-compatible API (`from_model_output` / `merge` / `compute`) and a stateful **Flax NNX** wrapper (`metrax.nnx`):

```python
import flax.nnx as nnx
import jax
import metrax.nnx as mnnx

class EvalMetrics(nnx.Object):
  def __init__(self):
    self.acc = mnnx.Accuracy()
    self.loss = mnnx.Average()

metrics = EvalMetrics()

@nnx.jit
def eval_step(model: nnx.Module, metrics: EvalMetrics, x: jax.Array, y: jax.Array):
  logits = model(x)
  preds = jax.numpy.argmax(logits, axis=-1)
  loss = jax.numpy.mean((jax.nn.one_hot(y, logits.shape[-1]) - jax.nn.softmax(logits)) ** 2)
  metrics.acc.update(predictions=preds, labels=y)
  metrics.loss.update(values=loss)

# Read host scalars only at epoch/eval boundaries (J-ASYNC-HOTPATH):
# - Always hoist @nnx.jit / @jax.jit eval_step to module scope (never nest inside evaluate(), IDIOM-005).
# - Under AxisType.Explicit, wrap the validation loop in `with jax.set_mesh(mesh):` and pad/mask trailing remainder batches so shapes stay static and divisible by mesh.shape["data"].
# final_acc = float(metrics.acc.compute()); metrics.acc.reset()
```

---

## 3. Equinox: Functional PyTree & SciML Standard

**Equinox** treats models as callable PyTrees where array leaves are dynamic and non-array leaves (hyperparameters, activation functions) are static. Use `eqx.filter_jit`, `eqx.filter_value_and_grad`, and `eqx.filter_shard` to compose cleanly with JAX Explicit Sharding:

```python
import equinox as eqx
import jax
import optax

class MLP(eqx.Module):
  layers: list

  def __init__(self, key):
    k1, k2 = jax.random.split(key)
    self.layers = [eqx.nn.Linear(64, 64, key=k1), eqx.nn.Linear(64, 10, key=k2)]

  def __call__(self, x):
    proj_in, proj_out = self.layers
    return proj_out(jax.nn.gelu(proj_in(x)))

@eqx.filter_jit
def step(model, opt_state, tx, x, y):
  def loss_fn(m):
    preds = jax.vmap(m)(x)
    return optax.softmax_cross_entropy_with_integer_labels(preds, y).mean()

  loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
  updates, opt_state = tx.update(grads, opt_state, eqx.filter(model, eqx.is_array))
  model = eqx.apply_updates(model, updates)
  return model, opt_state, loss
```

---

## 4. Optax (`0.2.9`): Chains, Muon, Shampoo & L-BFGS

Optax (`0.2.9`) absorbed L-BFGS, projections, and optimization primitives from retired **JAXopt**. When tests enable `jax.numpy_dtype_promotion("strict")`, wrap `tx.update(...)` / `optimizer.update(...)` inside `with jax.numpy_dtype_promotion("standard"):` because `optax.scale_by_adam` (`bias_correction`) evaluates `decay ** count` (`float ** int32`). If your config exposes an `optimizer` selector (e.g., `"muon"` vs `"adamw"`), wire `"muon"` directly to `optax.contrib.muon` and raise `ValueError` on unknown names rather than silently falling back to `optax.adamw`.

- **Composable chains (`optax.chain`)**: Combine `optax.clip_by_global_norm(1.0)`, schedules (`optax.warmup_cosine_decay_schedule`), and optimizers; wrap with `optax.MultiSteps(tx, every_k_schedule=4)` for gradient accumulation.
- **Subnormal `eps` trace-time check (`0.2.9`)**: Scale transforms (`adam`, `adamw`, `rmsprop`, `adagrad`, etc.) raise an explicit trace-time error if a concrete `eps` underflows into a subnormal value for the optimizer state dtype (for example, `eps=1e-8` with `mu_dtype=jnp.float16`). Keep second moments in `float32`/`bfloat16` or set `eps >= 1e-7` for `float16` states.
- **Muon (`optax.contrib.muon`)**: Applies Newton-Schulz orthogonalized momentum to 2D matrix parameters and automatically falls back to AdamW for embeddings/1D norms/biases (override with `muon_weight_mask` or `MuonDimensionNumbers` for >2D tensors). Widely used in MaxText LLM pretraining alongside **Shampoo**.
- **L-BFGS (`optax.lbfgs`)**: Second-order quasi-Newton optimization with built-in zoom linesearch (`optax.value_and_grad_from_state`) for SciML, PINNs, and low-batch fine-tuning.
- **K-FAC Second-Order Curvature (`google-deepmind/kfac-jax`, `kfac-jax>=0.0.8`)**: Kronecker-factored approximate curvature optimizer and Fisher estimator built on `optax` + `distrax` for PINNs, quantum variational Monte Carlo (FermiNet), and stiff curvature landscapes where first-order AdamW/Muon stalls.

---

## 5. Orbax v1 (`orbax-checkpoint 0.12.13+`, `arXiv:2605.23066`)

Use the concise **`orbax.checkpoint.v1`** API (`from orbax.checkpoint import v1 as ocp`, re-exporting `orbax.checkpoint.experimental.v1`) backed by **TensorStore + OCDBT / Zarr v3**:

- **Singular checkpoints (`ocp.save` / `ocp.load`)**: Use **`ocp.save(path, state)`** and **`ocp.load(path, abstract_state)`** (plus `save_async` / `load_async`, `save_checkpointables` / `load_checkpointables`, and `ocp.metadata`). Note that `save_pytree*`, `load_pytree*`, and `pytree_metadata` are **deprecated** in `orbax-checkpoint 0.12.13+`.
- **Sequence-of-steps & Pathways snapshots (`0.12.13+`)**: `ocp.training.Checkpointer(directory)` defaults to `save_decision_policy=ContinuousCheckpointingPolicy()` for zero-idle async background saves, retention/GC, multi-tier / emergency checkpointing, `CompressionPreset` profiles, slice-0-down Pathways colocated save resilience, and `ocp.training.pathways.Snapshotter` for fast host-memory snapshots.
- **Topology-agnostic resharding & casting**: Pass an `abstract_state` PyTree of `jax.ShapeDtypeStruct(..., sharding=NamedSharding(...))` (e.g., via `nnx.eval_shape`) to `ocp.load(...)` / `load_checkpointables(...)` so Orbax validates shapes/dtypes and streams directly into the target mesh without doubling peak HBM.
- **OCDBT sizing & `TensorStore` (`google/tensorstore`, `tensorstore>=0.1.87`)**: Orbax v1 and XSE rely on **TensorStore**'s async C++/Python multi-dimensional storage engine (GCS, S3, local NVMe, optimistic concurrency, ACID transactions, **OCDBT**, and **Zarr v3**). OCDBT coalesces array shards into ~2 GiB chunks for large multi-host models (Llama 70B/405B+); for tiny single-host models, non-OCDBT avoids B+ tree merge overhead. TensorStore can also be queried directly (`import tensorstore as ts`) for out-of-core scientific volumes and sharded array datasets.
- **Direct Safetensors loading (`SafetensorsLayout`)**: Supports `F8_E8M0` block-scaled FP8/MXFP8 metadata and header-cached parallel multi-file streaming via `CheckpointLayout.SAFETENSORS`:

```python
from orbax.checkpoint import v1 as ocp

with ocp.Context(checkpoint_layout=ocp.options.CheckpointLayout.SAFETENSORS):
  weights = ocp.load("/models/gemma/model.safetensors", abstract_state)
```

---

## 6. Grain (`0.2.19+`): Deterministic Pipelines & Exact Replay

**Grain** provides pure-CPU, TF-free deterministic data loading (`MapDataset` for random-access sources like ArrayRecord, Bagz, Parquet, GCS; `IterDataset` for sequential streaming/batching) with Prometheus telemetry:

- Always perform `.seed()`, `.shuffle()`, `.map()`, and `.mix()` on `MapDataset` **before** calling `.to_iter_dataset()` and `.batch()` (global out-of-core shuffle happens at the index level with negligible RAM).
- **Random-access storage formats (`ArrayRecord` & `Bagz`)**: Prefer **`google/array_record`** (`pip install "array-record>=0.10.0"`, Riegeli-derived random-access replacement for sequential TFRecord) or **`google-deepmind/bagz`** (`pip install "bagz>=0.3.8"`, `bagz-gcs` for direct GCS indexed per-record compressed strings used by `gemma`) to back `grain.MapDataset`.
- **On-device image transforms (`dm-pix`) vs. pure-`np` Grain workers**: Keep Grain `map` / `MapTransform` functions in **`numpy` (`np`)**, never `jax.numpy` (`jnp`): `mp_prefetch` spawns worker subprocesses where touching `jnp` initializes a separate PJRT client and triggers per-worker GPU VRAM preallocation (`GPU_0_bfc`) or TPU device-lock contention before copying outputs back to host `SharedMemoryArray`. Run differentiable or accelerator-batched image augmentations inside the main process's `@jax.jit` / `jax.vmap` step with **`google-deepmind/dm_pix`** (`pip install "dm-pix>=0.5.0"`; ignore legacy `pmap` snippets in older docs).
- Use `grain.experimental.ElasticIterator` when resuming a run onto a different shard count or global batch size.
- **Atomic checkpointing with Orbax**: Grain `DatasetIterator` implements `ocp.StatefulCheckpointable` (or `grain.checkpoint.CheckpointSave`/`CheckpointRestore` for Orbax v0 `Composite`), checkpointing index offsets alongside model/optimizer state so preemption or loss-spike rewind resumes at the exact record.

```python
import grain
from orbax.checkpoint import v1 as ocp

ds = (
    grain.MapDataset.source(array_record_source)
    .seed(42)
    .shuffle()
    .map(tokenize_fn)
    .to_iter_dataset(read_options=grain.ReadOptions(num_threads=16, prefetch_buffer_size=500))
    .batch(global_batch_size, drop_remainder=True)
)
ds_iter = iter(ds)

ckptr = ocp.training.Checkpointer("/gs/bucket/run_01")
# Save model/opt state and Grain DatasetIterator together atomically:
ckptr.save_checkpointables_async(step, {"state": state, "data": ds_iter})
# On restart: restore via ckptr.load_checkpointables(step=None, abstract_checkpointables={"state": abstract_state, "data": ds_iter})
```
