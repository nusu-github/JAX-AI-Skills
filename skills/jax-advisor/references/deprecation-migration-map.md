# 2026 Legacy-to-Modern JAX Migration Map

Use this reference when auditing or modernizing existing JAX, Flax, Haiku, JAXopt, JetStream, or TensorFlow/JAX hybrid codebases. Run automated detection first:

```bash
python3 scripts/audit_jax_project.py /path/to/repo --json
python3 scripts/audit_jax_project.py /path/to/repo --fail-on error
```

## 1. Exhaustive Library & API Deprecation Table

| Legacy Library / API | Audit Rule | 2026 Status | Recommended Migration Target |
| :--- | :--- | :--- | :--- |
| **`jax-ai-stack` metapackage** | `DEPS-001` | **Frozen at `2025.10.28`** (`jax==0.8.0`, `flax==0.12.0`, `optax==0.2.6`) | Pin individual packages explicitly (`jax>=0.12.2`, `flax>=0.12.12`, `optax>=0.2.9`, `orbax-checkpoint>=0.12.13`, `grain>=0.2.19`). |
| **Core stack pins below late-2026 floor (`jax>=0.12.1`, `orbax-checkpoint>=0.11.40`, `ml-dtypes<0.7.0`)** | `DEPS-005` | **Below recommended 2026 floor** | Upgrade minimum floors where compatible (`jax>=0.12.2` w/ TPU `eigh` >256 rows fix [or `jax==0.12.1` when locked to PyPI `flax==0.12.12`], `jaxlib>=0.12.2` [or `0.12.1` w/ `flax==0.12.12`], `ml-dtypes>=0.7.0`, `flax>=0.12.12`, `optax>=0.2.9`, `orbax-checkpoint>=0.12.13`, `grain>=0.2.19`, `qwix>=0.1.10`, `beartype>=0.23`, `ai-edge-litert>=2.5.0`). |
| **Undeclared `scipy` runtime import in `jax>=0.12.2` repo** | `DEPS-006` | **`scipy` optional for core JAX (`0.12.2+`)** | Declare `scipy` explicitly in `pyproject.toml`/`requirements*.txt` whenever importing `scipy` or `jax.experimental.sparse.linalg` (`jax.scipy` works without `scipy`). |
| **PyPI `flax==0.12.12` paired with `jax>=0.12.2`** | `DEPS-007` | **Runtime `ImportError` (`jax._src.tree_util._registry` removed in `jax 0.12.2`)** | Pair PyPI `flax==0.12.12` with `jax==0.12.1` and `jaxlib==0.12.1`, or upgrade to `flax>=0.12.13` (or `google/flax` Git `main`) when using `jax>=0.12.2`. |
| **HF `transformers` `Flax*` (`FlaxAutoModel`, `FlaxPreTrainedModel`)** | `API-001` | **Removed** (Transformers v5, Dec 2025; PyTorch-only) | Direct **Safetensors** load (`Orbax v1 CheckpointLayout`) into **Bonsai**, **MaxText**, **EasyDeL**, **Tunix**, **Keras 3**, or run PyTorch code via **`TorchTPU` OSS (`torch_tpu`)** / **`torchax`**. |
| **JetStream** | `DEPS-002` | **Archived read-only** (Feb 1, 2026) | **vLLM-JAX** (`vllm-project/vllm-jax`; PyTorch-native TPU serving uses `vllm-torchtpu`) or **SGLang-JAX** (`sgl-project/sglang-jax`) with **`llm-d 1.1` + `TPU Sync`**. |
| **`tpu-raiden-jax` / `tpu-raiden-torch`** | `DEPS-002` | **Retired & unmanaged on PyPI** (supply-chain risk) | **`tpu-sync-jax` / `tpu-sync-torch`** (`google/tpu-sync`, verifying strict `jaxlib` header ABI match; validated on `v6e`/`TPU7x`). |
| **`ai-edge-torch`** | `DEPS-002` | **Deprecated / Renamed** (`0.7.2` PyPI notice) | **`litert-torch`** (PyTorch -> LiteRT; includes internal `litert_torch.backend.jax_bridge`), or **`jax.export -> IREE`** / **`jax2tf -> SavedModel -> TFLiteConverter` (`ai-edge-litert`)** for OSS JAX models. |
| **`ai-edge-quantizer`** | `DEPS-002` | **Deprecated & Archived** (Nov 2026; PyPI `0.10.1` notice) | **`litert-quantizer`** (`0.13.0+`, `import litert_quantizer`, CLI `litert-quantizer` or `LiteRT-CLI`). |
| **`ai-edge-jax` (`import ai_edge_jax`)** | `DEPS-002` | **Not published on PyPI (HTTP 404)** (Google-internal Copybara build target) | **`jax.export` (StableHLO) -> IREE** (`.vmfb` / C runtime) for pure-JAX edge, or **`jax2tf -> SavedModel -> TFLiteConverter` + `litert-quantizer` / `LiteRT-CLI`** when `.tflite` / mobile NPU `ML Drift` is required in OSS. |
| **AQT (`aqtp` / `aqt`)** | `DEPS-002` | **EOL declared** (`google/aqt` README; PyPI `aqtp` frozen at `0.9.0`, while PyPI `aqt` is unrelated Anki GUI) | **`Qwix`** (`qwix>=0.1.10`: `QtProvider` / `QtRule` for XLA QAT/QT & SR, `OdmlQatProvider` for ODML). |
| **XPK (`xpk`, `AI-Hypercomputer/xpk`)** | `DEPS-002` | **Deprecated & Archived** (Nov 4, 2026; PyPI `1.16.0`) | **Google Cloud Cluster Toolkit** (`GoogleCloudPlatform/cluster-toolkit`, declarative Terraform/Packer blueprints used by `tpu-recipes` / `gpu-recipes`). |
| **`torchprime` (`AI-Hypercomputer/torchprime`)** | `DEPS-002` | **Archived** (Mar 3, 2026; not on PyPI) | **`TorchTPU` OSS** (`google-pytorch/torch_tpu`, `TorchTitan` + SimpleFSDP) for 100% PyTorch on TPU, or **MaxText** for native JAX. |
| **JAXopt** (`jaxopt`) | `DEPS-002` | **EOL / Unmaintained** (PyPI notice) | **Optax** (`0.2.9` L-BFGS, projections, losses) or **Optimistix** (nonlinear optimization, root finding, least squares, implicit diff). |
| **`pytype`** (`google/pytype`) | `DEPS-002` | **Archived** (Mar 16, 2026; frozen at `2024.10.11`, Python `<=3.12`) | **`Pyrefly`** (`[tool.pyrefly]`, non-SemVer — pin explicitly; experimental `@static_jaxtyping` in `pyrefly-shape-extensions` via `from shape_extensions import static_jaxtyping`), **`Pyright` / `basedpyright`** (Equinox/SciML), or **`ty`** (`uv`+`ruff`+`ty`), paired with **`jaxtyping` + `beartype`** and **`Ruff`**. |
| **`PyTorch/XLA` (`torch_xla` / `torch-xla`)** | `DEPS-004` | **Deprecated on Cloud TPU** (Oct 2026) | **`TorchTPU` OSS (`torch_tpu`, `pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu`)** to stay 100% PyTorch on TPUs, **`torchax`** for staged porting, or **Native JAX**. |
| **Haiku (`dm-haiku`)** | `DEPS-003` | **Maintenance mode** (`WARNING`) | **Flax NNX** (`flax.nnx`) or **Equinox**. |
| **Penzai (`penzai`)** | `DEPS-003` | **Archived** (Jun 2025, `0.2.5`, `INFO`) | Standalone active **Treescope** (`treescope>=0.1.11`, `google-deepmind/treescope`) for interactive PyTree/tensor inspection; **Flax NNX** or **Equinox** for models. |
| **Jraph / `tree-math` / `neural-tangents` / JAX-CFD** | `DEPS-003` | **Archived / Unmaintained** (`jraph`, `tree-math`, `neural-tangents` archived; `jax-cfd` unmaintained notice; `INFO`) | **Flax NNX / Equinox** (custom GNN PyTrees replacing `jraph`), **`jax.tree` / `optax.tree` / `equinox`** (replacing `tree-math`), and **JAX-Fluids / PhiFlow / Exponax** (replacing `jax-cfd`). |
| **Flax Linen (`flax.linen`)** | `API-008` | **Maintenance mode** (split docs; avoid in new code) | **Flax NNX** (`flax.nnx`); migrate incrementally via **`flax.nnx.bridge`**. |
| **Trax / Objax / Elegy** | `DEPS-002` | **Stalled / Legacy** | **Flax NNX**, **Equinox**, or **Keras 3** (for Keras-style workflows). |
| **T5X / Pax (`paxml`) / Praxis** | `DEPS-002` | **Legacy Google infra** | **MaxText** + **Flax NNX** + **Grain** + **Orbax v1** + **Pathways**. |
| **`jax2tf` -> TF Serving** | `API-007` | **Legacy server detour** (TF 2.21+ maintenance Mar 2026; `INFO`) | **XLA Serving Engine (`XSE`, `xla-saved-model`) + Orbax Serialization** or **Direct PJRT C API** (server), and **`jax.export` -> IREE** (pure-JAX edge); note **`jax2tf -> SavedModel -> TFLiteConverter`** remains the documented OSS bridge when targeting **LiteRT (`ML Drift` / mobile NPU `.tflite`)** since `ai_edge_jax` is not on PyPI. |
| **GSPMD / `jax_use_shardy_partitioner`** | `API-006` | **Retired / No-op flag** | **Shardy** (default MLIR partitioner) with `jax.jit` + `NamedSharding` / `AxisType.Explicit`. |
| **`jax_use_simplified_jaxpr_constants` / `jax_accurate_default_erfc`** | `API-015` | **Removed** (JAX 0.12.2) | Set `jax_embedded_constants_max_bytes=-1` (`jax_allowed_constants_max_bytes` caps closed-over constants); default `lax.erfc` lowering is permanent. |
| **`jax.experimental.host_callback`** | `API-002` | **Removed** | `jax.debug.callback` (inspection/logging) or `jax.experimental.io_callback` (ordered I/O returning values). |
| **`jax.experimental.pallas.triton` / `jax.pallas.triton` / `jaxlib.triton`** | `API-012` | **Removed** (JAX 0.12.2) | **`jax.pallas.mosaic_gpu`** or official Triton bindings via **`jax_triton`** (`jax-ml/jax-triton`); note **`jax.experimental.pallas.ops`** stays under `experimental`. |
| **`jax.experimental.pallas`** | `API-003` | **Promoted to top-level** (JAX 0.12.1; excludes `.ops`) | **`jax.pallas`** (`tpu`, `tpu_sc`, `mosaic_gpu`, `fuser`; keep `jax.experimental.pallas.ops` as-is because `jax.pallas.ops` does not exist). |
| **`jax.experimental.thunky`** | `API-013` | **Promoted to top-level** (JAX 0.12.2; deprecated) | **`jax.executor`** (`import jax.executor` for XLA GPU `ThunkExecutor` programs). |
| **`jax.experimental.shard_map`** | `API-004` | **Promoted to top-level** | **`jax.shard_map`**. |
| **`jax.experimental.export` / raw `compiler_ir()`** | `API-011` | **Deprecated** / unversioned | Top-level **`jax.export`** (`Exported` + StableHLO VHLO bytecode; 6mo backward / 3wk forward `jaxlib`, 5yr/2yr StableHLO opset). |
| **`jax.lax.psend` / `jax.lax.precv`** | `API-014` | **Deprecated** (JAX 0.12) | `jax.shard_map` collectives (`jax.lax.ppermute`, `all_to_all`, `psum_scatter`). |
| **Legacy `jax.pmap`** | `API-005` | Unified onto `jit`+`shard_map` (0.9.2+; no implicit resharding) | `jax.jit` + `NamedSharding` (global array view) or `jax.shard_map` (explicit per-device collectives). |
| **`jax.device_put_sharded` / `jax.device_put_replicated` / `jax.sharding.PmapSharding`** | `API-016` | **Removed** (JAX 0.10.0) | `jax.device_put(x, NamedSharding(mesh, spec))` or `jax.make_array_from_process_local_data`. |
| **Direct `with mesh:` context manager** | `API-017` | **Deprecated** (JAX 0.10.1+; slated for removal) | **`with jax.set_mesh(mesh):`** (scoped, thread-safe) or module-level `jax.set_mesh(mesh)`. |
| **`jax.random.PRNGKey`** | `API-009` | **Legacy untyped key** | **`jax.random.key`** (typed key arrays). |
| **Legacy XLA custom call (`register_custom_call_target`)** | `API-010` | **Replaced** | **`jax.ffi`** (`jax.ffi.ffi_call` / `register_ffi_target`) or **NVIDIA CuTe DSL** (`cutlass.jax.cutlass_call`). |
| **Orbax v1 `save_pytree*` / `load_pytree*` / `pytree_metadata`** | `API-018` | **Deprecated** (`orbax-checkpoint 0.12.13+`) | **`ocp.save` / `ocp.save_async`**, **`ocp.load` / `ocp.load_async`**, `ocp.metadata`, or `save_checkpointables` / `load_checkpointables`. |
| **Legacy Orbax v0 (`CheckpointManager`, `PyTreeCheckpointer`, `StandardCheckpointer`)** | `API-019` | **Superseded by v1** (`0.12.13+`) | **`orbax.checkpoint.v1`** (`from orbax.checkpoint import v1 as ocp`: `ocp.training.Checkpointer`, `ocp.save`, `ocp.load`). |
| **`orbax.checkpoint.experimental.v1` import path** | `API-020` | **Promoted to canonical `orbax.checkpoint.v1`** (`0.12.13+`) | **`from orbax.checkpoint import v1 as ocp`**. |
| **`jnp.linalg.qr(..., mode="full")`** | `API-021` | **Deprecated** (JAX `0.12.2`, NumPy 2.6 alignment) | **`jnp.linalg.qr(..., mode="reduced")`** (or `"complete"` if full Q is explicitly required). |
| **High-dim `jnp.dot(a, b)` (`a.ndim>=2 and b.ndim>2`)** | `API-022` | **Deprecated** (JAX `0.12.2`, NumPy 2.6 alignment) | **`jnp.tensordot(a, b, axes=(-1, -2))`** or **`jnp.matmul(a, b)`**. |
| **`warp.jax_experimental` (`wp.jax_experimental`)** | `API-023` | **Removed** (deprecated in NVIDIA Warp `1.14`, removed in `1.18.0`) | Top-level **`warp.jax_kernel()`**, **`warp.jax_callable()`**, **`warp.from_jax()`**, and **`warp.to_jax()`** (`warp-lang>=1.20`, `jax.ffi`-backed). |
| **`jax.sharding.SingleDeviceSharding`** | `API-024` | **Deprecated** (JAX `0.12.1+`, `INFO`) | **`jax.sharding.make_single_device_sharding(device)`** for construction and **`jax.sharding.is_single_device_sharding(sharding)`** for runtime checks. |
| **`@jaxtyped` or `@chex.assert_max_traces` placed above `@jax.jit`** | `IDIOM-003` | **Per-call Python overhead / counts calls instead of XLA traces** | Place `@jax.jit` outermost **above** `@jaxtyped(typechecker=beartype)` and `@chex.assert_max_traces(...)`. |
| **`from __future__ import annotations` in `jaxtyping` packages** | `IDIOM-004` | **Breaks runtime/trace-time shape checks & `--jaxtyping-packages`** | Remove `__future__.annotations` across `jaxtyping`-checked packages (Python 3.12-3.14; PEP 649 in 3.14) and keep `FA` off in Ruff. |
| **Nested `@jit` closure inside non-JIT function (`evaluate(...)`)** | `IDIOM-005` | **Per-call JIT cache miss & recompilation** | Hoist `@jax.jit` / `@nnx.jit` / `@eqx.filter_jit` functions to module top-level (or return/cache the compiled closure). |
| **Unconditional per-step host sync (`float()` / `.item()` / `np.asarray()` / `jax.device_get()`) in loop** | `IDIOM-006` | **Per-step D2H stall (`J-ASYNC-HOTPATH`)** | Throttle scalar metric reads to `log_interval_steps`; in evaluation loops, use 1-step async prefetch or on-device accumulation/Top-K reduction before `jax.device_get`. |
| **`jaxtyping` unactivated or only partially wired across modules** | `IDIOM-007` | **Annotations unchecked in undecorated modules** | Add `beartype>=0.23` to dev dependencies and configure `pytest --jaxtyping-packages=<pkg>,beartype.beartype` in `[tool.pytest.ini_options]`. |
| **`# noqa: F821` on 1D `jaxtyping` shape strings (`Float[Array, "n"]`)** | `IDIOM-008` | **Suppresses real undefined-name errors** | Prepend a leading space on 1D axis strings (`Float[Array, " n"]`) and remove `# noqa: F821`. |
| **Sharding tests in `tests/` without `jax_num_cpu_devices`** | `IDIOM-009` | **Bare `pytest` silently degenerates to 1 CPU** | Set `jax.config.update("jax_num_cpu_devices", 8)` at the top of `tests/conftest.py` and `assert jax.device_count() > 1`. |
| **Scalar `float` thresholds/weights in `@jit` `static_argnames` / `static_argnums`** | `IDIOM-010` | **XLA recompilation on every float value change** | Pass scalar `float` hyperparameters/thresholds as traced JAX arguments unless the `float` determines static output shapes or Python control-flow branching; keep shape/branch-determining args static. |
| **Grain `.batch(...).to_iter_dataset(...)` inverted pipeline order** | `IDIOM-011` | **Changes iterator checkpoint state across worker/thread modes** | Call `.to_iter_dataset(...)` on `MapDataset` **before** `.batch(...)` across all worker/thread configurations. |
| **`[tool.ruff.lint]` selecting `"FA"` or missing `"F722"` ignore with `jaxtyping`** | `IDIOM-012` | **Breaks runtime `jaxtyping` or rejects multi-axis shape strings** | Remove `"FA"` from Ruff `select` and add `ignore = ["F722", "E731", "E741"]` in `[tool.ruff.lint]`. |
| **Bare early `return` in `test_*` guards or hardcoded `.gemini/antigravity/brain/` scratch paths** | `IDIOM-013` | **Reports false green `PASSED` instead of `SKIPPED` / leaks ephemeral session paths** | Call `pytest.skip(...)` or `pytest.importorskip(...)` when optional deps/weights/GPUs are missing, and resolve external paths via env vars or `tmp_path` fixtures (`WARNING`). |

## 2. Concrete Code Migration Patterns

### 2.1 Flax Linen -> Flax NNX (Incremental via `nnx.bridge` or Direct)

Use `flax.nnx.bridge` to embed existing `flax.linen` modules inside NNX models (or vice versa) without a risky big-bang rewrite, then convert leaf modules to native `nnx.Module`:

```python
# Before (legacy flax.linen)
import flax.linen as nn

class LegacyMLP(nn.Module):
    features: int
    @nn.compact
    def __call__(self, x):
        return nn.Dense(self.features)(nn.relu(nn.Dense(self.features)(x)))

# Incremental bridge (transitional)
from flax import nnx
bridged = nnx.bridge.ToNNX(LegacyMLP(features=256), rngs=nnx.Rngs(0))
# Initialize parameters once with: nnx.bridge.lazy_init(bridged, sample_x)

# After (native 2026 Flax NNX)
class ModernMLP(nnx.Module):
    def __init__(self, din: int, dout: int, *, rngs: nnx.Rngs):
        self.fc1 = nnx.Linear(din, dout, rngs=rngs)
        self.fc2 = nnx.Linear(dout, dout, rngs=rngs)

    def __call__(self, x):
        return self.fc2(nnx.relu(self.fc1(x)))
```

### 2.2 `pmap` / `device_put_sharded` / `with mesh:` -> `jit` + `NamedSharding` / `with jax.set_mesh(mesh):`

Remove any `jax_use_shardy_partitioner` config updates (GSPMD is retired; Shardy is standard), replace removed C++ `pmap` placement helpers (`jax.device_put_sharded`, `jax.device_put_replicated`, `PmapSharding`) with `jax.device_put(..., NamedSharding)`, and replace deprecated `with mesh:` blocks with `with jax.set_mesh(mesh):`:

```python
# Before (legacy pmap + device_put_replicated + with mesh:)
# jax.config.update("jax_use_shardy_partitioner", True)  # Retired no-op
# from jax.experimental.shard_map import shard_map
# replicated_state = jax.device_put_replicated(state, jax.local_devices())  # Removed
# with mesh:  # Deprecated (API-017)
#     out = jax.pmap(step)(replicated_state, sharded_batch)

# After Option A: Global-view Explicit Sharding on Shardy
import jax
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

mesh = jax.make_mesh((4, 2), ("data", "model"), axis_types=(AxisType.Explicit, AxisType.Explicit))
replicated_sharding = NamedSharding(mesh, P())
in_sharding = NamedSharding(mesh, P("data", None))

@jax.jit
def step(params, batch):
    # jax.typeof(batch).sharding tracks layout (including unreduced/reduced) at trace time
    return params @ batch

params_repl = jax.device_put(params, replicated_sharding)
batch_sharded = jax.device_put(batch, in_sharding)
with jax.set_mesh(mesh):
    out = step(params_repl, batch_sharded)

# After Option B: Top-level Manual Per-Device SPMD
from functools import partial

@partial(jax.shard_map, mesh=mesh, in_specs=P("data", None), out_specs=P(None, None))
def manual_reduce(x_local):
    return jax.lax.psum(x_local, axis_name="data")
```

### 2.3 `host_callback` -> `jax.debug.callback` / `jax.experimental.io_callback`

```python
# Before (removed in modern JAX)
# from jax.experimental import host_callback
# host_callback.id_tap(lambda x, _: print(x), val)

# After: Side-effect debugging / logging
import jax
jax.debug.callback(lambda x: print("metric:", x), val)

# After: Ordered external I/O that returns a value to JAX computation
res = jax.experimental.io_callback(fetch_external_array, jax.ShapeDtypeStruct((4,), jax.numpy.float32), idx)
```

### 2.4 JAXopt -> Optax (`0.2.9`) or Optimistix

```python
# Before (EOL jaxopt)
# import jaxopt
# solver = jaxopt.LBFGS(fun=loss_fn)

# After Option A: Optax gradient-based optimization (L-BFGS, AdamW, Muon)
import optax
optimizer = optax.lbfgs()  # or optax.chain(optax.clip_by_global_norm(1.0), optax.contrib.muon(1e-3))

# After Option B: Optimistix for scientific root-finding, least-squares, implicit diff
import optimistix as optx
sol = optx.minimise(loss_fn, optx.BFGS(rtol=1e-6, atol=1e-6), y0=init_params)
```

### 2.5 HF `Flax*` (Removed in Transformers v5) -> Safetensors / `torchax` / Bonsai / `jax-llm-examples`

Because `transformers>=5.0` (Dec 2025) removed `FlaxAutoModel` and all `Flax*` classes:
1. **Native JAX training/research**: Load `.safetensors` weights directly with **Orbax v1** (`CheckpointLayout`) into **Bonsai**, **`jax-llm-examples`**, **MaxText**, **EasyDeL**, or **Keras 3**. Check tensor orientation carefully during conversion:
   - PyTorch `nn.Linear` `(out_features, in_features)` vs JAX/Flax `(in_features, out_features)` (requires `.T`).
   - PyTorch `Conv2d` `NCHW` `(out_c, in_c, kH, kW)` vs JAX/Flax `NHWC` / `(kH, kW, in_c, out_c)`.
   - Multi-head / GQA fused QKV projection splits and RoPE interleaved vs half-split conventions.
2. **Zero-rewrite PyTorch execution on TPU/JAX**: Wrap the PyTorch HF model with **`torchax`** (`google/torchax`).

### 2.6 Top-Level Pallas, `jax.executor`, `jax.export`, Typed PRNGs, `jax.ffi`, and Serving

- **Pallas & Mosaic GPU (`https://pallas.jax.dev`)**: Replace `from jax.experimental import pallas as pl` with `from jax import pallas as pl` (or `jax.pallas`), keeping `jax.experimental.pallas.ops` as-is (`jax.pallas.ops` does not exist). Because `jax.experimental.pallas.triton` and `jaxlib.triton` were **removed in JAX 0.12.2**, migrate GPU Pallas kernels to `jax.pallas.mosaic_gpu` or `jax_triton`.
- **XLA GPU Thunks & Schedule Mode**: Replace deprecated `jax.experimental.thunky` with top-level `import jax.executor` (`@executor.jit` for explicit multi-stream GPU overlap and NCCL collectives inside `@jax.shard_map`).
- **Export**: Replace `jax.experimental.export` (or archiving `jit().lower().compiler_ir()`) with top-level `jax.export.export(...)` + `Exported.serialize()` / `mlir_module_serialized` (StableHLO VHLO bytecode).
- **PRNG keys**: Replace `jax.random.PRNGKey(0)` with typed `jax.random.key(0)`.
- **External C++/CUDA ops**: Replace legacy XLA `register_custom_call_target` with `jax.ffi.register_ffi_target` + `jax.ffi.ffi_call` (or `cutlass.jax.cutlass_call` via `nvidia-cutlass-dsl`).
- **Serving & Edge**: Replace **JetStream** with **vLLM-JAX** (`vllm-project/vllm-jax`) or **SGLang-JAX** (`sgl-project/sglang-jax`) behind **`llm-d 1.1` + `TPU Sync`**; replace `jax2tf -> TF Serving` with **XLA Serving Engine (`XSE`, `openxla/xla-serving` + `xla-saved-model`)** or **Direct PJRT C API** (C++/Rust/Go) on servers, and **Qwix ODML + LiteRT (`ML Drift` GPU engine) / LiteRT-LM** or **StableHLO -> IREE** (`.vmfb`) on edge.

### 2.7 Staged PyTorch-to-TPU/JAX Porting (`TorchTPU` OSS vs `torchax`, Replacing `torch_xla`)

1. **Stay 100% PyTorch on TPUs (`TorchTPU` OSS, `google-pytorch/torch_tpu`)**: `PyTorch/XLA` (`torch_xla`) is officially deprecated on Cloud TPU. When migrating PyTorch workloads to Cloud TPUs without rewriting model code into JAX, install **`TorchTPU`** (`pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu` to avoid CUDA `torch` builds without mixing private registries; `torch.device("tpu")`, `transformers` v5 `device_map="tpu"`, `Diffusers`, **`TorchTitan` + SimpleFSDP**, `TorchRec`, **`vLLM-TorchTPU`**, **`SGLang-TorchTPU`**, `VeRL`, `Ray`, and `tpu-agent-suite`).
2. **Staged PyTorch-to-JAX Porting (`torchax` + XProf -> Selective Pure JAX)**:
   - Run existing PyTorch components on TPU quickly using **`torchax` + Pallas Attention**, profile with **XProf / Managed XProf**, and selectively rewrite only profiler-verified latency bottlenecks into pure JAX.
   - **Continuous batch=1 video/world-model rules**: Use **Ulysses context parallelism** (beats TP and Ring Attention at `batch=1`), stay in **native BF16** (avoids cross-chunk FP8 error accumulation), and enable **persistent XLA compilation caching** (`JAX_COMPILATION_CACHE_DIR`).
   - **Video diffusion hardening (Lightricks lessons)**: Unit-test sharding logic on a **virtual multi-CPU mesh** (`jax_num_cpu_devices`, `IDIOM-009`) before reserving TPUs, wrap diffusion loops in **`lax.fori_loop`** to shrink compile time and HBM overhead, and benchmark MFU against **MaxText**.
   - **Engineering discipline ([jax-engineering-principles.md](jax-engineering-principles.md))**: Separate domain math from imperative PyTorch execution mechanics ([`J-JAX-SHAPED`](jax-engineering-principles.md#J-JAX-SHAPED)), retire temporary `torchax` / `nnx.bridge` seams once parity passes to prevent dual-path wrapper bloat ([`J-SINGLE-PATH`](jax-engineering-principles.md#J-SINGLE-PATH)), and verify sharding, autodiff, and export contracts ([`J-INVARIANT-TESTS`](jax-engineering-principles.md#J-INVARIANT-TESTS)).

## 3. Large-Scale Multi-Agent TF-to-JAX Migration Playbook

Single-agent one-shot rewrites routinely fail on multi-file, thousands-of-lines production TensorFlow models due to context loss, hallucinated APIs, and silent state or numerical drift. Adopt Google's **3-role multi-agent migration pipeline** paired with a **dual verification gate**:

### 3.1 Three-Role Multi-Agent Pipeline

1. **Planner (Static Dependency DAG)**: Runs deterministic static dependency analysis over the TF repository to decompose migration work **bottom-up from leaf nodes** (layers/ops with zero unmigrated dependencies) upward to top-level models.
2. **Orchestrator (Context Chunking & Recovery)**: Groups DAG steps into tight, token-bounded context chunks, injects repository-specific **Playbooks + Golden Examples**, and handles build/test failure recovery and retries.
3. **Coder (Strict Test-and-Fix Loop)**: Operates in an isolated per-component loop — reading legacy files, writing idiomatic JAX / Flax NNX code, running builds, and passing component unit tests before advancing up the dependency tree.

### 3.2 Dual Verification Gate (Required Per Migrated Component)

1. **Quantitative Gate — Algorithmic Gradient Ascent Parity**: Rather than relying on random smoke-test tensors, run **algorithmic gradient ascent** over inputs to actively search for the **maximum numerical discrepancy** between original TF and migrated JAX layers (catching subtle broadcast, precision, or boundary-case divergence).
2. **Qualitative Gate — Blind-Audit LLM Judge**: Score migrated modules via an independent **blind-audit LLM Judge** against a framework-agnostic architectural checklist (idiomatic pure functional structure, explicit PRNG keys/sharding, zero hidden mutable state leaks or deprecated APIs).

Pair every migrated component with [jax-engineering-principles.md](jax-engineering-principles.md): separate pure domain math from legacy execution mechanics ([`J-JAX-SHAPED`](jax-engineering-principles.md#J-JAX-SHAPED)), remove dual legacy/modern wrapper seams once verified ([`J-SINGLE-PATH`](jax-engineering-principles.md#J-SINGLE-PATH)), and back gradient-ascent parity with sharding, `check_grads`, and `assert_max_traces` checks ([`J-INVARIANT-TESTS`](jax-engineering-principles.md#J-INVARIANT-TESTS)).

For repository-level PyTorch-to-JAX migration benchmarking, see **T2J-Bench (`google-research/t2j-bench`, arXiv:2605.29054)**: its 63-task suite introduces **`TWINHARNESS`** execution-based `torch`-free parity gates across training and inference repos. *(Caveat: T2J-Bench's 45 training tasks score against legacy `flax.linen` + `optax` while its 18 inference tasks target `flax.nnx`; new production ports should target **`flax.nnx`** or **`equinox`** per `API-008`.)*
