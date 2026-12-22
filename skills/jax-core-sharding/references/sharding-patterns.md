# JAX 0.12.2+ Distributed Sharding Patterns on Shardy

Reference for OpenXLA **Shardy** partitioning, Explicit vs. Auto vs. Manual (`jax.shard_map`) parallelism, `jax.pmap` migration, buffer donation, and device-local layouts in JAX `0.12.2+`.

---

## 1. Mesh Setup, `make_mesh`, and `AbstractMesh`

OpenXLA compiles `JAX Graph -> StableHLO (+ Shardy) -> HLO -> LLO -> Machine Code` through PJRT. Legacy **GSPMD is retired**, and `jax_use_shardy_partitioner` is a retired no-op.

```python
import jax
import jax.numpy as jnp
from jax.sharding import AbstractMesh, AxisType, Mesh, NamedSharding

# Preferred: jax.make_mesh chooses device order from physical topology
# and defaults all axis types to AxisType.Explicit.
mesh = jax.make_mesh((4, 2), ("data", "model"))
jax.set_mesh(mesh)  # sets active concrete mesh globally (or use `with jax.set_mesh(mesh):`)

# Explicit mesh constructor pitfall: Mesh() defaults to AxisType.Auto for legacy reasons.
# Always pass axis_types explicitly when instantiating Mesh directly:
custom_mesh = Mesh(
    jax.devices(),
    axis_names=("data",),
    axis_types=(AxisType.Explicit,),
)

# Inside @jax.jit, only the abstract mesh can be queried or changed:
@jax.jit
def rebind_abstract_mesh(x):
  print(jax.sharding.get_abstract_mesh())
  alt = AbstractMesh((8,), ("flat",), (AxisType.Explicit,))
  with jax.sharding.use_abstract_mesh(alt):
    return jax.reshard(x, jax.P("flat", None)) * 2.0
```

### `PartitionSpec` (`jax.P`), `NamedSharding`, and `unreduced`

- Use `jax.P` (alias for `jax.sharding.PartitionSpec`). Trailing `None` axes can be omitted (`jax.P("data", None)` equals `jax.P("data")`), though writing `None` explicitly clarifies tensor rank.
- Tuple entries shard one tensor axis across multiple mesh axes (e.g., `jax.P(("data", "fsdp"), "model")`).
- **`unreduced` sharding** represents delayed distributed reductions (common in autodiff backward passes):

```python
# Logical value is the sum of shards across the 'model' mesh axis without running all-reduce yet.
u_spec = jax.P("data", None, unreduced={"model"})
```

---

## 2. Explicit Sharding (`AxisType.Explicit`) vs. Auto Sharding

In **Explicit Sharding** ("sharding in types"), every array's sharding along Explicit mesh axes is part of its JAX abstract type and is inspectable at trace time via `jax.typeof(x).sharding`:

```python
mesh = jax.make_mesh((4, 2), ("data", "model"))
jax.set_mesh(mesh)

x = jax.device_put(jnp.ones((16, 64)), jax.P("data", "model"))
w = jax.device_put(jnp.ones((64, 128)), jax.P("model", None))
print(jax.typeof(x))  # float32[16@data, 64@model]

# Ambiguous contraction: contracting 'model' could produce replicated, reduce-scattered,
# or unreduced output. Explicit mode raises a trace-time error instead of guessing!
# Bad: jnp.dot(x, w)  -> raises error requiring `out_sharding`.
# Good: specify the exact collective semantics at the call site:
y = jnp.dot(x, w, out_sharding=jax.P("data", None))  # emits reduce/all-reduce cleanly
```

### Mixing Explicit and Auto Scopes (`@auto_axes` / `@explicit_axes`)

When a local subgraph has complex intermediate reshards where you want Shardy's compiler solver to pick layouts automatically, wrap only that function with `@jax.sharding.auto_axes`:

```python
from jax.sharding import auto_axes, explicit_axes

@auto_axes
def compiler_chosen_block(a, b):
  # Inside here, mesh axes become AxisType.Auto; jax.typeof hides Auto axes.
  h = jnp.dot(a, b)
  return jax.lax.with_sharding_constraint(h, jax.P("data", None))

# Caller supplies Explicit out_sharding at the boundary:
out = compiler_chosen_block(x, w, out_sharding=jax.P("data", None))
```

In full **Auto Sharding** mode (`axis_types=(AxisType.Auto, ...)`):
- `jax.typeof(x).sharding` omits `Auto` axes (only top-level `x.sharding` reveals what Shardy selected after compilation).
- `jax.lax.with_sharding_constraint(val, jax.P(...))` acts as a compiler hint under `Auto` and as a strict trace-time assertion under `Explicit`.

---

## 3. Manual Per-Device Parallelism with `jax.shard_map`

`jax.shard_map` is top-level in JAX `0.12.x` (do not use `jax.experimental.shard_map`). Inside the mapped function, arrays have **per-device shard shapes**, and communication requires explicit collectives (`lax.psum`, `lax.pmean`, `lax.psum_scatter`, `lax.all_gather`, `lax.all_to_all`, `lax.ppermute`). Avoid point-to-point `jax.lax.psend` / `jax.lax.precv` (deprecated in JAX `0.12.x`; express ring/pipeline transfers with `lax.ppermute` or `lax.all_to_all`).

```python
from functools import partial
import jax
import jax.numpy as jnp
from jax import lax

mesh = jax.make_mesh((4, 2), ("dp", "tp"))

@jax.jit
@partial(
    jax.shard_map,
    mesh=mesh,
    in_specs=(jax.P("dp", "tp"), jax.P("tp", None), jax.P(None, "tp")),
    out_specs=jax.P("dp", "tp"),
    check_vma=True,  # default True: validates varying vs invarying axes at trace time
)
def megatron_mlp_block(x_shard, w_in_shard, w_out_shard):
  # 1. Column-parallel linear (all-gather activations on 'tp' first if needed,
  # or reduce-scatter after row-parallel projection):
  h_shard = jax.nn.gelu(jnp.dot(x_shard, w_in_shard))
  # 2. Row-parallel linear producing unreduced shard sum over 'tp':
  partial_out = jnp.dot(h_shard, w_out_shard)
  # 3. Reduce-scatter back to P('dp', 'tp') across 'tp':
  return lax.psum_scatter(partial_out, axis_name="tp", scatter_dimension=1, tiled=True)
```

### Understanding `check_vma=True` and `lax.pcast`

- With `check_vma=True` (default), JAX tracks whether each intermediate inside `shard_map` is **varying** or **invarying** across each manual mesh axis.
- Returning a value that varies across `"tp"` with `out_specs=jax.P("dp", None)` (which promises replication across `"tp"`) fails immediately at trace time instead of silently dropping shards.
- Collectives like `lax.psum(x, "tp")` turn a varying tensor into an invarying one; if you later want to treat an invarying tensor as varying or unreduced manually, use `jax.lax.pcast`.

---

## 4. Migrating Legacy `jax.pmap` (Unified Since 0.9.2)

Since **JAX 0.9.2**, `jax.pmap` runs on top of `jax.jit(jax.shard_map(...))` and **no longer implicitly reshards mismatched inputs**. Migrate existing `pmap` code to eliminate leading device-axis rank hacks and multi-host synchronization drift:

| Legacy `jax.pmap` Pattern | Modern 2026 Equivalent |
| :--- | :--- |
| `jax.pmap(step, axis_name="batch")(params, batch)` with leading device dim `(num_devices, per_dev_bs, ...)` | Remove leading device dim; pass global batch `(global_bs, ...)` sharded via `NamedSharding(mesh, jax.P("dp", ...))` to `@jax.jit` |
| `lax.pmean(grads, axis_name="batch")` inside `pmap` | Omit entirely under `jit` + Explicit/Auto Shardy (compiler averages replicated gradients), OR keep inside `jax.shard_map(..., in_specs=..., out_specs=...)` |
| Host-local shard lists `[num_local_dev, ...]` | Stitch host-local arrays into one global `jax.Array` via `jax.make_array_from_process_local_data(sharding, local_arr)` |

```python
# Before (legacy):
# @partial(jax.pmap, axis_name="dp")
# def train_step(state, batch):
#   grads = jax.grad(loss_fn)(state.params, batch)
#   return apply_grads(state, lax.pmean(grads, "dp"))

# After (modern explicit Shardy, zero leading device axis):
mesh = jax.make_mesh((jax.device_count(),), ("dp",))
dp_sharding = NamedSharding(mesh, jax.P("dp"))
rep_sharding = NamedSharding(mesh, jax.P())

@jax.jit
def train_step(params, batch):
  loss, grads = jax.value_and_grad(loss_fn)(params, batch)
  # Global batch is f32[global_bs@dp, ...]; params are replicated f32[...].
  # Shardy automatically reduces grads across 'dp' when updating replicated params.
  return jax.tree.map(lambda p, g: p - 1e-3 * g, params, grads), loss

# Multi-host data loading helper:
# global_batch = jax.make_array_from_process_local_data(dp_sharding, local_host_batch)
```

---

## 5. Buffer Donation & Device-Local Layouts

### Zero-Copy Buffer Donation (`donate_argnums` / `donate_argnames`)

Use `donate_argnums` (or `donate_argnames`) in `@jax.jit` for large training states (`params`, `opt_state`) so XLA aliases input and output HBM buffers in place instead of doubling peak memory:

```python
@partial(jax.jit, donate_argnames=("params", "opt_state"))
def update_step(params, opt_state, batch):
  ...
  return new_params, new_opt_state, metrics
```

Donation rules:
- Input and output buffers must share the **same shape, dtype, and `NamedSharding`**; mismatched shardings force a copy and emit an unused-donation warning.
- As of **JAX `0.12.2+`**, donated input buffers (`donate_argnums` / `donate_argnames`) are **always marked deleted** after execution on CPU, GPU, and TPU even when XLA does not alias them to an output buffer. Never read donated Python references after the call returns.
- Alternatively, pass a mutable `jax.ref.Ref` (from `jax.new_ref`) when updating buffers in-place across calls without explicit return plumbing.

### Device-Local Layouts (`jax.experimental.layout`)

When profiling shows HBM transpose overhead between a compile-once initializer and a hot loop, use `Format(Layout.AUTO)` during `.trace(...).lower().compile()` to inspect `exe.input_formats` and compile upstream steps with matching `out_shardings=arg_formats`, or constrain intermediates with `with_layout_constraint`.

---

## 6. Hardware Topology & Workload Sharding Patterns (2026)

### 6.1 Ironwood (`TPU7x`, GA) Dual-Chiplet `TP=2` Parallelism

**Ironwood (`TPU7x` / `TPU v7x`, GA Mar 2026)** packages two chiplets per module joined by a high-bandwidth die-to-die interconnect and introduces native **FP8 MXUs**. To exploit that interconnect without paying inter-package ICI latency on tensor-parallel collectives:
- Default to **`tp=2`** along the innermost tensor-parallel axis, then compose **`FSDP + TP=2 + EP + CP`** across the wider mesh (pairing with **Tokamax** Splash Attention, Megablox Grouped MatMul, and VMEM pipelining).

```python
# Example 64-chip Ironwood mesh: FSDP=8, CP=2, EP=2, TP=2 (TP=2 maps onto dual chiplets)
ironwood_mesh = jax.make_mesh((8, 2, 2, 2), ("fsdp", "cp", "ep", "tp"))
jax.set_mesh(ironwood_mesh)
# Shard MoE/attention activations along ("fsdp", "cp", "tp") and expert weights along ("ep", "fsdp", "tp")
```

### 6.2 Single-CPU Sharding Unit Tests & `lax.fori_loop` (Lightricks Pattern)

Before reserving expensive TPU slices, follow **Lightricks** production video-diffusion practices to catch sharding bugs and trim XLA compile/HBM cost:
1. **Unit-Test Sharding on a Single Cheap CPU**: Set `XLA_FLAGS="--xla_force_host_platform_device_count=8"` before importing `jax` and assert `NamedSharding` / `jax.typeof(...)` shapes under `jax.eval_shape` locally on CPU.
2. **Collapse Repeated Blocks with `lax.fori_loop`**: Instead of unrolling N identical DiT/transformer layers in Python (which explodes XLA HLO size, compile times, and HBM buffers), stack layer parameters along axis `0` and execute with `jax.lax.fori_loop`. Benchmark final MFU against **MaxText** as a concrete reference baseline.

```python
# Run in unit tests BEFORE importing jax:
# import os; os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
import jax
import jax.numpy as jnp

def test_sharding_on_cpu():
  mesh = jax.make_mesh((4, 2), ("fsdp", "tp"))
  with jax.set_mesh(mesh):
    x_spec = jax.ShapeDtypeStruct((16, 64), jnp.bfloat16, sharding=jax.NamedSharding(mesh, jax.P("fsdp", "tp")))
    w_spec = jax.ShapeDtypeStruct((64, 128), jnp.bfloat16, sharding=jax.NamedSharding(mesh, jax.P("tp", None)))
    y_shape = jax.eval_shape(lambda a, b: jnp.dot(a, b, out_sharding=jax.P("fsdp", None)), x_spec, w_spec)
    assert y_shape.sharding.spec == jax.P("fsdp", None)

@jax.jit
def scanned_blocks(x, stacked_w):
  # stacked_w shape: (num_layers, dim, dim); XLA compiles the block body once
  return jax.lax.fori_loop(0, stacked_w.shape[0], lambda i, h: jax.nn.gelu(h @ stacked_w[i]), x)
```

### 6.3 Batch-Size-1 Ulysses Context Parallelism (Real-Time Video & World Models)

For continuous `batch=1` streaming generation (e.g., interactive 18 fps world models / video synthesis on 1 TPU slice), **Ulysses Context Parallelism** outperforms both Tensor Parallelism and Ring Attention:

| Strategy at `batch=1` | Communication Pattern | Why It Wins or Loses at Real-Time `batch=1` |
| :--- | :--- | :--- |
| **Ulysses CP (Recommended)** | Shards sequence/frame axis across `cp`; two `lax.all_to_all` head/seq transposes per attention layer | **Best latency**: local attention stays dense on full sequence for `heads/CP`; `all_to_all` traffic scales inversely with `cp` and avoids skinny matmuls. |
| **Tensor Parallelism (TP)** | Shards weights; per-layer `all_reduce` / `all_gather` | Skinny `batch=1` GEMMs underutilize MXUs and pay collective sync latency twice per block. |
| **Ring Attention** | Passes KV chunks sequentially around a `cp` ring | Optimal for massive offline contexts, but sequential ring hops add step latency for short real-time streaming chunks. |

- **Real-time Streaming Rules**: Pair `batch=1` **Ulysses CP** with **native BF16** (preventing cross-chunk FP8 quantization drift across continuous rollout chunks) and **persistent XLA compilation caching** (`JAX_COMPILATION_CACHE_DIR`) for sub-minute worker restarts.
