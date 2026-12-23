---
name: jax-core-sharding
description: "Guides JAX 0.12.2+ core idioms and distributed parallelism on Shardy: Auto sharding, Explicit sharding (AxisType.Explicit), Manual jax.shard_map, pmap migration, mutable Refs (jax.new_ref), callbacks, typed PRNG keys, buffer donation, Pyrefly/Ruff/jaxtyping contracts, and experimental HiJAX. Use when writing or debugging JAX meshes, collectives, Refs, or core APIs. Do not use for stack selection or audits (use jax-advisor), Flax NNX/Optax/Orbax/Grain/MaxText/Tunix (use jax-training-stack), Pallas/Tokamax/Qwix/XProf (use jax-kernels-perf), or vLLM-JAX/XSE/Safetensors/TorchTPU (use jax-serving-interop)."
license: Apache-2.0
---

# JAX Core & Distributed Sharding (JAX 0.12.2+)

Use this skill for core **JAX 0.12.2+** (Python 3.12-3.14; `scipy` is no longer a required runtime dependency) distributed parallelism on OpenXLA **Shardy**, mutable `Ref` buffers, modern callbacks, typed PRNG keys, buffer donation, static + runtime typing (`Pyrefly` + `Ruff` + `jaxtyping`), and experimental **HiJAX** types.

- Detailed sharding, Shardy, `shard_map`, and `pmap` migration recipes: [Sharding Patterns](references/sharding-patterns.md)
- Mutable `Ref` buffers, callbacks, HiJAX, typed PRNG, Chex, and `jaxtyping`: [Refs, Callbacks, and HiJAX](references/refs-and-hijax.md)

## 1. Distributed Parallelism Decision Tree

JAX 0.12 compiles `JAX Graph -> StableHLO (+ Shardy) -> HLO -> LLO -> Machine Code` through PJRT. **GSPMD is retired**, and `jax_use_shardy_partitioner` is a retired no-op flag. Choose among the three composable parallelism modes:

| Criterion | Explicit Sharding (Default) | Auto Sharding | Manual Per-Device (`jax.shard_map`) |
| :--- | :--- | :--- | :--- |
| **View & Collectives** | Global array; compiler inserts collectives | Global array; compiler infers + inserts | Per-device shard; user writes collectives |
| **Mesh Setup** | `jax.make_mesh(...)` (`AxisType.Explicit`) + `NamedSharding` / `PartitionSpec` (`jax.P`) | `Mesh(..., axis_types=(AxisType.Auto, ...))` or `@auto_axes` | `jax.shard_map(..., mesh=mesh, in_specs=..., out_specs=...)` |
| **Trace-Time Checking** | `jax.typeof(x).sharding` catches ambiguity early | Opaque at trace time (`jax.typeof` hides Auto axes) | `check_vma=True` verifies varying vs invarying values |
| **Best For** | Production training/inference needing predictable comms | Rapid prototyping or delegating local subgraphs via `@auto_axes` | Overlapping collectives, custom TP/CP rings, Pallas multi-device |

**Rule of thumb:**
1. Start with **Explicit Sharding** (`jax.make_mesh` defaults to `AxisType.Explicit`). Specify `out_sharding=` whenever contractions or reductions are ambiguous so Shardy never silently inserts an expensive all-gather.
2. Wrap local subgraphs with `@jax.sharding.auto_axes` (and `jax.lax.with_sharding_constraint`) when you want Shardy to search intermediate layouts — or when a data-sharded reduction (e.g., `max_d = jnp.max(depth)`) drives a dynamic `lax.fori_loop` upper bound under `AxisType.Explicit` (for Flax NNX modules, pass `nnx.split` `state` across the `@auto_axes` boundary and `nnx.merge` inside).
3. Drop into **`jax.shard_map`** (promoted to top-level in JAX 0.12; never import `jax.experimental.shard_map`) when you need explicit `lax.psum`, `lax.all_gather`, `lax.psum_scatter`, or Pallas multi-device communication.

```python
from functools import partial
import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

mesh = jax.make_mesh((4, 2), ("data", "model"))  # AxisType.Explicit by default
jax.set_mesh(mesh)

x = jax.device_put(jnp.ones((8, 64)), NamedSharding(mesh, P("data", "model")))
w = jax.device_put(jnp.ones((64, 128)), NamedSharding(mesh, P("model", None)))
print(jax.typeof(x))  # float32[8@data, 64@model]

@jax.jit
def explicit_matmul(a, b):
  # Explicit mode prevents silent all-gather by requiring out_sharding here:
  return jnp.dot(a, b, out_sharding=jax.P("data", None))

@jax.jit
@partial(jax.shard_map, mesh=mesh, in_specs=(jax.P("data", "model"), jax.P("model", None)), out_specs=jax.P("data", None))
def manual_tp_matmul(a_shard, b_shard):
  partial_sum = jnp.dot(a_shard, b_shard)
  return lax.psum(partial_sum, axis_name="model")
```

## 2. `jax.pmap` Status & Migration

- Since **JAX 0.9.2** (and C++ `pmap` removal in **0.10.0**), `jax.pmap` lowers onto `jax.jit` + `jax.shard_map` without implicit input resharding, and `jax.sharding.PmapSharding`, `jax.device_put_sharded`, and `jax.device_put_replicated` have been **removed**.
- Never write `jax.pmap` in new code. Migrate legacy `pmap`:
  - Replace data-parallel `pmap` with `jax.jit` + `NamedSharding(mesh, jax.P("data", ...))` (eliminates the leading device axis).
  - Replace custom-collective `pmap` with `jax.jit(jax.shard_map(...))` using `in_specs` / `out_specs` and `jax.make_array_from_process_local_data` for multi-host batches.

## 3. Core 0.12.2+ Primitives: When to Use What

| Need | Modern 2026 API | Key Rule / Guardrail |
| :--- | :--- | :--- |
| **In-place mutable state** (metrics, KV caches, microbatch accum) | `jax.new_ref(..., grad=..., reread=...)` / `jax.ref` / `jax.freeze` | Reads/writes use `ref[...]`. Pass `reread=True` for unmutated `Ref`s re-read under `jax.remat` (`jax_remat3=True`); never return a `Ref` from `jit` or alias it twice. |
| **Split fwd/bwd pipelines & FSDP weight re-gather** | `jax.fwd_and_bwd` & first-class `jax.vjp(..., saveable_args=...)` PyTrees | Use `jax.fwd_and_bwd(fun, argnums, has_aux=False, jitted=True)` for reusable split forward/backward steps across iterations; `f_vjp` is a PyTree passable across `@jax.jit` stages (restore excluded `args_res` before calling `f_vjp`; use `lax.optimization_barrier` if re-gathering in one program). |
| **Per-function XLA flags, constants & Host Offloading** | `jax.jit(..., compiler_options=...)`, `jax_allowed_constants_max_bytes`, `memory_kind="pinned_host"`, `jax.copy_to_host_async` | Tune `CompilerEffortLevel` (`O0`-`O3`) per function; cap closed-over constants via `jax.config.update("jax_allowed_constants_max_bytes", ...)` (closed-over `np.ndarray`s freeze at first trace and ignore later in-place Python edits); offload via `.with_memory_kind("pinned_host")` (`"swap"`), and overlap D2H copies via `jax.copy_to_host_async(pytree)` / `arr.copy_to_host_async()`. |
| **`np` (static/host) vs. `jnp` (traced/device)** | `math.prod` / `np` for static shapes & host staging; `make_single_device_sharding` | Compute static `.reshape(...)` / Pallas `grid` sizes with `math.prod(x.shape)` or `np.prod(x.shape)` (`jnp.array(x.shape).prod()` creates a `JitTracer` and fails). Note `jnp.zeros(huge)` without `out_sharding=` allocates on `devices()[0]` (`make_single_device_sharding`, replacing deprecated `SingleDeviceSharding` `API-024`) outside `set_mesh` and **replicates `P(None, None)` on every chip** inside `with jax.set_mesh(mesh):`; stage large host arrays in `np` before sharded `device_put` and pass explicit `dtype=`. |
| **Host logging / external I/O & grad logs** | `jax.debug.callback` / `jax.experimental.io_callback` / `jax.grad(..., with_logs=True)` | `debug.callback` returns `None`; `io_callback` returns host values (`ordered=False` for `vmap`). `jax.grad(..., with_logs=True)` / `value_and_grad(..., with_logs=True)` return **backward-pass** gradient log diagnostics (`(grad, logs)`), distinct from `has_aux=True` for forward auxiliary outputs. Never call `.item()` or `print()` inside `@jax.jit`. |
| **Custom non-PyTree types & unified AD** | `jax.custom_vjp` / `jax.custom_jvp` (stable); `jax.experimental.hijax` (`HiPrim`, `HiType`, experimental) | Keep `jax.custom_vjp`/`custom_jvp` for standard custom derivatives. Use experimental `from jax.experimental.hijax import HiPrim, HiType, ShapedArray, register_hitype` (APIs still evolving) when you need a non-PyTree type, distinct tangent type, or unified `jvp`/`vjp`/`vmap`/Explicit Sharding rules. |
| **Randomness, cache & thread safety** | `jax.random.key(seed)`, `jax.avals`, `jax.live_devices()`, `jax.thread_guard`, `JAX_COMPILATION_CACHE_DIR` | Typed PRNG keys carry `key<fry>`; inspect abstract types via `jax.avals`. `0.12.2` supports Python `3.14t` free-threaded builds, `jax.thread_guard` for multi-controller thread safety, and CPU/zstd fixes in `JAX_COMPILATION_CACHE_DIR`. |
| **Zero-copy state update & execution control** | `jax.jit(..., donate_argnums=...)`, `Ref`, `jax.execution_options` | Donated buffers must match shape, dtype, and `NamedSharding`; in JAX `0.12.2+`, donated inputs are **always marked deleted** even if unaliased. |
| **Static + runtime typing & CPU tests** | `Pyrefly`, `Ruff`, `jaxtyping` + `beartype`, `jax_num_cpu_devices` | Pin `Pyrefly` (non-SemVer; optional experimental `@static_jaxtyping` lives in `pyrefly-shape-extensions` via `from shape_extensions import static_jaxtyping`). Configure `Ruff` (`ignore=["F722","E731","E741"]`, `B023`, `" dim"` 1D shapes) and `jax_num_cpu_devices` (see `jax-testing-debugging`). |

See [jax-engineering-principles.md](../jax-advisor/references/jax-engineering-principles.md) for the full `J-*` checklist.

### Quick Modern Pattern: Mutable `Ref` + Typed PRNG + Callback

```python
import jax
import jax.numpy as jnp

@jax.jit
def step_with_metrics(params, batch, loss_acc_ref, key):
  subkey, next_key = jax.random.split(key)
  noise = jax.random.normal(subkey, batch.shape) * 1e-3
  loss = jnp.mean((batch + noise - params) ** 2)
  loss_acc_ref[...] += jax.lax.stop_gradient(loss)  # in-place plumbing update
  jax.debug.callback(lambda v: print(f"loss={float(v):.4f}"), loss)
  return params - 0.1 * (params - batch), next_key

key = jax.random.key(0)
acc_ref = jax.new_ref(jnp.array(0.0))
params, key = step_with_metrics(jnp.zeros((4,)), jnp.ones((4,)), acc_ref, key)
total_loss = jax.freeze(acc_ref)
```

## 4. Anti-Pattern Checklist

- **Never** set `jax_use_shardy_partitioner` (no-op), tune GSPMD flags, or set removed `0.12.2` flags (`jax_use_simplified_jaxpr_constants` -> `jax_embedded_constants_max_bytes=-1` / `jax_allowed_constants_max_bytes`, `jax_accurate_default_erfc`).
- **Never** use deprecated `with mesh:` as a context manager (use `with jax.set_mesh(mesh):`), compare `PartitionSpec` directly to a Python `tuple`, or construct `Mesh(...)` without `axis_types=` expecting Explicit sharding (use `jax.make_mesh(...)`).
- **Never** use removed `jax.device_put_sharded` / `jax.device_put_replicated` / `PmapSharding`, deprecated `jax.sharding.SingleDeviceSharding` (`API-024` -> `make_single_device_sharding` / `is_single_device_sharding`), `jax.experimental.shard_map`, `jax.pmap`, `jax.experimental.host_callback`, `jax.random.PRNGKey`, deprecated `jax.lax.psend`/`precv`, `jnp.linalg.qr(..., mode="full")`, high-dim `jnp.dot` (`a.ndim >= 2 and b.ndim > 2`), or archived `pytype` (note `jax.experimental.pallas.ops` remains under `experimental`).
- **Never** call `.item()`, `float()`, `np.asarray()`, `print()`, `block_until_ready()`, or `random`/`np.random` directly inside `@jax.jit` (`J-ASYNC-HOTPATH`, `J-JAX-SHAPED`, `J-SANS-IO-STEP`), or mark non-shape/non-branch scalar `float` hyperparameters static (`IDIOM-010`).
- **Never** unroll repeated layers in Python inside `@jax.jit` (use `lax.scan`/`lax.fori_loop`), omit `jax.lax.optimization_barrier` when re-gathering `saveable_args=False` weights inside one compiled FSDP program, or skip `jax_num_cpu_devices` CPU sharding tests.
- **Never** write raw container constructors for a `HiType` in traced user code; wrap operations in experimental `jax.experimental.hijax.HiPrim` subclasses (construct containers only inside `expand`), and prefer `jax.custom_vjp` / `jax.custom_jvp` for standard/simple derivatives.
- **Never** pass a `Ref` twice to the same `jit` call, return a `Ref` from `jit`, or apply `jax.remat` to an impure function mutating a `Ref` without `reread=True`.
- **Never** place `@jaxtyped(typechecker=beartype)` outside `@jax.jit`, enable `from __future__ import annotations` / Ruff `FA` with runtime `jaxtyping`, import `static_jaxtyping` from `jaxtyping` (use `from shape_extensions import static_jaxtyping`), or read donated inputs after `donate_argnums` (always deleted in `0.12.2+`).
