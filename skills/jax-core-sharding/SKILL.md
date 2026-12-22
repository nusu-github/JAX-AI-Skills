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
2. Wrap local subgraphs with `@jax.sharding.auto_axes` (and `jax.lax.with_sharding_constraint`) when you want Shardy to search intermediate layouts without giving up Explicit boundaries elsewhere.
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

- Since **JAX 0.9.2** (following the 0.8.0 transition), `jax.pmap` lowers internally onto `jax.jit` + `jax.shard_map` and **no longer performs implicit input resharding**.
- Never write `jax.pmap` in new code. Migrate legacy `pmap`:
  - Replace data-parallel `pmap` with `jax.jit` + `NamedSharding(mesh, jax.P("data", ...))` (eliminates the leading device axis).
  - Replace custom-collective `pmap` with `jax.jit(jax.shard_map(...))` using `in_specs` / `out_specs` and `jax.make_array_from_process_local_data` for multi-host batches.

## 3. Core 0.12.2+ Primitives: When to Use What

| Need | Modern 2026 API | Key Rule / Guardrail |
| :--- | :--- | :--- |
| **In-place mutable state** (metrics, KV caches, microbatch accum, buffer lifetimes) | `jax.new_ref(..., grad=..., reread=...)` / `jax.ref` / `jax.freeze` | Reads/writes use `ref[...]` or `jax.ref.get`/`swap`. Pass `reread=True` for unmutated `Ref`s re-read under `jax.remat` (`jax_remat3=True`); never return a `Ref` from `jit` or alias it as two args. |
| **Host logging / external I/O & grad logs** | `jax.debug.callback` / `jax.experimental.io_callback` / `jax.grad(..., with_logs=True)` | `debug.callback` returns `None`; `io_callback` returns host values (`ordered=False` for `vmap`); `with_logs=True` emits forward diagnostics cleanly. Never call `.item()`, `print()`, or `np.random` inside `@jax.jit` (`J-ASYNC-HOTPATH`). |
| **Custom non-PyTree array types** (quantized tensors, structured sparsity) | `jax.experimental.hijax` (`HiType`, `HiPrim`) | Use only when PyTree flattening fails (e.g., distinct tangent types, invariants, Explicit Sharding type rules). Keep stable custom autodiff on `custom_jvp`/`custom_vjp`. |
| **Randomness** | `jax.random.key(seed)` + `jax.random.split` | Typed PRNG keys carry dtype `key<fry>`; catch accidental key reuse early. Never use legacy `jax.random.PRNGKey` or host RNG inside `jit`. |
| **Zero-copy state update & execution control** | `jax.jit(..., donate_argnums=...)`, `Ref`, `jax.execution_options` | Donated buffers must match input/output shape, dtype, and `NamedSharding`; in JAX `0.12.2+`, donated inputs are **always marked deleted** even if unaliased. |
| **Static + runtime typing & Ruff** | `Pyrefly` (`[tool.pyrefly]`), `Ruff`, `flax.struct.dataclass`/`NamedTuple`, `jaxtyping` + `beartype`, `chex` | Default to `Pyrefly` (`Pyright` for Equinox/SciML; `ty` for Astral stack; never archived `pytype`). Configure `Ruff` (`ignore=["F722","E731","E741"]`, `B023` enabled, `" dim"` for 1D shapes). Run `pytest --jaxtyping-packages` or put `@jax.jit` **above** `@jaxtyped` (`J-STRONG-TYPES`). |
| **Pure step loops & CPU tests** | `lax.scan`/`lax.fori_loop`, `jax.eval_shape`, `jax.avals` | Keep compiled steps pure (`J-SANS-IO-STEP`), avoid Python loop unrolling (`J-JAX-SHAPED`), and verify sharding on CPU via `XLA_FLAGS="--xla_force_host_platform_device_count=8"`. |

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

- **Never** set `jax_use_shardy_partitioner` (no-op), tune GSPMD flags, or set removed `0.12.2` flags (`jax_use_simplified_jaxpr_constants` -> `jax_embedded_constants_max_bytes=-1`, `jax_accurate_default_erfc`).
- **Never** construct `jax.sharding.Mesh(...)` without `axis_types=` expecting Explicit sharding (`Mesh` defaults to `AxisType.Auto` for compatibility; use `jax.make_mesh(...)` instead).
- **Never** use `jax.experimental.shard_map`, `jax.pmap`, `jax.experimental.host_callback`, `jax.random.PRNGKey`, deprecated `jax.lax.psend`/`jax.lax.precv` (prefer `lax.ppermute`/`all_to_all`/`psum_scatter`), or archived `pytype` in new code.
- **Never** call `.item()`, `float()`, `np.asarray()`, `print()`, `block_until_ready()`, or `random`/`np.random` directly inside `@jax.jit` (`J-ASYNC-HOTPATH`, `J-JAX-SHAPED`, `J-SANS-IO-STEP`).
- **Never** unroll repeated layers in Python inside `@jax.jit` (use `lax.scan`/`lax.fori_loop`), use untyped state dicts where typed PyTrees fit, or skip `jax.eval_shape` + `XLA_FLAGS="--xla_force_host_platform_device_count=8"` CPU sharding checks (`J-JAX-SHAPED`, `J-STRONG-TYPES`).
- **Never** write raw container constructors for a `HiType` in traced user code; wrap operations in `HiPrim` subclasses and construct containers only inside `expand`.
- **Never** pass a `Ref` twice to the same `jit` call, return a `Ref` from `jit`, or apply `jax.remat` to an impure function mutating a `Ref` without `reread=True`.
- **Never** place `@jaxtyped(typechecker=beartype)` outside `@jax.jit` (keep `@jax.jit` outermost), enable `from __future__ import annotations` / Ruff `FA` with runtime `jaxtyping`, or disable Ruff `F821` globally instead of writing `" dim"` for 1D shapes.
- **Never** read or mutate donated inputs after a `donate_argnums` call (always marked deleted in `0.12.2+` even when unaliased) or donate buffers whose input and output shardings differ.
