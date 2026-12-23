---
name: jax-testing-debugging
description: >-
  Designs JAX 0.12.2+ test suites, pytest/CI harnesses, runtime checkify assertions,
  NaN and tracer-leak debugging, slow-compilation/re-tracing diagnostics
  (eqn_count_pprof), Pallas interpret=True CPU kernel tests, Orbax/Grain resume
  parity checks, and microbenchmarks. Use when writing unit/sharding/gradient tests,
  configuring pytest conftest.py, debugging JIT errors or recompilation, or
  benchmarking JAX functions. Do not use for stack selection or audits (use
  jax-advisor), Shardy mesh architecture (use jax-core-sharding), training frameworks
  (use jax-training-stack), hardware kernel tuning (use jax-kernels-perf), or
  production serving (use jax-serving-interop).
license: Apache-2.0
---

# JAX Testing, CI, Debugging & Benchmarking (JAX 0.12.2+)

Build fast, deterministic CPU-first test suites (`J-INVARIANT-TESTS`, `J-SANS-IO-STEP`), isolate `@jax.jit` numerical or tracing failures without stalling multi-host collectives, pinpoint slow XLA compilations, and measure true accelerator timings.

- `pytest` & CI architecture, virtual CPU meshes, tolerances, autodiff/Hypothesis, Pallas `interpret=True`, Orbax/Grain resume parity, and the **6 AI/CI Test-Authoring Mirages Checklist**: [Pytest, CI & Invariant Recipes](references/pytest-ci-and-invariants.md)
- Functional `checkify` assertions, NaN/PDB debugging, re-tracing & `eqn_count_pprof` flamegraphs, and microbenchmarking: [Debugging, Re-Tracing & Benchmarking](references/debugging-retracing-and-benchmarking.md)

## 1. Testing, Debugging & Benchmarking Decision Tree

| Goal / Symptom | Recommended Tooling | Key Guardrail |
| :--- | :--- | :--- |
| **Multi-device sharding tests in CI (no GPU/TPU)** | `jax.config.update("jax_num_cpu_devices", 8)` in `tests/conftest.py` (`IDIOM-009`) | Must run **before** `jax.devices()` initializes the CPU backend (`JAX_NUM_CPU_DEVICES=8` in env) + `assert jax.device_count() > 1`. |
| **Catch silent leaks, key reuse, thread races, implicit casts/transfers** | `check_tracer_leaks`, `debug_key_reuse`, `jax.thread_guard`, `numpy_rank_promotion("raise")`, `numpy_dtype_promotion("strict")`, `transfer_guard("disallow")` | Enable via `pytest` fixtures in CI; scope Optax `tx.update(...)` inside `with jax.numpy_dtype_promotion("standard"):` (`scale_by_adam` computes `float ** int32`), filter `BeartypeDecorHintPep585DeprecationWarning` when annotating `nnx.State`, and use `with jax.thread_guard():` (`3.14t`). |
| **Verify math, autodiff, TPU `eigh` & trace count (`J-INVARIANT-TESTS`)** | `jax.eval_shape`, 1-dev vs N-dev parity, `jax.test_util.check_grads` (`enable_x64`), `@chex.all_variants`, `chex.assert_max_traces` | Never write tautological or shape-only sharding tests; wrap `@jax.jit` **above** `@chex.assert_max_traces(n=1)` (`IDIOM-003`, `WARNING`). Pin `jax>=0.12.2` (`ml_dtypes>=0.7.0`) for the TPU `eigh` (>256 rows) fix. |
| **Test Pallas TPU/GPU kernels on CPU CI** | `pl.pallas_call(..., interpret=True)` + `pl.enable_debug_checks(True)` | Simulates grid/BlockSpec/VMEM execution in Python/NumPy on CPU in < 1s without TPU/GPU hardware (note `jax.experimental.pallas.ops` remains under `experimental`). |
| **Verify checkpoint & dataloader fault recovery** | 4-step continuous run vs 2-step `Orbax v1` + `Grain` (`to_iter_dataset().batch()`, `IDIOM-011`) atomic `save_checkpointables` -> resharded restore -> 2-step resume | Assert exact loss/weight parity across mesh resharding boundaries (`ShapeDtypeStruct` abstract target). |
| **Verify Python-free native runtimes (`J-FFI-BOUNDARY`)** | 3-way `jax.jit` <-> `jax.export` <-> native binary parity + plugin-free `--check-artifacts` / host-helper tests | Pass every generated/corrupted fixture (e.g., malformed artifact headers or golden tensors) to the parser; **never** invoke a CLI with zero args just to assert `"Usage:"` (`Dead-Input` mirage). |
| **Runtime value/NaN/OOB checks & template logs inside `@jax.jit`** | `jax.experimental.checkify` (`checkify.check`, `errors=checkify.all_checks`), `jax.debug.print(t"...")` | `checkify` is multi-host safe (Python 3.14+ supports PEP 750 `t"..."` in `jax.debug.print`); `jax_debug_nans` / `jax_disable_jit` are single-process only (can hang multi-host collectives). |
| **Unexpected recompilation, constants & slow XLA compile** | `JAX_LOG_COMPILES=1`, `JAX_EXPLAIN_CACHE_MISSES=1`, `JAX_COMPILATION_CACHE_DIR`, `jax_allowed_constants_max_bytes`, `eqn_count_pprof` | `eqn_count_pprof` exposes unrolled loops or static `float` thresholds (`IDIOM-010`, `WARNING`: excludes shape/branch-controlling `float`s). `0.12.2` fixes CPU/zstd cache keys and caps closed-over constants via `jax_allowed_constants_max_bytes`. |
| **Microbenchmarking, TPU sweeps & async D2H overlap** | Warmup call -> `jax.copy_to_host_async` / `jax.block_until_ready(out)` -> pre-placed inputs -> matching `float32` dtypes; **TPUMS** (`accelerator-microbenchmarks`) & **`CHS`** on Cloud TPU | Never time the first JIT call, omit `block_until_ready()`, or compare JAX `float32` against NumPy `float64`; use `jax.copy_to_host_async(pytree)` / `arr.copy_to_host_async()` for async host overlap, and run **TPUMS** before writing bespoke TPU hardware benchmarks. |

See [jax-engineering-principles.md](../jax-advisor/references/jax-engineering-principles.md) for the complete `J-*` engineering checklist.

## 2. Canonical `tests/conftest.py` & Invariant Test Pattern

```python
# tests/conftest.py -- set virtual CPU device count BEFORE any jax.devices() call!
import jax
import pytest

jax.config.update("jax_num_cpu_devices", 8)

@pytest.fixture(autouse=True)
def strict_jax_guards():
  with (
      jax.check_tracer_leaks(True),
      jax.debug_key_reuse(True),
      jax.numpy_rank_promotion("raise"),
      jax.numpy_dtype_promotion("strict"),
  ):
    yield
```

```python
# tests/test_layer.py -- run with: pytest --jaxtyping-packages=my_pkg,beartype.beartype
import chex
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from jax.test_util import check_grads

def rms_linear(w: jax.Array, x: jax.Array) -> jax.Array:
  rms = jnp.sqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + 1e-6)
  return (x / rms) @ w

def test_sharding_parity_autodiff_and_single_trace():
  assert jax.device_count() == 8  # Fail loudly if virtual CPU setup was skipped
  mesh = jax.make_mesh((4, 2), ("dp", "tp"))
  w = jax.random.normal(jax.random.key(0), (16, 32), dtype=jnp.float32)
  x = jax.random.normal(jax.random.key(1), (8, 16), dtype=jnp.float32)

  # 1. Single-device reference vs 8-CPU-device Explicit Sharding parity + max-1 trace
  dev0 = jax.devices()[0]
  y_ref = rms_linear(jax.device_put(w, dev0), jax.device_put(x, dev0))

  with jax.set_mesh(mesh):
    w_sharded = jax.device_put(w, NamedSharding(mesh, P("tp", None)))
    x_sharded = jax.device_put(x, NamedSharding(mesh, P("dp", "tp")))
    compiled = jax.jit(
        chex.assert_max_traces(
            lambda a, b: rms_linear(a, b),  # or pass out_sharding=P("dp", None) on jnp.dot
            n=1,
        ),
        out_shardings=NamedSharding(mesh, P("dp", None)),
    )
    y_sharded = compiled(w_sharded, x_sharded)
    _ = compiled(w_sharded, x_sharded)  # Must hit JIT cache (0 extra traces)
    chex.assert_trees_all_close(y_ref, y_sharded, rtol=1e-5, atol=1e-5)

  # 2. Finite-difference gradient check under float64 to avoid step-size rounding false alarms
  with jax.enable_x64(True):
    check_grads(
        lambda w64, x64: jnp.sum(rms_linear(w64, x64) ** 2),
        (w.astype(jnp.float64), x.astype(jnp.float64)),
        order=1,
        modes=("fwd", "rev"),
    )
```

## 3. Anti-Pattern Checklist

- **Never** leave generated test tensors or corrupted artifacts (e.g., malformed `.safetensors` / StableHLO headers) unused while invoking a native runner with zero arguments to check `"Usage:"` (`Dead-Input` mirage, `must` blocker), or execute bare early `return`s inside `test_*` functions when optional weights, `torch`, or GPUs are missing (`IDIOM-013`, `WARNING` — always call `pytest.skip(...)` or `pytest.importorskip(...)` and never hardcode `.gemini/antigravity/brain/` scratch paths).
- **Never** rely solely on manual `README` `XLA_FLAGS` or set `jax_num_cpu_devices` *after* `jax.devices()` initializes PJRT (`IDIOM-009`, `WARNING`); configure `tests/conftest.py` up front, assert `jax.device_count() > 1`, and check 1-dev vs. N-dev numerical parity (never `.shape`/`isfinite` alone).
- **Never** leave `jaxtyping` partially wired (decorating one function with `@jaxtyped` without `--jaxtyping-packages`, keeping `from __future__ import annotations` or Ruff `FA` enabled, importing `static_jaxtyping` from `jaxtyping` instead of experimental `pyrefly-shape-extensions`'s `shape_extensions`, omitting `"F722"` from Ruff `ignore`, or silencing 1D shapes with `# noqa: F821` instead of `" dim"`, `IDIOM-004`/`007`/`008`/`012`). Pin `Pyrefly` (non-SemVer) and declare `scipy` explicitly if importing `scipy` or `jax.experimental.sparse.linalg` on `0.12.2+` (`DEPS-006`, `WARNING`).
- **Never** place `@chex.assert_max_traces(n=1)` *outside* `@jax.jit` (`IDIOM-003`, `WARNING`: decorator ordering error) or pass non-shape/non-branch scalar `float` hyperparameters in `static_argnames` / `static_argnums` (`IDIOM-010`, `WARNING`: keep static only if controlling static output shape or Python branching).
- **Never** write Python `assert x > 0` on traced values inside `@jax.jit` (raises `TracerBoolConversionError`), or call `.item()` / `print()` / `random.*` inside `@jax.jit` (`IDIOM-001`/`002`, `ERROR`); use `jax.experimental.checkify` and `jax.debug.print`.
- **Never** enable `jax_debug_nans` or `jax_disable_jit` on multi-controller multi-host jobs (one host raising a Python exception while peers wait in a collective hangs the cluster).
- **Never** run `check_grads` on `bfloat16`/`float16` inputs without `jax.enable_x64(True)` or widened finite-difference `eps`/tolerances, or ignore `0.12.2` deprecations (`jnp.linalg.qr(..., mode="full")`, high-dim `jnp.dot` — `API-021`/`022`, `WARNING`).
- **Never** benchmark JAX code without warming up compilation first, calling `jax.block_until_ready()`, pre-placing inputs on device, and matching floating-point precision (`float32` vs `float64`).
