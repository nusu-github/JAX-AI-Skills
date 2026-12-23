# Pytest, CI & Invariant Testing Recipes for JAX (0.12.2+)

Production playbook for building fast, hardware-free CPU CI pipelines that catch sharding mismatches, tracer leaks, PRNG reuse, broken custom VJP/HiPrim rules, Pallas indexing bugs, and checkpoint-resume drift before reserving TPU or GPU slices.

---

## 1. `pytest` + Virtual Multi-CPU Setup (`conftest.py`)

PJRT initializes the host CPU backend lazily on the first device query or array allocation. Once initialized, the CPU device count cannot be mutated in that Python process.

### 1.1 Standard `tests/conftest.py`

Set `jax.config.update("jax_num_cpu_devices", 8)` (or export `JAX_NUM_CPU_DEVICES=8` in CI) at the very top of `tests/conftest.py` **before** importing modules that allocate top-level JAX arrays:

```python
# tests/conftest.py
import jax
import pytest

# Must execute before any jax.devices() or jnp.array(...) call!
jax.config.update("jax_num_cpu_devices", 8)


@pytest.fixture(autouse=True)
def jax_strict_test_guards():
  """Enable zero-tolerance correctness guards during unit tests."""
  with (
      jax.check_tracer_leaks(True),
      jax.debug_key_reuse(True),
      jax.numpy_rank_promotion("raise"),
      jax.numpy_dtype_promotion("strict"),
  ):
    yield


@pytest.fixture
def disallow_implicit_transfers():
  """Opt-in fixture ensuring compiled hot loops perform zero implicit host<->device copies."""
  with jax.transfer_guard("disallow"):
    yield
```

Run `pytest` in CI together with `Pyrefly`, `Ruff`, and `jaxtyping`'s import hook so annotated functions are shape/dtype-checked without cluttering production modules with decorators:

```bash
ruff check .
pyrefly check
JAX_NUM_CPU_DEVICES=8 pytest --jaxtyping-packages=my_pkg,beartype.beartype
```

**CI Dependency, Optax `strict` Guard & Type-Checker Notes (`0.12.2+`):**
- **Pyrefly is non-SemVer & `nnx.State` Beartype Warning**: Pin `pyrefly` explicitly in CI (or run `pyrefly suppress` on upgrades). Experimental `@static_jaxtyping` lives in `pyrefly-shape-extensions` (`from shape_extensions import static_jaxtyping`, never `from jaxtyping import static_jaxtyping`). When running `pytest --jaxtyping-packages=my_pkg,beartype.beartype` on Flax NNX functions typed with `nnx.State`, add `"ignore::beartype.roar.BeartypeDecorHintPep585DeprecationWarning"` to `[tool.pytest.ini_options] filterwarnings` (`nnx.State` internally references `typing.Hashable`).
- **`jax.numpy_dtype_promotion("strict")` + `optax` (`0.2.9`)**: `optax.scale_by_adam` (`bias_correction`) computes `decay ** count` (`float ** int32`), raising `TypePromotionError` under `"strict"`; wrap `tx.update(...)` / `optimizer.update(...)` in `with jax.numpy_dtype_promotion("standard"):` while keeping model forward/backward under `"strict"`.
- **Packaging (`DEPS-005` / `DEPS-006` / `DEPS-007`)**: `jax>=0.12.2` requires `ml_dtypes>=0.7.0` and drops `scipy` as a mandatory runtime dependency (`DEPS-006` if `scipy` or `jax.experimental.sparse.linalg` is imported undeclared). Note PyPI `flax==0.12.12` raises `ImportError` (`_registry`) under `jax>=0.12.2` (`DEPS-007`); pair locked PyPI `flax==0.12.12` with `jax==0.12.1` + `jaxlib==0.12.1` until `flax>=0.12.13` (or `google/flax` Git `main`).

### 1.2 Testing Multiple Device Counts via Subprocess Isolation

When a single test suite needs to test topologies requiring *different* virtual device counts (e.g., 6 devices for `3x2` pipeline/tensor parallelism vs. 8 devices for `4x2` FSDP/TP), either slice `jax.devices()[:6]` when forming `Mesh`, or spawn an isolated subprocess with `JAX_NUM_CPU_DEVICES`:

```python
import os
import subprocess
import sys


def run_in_fresh_topology(num_devices: int, snippet: str) -> None:
  env = {
      **os.environ,
      "JAX_NUM_CPU_DEVICES": str(num_devices),
      "PYTHONDONTWRITEBYTECODE": "1",
  }
  res = subprocess.run(
      [sys.executable, "-c", snippet],
      env=env,
      capture_output=True,
      text=True,
      check=False,
  )
  assert res.returncode == 0, f"Topology ({num_devices} devs) failed:\n{res.stderr}"
```

---

## 2. Strict JAX Guard Context Managers Explained

| Context Manager / Config | Bug Class Caught | Caveats |
| :--- | :--- | :--- |
| `jax.check_tracer_leaks(True)` | Traced values escaping into Python globals, caches, or closures | Adds GC/tracing overhead; enable in tests, never in prod benchmarks. |
| `jax.debug_key_reuse(True)` | Passing the same typed `jax.random.key` to two stochastic ops without `split` | Works with typed keys (`jax.random.key`); legacy `PRNGKey` bypasses key-dtype safety. |
| `jax.numpy_rank_promotion("raise")` | Accidental `(B, 1) + (B,)` broadcasting turning loss vectors into `(B, B)` matrices | Use explicit `None` / `jnp.expand_dims` or `jnp.einsum` instead of implicit rank promotion. |
| `jax.numpy_dtype_promotion("strict")` | Silent mixed-precision promotion (e.g., `bfloat16 + float32` widening an entire activation tensor) | Allows matching real/complex pairs (`float32` + `complex64`) in JAX `0.12.2+`; cast mixed floats explicitly. |
| `jax.transfer_guard("disallow")` | Implicit host<->device transfers (`print(arr)`, NumPy array passed directly to `jit` without `device_put`) | Explicit `jax.device_put`, `jax.copy_to_host_async`, and `jax.device_get` remain allowed. |
| `jax.thread_guard()` | Cross-thread device enqueue races in multi-controller / Python `3.14t` free-threaded runs | JAX `0.12.2` also fixed free-threaded `jaxlib` cache races on Python `3.14t`. |

---

## 3. Precision-Stratified Numerical Tolerance Matrix

XLA fuses multiply-adds, reorders reductions across Shardy shards, and uses lower-mantissa MXU/TensorCore accumulators. Never hardcode `1e-7` for low-precision tests (and on TPU, pin `jax>=0.12.2` for the `eigh` `>256` rows fix; avoid deprecated `jnp.linalg.qr(..., mode="full")` and high-dim `jnp.dot` flagged by `API-021`/`API-022`, `WARNING`):

| Precision / Comparison | Typical `rtol` | Typical `atol` | Additional Verification Rule |
| :--- | :--- | :--- | :--- |
| **`float64` (`enable_x64=True`)** | `1e-11` - `1e-12` | `1e-12` | Ideal for `jax.test_util.check_grads` finite-difference checks. |
| **`float32` (default IEEE / TF32 off)** | `1e-5` | `1e-5` - `1e-6` | Set `jax_default_matmul_precision="highest"` when comparing CPU vs GPU/TPU `float32`. |
| **`float32` (TPU MXU / GPU TF32 default)** | `1e-3` - `1e-2` | `1e-3` | Default TPU matmul rounds inputs to `bfloat16` unless `precision=jax.lax.Precision.HIGHEST`. |
| **`bfloat16` / `float16`** | `1e-2` - `2e-2` | `5e-3` - `1e-2` | `bfloat16` has only 7 mantissa bits (~`7.8e-3` ULP near `1.0`); also assert `jnp.all(jnp.isfinite(y))`. |
| **`fp8` / `int8` / `nf4` (Qwix PTQ/QAT)** | `5e-2` - `1e-1` | `2e-2` - `5e-2` | Pair elementwise bounds with **cosine similarity `> 0.995`** and top-1 / KL-divergence parity. |

---

## 4. Variants, Autodiff (`check_grads`), & Property-Based Testing

### 4.1 `@chex.all_variants` & Re-Trace Guards

Use `chex.variants` to run the exact same test body under `@jax.jit`, eager execution (`without_jit`), and `jax.vmap` (`with_vmap`):

```python
import chex
import jax
import jax.numpy as jnp


class LayerVariantsTest(chex.TestCase):

  @chex.all_variants(with_jit=True, without_jit=True, with_device=True)
  def test_gelu_residual_variants(self):
    fn = self.variant(lambda x: x + jax.nn.gelu(x))
    x = jnp.linspace(-2.0, 2.0, 16, dtype=jnp.float32)
    out = fn(x)
    chex.assert_shape(out, (16,))
    assert jnp.all(jnp.isfinite(out))
```

When guarding against accidental re-tracing across batches, keep `@jax.jit` **outermost** (`IDIOM-003`, `WARNING` decorator ordering error; also keep non-shape/non-branch scalar `float`s dynamic, `IDIOM-010`, `WARNING`):

```python
# Correct: counts XLA traces (second call with identical shape/dtype/sharding reuses cache)
step_fn = jax.jit(chex.assert_max_traces(raw_step_fn, n=1))
```

### 4.2 Custom Derivative Testing (`check_grads`, `check_jvp`, `check_vjp`)

Whenever you author a `@jax.custom_jvp`, `@jax.custom_vjp` (fully supported for standard derivatives), or experimental `jax.experimental.hijax.HiPrim` rule, test **both** analytical JVP/VJP consistency and `float64` finite differences:

```python
import jax
import jax.numpy as jnp
from jax.test_util import check_grads, check_jvp, check_vjp


def verify_custom_primitive(fn, *sample_f32_args):
  with jax.enable_x64(True):
    args64 = jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.float64), sample_f32_args)
    check_grads(fn, args64, order=1, modes=("fwd", "rev"), atol=1e-6, rtol=1e-6)
    check_jvp(fn, jax.jvp, args64, atol=1e-6, rtol=1e-6)
    check_vjp(fn, jax.vjp, args64, atol=1e-6, rtol=1e-6)
```

### 4.3 Property-Based Testing with `Hypothesis`

Pair `hypothesis.extra.numpy` with `jax.jit` to fuzz extreme exponents, negative zeros, non-power-of-two batch/sequence dimensions, and mask boundaries (compile once per shape bucket or test eager vs. `jit` equivalence):

```python
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp
import jax
import jax.numpy as jnp
import numpy as np


@settings(max_examples=25, deadline=None)
@given(
    arr=hnp.arrays(
        dtype=np.float32,
        shape=hnp.array_shapes(min_dims=2, max_dims=3, min_side=1, max_side=16),
        elements=st.floats(-50.0, 50.0, allow_nan=False, allow_infinity=False),
    )
)
def test_stable_logsumexp_eager_vs_jit(arr: np.ndarray):
  x = jnp.asarray(arr)
  y_eager = jax.nn.logsumexp(x, axis=-1)
  y_jit = jax.jit(lambda t: jax.nn.logsumexp(t, axis=-1))(x)
  np.testing.assert_allclose(y_eager, y_jit, rtol=1e-5, atol=1e-5)
```

---

## 5. Testing Pallas TPU/GPU Kernels on CPU CI (`interpret=True`)

You do **not** need a Cloud TPU or Hopper/Blackwell GPU in GitHub Actions to unit-test Pallas tiling, `BlockSpec` index maps, masking, and scratch-buffer logic. Passing `interpret=True` runs `pl.pallas_call` (and `pl.enable_debug_checks(True)` validates runtime bounds) on CPU in pure Python/NumPy (note `jax.experimental.pallas.ops` stays under `experimental`; `jax.pallas.ops` does not exist):

```python
from functools import partial
import chex
import jax
from jax import pallas as pl
import jax.numpy as jnp


def tiled_axpy_kernel(x_ref, y_ref, out_ref, *, alpha: float):
  out_ref[...] = alpha * x_ref[...] + y_ref[...]


def tiled_axpy(x: jax.Array, y: jax.Array, *, alpha: float = 2.0, interpret: bool = False) -> jax.Array:
  bm, bn = 32, 32
  spec = pl.BlockSpec((bm, bn), lambda i, j: (i, j))
  return pl.pallas_call(
      partial(tiled_axpy_kernel, alpha=alpha),
      out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
      grid=(x.shape[0] // bm, x.shape[1] // bn),
      in_specs=[spec, spec],
      out_specs=spec,
      interpret=interpret,  # True on CPU CI; False on real TPU/GPU hardware
  )(x, y)


def test_pallas_kernel_on_cpu_ci():
  x = jax.random.normal(jax.random.key(0), (64, 64), dtype=jnp.float32)
  y = jax.random.normal(jax.random.key(1), (64, 64), dtype=jnp.float32)
  with pl.enable_debug_checks(True):
    actual = tiled_axpy(x, y, alpha=3.5, interpret=(jax.default_backend() == "cpu"))
  chex.assert_trees_all_close(actual, 3.5 * x + y, rtol=1e-6, atol=1e-6)
```

---

## 6. Checkpoint & Data-Pipeline Resume Parity Test (`Orbax v1` + `Grain`)

Every production training loop (`J-SANS-IO-STEP`) should verify on CPU that **interrupting at step 2, saving `Orbax v1` + `Grain` state, and restoring onto a new mesh topology for steps 3-4 produces the exact same weights and losses as an uninterrupted 4-step run**:

```python
from pathlib import Path
import chex
import grain
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from orbax.checkpoint import v1 as ocp


def make_dataset_iter(seed: int = 0):
  ds = (
      grain.MapDataset.range(64)
      .seed(seed)
      .shuffle()
      .map(lambda idx: jnp.float32(idx) * jnp.ones((4,), dtype=jnp.float32))
      .to_iter_dataset()
      .batch(8, drop_remainder=True)
  )
  return iter(ds)


@jax.jit
def pure_sgd_step(w: jax.Array, batch: jax.Array) -> tuple[jax.Array, jax.Array]:
  loss = jnp.mean((batch @ w) ** 2)
  grad = jax.grad(lambda p: jnp.mean((batch @ p) ** 2))(w)
  return w - 1e-3 * grad, loss


def test_orbax_v1_and_grain_resharded_resume_parity(tmp_path: Path):
  mesh_a = jax.make_mesh((4,), ("dp",))
  mesh_b = jax.make_mesh((8,), ("dp",))  # Different mesh size on resume!

  # Run A: 4 uninterrupted steps on mesh_a
  it_a = make_dataset_iter(seed=7)
  w_a = jax.device_put(jnp.ones((4, 2), dtype=jnp.float32), NamedSharding(mesh_a, P()))
  losses_uninterrupted = []
  for _ in range(4):
    batch = jax.device_put(jnp.asarray(next(it_a)), NamedSharding(mesh_a, P("dp", None)))
    w_a, loss = pure_sgd_step(w_a, batch)
    losses_uninterrupted.append(loss)

  # Run B: 2 steps on mesh_a -> atomic Orbax v1 + Grain save -> restore onto mesh_b -> 2 steps
  ckpt_dir = tmp_path / "ckpts"
  it_b = make_dataset_iter(seed=7)
  w_b = jax.device_put(jnp.ones((4, 2), dtype=jnp.float32), NamedSharding(mesh_a, P()))
  losses_resumed = []
  with ocp.training.Checkpointer(ckpt_dir) as ckptr:
    for step in range(1, 3):
      batch = jax.device_put(jnp.asarray(next(it_b)), NamedSharding(mesh_a, P("dp", None)))
      w_b, loss = pure_sgd_step(w_b, batch)
      losses_resumed.append(loss)
    ckptr.save_checkpointables(2, {"weights": w_b, "data": it_b})

  it_restored = make_dataset_iter(seed=7)
  abstract_w_mesh_b = jax.ShapeDtypeStruct(
      (4, 2), jnp.float32, sharding=NamedSharding(mesh_b, P())
  )
  with ocp.training.Checkpointer(ckpt_dir) as ckptr:
    restored = ckptr.load_checkpointables(
        2, abstract_checkpointables={"weights": abstract_w_mesh_b, "data": it_restored}
    )
  w_restored = restored["weights"]
  for _ in range(2):
    batch = jax.device_put(jnp.asarray(next(it_restored)), NamedSharding(mesh_b, P("dp", None)))
    w_restored, loss = pure_sgd_step(w_restored, batch)
    losses_resumed.append(loss)

  chex.assert_trees_all_close(w_a, w_restored, rtol=1e-6, atol=1e-6)
  chex.assert_trees_all_close(losses_uninterrupted, losses_resumed, rtol=1e-6, atol=1e-6)
```

---

## 7. Six AI & CI Test-Authoring Mirages to Avoid (Field-Trial Checklist)

Code reviews across real-world JAX + native PJRT/Edge repositories repeatedly uncover six "green-CI mirage" test patterns that pass unconditionally even when production code is broken:

1. **Dead-Input / Zero-Arg CLI `"Usage:"` Subprocess Mirages (`must` blocker)**:
   - **Trap**: Constructing an adversarial or golden artifact in `pytest` (e.g., a malformed `.safetensors` / StableHLO header with an oversized length or a golden batch) and then invoking a native binary with **zero arguments**, asserting `"Usage:" in res.stderr` (`returncode == 1`) because full inference requires an accelerator PJRT plugin. The target parser never executes a single line.
   - **Fix**: Every constructed fixture **must** be passed to the target function or native parser (via a plugin-free `--check-artifacts` / CPU-PJRT validation subcommand or native unit test target), asserting the specific parser error message and non-usage failure exit code.
2. **Silent 1-CPU Sharding Degeneration & Shape-Only Assertions (`IDIOM-009`, `WARNING`)**:
   - **Trap**: Documenting `XLA_FLAGS="--xla_force_host_platform_device_count=..."` only in `README.md` without `tests/conftest.py`, and asserting only `out.shape == expected` or `jnp.all(jnp.isfinite(out))`. Bare `pytest` silently runs on 1 CPU device, turning `NamedSharding`, `psum`, and `all_gather` into identity no-ops.
   - **Fix**: Set `jax.config.update("jax_num_cpu_devices", 8)` at the top of `tests/conftest.py`, assert `jax.device_count() > 1` inside distributed tests, and assert `chex.assert_trees_all_close(y_1dev, y_sharded)`.
3. **Half-Wired `jaxtyping`, Invalid `static_jaxtyping`, Ruff Conflicts & `# noqa: F821` (`IDIOM-004` `WARNING`, `IDIOM-007` `WARNING`/`INFO`, `IDIOM-008` `INFO`, `IDIOM-012` `WARNING`/`INFO`)**:
   - **Trap**: Installing `beartype` and decorating one entrypoint with `@jaxtyped` while omitting `--jaxtyping-packages`, leaving sibling modules unchecked (`IDIOM-007` `INFO`), importing `from jaxtyping import static_jaxtyping` (`IDIOM-007` `WARNING`, raises `ImportError`), keeping `from __future__ import annotations` (`IDIOM-004` `WARNING`) or Ruff `FA` (`IDIOM-012` `WARNING`) enabled, or silencing 1D shapes with `# noqa: F821` (`IDIOM-008` `INFO`).
   - **Fix**: Configure `addopts = "--jaxtyping-packages=my_pkg,beartype.beartype"` in `[tool.pytest.ini_options]` (or experimental `from shape_extensions import static_jaxtyping` from `pyrefly-shape-extensions` with pinned non-SemVer `Pyrefly`), remove `from __future__ import annotations` across `jaxtyping`-checked packages, set `ignore = ["F722", "E731", "E741"]` (with `FA` disabled) in `[tool.ruff.lint]`, and write leading-space 1D axis strings (`Float[Array, " seq"]`).
4. **Non-Atomic Checkpoint Sidecars, Inverted Grain Batching & Missing `x64` `check_grads` (`IDIOM-011`, `INFO`; `API-019`, `INFO`)**:
   - **Trap**: Writing Grain iterator state to a separate JSON sidecar file outside `Orbax v1` (or mixing `ds.batch(...).to_iter_dataset()` with `ds.to_iter_dataset().batch(...)` across worker/thread modes, or keeping legacy Orbax v0 checkpointers `API-019`), testing same-mesh save/load smoke checks only, and skipping `check_grads` on `@jax.custom_vjp`, PDE/SciML integrators, spatial interpolation, or custom loss ops.
   - **Fix**: Standardize on `MapDataset.to_iter_dataset().batch(...)` (`IDIOM-011`), save model state and `grain.DatasetIterator` atomically via `ckptr.save_checkpointables_async(step, {"state": state, "data": data_iter})`, verify 2+2-step resharded (`mesh_a -> mesh_b`) resume parity using `jax.ShapeDtypeStruct` abstract targets, and run `with jax.enable_x64(True): check_grads(...)`.
5. **Untested Python-Free Native Host Helpers (`J-FFI-BOUNDARY`)**:
   - **Trap**: Re-implementing pre/post-processing (e.g., positional IDs, sampling/Top-K filtering, audio resampling/loudness normalization, or `.safetensors` loaders) inside C++/Rust/Go/Edge runners without direct unit parity tests against Python JAX/NumPy/SciPy references (or testing audio resampling only at `input_sr == target_sr`, bypassing the resampler).
   - **Fix**: Keep host helpers in a PJRT-plugin-free core module and run direct Python-vs-native numerical parity (including cross-rate resampling) + bounded header/file-read tests alongside 3-way `jax.jit` <-> `jax.export` <-> native runtime parity.
6. **Silent Early `return` Pass-Mirages, Unguarded Optional Imports & Ephemeral Agent Scratch Paths (`IDIOM-013`, `WARNING` / `must` blocker)**:
   - **Trap**: Hardcoding ephemeral agent session paths (e.g., `/home/.../.gemini/antigravity/brain/.../scratch/upstream_repo`) in parity tests, writing `if not path.is_dir(): return` or `except ImportError: return` inside `test_*` functions (which reports false green **`PASSED`** instead of **`SKIPPED`** when weights or `torch` are absent), or placing top-level `import torch` in optional parity tests that crashes `pytest` collection on `[dev]`-only installs.
   - **Fix**: Resolve external reference directories strictly via environment variables or fixtures, replace every conditional early `return` in `test_*` with `pytest.skip("reason")` or `torch = pytest.importorskip("torch")`, and verify CLI `[project.scripts]` entrypoints directly rather than only `python -m`.
