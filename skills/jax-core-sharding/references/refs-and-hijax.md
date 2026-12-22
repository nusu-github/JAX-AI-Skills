# Mutable Refs, Callbacks, HiJAX, Typed PRNG & Type Checking

Reference for JAX `0.12.2+` stateful `Ref` buffers, modern host callbacks, experimental `jax.experimental.hijax` custom types, typed PRNG keys, and `Pyrefly` / `Ruff` / `chex` / `jaxtyping` contracts.

---

## 1. Mutable Arrays (`jax.new_ref` / `jax.ref` / `jax.freeze`)

`Ref` provides in-place mutable buffers compatible with `jax.jit`, `jax.grad`, `jax.vjp`, and `jax.lax.scan`. It solves two problems without breaking functional purity for callers:
1. **Data plumbing**: accumulating metrics, normalization stats, or KV caches without threading extra return values through every intermediate function.
2. **Memory lifetimes & in-place updates**: keeping a fixed HBM buffer across `jit` calls (obviating `donate_argnums`) or accumulating microbatch gradients without materializing per-microbatch copies.

```python
import jax
import jax.numpy as jnp

# Allocate and mutate a Ref in place (JAX 0.12.2+ supports grad= and reread= flags)
kv_ref = jax.new_ref(jnp.zeros((8, 128, 64), dtype=jnp.bfloat16))
ro_cache_ref = jax.new_ref(jnp.ones((64,), dtype=jnp.float32), grad=False, reread=True)

@jax.jit
def write_kv_slot(kv_cache_ref, step_idx, k_slice):
  # NumPy-style indexing (or jax.ref.get / jax.ref.set / jax.ref.swap)
  kv_cache_ref[:, step_idx, :] = k_slice

write_kv_slot(kv_ref, 3, jnp.ones((8, 64), dtype=jnp.bfloat16))
frozen_kv = jax.freeze(kv_ref)  # invalidates kv_ref and returns immutable jax.Array
```

### Purity, Aliasing, `reread=True` & Transform Rules

- **Caller purity**: A function that creates and freezes a `Ref` internally is **pure** and works with `grad`, `vmap`, `shard_map`, and `remat`. A function taking a `Ref` arg or closing over one is **impure** (sequenced in Python program order).
- **`grad=` and `reread=` options (JAX 0.12.2+)**:
  - `jax.new_ref(init_val, grad=False)` marks a `Ref` as non-differentiable (e.g., step counters, diagnostic buffers, integer caches).
  - `jax.new_ref(init_val, reread=True)` promises the `Ref` is not mutated across a rematerialized region, allowing `jax.checkpoint` / `jax.remat` (under `jax_remat3=True`) to re-read the `Ref` in the backward pass instead of saving activation copies. Without `reread=True`, `jax.remat` rejects impure functions mutating or reading external `Ref`s.
- **Anti-aliasing restrictions** (enforced at trace time):
  - Cannot return a `Ref` from `@jax.jit`, `scan`, `while_loop`, or `cond`.
  - Cannot pass the same `Ref` twice to one `jit` call, nor pass a `Ref` while also closing over it.
  - Cannot call `jax.freeze(ref)` outside the scope that created `ref`.
  - Cannot `jax.vmap` or `jax.shard_map` a function that **closes over** a `Ref` (pass the `Ref` as an explicit argument mapped via `in_axes`/`in_specs`), and cannot apply `jax.remat` to an impure function mutating a `Ref` without `reread=True`.
- **Arithmetic syntax**: Never pass a `Ref` directly to `jnp.sin(ref)`; read an `Array` first via `ref[...]` or `jax.ref.get(ref, idx)`. Out-of-bounds static indices raise errors rather than clamping.

### Autodiff with `Ref` (`jax.vjp(...).with_refs(...)`) & Auxiliary Grad Logs

`jax.grad` cannot differentiate directly with respect to a `Ref` argument. Instead, use `jax.vjp` and bind gradient accumulators via `.with_refs(...)`:

```python
def microbatch_loss(w, x_mb):
  return jnp.mean((x_mb @ w) ** 2)

def accumulate_microbatches(w, x_mubatches):
  grad_acc = jax.new_ref(jnp.zeros_like(w))

  def body(_, x_mb):
    loss, vjp_fn = jax.vjp(lambda weights: microbatch_loss(weights, x_mb), w)
    # Accumulates gradient directly into grad_acc in-place (+=), avoiding extra HBM buffers
    vjp_fn.with_refs(grad_acc)(jnp.ones_like(loss))
    return None, loss

  _, losses = jax.lax.scan(body, None, x_mubatches)
  return jax.freeze(grad_acc), jnp.mean(losses)
```

For value arguments where only some gradients are needed, mix entries in `.with_refs(...)`:
- Pass a `Ref` to accumulate in-place (`grad_acc += ct`).
- Pass `jax.ad.GradValue()` to return that argument's cotangent as a normal immutable value.
- Pass `jax.ad.DontWant()` to skip computing that argument's cotangent entirely (dead-code elimination in transpose rules).
- **Backward-pass gradient logs & execution controls (`0.12.1+` / `0.12.2+`)**:
  - `jax.grad(..., with_logs=True)` and `jax.value_and_grad(..., with_logs=True)` (keyword-only) return **backward-pass** gradient log diagnostics (matching `jax.vjp(...)[1].with_logs`): `grad` returns `(grad, logs)` (or `(grad, aux, logs)` when `has_aux=True`), and `value_and_grad` returns `(val, (grad, logs))` (or `((val, aux), (grad, logs))`). Forward-pass auxiliary outputs continue to use `has_aux=True`.
  - Inspect abstract array types with `jax.avals` (alongside `Mesh.axes` / `AbstractMesh.axes`, e.g., `f32[3@X]`), enforce closed-over constant byte caps with `jax_allowed_constants_max_bytes` (or embed all via `jax_embedded_constants_max_bytes=-1`), and pass per-call options via `jax.execution_options`.

### First-Class VJP PyTrees, `jax.fwd_and_bwd`, & `saveable_args` (Split Fwd/Bwd & FSDP Re-Gather)

For reusable split forward/backward steps across iterations, use **`jax.fwd_and_bwd(fun, argnums, has_aux=False, jitted=True)`** (`0.12.2` fixed duplicate `argnums` checking). Additionally, the callable returned by `jax.vjp` is a **first-class PyTree** whose leaves are the forward pass's saved residuals. You can pass it across separate `@jax.jit` functions (e.g., custom 1F1B / Zero-Bubble pipeline schedules or `memory_kind="pinned_host"` residual offloading) and exclude verbatim arguments such as large gathered weights via **`saveable_args`**:

```python
# 1. Separately compiled forward & backward stages excluding weights from saved residuals
@jax.jit
def fwd_stage(w, x):
  return jax.vjp(layer_fn, w, x, saveable_args=(False, True))  # w replaced by NotSaveable()

@jax.jit
def bwd_stage(f_vjp, w, y_bar):
  f_vjp.args_res[0] = w  # Restore excluded weight before applying VJP
  return f_vjp(y_bar)

# 2. FSDP weight re-gather inside a single compiled program:
# MUST apply jax.lax.optimization_barrier(w_shard) before re-gathering in backward;
# otherwise XLA's CSE reuses the forward all-gather and keeps full weights alive!
def fsdp_bwd(res, y_bar):
  layer_vjp, w_shard = res
  w_shard = jax.lax.optimization_barrier(w_shard)
  layer_vjp.args_res[0] = jax.lax.all_gather(w_shard, "fsdp", tiled=True)
  w_bar, x_bar = layer_vjp(y_bar)
  return jax.lax.psum_scatter(w_bar, "fsdp", scatter_dimension=0, tiled=True), x_bar
```

---

## 2. Modern Host Callbacks

`jax.experimental.host_callback` has been **removed**. Choose the exact replacement by whether the host function is pure and whether it returns values to XLA:

| Callback API | Returns Values? | Purity / Side Effects | `vmap` / Ordering Notes |
| :--- | :--- | :--- | :--- |
| **`jax.debug.callback`** | No (`None`) | Impure debugging, logging, printing | Reflects actual XLA execution; `ordered=True` preserves sequence across calls |
| **`jax.experimental.io_callback`** | Yes (`result_shape_dtypes`) | Impure host I/O (reading env, external step) | Compatible with `vmap` **only when `ordered=False`** |
| **`jax.pure_callback`** | Yes (`result_shape_dtypes`) | Strictly pure & deterministic host compute | Supports `vmap` via `vmap_method=...`; compiler may reorder, deduplicate, or DCE |

```python
import jax
import jax.numpy as jnp

@jax.jit
def logged_step(x):
  y = jnp.sum(x ** 2)
  jax.debug.callback(lambda val: print(f"step_sq_sum={val}"), y, ordered=True)
  # For host-returned metrics/tokens with side effects:
  host_scale = jax.experimental.io_callback(
      lambda v: jnp.array(1.0 if float(v) > 0 else 0.5, dtype=jnp.float32),
      jax.ShapeDtypeStruct((), jnp.float32),
      y,
      ordered=False,
  )
  return y * host_scale
```

---

## 3. Custom Types & Unified Custom Derivatives with `jax.experimental.hijax`

**Experimental Status & Scope:** `from jax.experimental.hijax import HiPrim, HiType, ShapedArray, register_hitype` is still **experimental** and its APIs are expected to evolve. JAX's classic `jax.custom_jvp` and `jax.custom_vjp` decorators remain **fully supported** and are often more convenient for standard/simple custom derivatives. Use `HiPrim` / `HiType` when you need unified `jvp`, `vjp_fwd` / `vjp_bwd` (with structured residuals), `vmap`, and Explicit Sharding rules in one primitive (e.g., wrapping `jax.ffi` calls), or when you need a **non-PyTree-leaf type** that:
- Appears in jaxprs as a single value of a single type (`q8[128@data, 64]`) instead of flattened leaves.
- Enforces strict invariants (values are only created/consumed via `HiPrim` operations).
- Has a **tangent type different from its primal structure** (e.g., `int8` + `float32` scale has a continuous `float32` tangent).
- Participates directly in **Explicit Sharding** (`jax.typeof(x).sharding`) and custom `vmap` rules.

```python
from dataclasses import dataclass
import jax
import jax.numpy as jnp
from jax.experimental.hijax import HiPrim, HiType, ShapedArray, register_hitype
from jax.sharding import NamedSharding

@dataclass(frozen=True)
class QArray:
  qvalue: jax.Array   # int8[..., n]
  scale: jax.Array    # float32[...]

@dataclass(frozen=True)
class QArrayTy(HiType):
  shape: tuple[int, ...]
  sharding: NamedSharding

  def lo_ty(self):
    scale_sharding = self.sharding.update(spec=jax.P(*self.sharding.spec[:-1]))
    return [
        ShapedArray(self.shape, jnp.dtype("int8"), sharding=self.sharding),
        ShapedArray(self.shape[:-1], jnp.dtype("float32"), sharding=scale_sharding),
    ]

  def lower_val(self, q):
    return [q.qvalue, q.scale]

  def raise_val(self, qvalue, scale):
    return QArray(qvalue, scale)

  def to_tangent_aval(self):
    return ShapedArray(self.shape, jnp.dtype("float32"), sharding=self.sharding)

register_hitype(QArray, lambda q: QArrayTy(q.qvalue.shape, jax.typeof(q.qvalue).sharding))

class Quantize(HiPrim):
  def __init__(self, x_aval):
    self.in_avals = (x_aval,)
    self.out_aval = QArrayTy(x_aval.shape, x_aval.sharding)
    self.params = {}
    super().__init__()

  def expand(self, x):
    # Container construction happens ONLY inside expand / raise_val, never in traced user code!
    scale = jnp.maximum(jnp.max(jnp.abs(x), axis=-1), 1e-6) / 127.0
    qvalue = jnp.round(x / scale[..., None]).astype(jnp.int8)
    return QArray(qvalue, scale)

  def vjp_fwd(self, nzs_in, x):
    return self(x), None

  def vjp_bwd_retval(self, _res, g):
    return (g,)  # straight-through estimator

def quantize(x):
  return Quantize(jax.typeof(x))(x)
```

Key HiJAX implementation rules:
- **Primitives outside, container inside**: Never construct `QArray(...)` directly inside `@jax.jit` user functions (that smuggles tracers); always call `HiPrim` wrappers like `quantize(x)` and manipulate `QArray` inside `expand`, `lower_val`, and `raise_val`. (`HiPrim.__init__` executes `self.__dict__.update(self.params)`, so `self.<param>` attribute access works inside `expand`.)
- **Unified autodiff, structured residuals & batching**: Implement `jvp` (for unified forward/reverse autodiff derivation) or `vjp_fwd` / `vjp_bwd` (handling `GradAccum`: `ValAccum`, `RefAccum`, `NullAccum`, plus inspectable structured residuals on the returned first-class VJP object). Verify every `HiPrim` with `jax.test_util.check_jvp`, `check_vjp`, and `check_grads` under `jax.enable_x64(True)` (see `jax-testing-debugging`).
- **Explicit Sharding consistency**: Keep `out_aval.sharding` consistent with what `expand` actually emits (JAX trusts your typing rule).

---

## 4. Typed PRNG Keys, Static Checkers (`Pyrefly`), `Ruff`, `Chex`, and `jaxtyping`

### Typed PRNG (`jax.random.key`)

Always create keys with `jax.random.key(seed)` (returns dtype `key<fry>`, incompatible with accidental arithmetic or silent array indexing) instead of legacy `jax.random.PRNGKey`:

```python
root_key = jax.random.key(42)
k_init, k_train = jax.random.split(root_key)
k_steps = jax.random.split(k_train, 8)
```

During testing, wrap critical stochastic code with `with jax.debug_key_reuse(True):` (or `jax.experimental.key_reuse`) to catch accidental reuse of the same PRNG key.

### Two-Layer Type Checking & Linting (`Pyrefly` + `jaxtyping`/`beartype` + `Ruff`)

Because Python static type checkers do not prove dynamic rank/axis-dimension expressions (`"batch seq dim"`), pair **Layer 1 static type checking** with **Layer 2 trace-time shape/dtype checking** and a **JAX-safe `Ruff` config**:

1. **Layer 1 -- Static Type Checker**:
   - **Default (`Pyrefly`, `[tool.pyrefly]`)**: Aligned with upstream `jax-ml/jax`, `google/flax`, `google-deepmind/optax`, and `google/qwix`. Pyrefly **does not follow strict SemVer** (releases may introduce new type errors or breaking changes; pin explicitly or use `pyrefly suppress` on upgrades). For optional static shape checks (Pyrefly `1.4.0+`), `@static_jaxtyping` is **experimental** and shipped in the separate **`pyrefly-shape-extensions`** distribution (`from shape_extensions import static_jaxtyping`, **never** `from jaxtyping import static_jaxtyping`, which raises `ImportError`); it supports only a subset of `jaxtyping` syntax (no dtype refinement checks, full dimension expressions, PyTree annotations, or broadcast semantics). Always define `[tool.pyrefly]` in `pyproject.toml`.
   - **Equinox / SciML (`Pyright` or `basedpyright`, `[tool.pyright]`)**: Aligned with `equinox`/`diffrax`/`optimistix`/`lineax` (`reportIncompatibleVariableOverride = false` for abstract `eqx.Module` fields).
   - **All-Astral `uv` + `ruff` + `ty` (`ty 1.5+`, `[tool.ty]`)**: Fast Rust gradual baseline for CI/monorepos without `pyrefly` (`ty` treats `Float[Array, "..."]` structurally as `Array`).
   - **Never use `pytype`**: `google/pytype` is archived (EOL Mar 2026, capped at Python `<=3.12`, incompatible with JAX `0.12.2+` which requires Python `>=3.12`).
2. **Layer 2 -- Trace-Time Shape/Dtype Contracts (`jaxtyping` + `beartype` and `Chex`)**:
   - In test suites, run **`pytest --jaxtyping-packages=my_pkg,beartype.beartype`** (via `install_import_hook`) so annotated functions are checked during CI without runtime decorator clutter.
   - When decorating explicitly, place `@jax.jit` **above** `@jaxtyped(typechecker=beartype)` so checks execute once at trace time with zero per-step dispatch overhead.
   - **Never** add `from __future__ import annotations` (or Ruff `FA` rules) in modules using runtime `jaxtyping`.
3. **Linter & Formatter (`Ruff`)**:
   - Add `ignore = ["F722", "E731", "E741"]` under `[tool.ruff.lint]` (`F722` avoids syntax false positives on multi-axis `jaxtyping` strings) and keep **`B023`** (`flake8-bugbear`) enabled to catch loop-variable capture bugs inside `lax.scan` / `fori_loop` closures.
   - For **single-axis 1D annotations**, include a leading space (`Float[Array, " dim"]` or `" *batch"`) instead of disabling `F821` globally.

```toml
# pyproject.toml
[tool.pyrefly]
project-includes = ["src", "tests"]
python-version = "3.12"

[tool.ruff.lint]
select = ["E4", "E7", "E9", "F", "I", "B", "UP"]
ignore = ["F722", "E731", "E741"]  # F722: jaxtyping strings; never enable "FA"
```

```python
from beartype import beartype
import chex
import jax
from jaxtyping import Array, Float, jaxtyped

@jax.jit
@jaxtyped(typechecker=beartype)
def scaled_residual(
    x: Float[Array, "batch seq dim"],
    w: Float[Array, "dim dim"],
    bias: Float[Array, " dim"],  # leading space avoids Ruff F821 on 1D axis names
) -> Float[Array, "batch seq dim"]:
  return x + (x @ w) + bias

# Chex for structural unit tests & multi-step assertions:
def verify_step_outputs(tree_a, tree_b, logits):
  chex.assert_shape(logits, (None, None, 32000))
  chex.assert_trees_all_close(tree_a, tree_b, atol=1e-5)
```

### Typed PyTrees, `jax.eval_shape`, & Invariant Tests (`J-STRONG-TYPES`, `J-INVARIANT-TESTS`)

Model parameters and optimizer state as typed PyTrees (`flax.struct.dataclass` or `typing.NamedTuple`) instead of untyped `dict`s, validate output shapes and `NamedSharding` before HBM allocation with `jax.eval_shape`, and guard transformations with trace, autodiff, and sharding-parity invariants (see [jax-engineering-principles.md](../../jax-advisor/references/jax-engineering-principles.md)):

```python
from typing import NamedTuple
import chex
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from jax.test_util import check_grads

class LinearState(NamedTuple):  # or @flax.struct.dataclass
  weight: jax.Array
  bias: jax.Array

def forward(state: LinearState, x: jax.Array) -> jax.Array:
  return x @ state.weight + state.bias

# Place @jax.jit outermost above @chex.assert_max_traces(n=1) so it counts traces, not calls
jitted_forward = jax.jit(chex.assert_max_traces(forward, n=1))

def verify_invariants(state: LinearState, x: jax.Array) -> None:
  # 1. Abstract shape & sharding check before reserving TPU/GPU slices
  mesh = jax.make_mesh((jax.device_count(),), ("data",))
  with jax.set_mesh(mesh):
    rep = NamedSharding(mesh, P())
    state_sharded = jax.tree.map(lambda a: jax.device_put(a, rep), state)
    x_sharded = jax.device_put(x, NamedSharding(mesh, P("data", None)))
    y_abs = jax.eval_shape(forward, state_sharded, x_sharded)
    assert y_abs.shape == (x.shape[0], state.bias.shape[0])
    assert y_abs.sharding.spec == P("data", None)

    # 2. 1-device reference vs multi-device sharded numerical parity + max-1 trace guard
    dev0 = jax.devices()[0]
    y_ref = forward(jax.tree.map(lambda a: jax.device_put(a, dev0), state), jax.device_put(x, dev0))
    y_sharded = jitted_forward(state_sharded, x_sharded)
    _ = jitted_forward(state_sharded, x_sharded)  # Second call must reuse cached trace
    chex.assert_trees_all_close(y_ref, y_sharded, rtol=1e-5, atol=1e-5)

  # 3. Finite-difference vs reverse-mode autodiff check
  check_grads(lambda w: jnp.sum(forward(LinearState(w, state.bias), x) ** 2), (state.weight,), order=1, modes=("rev",))
```

