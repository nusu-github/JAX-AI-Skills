# Mutable Refs, Callbacks, HiJAX, Typed PRNG & Runtime Assertions

Reference for JAX `0.12.1+` stateful `Ref` buffers, modern host callbacks, experimental `jax.experimental.hijax` custom types, typed PRNG keys, and `chex` / `jaxtyping` contracts.

---

## 1. Mutable Arrays (`jax.new_ref` / `jax.ref` / `jax.freeze`)

`Ref` provides in-place mutable buffers compatible with `jax.jit`, `jax.grad`, `jax.vjp`, and `jax.lax.scan`. It solves two problems without breaking functional purity for callers:
1. **Data plumbing**: accumulating metrics, normalization stats, or KV caches without threading extra return values through every intermediate function.
2. **Memory lifetimes & in-place updates**: keeping a fixed HBM buffer across `jit` calls (obviating `donate_argnums`) or accumulating microbatch gradients without materializing per-microbatch copies.

```python
import jax
import jax.numpy as jnp

# Allocate and mutate a Ref in place
kv_ref = jax.new_ref(jnp.zeros((8, 128, 64), dtype=jnp.bfloat16))

@jax.jit
def write_kv_slot(kv_cache_ref, step_idx, k_slice):
  # NumPy-style indexing (or jax.ref.get / jax.ref.set / jax.ref.swap)
  kv_cache_ref[:, step_idx, :] = k_slice

write_kv_slot(kv_ref, 3, jnp.ones((8, 64), dtype=jnp.bfloat16))
frozen_kv = jax.freeze(kv_ref)  # invalidates kv_ref and returns immutable jax.Array
```

### Purity, Aliasing & Transform Rules

- **Caller purity**: A function that creates and freezes a `Ref` internally is **pure** and works with `grad`, `vmap`, `shard_map`, and `remat`. A function taking a `Ref` arg or closing over one is **impure** (sequenced in Python program order).
- **Anti-aliasing restrictions** (enforced at trace time):
  - Cannot return a `Ref` from `@jax.jit`, `scan`, `while_loop`, or `cond`.
  - Cannot pass the same `Ref` twice to one `jit` call, nor pass a `Ref` while also closing over it.
  - Cannot call `jax.freeze(ref)` outside the scope that created `ref`.
  - Cannot `jax.vmap` or `jax.shard_map` a function that **closes over** a `Ref` (pass the `Ref` as an explicit argument mapped via `in_axes`/`in_specs`), and cannot apply `jax.checkpoint` (`jax.remat`) to an impure function.
- **Arithmetic syntax**: Never pass a `Ref` directly to `jnp.sin(ref)`; read an `Array` first via `ref[...]` or `jax.ref.get(ref, idx)`. Out-of-bounds static indices raise errors rather than clamping.

### Autodiff with `Ref` (`jax.vjp(...).with_refs(...)`)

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

## 3. Custom Types & Primitives with `jax.experimental.hijax`

**Note:** `jax.experimental.hijax` is experimental and evolving. Keep using standard PyTrees + `jax.custom_jvp` / `jax.custom_vjp` for ordinary custom derivatives on arrays. Reach for **HiJAX** (`HiType` + `HiPrim`) when you need a **non-PyTree-leaf type** that:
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
- **Primitives outside, container inside**: Never construct `QArray(...)` directly inside `@jax.jit` user functions (that smuggles tracers); always call `HiPrim` wrappers like `quantize(x)` and manipulate `QArray` inside `expand`, `lower_val`, and `raise_val`.
- **Unified autodiff & batching**: Implement `jvp` (for unified forward/reverse autodiff derivation) or `vjp_fwd` / `vjp_bwd` (handling `GradAccum`: `ValAccum`, `RefAccum`, `NullAccum`). For `vmap`, implement `dec_rank` / `inc_rank` + a `MappingSpec` subclass on `HiType`, plus batch rules on `HiPrim` with explicit `axis_size` and spec-valued `in_axes` / `out_axes`.
- **Explicit Sharding consistency**: Keep `out_aval.sharding` consistent with what `expand` actually emits (JAX trusts your typing rule).

---

## 4. Typed PRNG Keys, `Chex`, and `jaxtyping`

### Typed PRNG (`jax.random.key`)

Always create keys with `jax.random.key(seed)` (returns dtype `key<fry>`, incompatible with accidental arithmetic or silent array indexing) instead of legacy `jax.random.PRNGKey`:

```python
root_key = jax.random.key(42)
k_init, k_train = jax.random.split(root_key)
k_steps = jax.random.split(k_train, 8)
```

During testing, wrap critical stochastic code with `with jax.debug_key_reuse(True):` (or `jax.experimental.key_reuse`) to catch accidental reuse of the same PRNG key.

### Shape & Tree Contracts (`jaxtyping` + `beartype` and `Chex`)

- **`jaxtyping` + `beartype`**: Place `@jax.jit` **above** `@jaxtyped(typechecker=beartype)` so shape/dtype checks execute once at trace time with zero runtime dispatch overhead. Avoid `from __future__ import annotations` in modules using runtime `jaxtyping`.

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
) -> Float[Array, "batch seq dim"]:
  return x + (x @ w)

# Chex for structural unit tests & multi-step assertions:
def verify_step_outputs(tree_a, tree_b, logits):
  chex.assert_shape(logits, (None, None, 32000))
  chex.assert_trees_all_close(tree_a, tree_b, atol=1e-5)
```
