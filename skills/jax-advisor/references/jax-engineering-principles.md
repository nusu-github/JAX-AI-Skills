# JAX AI Engineering Principles

Canonical engineering rules for writing, porting, testing, and documenting idiomatic JAX 0.12+ systems.

## Golden Rule & Applicability

- **`must` vs `should`**: Rules marked **`must`** protect trace-time soundness, collective/numerical correctness, async device throughput, or API compatibility. Rules marked **`should`** establish strong defaults that adapt when profiling, hardware constraints, or existing module conventions justify an exception.
- **Spirit over letter**: Apply principles proportionally to task scope. Never launch unsolicited repo-wide rewrites during a surgical bug fix; preserve surrounding patterns unless refactoring is explicitly requested.

## Quick Checklist

| ID | Level | Rule Summary |
| :--- | :--- | :--- |
| [J-JAX-SHAPED](#J-JAX-SHAPED) | `must` / `should` | Separate domain math from imperative mechanics when authoring or porting to JAX. |
| [J-SINGLE-PATH](#J-SINGLE-PATH) | `should` | Expose one canonical implementation path; retire migration seams after parity passes. |
| [J-FFI-BOUNDARY](#J-FFI-BOUNDARY) | `must` / `should` | Keep computation in JAX or core libraries; FFI/PJRT glue only translates buffers and status. |
| [J-STRONG-TYPES](#J-STRONG-TYPES) | `must` / `should` | Prefer typed PyTrees, `Pyrefly` + `Ruff` + `jaxtyping`/`beartype`, outermost `@jax.jit`, and `AxisType.Explicit`. |
| [J-DOCUMENTED-MAGIC](#J-DOCUMENTED-MAGIC) | `should` | Document why hardware- and compiler-coupled constants were chosen and what breaks if altered. |
| [J-SANS-IO-STEP](#J-SANS-IO-STEP) | `must` / `should` | Separate pure JAX step math from Grain/Orbax/logging I/O; run local CPU sharding tests. |
| [J-INVARIANT-TESTS](#J-INVARIANT-TESTS) | `must` / `should` | Test mathematical, compilation, and sharding invariants—never tautological mirrors. |
| [J-PROFILE-FIRST](#J-PROFILE-FIRST) | `should` | Profile hot paths with XProf or `nsys-jax` before dropping down abstraction levels. |
| [J-ASYNC-HOTPATH](#J-ASYNC-HOTPATH) | `must` | Keep compiled hot loops free of `.item()`, `float()`, `np.asarray()`, `block_until_ready()`, and `print()`. |
| [J-NO-META-DOCS](#J-NO-META-DOCS) | `should` | Document the end-state architecture and contracts, never migration diaries or agent self-reports. |
| [J-CONCISE-DOCS](#J-CONCISE-DOCS) | `should` | Lead with a ~15-word summary plus explicit shape, sharding, example, and error contracts. |

---

## Core Principles

<a id="J-JAX-SHAPED"></a>
### J-JAX-SHAPED: JAX Code Solves JAX Problems (`must` / `should`)

**Why:** Literal 1-to-1 ports of PyTorch/TF/NumPy execution mechanics trigger graph unrolling, recompilation storms, host stalls, and silent state or RNG bugs.

Separate domain math from execution mechanics when porting or writing models. Express computations as pure array transformations over static shapes and global shardings rather than imperative Python control flow or manual per-rank plumbing:

| Imperative / Legacy Pattern | Idiomatic JAX 0.12.2+ Pattern | Why / Guardrail |
| :--- | :--- | :--- |
| Python `for`-loops over steps/layers | `jax.lax.scan` or `jax.lax.fori_loop` | Prevents graph unrolling, long compile times, and HBM bloat |
| Data-dependent `if`/`else` on arrays | `jax.lax.cond`, `jax.lax.switch`, or `jnp.where` | Avoids `TracerBoolConversionError` inside `@jax.jit` (`must`) |
| In-place mutation / hidden state / global RNG | Pure fn + `x.at[...].set(v)` or scoped `jax.new_ref`; explicit `jax.random.key` | Avoids aliasing traps and frozen trace-time `random`/`np.random` (`must`) |
| Dynamic shapes inside loops | Static padding / length bucketing; `jax.export.symbolic_shape` at export | Avoids per-shape recompilation while supporting polymorphic serving |
| Scalar `float` thresholds/weights in `static_argnames` | Traced scalar `float` arguments (keep `static` only for shape/branch-determining args) | Prevents XLA recompilation on hyperparameter or threshold sweeps (`IDIOM-010`) |
| Per-step `.item()` / `print()` in `@jit`/hot loops | `jax.debug.callback`, cadence-throttled host reads, or 1-step async prefetch | Preserves asynchronous device dispatch (`IDIOM-001`, `IDIOM-006`, `must`) |
| Manual `DataLoader` + DDP rank plumbing | **Grain** (`to_iter_dataset().batch()`, `IDIOM-011`) + global `NamedSharding` / **Shardy** | Gives deterministic checkpoint replay and compiler-managed collectives |

#### `numpy` (`np`) vs. `jax.numpy` (`jnp`) Boundary Contract

Keep both `import numpy as np` (compile-time static & host CPU eager work) and `import jax.numpy as jnp` (traced runtime XLA device work) distinct (`docs/tracing.md`, `docs/faq.rst`):

- **Where to use `numpy` (`np`) / Python `math` (do NOT use `jnp`)**:
  1. **Compile-time static shape, grid & FFI attribute math (`must`)**: Inside `@jax.jit`, `x.shape` is a static tuple, whereas `jnp.array(x.shape).prod()` produces a `JitTracer` (`TypeError: Shapes must be 1D sequences of concrete values of integer type`, while `jnp.prod(x.shape)` rejects tuples). Compute static `.reshape(...)` dimensions, Pallas `grid` / `BlockSpec` bounds, and static `jax.ffi` / `HiPrim` C scalars (`np.float32(eps)`) with **`math.prod(x.shape)`** or **`np.prod(x.shape)`**.
  2. **Grain `mp_prefetch` workers, tokenization & small host CPU I/O (`should`)**: Grain `mp_prefetch` spawns worker subprocesses; calling `jnp` inside worker transforms initializes a separate PJRT client and triggers default GPU VRAM preallocation (`GPU_0_bfc`) in *every* worker (or contends for single-process TPU device locks), only to copy results back into host `SharedMemoryArray`. Keep Grain transforms, `.npz`/Safetensors staging, `jax.debug.callback` host handlers, and single-op CPU array glue in **`np`** (which also has lower per-op CPU dispatch overhead than eager JAX).
  3. **Pre-sharding host staging & independent test oracles (`should`)**: Calling `jnp.zeros(huge_shape)` without `out_sharding=` allocates on `devices()[0]` (`make_single_device_sharding(devices()[0])`; note `jax.sharding.SingleDeviceSharding` is deprecated in `0.12.1+`, `API-024`) outside `jax.set_mesh`, and **replicates `P(None, None)` across every mesh device's HBM** inside `with jax.set_mesh(mesh):` (`AxisType.Explicit`). Stage unsharded host data in **`np`** before `jax.device_put(..., NamedSharding(mesh, P(...)))` / `make_array_from_process_local_data`, and write unit-test reference oracles in **`np` / `scipy` (`float64`)** rather than mirroring the same `jnp` ops.
- **Where to use `jax.numpy` (`jnp`) & `jax.random` (`must`)**:
  - All runtime array math and PRNG calls (`jax.random.key`) inside `@jax.jit`, `grad`, `vmap`, `shard_map`, and `lax.scan`/`cond` (`np.*` on `Tracer`s raises `TracerArrayConversionError`; `np.random.*` freezes a trace-time constant, `IDIOM-001`/`002`), keeping hot loops free of per-step `np.asarray(dev_arr)` D2H stalls (`IDIOM-006`).
- **Two Boundary Traps**:
  1. **Default `float64` truncation & `strict` `bfloat16`/`float16` promotion**: With default `jax_enable_x64=False`, JAX silently truncates incoming `np.float64` arrays (e.g., `np.ones((4,))`) to `float32`; adding that implicit `float32` to `bfloat16`/`float16` activations (or mixing `np.float64` with `jnp.float32` under `enable_x64(True)`) raises `TypePromotionError` under `jax.numpy_dtype_promotion("strict")` and skews `np` (`float64`) vs. `jnp` (`float32`) benchmarks. Always pass explicit `dtype=`.
  2. **Closed-over `np.ndarray` constant freezing**: Closing over a host `np.ndarray` inside `@jax.jit` snapshots its initial values as an immutable HLO constant (later in-place `buf[:] = ...` Python mutations are ignored, and large arrays bloat HLO). Pass mutable data as traced arguments and cap accidental captures via `jax.config.update("jax_allowed_constants_max_bytes", ...)`.

```python
import math
import jax
import jax.numpy as jnp
import numpy as np

@jax.jit
def flatten_and_scale(x: jax.Array, scale: jax.Array) -> jax.Array:
  flat_dim = math.prod(x.shape[1:])  # or int(np.prod(x.shape[1:])) — stays static!
  # jnp.array(x.shape[1:]).prod() here would become a JitTracer and fail reshape()
  return x.reshape((x.shape[0], flat_dim)) * scale
```

<a id="J-SINGLE-PATH"></a>
### J-SINGLE-PATH: Expose One Canonical Implementation Path (`should`)

**Why:** Retaining parallel legacy and modern wrappers after refactoring doubles maintenance cost and breeds behavioral drift.

Expose one canonical implementation path per module. Treat `flax.nnx.bridge` (during Linen-to-NNX migrations) and `torchax` (during staged PyTorch-to-JAX ports) strictly as temporary transition seams, and remove the legacy path once parity invariants pass.

<a id="J-FFI-BOUNDARY"></a>
### J-FFI-BOUNDARY: Keep Computation in JAX/Core Modules; FFI Layers Only Translate (`must` / `should`)

**Why:** Embedding numerical or business logic inside FFI glue couples domain algorithms to ABI internals and blocks standalone testing.

Keep domain math and numerical algorithms in JAX/StableHLO or a standalone PJRT-plugin-free core library; FFI wrappers **must** only marshal buffer descriptors, validate shapes/dtypes/layouts/alignment, and translate error statuses. This applies equally to in-process `jax.ffi` handlers (`register_ffi_target` / `ffi_call`) and Python-free **Direct PJRT C API**, **XSE**, **LiteRT / `ML Drift`**, or **IREE** binaries in any host language (C++, Rust, Go, Swift/Kotlin, C#, WASM):
- **Header, memory & donated-buffer safety (`must`)**: Bound header byte size, compute tensor byte length (`prod(shape) * dtype_bytes`) with **checked 64-bit integer multiplication**, pass explicit `preallocate=false` / `memory_fraction` options to `PJRT_Client_Create` (`XLA_PYTHON_CLIENT_PREALLOCATE` is Python-only), and never read donated buffers or unresolved `PJRT_Event` outputs.
- **Pre-`dlopen` validation & pure-core testability (`should`)**: Parse CLI flags, manifests, and `.safetensors` / StableHLO headers **before** `dlopen`ing accelerator PJRT plugins (or expose a plugin-free `--check-artifacts` mode for GPU-less CPU CI), and run direct Python-vs-native unit parity tests on any host pre/post-processing helpers.

<a id="J-STRONG-TYPES"></a>
### J-STRONG-TYPES: Typed PyTrees, Two-Layer Type Checking (`Pyrefly` + `jaxtyping`), `Ruff`, and `AxisType.Explicit` (`must` / `should`)

**Why:** Untyped dictionaries defer structural bugs to runtime, implicit sharding axes hide expensive compiler-inserted resharding, and unconfigured linters collide with `jaxtyping` annotations.

1. **Typed PyTrees & `AxisType.Explicit`**: Model structured state as typed PyTrees (`nnx.Module`, `equinox.Module`, `flax.struct.dataclass`, or `NamedTuple`) rather than raw dicts. Validate layouts with `jax.eval_shape` and `AxisType.Explicit` meshes so `jax.typeof(x).sharding` catches silent all-gathers at trace time.
2. **Layer 1 — Static Structural Type Checking (`Pyrefly` Default; Never Archived `pytype`)**:
   - **`Pyrefly` (`pyrefly>=1.5`, Default)**: Standard static checker adopted upstream across `jax-ml/jax`, `google/flax`, `google-deepmind/optax`, and `google/qwix`. Note that `Pyrefly` **does not follow strict SemVer** (minor releases may introduce new type errors or breaking changes — pin explicitly or use `pyrefly suppress` on upgrades). Experimental `@static_jaxtyping` (Pyrefly 1.4.0+, supporting only a subset of `jaxtyping` syntax without dtype refinement, full dimension expressions, PyTree annotations, or broadcast semantics) ships in the separate **`pyrefly-shape-extensions`** package (`from shape_extensions import static_jaxtyping`, **never** `from jaxtyping import static_jaxtyping`). Always configure `[tool.pyrefly]` explicitly so CLI runs do not fall back to a minimal unconfigured preset.
   - **Contextual Alternatives**: Use **`Pyright` / `basedpyright`** for **Equinox / SciML** codebases (setting `reportIncompatibleVariableOverride = false` for `eqx.AbstractVar`), or **`ty` (`ty>=1.5`)** when standardizing on an all-Astral `uv` + `ruff` + `ty` stack or incremental CI baselines (`ty check --update-baseline`). Never use **`pytype`** (archived March 2026, frozen at `2024.10.11`, Python `<=3.12`).
3. **Layer 2 — Trace-Time / Test-Time Shape & Dtype Checking (`jaxtyping` + `beartype`)**:
   - Prefer `pytest --jaxtyping-packages=<pkg>,beartype.beartype` (or `install_import_hook`) in test suites for zero-overhead package-wide checks (avoid leaving sibling modules unchecked when only one module uses `@jaxtyped`, `IDIOM-007`). When decorating compiled boundaries directly, place `@jax.jit` **outermost above** `@jaxtyped(typechecker=beartype)` and `@chex.assert_max_traces(...)` (`must` so checks and trace counters run at trace time rather than every call, `IDIOM-003`), and **must** omit `from __future__ import annotations` across `jaxtyping`-checked packages (`IDIOM-004`).
4. **JAX-Safe `Ruff` Configuration (`ruff>=0.17.8`)**:
   - Enable `select = ["E", "F", "I", "UP", "B"]` (`B023` catches Python loop-variable closure bugs inside `lax.cond` / `jit`), ignore `"F722"` (multi-axis `jaxtyping` strings) plus `"E731"`/`"E741"` (idiomatic `jax.tree.map` lambdas and math names), prepend a leading space on 1D shapes (`Float[Array, " dim"]`) instead of `# noqa: F821` (`IDIOM-008`), and never enable `"FA"` (`flake8-future-annotations`, `IDIOM-012`).

```toml
# pyproject.toml (recommended late-2026 JAX lint + 2-layer typing setup)
[tool.ruff]
target-version = "py312"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B"] # B023 catches loop-closure capture bugs in JAX transforms
ignore = ["F722", "E731", "E741"]   # F722: jaxtyping strings; E731: tree.map lambdas; E741: math vars

[tool.pyrefly] # Default static checker (use [tool.pyright] for Equinox/SciML or [tool.ty] for Astral stack)
python-version = "3.12"
project-includes = ["src", "tests"]

[tool.pytest.ini_options]
addopts = "--jaxtyping-packages=my_pkg,beartype.beartype"
```

```python
from beartype import beartype
from flax import struct
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
from jaxtyping import Array, Float, jaxtyped

@struct.dataclass
class Weights:
  w: Float[Array, "d_in d_out"]

@jax.jit
@jaxtyped(typechecker=beartype)
def project(state: Weights, x: Float[Array, "b d_in"]) -> Float[Array, "b d_out"]:
  return jnp.dot(x, state.w, out_sharding=P("data", None))

mesh = jax.make_mesh((1, 1), ("data", "model"), axis_types=(AxisType.Explicit, AxisType.Explicit))
with jax.set_mesh(mesh):
  out_aval = jax.eval_shape(
      project,
      Weights(jax.ShapeDtypeStruct((8, 4), jnp.float32, sharding=NamedSharding(mesh, P("model", None)))),
      jax.ShapeDtypeStruct((2, 8), jnp.float32, sharding=NamedSharding(mesh, P("data", "model"))),
  )
```

<a id="J-DOCUMENTED-MAGIC"></a>
### J-DOCUMENTED-MAGIC: Document Hardware- and Compiler-Coupled Magic Constants (`should`)

**Why:** Unexplained tuning constants invite blind edits that cause VMEM OOMs, collective regressions, or low-precision instability.

Document *why* each hardware- or compiler-coupled constant was chosen and *what breaks* if altered: `XLA_FLAGS` (async collective thresholds, host device count, compile cache flags), Pallas `block_shape` / VMEM tile sizes (TPU MXU `8x128` lanes, SRAM capacity), mesh axis dimensions (e.g., `TP=2` matching Ironwood dual-chiplet link), quantization epsilons, and LR warmup steps.

<a id="J-SANS-IO-STEP"></a>
### J-SANS-IO-STEP: Separate Pure JAX Step Math from Data, Checkpoint, and Telemetry I/O (`must` / `should`)

**Why:** Coupling compiled step functions to filesystems, dataloaders, or remote logging prevents fast local CPU tests and tangles compilation boundaries with side effects.

Keep `loss_fn`, `train_step`, and `eval_step` strictly pure over PyTrees and arrays (`(state, batch, key) -> (next_state, metrics)`). Run **Grain** pipelines, **Orbax v1** / GCS / Lustre checkpoints, and telemetry logging outside `@jax.jit`. This enables fast local distributed CPU tests via `jax.config.update("jax_num_cpu_devices", 8)` at the top of `tests/conftest.py` (`IDIOM-009`, or `JAX_NUM_CPU_DEVICES=8` before backend initialization).

<a id="J-INVARIANT-TESTS"></a>
### J-INVARIANT-TESTS: Test Mathematical, Compilation, and Sharding Invariants — Never Tautologies (`must` / `should`)

**Why:** Tests that mirror hardcoded constants, check `.shape` on a single CPU device, or generate adversarial files without passing them to the parser pass even when autodiff, sharding, or native runtimes silently break.

Verify behavioral invariants, numerical properties, and cross-runtime contracts rather than restating formulas, executing silent early `return`s when optional weights/deps are missing (`IDIOM-013`, always call `pytest.skip` / `pytest.importorskip` and never hardcode `.gemini/antigravity/brain/` scratch paths), or settling for zero-arg CLI `"Usage:"` smoke checks (see [jax-testing-debugging](../../jax-testing-debugging/SKILL.md) for full `pytest` CI fixtures, the **6 AI/CI Test-Authoring Mirages Checklist**, `Hypothesis` property tests, `jax.experimental.checkify` functional runtime assertions, Pallas `interpret=True` + `pl.enable_debug_checks(True)` CPU testing, atomic Orbax/Grain resharded resume parity, `eqn_count_pprof` re-trace diagnosis, and 5-rule microbenchmarking; note that `jax_debug_nans` / `jax_disable_jit` hang multi-controller collectives when only one host hits a NaN):

```python
import chex
import jax
import jax.export
import jax.numpy as jnp
import jax.test_util
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

# Configure virtual CPU devices in tests/conftest.py before backend init (IDIOM-009):
# jax.config.update("jax_num_cpu_devices", 8)  # or JAX_NUM_CPU_DEVICES=8
assert jax.device_count() > 1  # Prevent silent 1-CPU degeneration on bare pytest

def loss_fn(w, x):
  return jnp.mean(jnp.tanh(x @ w) ** 2)

w = jnp.full((8, 4), 0.25, dtype=jnp.float32)
x = jnp.arange(64, dtype=jnp.float32).reshape(8, 8) / 64.0

# (a) 1-device vs N-device NamedSharding numerical parity (scoped with jax.set_mesh)
ref = loss_fn(w, x)
mesh = jax.make_mesh((jax.device_count(),), ("data",), axis_types=(AxisType.Explicit,))
with jax.set_mesh(mesh):
  sharded_out = jax.jit(loss_fn)(
      jax.device_put(w, NamedSharding(mesh, P())),
      jax.device_put(x, NamedSharding(mesh, P("data", None))),
  )
chex.assert_trees_all_close(sharded_out, ref, atol=1e-5)

# (b) Autodiff check (forward + reverse vs finite differences in float64)
with jax.enable_x64(True):
  jax.test_util.check_grads(
      loss_fn, (w.astype(jnp.float64), x.astype(jnp.float64)),
      order=1, modes=("fwd", "rev"), atol=1e-5, rtol=1e-5,
  )

# (c) Eager / jit / jax.export StableHLO round-trip parity (+ native runtime when present)
jit_fn = jax.jit(loss_fn)
blob = jax.export.export(jit_fn)(w, x).serialize()
chex.assert_trees_all_close(jit_fn(w, x), jax.export.deserialize(blob).call(w, x), atol=1e-6)

# (d) Recompilation guard (@jax.jit outermost above assert_max_traces) + finite check
guarded = jax.jit(chex.assert_max_traces(loss_fn, n=1))
for scale in (1.0, 2.0):
  chex.assert_tree_all_finite(guarded(w, x * scale))
```

<a id="J-PROFILE-FIRST"></a>
### J-PROFILE-FIRST: Profile Hot Paths Before Descending Abstraction Levels (`should`)

**Why:** Hand-writing low-level kernels before measuring optimizes non-bottlenecks and discards XLA cross-op fusion.

Capture traces first with **XProf** (<1% TPU overhead), **GKE Managed XProf** (live Ray TPU workers), or **Nsight Systems (`nsys-jax`)** before moving down the Continuum of Abstraction: `JAX + XLA/Shardy` -> drop-in **Tokamax / Qwix** -> `jax.pallas` / **CuTe DSL** / `jax.ffi`. Never wrap isolated bandwidth-bound elementwise/norm ops (e.g., standalone `RMSNorm` or `Snake1d`) in opaque `jax.ffi` calls: `jax.ffi` creates an XLA fusion barrier that blocks producer-consumer fusion with adjacent casts and residual adds, often regressing end-to-end latency by 20–40%+ vs. pure XLA fusion.

<a id="J-ASYNC-HOTPATH"></a>
### J-ASYNC-HOTPATH: Keep Compiled Hot Loops Free of Host Synchronization and Noisy Prints (`must`)

**Why:** Per-step host reads stall asynchronous device dispatch, while bare `print()` inside `@jit` runs once at trace time and logs tracer metadata instead of values.

Never call `.item()`, `float()`, `np.asarray()`, `jax.device_get()`, `jax.block_until_ready()`, or bare `print()` inside `@jax.jit` or unconditionally per step in outer training loops (`IDIOM-001`, `IDIOM-006`). Accumulate metrics on device via `jax.new_ref` or returned scalars, overlap host transfers via `jax.copy_to_host_async`, and emit telemetry via `jax.debug.callback` or host logging at fixed `log_interval_steps` intervals.

<a id="J-NO-META-DOCS"></a>
### J-NO-META-DOCS: Document the End-State, Not Migration Diaries or Agent Self-Reports (`should`)

**Why:** Version-delta prose ("Changed from X to Y") and status logs bloat context windows and go stale as soon as code evolves.

Document the current end-state design, invariants, and interfaces directly; keep release notes and refactor history in Git commits and `CHANGELOG.md`.

<a id="J-CONCISE-DOCS"></a>
### J-CONCISE-DOCS: Lead with a One-Line Summary and Explicit Contracts (`should`)

**Why:** Long narrative paragraphs bury the tensor shapes, shardings, and failure modes readers need.

Start modules, public functions, and reference guides with a ~15-word summary, followed by explicit shape/dtype and `PartitionSpec` contracts, a minimal runnable example, and error/invariant conditions.
