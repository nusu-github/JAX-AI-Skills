# Debugging `@jax.jit`, Diagnosing Re-Tracing, & Benchmarking JAX (0.12.2+)

Field guide for catching runtime NaNs/OOBs safely inside compiled XLA graphs, debugging single-process vs. multi-host execution, eliminating slow XLA compilation and accidental re-tracing, and running accurate accelerator microbenchmarks.

---

## 1. Functional Runtime Assertions Inside `@jax.jit` (`jax.experimental.checkify`)

Plain Python `assert x > 0` or `if jnp.any(jnp.isnan(x)):` inside `@jax.jit` fails immediately at trace time with `TracerBoolConversionError` because `x` is an abstract `Tracer`, not a concrete value.

Use **`jax.experimental.checkify`** to lift runtime assertions, NaN checks, division-by-zero checks, and out-of-bounds index checks into functional XLA error values (`Error` PyTrees) that compose with `jax.jit`, `jax.vmap`, `jax.grad`, and `jax.lax.scan`:

```python
import jax
from jax.experimental import checkify
import jax.numpy as jnp


def normalize_probs(logits: jax.Array, mask: jax.Array) -> jax.Array:
  # User invariant checked inside compiled XLA code without host sync during execution:
  checkify.check(jnp.all(jnp.sum(mask, axis=-1) > 0), "Empty attention mask row!")
  probs = jax.nn.softmax(jnp.where(mask, logits, -1e9), axis=-1)
  return probs


# Wrap with checkify + jax.jit; enable user_checks + nan_checks + div_checks + index_checks
checked_normalize = jax.jit(
    checkify.checkify(normalize_probs, errors=checkify.all_checks)
)

err, probs = checked_normalize(
    jnp.array([[1.0, 2.0]]),
    jnp.array([[True, False]]),
)
err.throw()  # Inspects error code on host AFTER async execution when ready
```

| `checkify` Error Set | What It Catches Inside `@jax.jit` |
| :--- | :--- |
| `checkify.user_checks` | Explicit `checkify.check(pred, "msg {val}", val=...)` assertions. |
| `checkify.nan_checks` | Any primitive op producing `NaN` (pinpoints exact source op). |
| `checkify.div_checks` | Division or remainder by zero. |
| `checkify.index_checks` | Out-of-bounds array indexing (instead of JAX's default silent clamping/dropping!). |
| `checkify.float_checks` | Union of `nan_checks | div_checks`. |
| `checkify.automatic_checks` | Union of `nan_checks | div_checks | index_checks`. |
| `checkify.all_checks` | All user and automatic checks combined (recommended in unit/integration tests). |

---

## 2. Interactive Debugging (`jax.debug.*`, `disable_jit`, & Multi-Host Warning)

### 2.1 Print & Breakpoint Inside Compiled Code

- **`jax.debug.print`**: Formats device values at runtime without breaking compilation (`jax.debug.print("step={s} loss={l:.4f}", s=step, l=loss)`). On **Python 3.14+**, `jax.debug.print` also accepts PEP 750 template strings (`t"loss={loss:.4f}"`) in JAX `0.12.1+`.
- **`jax.debug.breakpoint()`**: Pauses XLA execution and opens an interactive CLI inspector showing live device array values in the call stack.
- **`with jax.disable_jit():` (or `JAX_DISABLE_JIT=1`)**: Runs `@jax.jit` functions eagerly op-by-op so standard Python `breakpoint()` / `pdb` postmortem and `print()` work directly.
- **`with jax.thread_guard():` & Python `3.14t` free-threaded builds**: Detects concurrent multi-thread device enqueue races in multi-controller JAX (`0.12.2` also fixed free-threaded race conditions in `jaxlib` caches).

### 2.2 Critical Multi-Controller Hang Trap

> **Warning (`jax_debug_nans` / `jax_disable_jit` on Multi-Host Jobs)**:
> In multi-controller (`jax.distributed.initialize`) clusters, every host must enter collective ops in lockstep. If **only one host's shard** produces a `NaN` under `JAX_DEBUG_NANS=1`, that process raises a Python `FloatingPointError` while all peer hosts hang indefinitely waiting at the next collective!
> - Use `jax_debug_nans` and `jax_disable_jit` **only in single-process local reproducers** (such as `jax_num_cpu_devices=8` on CPU or a single-host GPU/TPU node).
> - In multi-controller jobs, use **`checkify`** (which keeps execution lockstep on device and returns an `Error` array) or log per-step `jnp.isnan(loss)` at the outer host telemetry boundary.

---

## 3. Diagnosing Slow Compilation & Accidental Re-Tracing

### 3.1 Enable Compilation & Cache-Miss Explanations

```bash
export TF_CPP_MIN_LOG_LEVEL=0
export JAX_LOG_COMPILES=1
export JAX_EXPLAIN_CACHE_MISSES=1
python train.py
```

Or scoped in Python:

```python
with jax.log_compiles(True), jax.explain_cache_misses(True):
  train_step(state, batch)
```

 Look at the phase breakdown in the emitted logs:
1. **`Finished tracing ... in X sec` is slow or repeats every step**:
   - **Repeated every step (`JAX_EXPLAIN_CACHE_MISSES=1` tells you why)**:
     - Passing changing **Python `int`/`float` scalars** (e.g., `step` or `lr` as Python float instead of `jnp.asarray(step, dtype=jnp.int32)`).
     - Passing **variable sequence lengths / final partial batch shapes** (fix: pad/bucket shapes to powers of two or `drop_remainder=True` in Grain).
     - Mutating PyTree keys/metadata, passing a `static_argnames` config whose scalar `float` loss weights change across epochs (`IDIOM-010`, `WARNING`: keep scalar `float`s dynamic unless they determine static output shapes or Python control-flow branching), or defining a **nested `@jax.jit` / `@nnx.jit` closure inside an outer function** like `evaluate(...)` (`IDIOM-005`, `WARNING` — hoist `@jit` functions to module top-level).
   - **Single trace takes tens of seconds + huge jaxpr (or bloated constants)**:
     - An **unrolled Python `for` loop** over layers or timesteps inside `@jax.jit` (`J-JAX-SHAPED`). Use `eqn_count_pprof` below to locate the exact line, and use `jax_allowed_constants_max_bytes` (`0.12.2`) to enforce an upper byte cap on closed-over constants (raising `ValueError` with the first use site when exceeded; set `jax_embedded_constants_max_bytes=-1` to embed all constants).
2. **`Finished XLA compilation ... in X sec` dominates**:
   - Enable persistent compilation caching (`JAX_ENABLE_COMPILATION_CACHE=yes`, `JAX_COMPILATION_CACHE_DIR=...`; JAX `0.12.2` fixed multi-process CPU cache keys and Python 3.14 `compression.zstd` handling); verify cache hits in CI with `jax_compilation_cache_check_contents=True`.
   - Collapse stacked identical transformer/DiT blocks into `jax.lax.scan` or `jax.lax.fori_loop`.
   - Lower compilation effort for non-critical helper functions via `jax.jit(init_fn, compiler_options={"optimization_level": jax.CompilerEffortLevel.O1})`.

### 3.2 Pinpointing Unrolled Python Loops with `eqn_count_pprof` Flamegraphs

JAX `0.11+` / `0.12+` can dump a `pprof` profile of jaxpr equation counts aggregated by Python call stack:

```bash
JAX_DUMP_IR_TO=/tmp/jax_ir \
JAX_DUMP_IR_MODES=eqn_count_pprof \
  python train.py

# Print top offending Python source lines by emitted jaxpr equations:
pprof -top /tmp/jax_ir/jax_*eqn_count_pprof

# Or inspect interactively as a browser flamegraph:
pprof -http=localhost:8080 /tmp/jax_ir/jax_*eqn_count_pprof
```

Any Python `for` loop unrolling thousands of equations appears immediately as a 95%+ flat bar pointing to the exact file and line number—replace it with `jax.lax.scan` or `jax.lax.fori_loop`. To inspect exported MLIR / StableHLO (`jax.export`) or `.tflite` subgraph structure visually, launch **`Model Explorer`** (`pip install "ai-edge-model-explorer>=0.2.0"`, `model-explorer model.mlir`).

---

## 4. Disciplined JAX Microbenchmarking

Naive `time.perf_counter()` around a JAX call measures **async C++ dispatch queue submission (~50 us)** or **one-time XLA compilation (~10 s)** rather than steady-state device kernel time.

### 4.1 The 5 Mandatory Microbenchmark Rules

1. **Pre-place inputs on the target device (`jax.device_put` + `block_until_ready`)** so host-to-device PCIe transfer is not mixed into kernel runtime.
2. **Match dtypes & matmul precision explicitly**: JAX defaults to `float32` (and `bfloat16`/`TF32` MXU/TensorCore accumulation), whereas NumPy defaults to `float64`. Match `dtype=np.float32` and `jax.lax.Precision` for apples-to-apples comparisons.
3. **Warm up `@jax.jit` once and block** before starting the timer or opening `with jax.profiler.trace(trace_dir):` (capture steady-state steps such as `2..6` and call `jax.block_until_ready` before closing the trace context so XLA compilation does not swamp XProf Roofline/Trace Viewer).
4. **Call `jax.block_until_ready(out)` inside the timed region** (on the final iteration for throughput, or per iteration for single-step latency; in real training loops outside benchmarks, never sync per step—overlap D2H copies via `jax.copy_to_host_async(pytree)` / `arr.copy_to_host_async()` and read scalars only every `log_interval_steps`, `IDIOM-006`, `INFO`).
5. **Annotate steps with `jax.named_scope` / `jax.profiler.StepTraceAnnotation`** when capturing XProf or `nsys-jax` device-side kernel durations (device hardware timers avoid Python host jitter altogether for sub-millisecond kernels).

```python
import statistics
import time
import jax
import jax.numpy as jnp


def benchmark_jax_fn(fn, *args, warmup: int = 3, repeat: int = 20) -> dict[str, float]:
  """Measure compile time and steady-state per-call latency in milliseconds."""
  # 1. Ensure inputs already reside on device
  dev_args = jax.tree.map(jax.device_put, args)
  jax.block_until_ready(dev_args)

  jitted = jax.jit(fn)

  # 2. Separate AOT compile + warmup from steady-state execution
  t0 = time.perf_counter()
  compiled = jitted.lower(*dev_args).compile()
  compile_ms = (time.perf_counter() - t0) * 1e3

  for _ in range(warmup):
    jax.block_until_ready(compiled(*dev_args))

  # 3. Timed steady-state iterations with StepTraceAnnotation for XProf / nsys
  samples_ms: list[float] = []
  for step in range(repeat):
    with jax.profiler.StepTraceAnnotation("bench_step", step_num=step):
      start = time.perf_counter()
      out = compiled(*dev_args)
      jax.block_until_ready(out)
      samples_ms.append((time.perf_counter() - start) * 1e3)

  return {
      "compile_ms": compile_ms,
      "median_ms": statistics.median(samples_ms),
      "min_ms": min(samples_ms),
      "p95_ms": sorted(samples_ms)[int(0.95 * (len(samples_ms) - 1))],
  }
```

### 4.2 Official Cloud TPU Hardware Benchmarking (`TPUMS`) & Pre-Flight Health (`CHS`)

Before writing custom MXU, HBM, PCIe, ICI, or DCN microbenchmarks on Cloud TPUs (`TPU7x` Ironwood or `v6e` Trillium):
1. **TPUMS (`AI-Hypercomputer/accelerator-microbenchmarks`, Python 3.12+ / JAX 0.12+)**: Run Google's official JAX-based TPU Microbenchmark Suite (`git clone https://github.com/AI-Hypercomputer/accelerator-microbenchmarks && pip install -e .`, `tpums` CLI), which handles JIT warmup, synchronization, XProf hardware counter capture, and CSV/JSON sweeps reporting achieved **TFLOPS** and **GB/s** as `%` of theoretical Roofline limits across GEMM, HBM STREAM, PCIe, ICI D2D/collectives, and DCN collectives.
2. **Cluster Health Scanner (`GoogleCloudPlatform/cluster-health-scanner`, `CHS`)**: When isolating stragglers or bad slices across GKE, Slurm, or GCE VMs (`us-docker.pkg.dev/gce-ai-infra/chs/chs`), run non-destructive `CHS` checks (`bill_of_health.html` / `.json`) on idle nodes before attributing multi-host slowdowns to JAX/XLA regressions.
