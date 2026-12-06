# 2026 Legacy-to-Modern JAX Migration Map

Use this reference when auditing or modernizing existing JAX, Flax, Haiku, JAXopt, JetStream, or TensorFlow/JAX hybrid codebases. Run automated detection first:

```bash
python3 scripts/audit_jax_project.py /path/to/repo --json
python3 scripts/audit_jax_project.py /path/to/repo --fail-on error
```

## 1. Exhaustive Library & API Deprecation Table

| Legacy Library / API | Audit Rule | 2026 Status | Recommended Migration Target |
| :--- | :--- | :--- | :--- |
| **`jax-ai-stack` metapackage** | `DEPS-001` | **Frozen at `2025.10.28`** (`jax==0.8.0`, `flax==0.12.0`, `optax==0.2.6`) | Pin individual packages explicitly (`jax>=0.12.1`, `flax>=0.12.12`, `optax>=0.2.9`, `orbax-checkpoint>=0.11.40`, `grain>=0.2.18`). |
| **HF `transformers` `Flax*` (`FlaxAutoModel`, `FlaxPreTrainedModel`)** | `API-001` | **Removed** (Transformers v5, Dec 2025; PyTorch-only) | Direct **Safetensors** load (`Orbax v1 CheckpointLayout`) into **Bonsai**, **MaxText**, **EasyDeL**, **Tunix**, **Keras 3**, or run PyTorch code via **`TorchTPU` OSS** (`device_map="tpu"`) / **`torchax`**. |
| **JetStream** | `DEPS-002` | **Archived read-only** (Feb 1, 2026) | **vLLM-JAX** (`vllm-project/vllm-jax`) or **SGLang-JAX** (`sgl-project/sglang-jax`) with **`llm-d 1.0` + `TPU Sync`**. |
| **JAXopt** (`jaxopt`) | `DEPS-002` | **EOL / Unmaintained** (PyPI notice) | **Optax** (`0.2.9` L-BFGS, projections, losses) or **Optimistix** (nonlinear optimization, root finding, least squares, implicit diff). |
| **Haiku (`dm-haiku`)** | `DEPS-003` | **Maintenance mode** | **Flax NNX** (`flax.nnx`) or **Equinox**. |
| **Flax Linen (`flax.linen`)** | `API-008` | **Maintenance mode** (split docs; avoid in new code) | **Flax NNX** (`flax.nnx`); migrate incrementally via **`flax.nnx.bridge`**. |
| **Trax / Objax / Elegy** | `DEPS-002` | **Stalled / Legacy** | **Flax NNX**, **Equinox**, or **Keras 3** (for Keras-style workflows). |
| **T5X / Pax (`paxml`) / Praxis** | `DEPS-002` | **Legacy Google infra** | **MaxText** + **Flax NNX** + **Grain** + **Orbax v1** + **Pathways**. |
| **`jax2tf` -> TF Serving** | `API-007` | **Legacy serving detour** (TF 2.21 maintenance Mar 2026) | **XLA Serving Engine (`XSE` / NSE) + Orbax Serialization** or **Direct PJRT C API** (server), and **Qwix ODML + LiteRT (`ML Drift` GPU engine) / LiteRT-LM** or **IREE** (edge). |
| **GSPMD / `jax_use_shardy_partitioner`** | `API-006` | **Retired / No-op flag** | **Shardy** (default MLIR partitioner) with `jax.jit` + `NamedSharding` / `AxisType.Explicit`. |
| **`jax.experimental.host_callback`** | `API-002` | **Removed** | `jax.debug.callback` (inspection/logging) or `jax.experimental.io_callback` (ordered I/O returning values). |
| **`jax.experimental.pallas`** | `API-003` | **Promoted to top-level** (JAX 0.12.1) | **`jax.pallas`** (and `jax.pallas.tpu`, `jax.pallas.mosaic_gpu`, Fuser API). |
| **`jax.experimental.shard_map`** | `API-004` | **Promoted to top-level** | **`jax.shard_map`**. |
| **`jax.experimental.export` / raw `compiler_ir()`** | `API-011` | **Deprecated** / unversioned | Top-level **`jax.export`** (`Exported` + StableHLO VHLO bytecode; 6mo backward / 3wk forward `jaxlib`, 5yr/2yr StableHLO opset). |
| **Legacy `jax.pmap`** | `API-005` | Unified onto `jit`+`shard_map` (0.9.2+; no implicit resharding) | `jax.jit` + `NamedSharding` (global array view) or `jax.shard_map` (explicit per-device collectives). |
| **`jax.random.PRNGKey`** | `API-009` | **Legacy untyped key** | **`jax.random.key`** (typed key arrays). |
| **Legacy XLA custom call (`register_custom_call_target`)** | `API-010` | **Replaced** | **`jax.ffi`** (`jax.ffi.ffi_call` / `register_ffi_target`) or **NVIDIA CuTe DSL** (`cutlass.jax.cutlass_call`). |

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

### 2.2 `pmap` / `experimental.shard_map` -> `jit` + `NamedSharding` / `jax.shard_map`

Remove any `jax_use_shardy_partitioner` config updates (GSPMD is retired; Shardy is standard). Prefer `jax.jit` with `AxisType.Explicit` (`jax.typeof(x).sharding` catches implicit resharding at trace time) or top-level `jax.shard_map`:

```python
# Before (legacy pmap + experimental.shard_map)
# jax.config.update("jax_use_shardy_partitioner", True)  # Retired no-op
# from jax.experimental.shard_map import shard_map
# out = jax.pmap(step)(replicated_state, sharded_batch)

# After Option A: Global-view Explicit Sharding on Shardy
import jax
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

mesh = jax.make_mesh((4, 2), ("data", "model"), axis_types=(AxisType.Explicit, AxisType.Explicit))
jax.set_mesh(mesh)
in_sharding = NamedSharding(mesh, P("data", None))

@jax.jit
def step(params, batch):
    # jax.typeof(batch).sharding tracks layout at trace time
    return params @ batch

batch_sharded = jax.device_put(batch, in_sharding)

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

### 2.5 HF `Flax*` (Removed in Transformers v5) -> Safetensors / `torchax` / Bonsai

Because `transformers>=5.0` (Dec 2025) removed `FlaxAutoModel` and all `Flax*` classes:
1. **Native JAX training/research**: Load `.safetensors` weights directly with **Orbax v1** (`CheckpointLayout`) into **Bonsai**, **MaxText**, **EasyDeL**, or **Keras 3**. Check tensor orientation carefully during conversion:
   - PyTorch `nn.Linear` `(out_features, in_features)` vs JAX/Flax `(in_features, out_features)` (requires `.T`).
   - PyTorch `Conv2d` `NCHW` `(out_c, in_c, kH, kW)` vs JAX/Flax `NHWC` / `(kH, kW, in_c, out_c)`.
   - Multi-head / GQA fused QKV projection splits and RoPE interleaved vs half-split conventions.
2. **Zero-rewrite PyTorch execution on TPU/JAX**: Wrap the PyTorch HF model with **`torchax`** (`google/torchax`).

### 2.6 Top-Level Pallas, `jax.export`, Typed PRNGs, `jax.ffi`, and Serving

- **Pallas**: Replace `from jax.experimental import pallas as pl` with `from jax import pallas as pl` (or `jax.pallas`).
- **Export**: Replace `jax.experimental.export` (or archiving `jit().lower().compiler_ir()`) with top-level `jax.export.export(...)` + `Exported.serialize()` / `mlir_module_serialized` (StableHLO VHLO bytecode).
- **PRNG keys**: Replace `jax.random.PRNGKey(0)` with typed `jax.random.key(0)`.
- **External C++/CUDA ops**: Replace legacy XLA `register_custom_call_target` with `jax.ffi.register_ffi_target` + `jax.ffi.ffi_call` (or `cutlass.jax.cutlass_call` via `nvidia-cutlass-dsl`).
- **Serving & Edge**: Replace **JetStream** with **vLLM-JAX** (`vllm-project/vllm-jax`) or **SGLang-JAX** (`sgl-project/sglang-jax`) behind **`llm-d 1.0` + `TPU Sync`**; replace `jax2tf -> TF Serving` with **XLA Serving Engine (`XSE`, `openxla/xla-serving`; formerly NSE) + Orbax Serialization** or **Direct PJRT C API** (C++/Rust/Go) on servers, and **Qwix ODML + LiteRT (`ML Drift` GPU engine) / LiteRT-LM** or **StableHLO -> IREE** (`.vmfb`) on edge.

### 2.7 Staged PyTorch-to-TPU/JAX Porting (`TorchTPU` OSS vs `torchax`)

1. **Stay 100% PyTorch on TPUs (`TorchTPU` OSS, Oct 2026)**: When migrating PyTorch workloads to Cloud TPUs without rewriting model code into JAX, use **`TorchTPU`** (`transformers` v5 `device_map="tpu"`, `Diffusers`, **`TorchTitan` + SimpleFSDP** reaching 52% MFU across 8,192 Ironwood TPUs, **`vLLM-TorchTPU`**, **`SGLang-TorchTPU`**, `VeRL`, `Ray`).
2. **Staged PyTorch-to-JAX Porting (`torchax` + XProf -> Selective Pure JAX)**:
   - Run existing PyTorch components on TPU quickly using **`torchax` + Pallas Attention**, profile with **XProf / Managed XProf**, and selectively rewrite only profiler-verified latency bottlenecks into pure JAX (Visko blueprint: **5.8x audio speedup**, achieving **1.07x real-time playback at 18 fps** on one TPU slice).
   - **Continuous batch=1 video/world-model rules**: Use **Ulysses context parallelism** (beats TP and Ring Attention at `batch=1`), stay in **native BF16** (avoids cross-chunk FP8 error accumulation), and enable **persistent XLA compilation caching**.
   - **Video diffusion hardening (Lightricks lessons)**: Unit-test sharding logic on a **single cheap CPU** before reserving TPUs, wrap diffusion loops in **`lax.fori_loop`** to shrink compile time and HBM overhead, and benchmark MFU against **MaxText**.
   - **Engineering discipline ([jax-engineering-principles.md](jax-engineering-principles.md))**: Separate domain math from imperative PyTorch execution mechanics ([`J-JAX-SHAPED`](jax-engineering-principles.md#J-JAX-SHAPED)), retire temporary `torchax` / `nnx.bridge` seams once parity passes to prevent dual-path wrapper bloat ([`J-SINGLE-PATH`](jax-engineering-principles.md#J-SINGLE-PATH)), and verify sharding, autodiff, and export contracts ([`J-INVARIANT-TESTS`](jax-engineering-principles.md#J-INVARIANT-TESTS)).

## 3. Large-Scale Multi-Agent TF-to-JAX Migration Playbook (Google 6.4x-8x Blueprint)

Single-agent one-shot rewrites routinely fail on multi-file, thousands-of-lines production TensorFlow models due to context loss, hallucinated APIs, and silent state or numerical drift. Adopt Google's **3-role multi-agent migration pipeline** paired with a **dual verification gate**:

### 3.1 Three-Role Multi-Agent Pipeline

1. **Planner (Static Dependency DAG)**: Runs deterministic static dependency analysis over the TF repository to decompose migration work **bottom-up from leaf nodes** (layers/ops with zero unmigrated dependencies) upward to top-level models.
2. **Orchestrator (Context Chunking & Recovery)**: Groups DAG steps into tight, token-bounded context chunks, injects repository-specific **Playbooks + Golden Examples**, and handles build/test failure recovery and retries.
3. **Coder (Strict Test-and-Fix Loop)**: Operates in an isolated per-component loop — reading legacy files, writing idiomatic JAX / Flax NNX code, running builds, and passing component unit tests before advancing up the dependency tree.

### 3.2 Dual Verification Gate (Required Per Migrated Component)

1. **Quantitative Gate — Algorithmic Gradient Ascent Parity**: Rather than relying on random smoke-test tensors, run **algorithmic gradient ascent** over inputs to actively search for the **maximum numerical discrepancy** between original TF and migrated JAX layers (catching subtle broadcast, precision, or boundary-case divergence).
2. **Qualitative Gate — Blind-Audit LLM Judge**: Score migrated modules via an independent **blind-audit LLM Judge** against a framework-agnostic architectural checklist (idiomatic pure functional structure, explicit PRNG keys/sharding, zero hidden mutable state leaks or deprecated APIs).

Pair every migrated component with [jax-engineering-principles.md](jax-engineering-principles.md): separate pure domain math from legacy execution mechanics ([`J-JAX-SHAPED`](jax-engineering-principles.md#J-JAX-SHAPED)), remove dual legacy/modern wrapper seams once verified ([`J-SINGLE-PATH`](jax-engineering-principles.md#J-SINGLE-PATH)), and back gradient-ascent parity with sharding, `check_grads`, and `assert_max_traces` checks ([`J-INVARIANT-TESTS`](jax-engineering-principles.md#J-INVARIANT-TESTS)).
