---
name: jax-kernels-perf
description: >-
  Optimizes JAX workloads on TPU and GPU using XProf (plus Ray on GKE Managed
  XProf), NVIDIA JAX-Toolbox, Tokamax, Qwix (including Stochastic Rounding),
  jax.pallas (TensorCore, SparseCore, Mosaic GPU, Fuser), CuTe DSL, and jax.ffi.
  Use for profiling bottlenecks, custom kernels, MoE/attention ops, and
  quantization. Do not use for stack selection or legacy audits (use
  jax-advisor), Shardy/shard_map/Refs (use jax-core-sharding), Flax
  NNX/Optax/Orbax/Grain/MaxText/Tunix training (use jax-training-stack), or
  serving and PyTorch/HF interop (use jax-serving-interop).
license: Apache-2.0
---

# JAX Kernels & Performance Engineering (2026)

Optimize JAX `0.12.2+` workloads by following a **profile-first** workflow and descending the **Continuum of Abstraction** only when verified hardware metrics justify lower-level control.

## 1. Profile-First Discipline (Mandatory First Step)

Never write a custom Pallas, CuTe DSL, or C++/CUDA FFI kernel without first capturing hardware telemetry:

1. **XProf (`xprof 2.24+`, `openxla.org/xprof`) & Ray on GKE Managed XProf (Nov 2026)**:
   - Co-designed TPU hooks capture traces at **< 1% overhead**; supplants legacy `tensorboard_plugin_profile`. Views: **Roofline**, **HLO Op Profile**, **Trace Viewer**, **HLO Graph**, **Memory**, and **Megascale Viewer**.
   - **Ray on GKE Observability**: Ray 2.56/2.58 + KubeRay 1.8 (`RayNodeEventForwarder`) and **`google-cloud-mldiagnostics` (`1.0.14+`)** forward K8s Pod/node faults and enable **programmatic/on-demand JAX profiling on live Ray TPU workers**, opening shareable trace URLs directly in **GKE ML Diagnostics Managed XProf**.
2. **NVIDIA JAX-Toolbox (`docs.nvidia.com/jax-toolbox/dev/llms.txt`) -- GPU Deep Tuning**:
   - Check `/llms.txt` and `.md` docs for CUDA 12.9-13.x flags (`jax[cuda13]` default for Ampere+), Hopper/Blackwell **NVFP4**, **AutoPGLE**, and `nsys-jax` / `ncu`. Always enable **persistent XLA compilation caching** (`JAX_ENABLE_COMPILATION_CACHE=yes`, `JAX_COMPILATION_CACHE_DIR`) for AutoPGLE handoff and sub-minute worker restarts.

```python
import jax

train_step(state, batch).block_until_ready()  # Warm up JIT before profiling
with jax.profiler.trace("/tmp/profile-data"):
  for _ in range(5):
    state = train_step(state, batch)
  jax.block_until_ready(state)
```

```bash
xprof --port=8791 /tmp/profile-data  # Local UI (or use Managed XProf on GKE Ray workers)
export JAX_ENABLE_COMPILATION_CACHE=yes JAX_COMPILATION_CACHE_DIR=/tmp/jax_cache
JAX_ENABLE_PGLE=yes python train.py && JAX_COMPILATION_CACHE_EXPECT_PGLE=yes nsys profile python train.py
```

## 2. Continuum of Abstraction Decision Tree

```text
Workload bottleneck identified in XProf / Managed XProf / nsys-jax?
 ├── NO (or unknown) ──▶ Stay High: JAX 0.12.2+ + XLA / Shardy + O1 + AutoPGLE
 └── YES ──▶ Is it a standard LLM/MoE/Attention op or quantization bottleneck?
      ├── Quantization (PTQ/QAT/QT/SR/ODML) ───▶ Mid: Qwix (0.1.10+) or NVIDIA TransformerEngine (transformer_engine.jax 2.22+)
      ├── Standard SOTA Kernel (MoE/Attn/TopK) ─▶ Mid: Tokamax (0.0.19+, openxla.org/tokamax)
      └── Novel op, bespoke fusion, or existing C++/CUDA/Sim lib?
           ├── TPU (TensorCore / SparseCore / CAE) or GPU ─▶ Low: jax.pallas (mosaic_gpu on GPU; jax-tpu-embedding SPAX for tables)
           ├── NVIDIA GPU Ampere/Hopper/Blackwell in Python ▶ Low: CuTe DSL (cutlass_call, 4.9+) or NVIDIA Warp (wp.jax_kernel, 1.20+)
           └── Existing C++/CUDA library / GPU Thunk splice ▶ Low: jax.ffi (+ custom_vjp / exp. HiPrim) / jax.executor
```

| Layer | Technologies | When to Use |
| :--- | :--- | :--- |
| **High** | JAX `0.12.2+` + XLA + Shardy | Default for all models; compiler fuses elementwise ops, schedules collectives (`jax_optimization_level="O1"`), and lowers `jax.lax.dot_general_ext` (`BlockScaling` / `StructuredSparsity`; **no autodiff or `vmap` support** — use **Qwix** or wrap in `custom_vjp` / `HiPrim` inside training loops). |
| **Mid** | **Tokamax (`0.0.19+`)**, **Qwix (`0.1.10+`)**, **TransformerEngine (`2.22+`)** | Drop-in autotuned MoE (`ragged_dot`), Splash/Paged/Ring Attention, MLA, Gated DeltaNet, TopK, regex quantization + SR (Qwix replaces EOL `aqtp`), and Hopper/Blackwell FP8/MXFP8/NVFP4 modules (`transformer_engine.jax`). |
| **Low** | **`jax.pallas`**, **CuTe DSL**, **Warp (`wp.jax_kernel`)**, **`jax.ffi`**, **`jax.executor`** | Explicit VMEM/SMEM/Shared-Memory tiling, SparseCore gathers (`jax-tpu-embedding` for high-level tables), CAE collectives, warp specialization, Python simulation FFI (`warp-lang`), C++/CUDA bindings, or XLA GPU `ThunkExecutor` splicing. |

## 3. Mid-Level Acceleration: Tokamax, Qwix & Stochastic Rounding

- **Tokamax (`openxla/tokamax` `0.0.19+`, `openxla.org/tokamax`)**: OpenXLA Pallas/PyTorch kernel suite (`ragged_dot`, `fused_moe`, `splash_attention`, `batched_rpa`, `mla`/`sparse_mla`, `causal_conv1d_gated_delta_rule`, SparseCore `topk`/`csa_gather`, `linear_softmax_xent_loss`, `@op_fusion.fuse` VMEM fusion) with `ArgSpecs` and `xplane_to_bound_args.py` autotuning.
- **Qwix (`google/qwix` `0.1.10+`)**: Intercepts `dot_general`, `einsum`, and `conv_general_dilated` via regex `QuantizationRule` without rewriting models (`qwix.quantize_model(nnx_model, qwix.PtqProvider(rules), sample_input)` — pass `*model_inputs` so Qwix traces Flax NNX modules and binds `QArray` weights directly into XLA's fused quantized `dot_general`; **never** hand-roll `QuantizedLinear` wrappers that eagerly materialize `w_q.astype(dt) * scale` before `jnp.einsum`, which forfeits fused quantized matmul lowering and bloats transient HBM). Supports PTQ, QAT, QT, QLoRA, KV-cache, ODML/LiteRT, native `int4`/`int8`/`fp8`, emulated `nf4`, Tokamax dispatch, and `DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3`/`_X4` BF16 emulation (`0.12.1+`). Because `jax.lax.dot_general_ext` does not support differentiation or `vmap`, use **`qwix.QtProvider`** / **`qwix.QtRule`** (or wrap in `jax.custom_vjp`) inside training loops. On XLA, `qwix.QtProvider` runs **real quantized forward ops** with float STE backward (`bwd_qtype=None`, QAT) or **quantized forward + backward** (`QtRule(bwd_qtype=...)`, QT); only `qwix.OdmlQatProvider` inserts `FakeQuant` ops for static-range LiteRT fusion.
- **Stochastic Rounding (SR) for Low-Precision Training (`FP8`/`INT8`/`INT4`/`FP4`/`NVFP4`)**:
  Round-to-Nearest (RTN) introduces systematic `O(N)` bias that vanishes small updates; SR gives `E[SR(x)] = x` (`O(sqrt(N))` unbiased random walk). Supported natively in **TPU MXUs** (via **Qwix**) and Blackwell **`NVFP4BlockScaling`** (auto backward SR).
  - **3 Production Rules**: (1) **Training only** -- always use deterministic **RTN** for inference; (2) **Gradient-norm triage** -- vanishing grad norms indicate enabling SR, while exploding norms point to LR/scaling/stability bugs; (3) **Reproducibility** -- seed globally with typed `jax.random.key(...)`.
- **Continuous Streaming Precision**: Keep **native BF16** (not FP8) in continuous real-time video/world-model streams to prevent cross-chunk quantization drift.

```python
import qwix, tokamax
from tokamax.ops import op_fusion

rules = [qwix.QuantizationRule(module_path=".*attn|.*mlp", weight_qtype="int8", act_qtype="int8")]
ptq_model = qwix.quantize_model(model, qwix.PtqProvider(rules), sample_input)

@jax.jit
@op_fusion.fuse
def fused_moe_proj(x, rms_w, experts_w, group_sizes):
  out = tokamax.ragged_dot(rms_norm(x, rms_w), experts_w, group_sizes=group_sizes, implementation="mosaic_tpu_v2")
  return jax.nn.silu(out)
```

## 4. Low-Level Kernels & GPU Schedule Mode: `jax.pallas`, CuTe DSL, `jax.ffi` & `jax.executor`

- **`jax.pallas` (`pallas.jax.dev`; top-level in JAX `0.12.1+`, `pallas.triton` & `jaxlib.triton` removed in `0.12.2`)**: `tpu`, `tpu_sc`, `mosaic_gpu`, and `fuser` promoted to `jax.pallas`, while **`jax.experimental.pallas.ops` stayed under `jax.experimental.pallas`** (`jax.pallas.ops` does **not** exist). Covers TensorCore `jax.pallas.tpu` (`VMEM`/`SMEM`/`HBM` DMA pipelining via `pl.kernel` + `pltpu.emit_pipeline`), SparseCore `jax.pallas.tpu_sc` (`VectorSubcoreMesh`), **TPU 8i CAE** collectives (replacing SparseCore on 8i), `@fuser.fuse` VMEM prologue/epilogue fusion, and `jax.pallas.mosaic_gpu` (`plgpu.kernel`, TMA, 2CTA MMA). Unit-test Pallas tiling/index maps on CPU CI without TPU/GPU hardware via `interpret=True` + `pl.enable_debug_checks(True)` (see `jax-testing-debugging`).
- **`jax.executor` ("Schedule Mode" -- 3rd Level of GPU Control, Promoted in `0.12.2`)**: Between declarative `@jax.jit` and SM-level kernels sits **`@executor.jit`** (`import jax.executor as executor`), programming the XLA:GPU runtime thunk schedule directly from Python with mutable `Ref`s, multi-stream events (`executor.async_start` / `async_done`), grouped NCCL collectives (`executor.collective_group`, `collective_permute`, `all_reduce`), and spliced `executor.call_jax` / `ptx_kernel` / `custom_call` inside `@jax.shard_map`.
- **NVIDIA CuTe DSL (`nvidia-cutlass-dsl[cu13]>=4.9.0`, CUTLASS 4.4+) & NVIDIA Warp (`warp-lang>=1.20`)**: Author `@cute.kernel` / `@cute.jit` tensor kernels (`cutlass.jax.cutlass_call`), or wrap `@wp.kernel` simulation/geometry kernels via top-level **`wp.jax_kernel` / `wp.jax_callable`** (never removed `wp.jax_experimental`, `API-023`).
- **`jax.ffi` (`0.12.2+`) & XLA Fusion-Barrier Guardrail (`J-PROFILE-FIRST`, `J-FFI-BOUNDARY`)**: Typed C++/CUDA FFI (`jax.ffi.ffi_call`, `register_ffi_target`, including `float8_e5m3fnu`) replacing legacy XLA custom calls; pair with `@jax.custom_vjp` / `@jax.custom_jvp` (or experimental `from jax.experimental.hijax import HiPrim`) + `shard_map`, thread every configurable module hyperparameter (e.g., `eps=np.float32(self.eps)`) as an FFI `.Attr<T>()` rather than hardcoding constants in `.cu`, clamp CUDA launch grids with grid-stride loops + checked 64-bit stride math, and **never** wrap isolated bandwidth-bound elementwise/norm ops (`RMSNorm`, `Snake1d`, activations) in `jax.ffi` — opaque FFI calls block XLA:GPU producer-consumer fusion with surrounding casts and residual adds, empirically regressing end-to-end latency by 20–40%+ vs. pure JAX.
- **Document Hardware & Compiler Constants (`J-DOCUMENTED-MAGIC`)**: Comment *why* Pallas `block_shape`/VMEM tile sizes, `compiler_options` / `XLA_FLAGS`, and quantization epsilons were chosen and what breaks if altered (see [jax-engineering-principles.md](../jax-advisor/references/jax-engineering-principles.md)).

## 5. Hardware Targeting Reference (Late 2026)

| Accelerator | Availability, Precision & Key Specs | Primary Kernel / Optimization Path |
| :--- | :--- | :--- |
| **TPU v5p** | **GA**; FP8 / BF16; 8,960 chips/Pod, 3D torus; 95 GiB usable (96 GiB phys) HBM; 4 SparseCores/chip | `jax.pallas.tpu`, `tpu_sc`, Tokamax `mosaic_tpu_v2`, Qwix `fp8`/`int8` |
| **TPU v6e (Trillium)** | **GA**; BF16 / INT8; 32 GB HBM; 2 SparseCores | `jax.pallas.tpu`, Tokamax `mosaic_tpu_v2`, Qwix `int8`/`int4` |
| **TPU7x Ironwood** | **GA (Mar 2026)**; Native **FP8 MXU** + SR; 192 GB HBM; 2 SparseCores (4 phys); `TP=2` dual-chiplet | Tokamax FP8 + `splash_attention`, **VMEM pipelining**, `tpu_sc`, Qwix `fp8` |
| **TPU 8t / 8tx (2026)** | **Preview / Coming Soon**; **8t**: 9,600-chip 3D Torus, 216 GB HBM, 128 MB VMEM, 12.6 PFLOPs native **FP4**, **SparseCore** retained, Virgo, TPUDirect; **8tx**: confidential **5th Gen AMD EPYC** | Tokamax MoE/Attn, `tpu_sc`, Qwix SR (`fp4`/`fp8`/`int8`/`int4`) |
| **TPU 8i / 8i Max (2026)** | **Preview / Coming Soon**; **8i**: `Boardfly` (1,152 chips/Pod), 288 GB HBM, **384 MB SRAM**, FP4, **SparseCore retired (replaced by CAE)**; **8i Max**: dual-chip (**2x compute/SRAM/HBM BW**) | Tokamax `batched_rpa` / MLA / fused MoE, CAE collectives, Qwix RTN inference |
| **NVIDIA Hopper (SM 9.0)** | **GA**; FP8 / BF16; TMA + WGMMA; NVLink4 | `jax_optimization_level="O1"`, `NCCL_NVLS_ENABLE=1`, Mosaic GPU, CuTe DSL, `@executor.jit` |
| **NVIDIA Blackwell (SM 10.0)** | **GA**; **`NVFP4BlockScaling`** (auto backward SR + 16x16 RHT); 2CTA MMA | MaxText `te_nvfp4`, CuTe DSL, Mosaic GPU, `dot_general_ext`; command buffer `FUSION,CUSTOM_CALL` |

## 6. Anti-Pattern Checklist

- **Never** write custom kernels before profiling in XProf (`2.24+`) / Managed XProf / `nsys-jax`, or skip persistent XLA compilation caching (`JAX_COMPILATION_CACHE_DIR`).
- **Never** import `jax.experimental.pallas` (except `jax.experimental.pallas.ops`, which stayed under `experimental`; `jax.pallas.ops` does not exist), removed `jax.experimental.pallas.triton` / `jaxlib.triton`, removed `warp.jax_experimental` (`API-023` -> `wp.jax_kernel` / `wp.jax_callable`), EOL `aqtp`/`aqt` (`DEPS-002` -> `qwix`), deprecated `jax.experimental.thunky` (use `jax.executor`), or legacy XLA custom calls (`api_version=0`); use `jax.pallas`, `jax.pallas.mosaic_gpu`, `jax.executor`, `wp.jax_kernel`, and `jax.ffi`.
- **Never** differentiate or `vmap` directly over raw `jax.lax.dot_general_ext` (AD and batching are unsupported; use Qwix `QtProvider`/`QtRule` or `custom_vjp`), enable Stochastic Rounding during inference (use deterministic RTN), omit `jax.random.key(...)` seeding, or force FP8 on continuous real-time video streams (use native BF16).
- **Never** set `CUDA_DEVICE_MAX_CONNECTIONS=1` on Blackwell, confuse Qwix `QtProvider` QAT (`bwd_qtype=None`, real quantized fwd + float STE bwd) with full QT (`bwd_qtype` quantized fwd+bwd) or ODML `FakeQuant` (`OdmlQatProvider`), call `jax.jit` inside `fuser.Fusion`, or install `jax-ai-stack`.
- **Never** embed business/numerical logic inside `jax.ffi` translation glue (`J-FFI-BOUNDARY`), wrap isolated bandwidth-bound norms/activations in opaque `jax.ffi` calls that break XLA producer-consumer fusion (`J-PROFILE-FIRST`), hand-roll eager `w_q.astype(dt) * scale` dequantization in place of `qwix.quantize_model(..., qwix.PtqProvider(rules), sample_input)`, or leave hardware-coupled `XLA_FLAGS`, Pallas tile sizes, or quantization epsilons undocumented (`J-DOCUMENTED-MAGIC`).

## 7. Deep-Dive Reference Guides

- [pallas-cute-ffi.md](references/pallas-cute-ffi.md): Top-level `jax.pallas` (`pallas.jax.dev`, TensorCore, SparseCore, Mosaic GPU, Fuser API, `jax.experimental.pallas.ops`), **`jax.executor` Schedule Mode**, NVIDIA CuTe DSL (`cutlass_call`), and `jax.ffi` + `custom_vjp` / experimental `HiPrim` patterns.
- [tokamax-qwix-xprof.md](references/tokamax-qwix-xprof.md): XProf, Ray on GKE Managed XProf, NVIDIA JAX-Toolbox/PGLE/NVFP4, Tokamax, 8th-Gen TPU/VMEM, Qwix, and Stochastic Rounding.
