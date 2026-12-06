---
name: jax-kernels-perf
description: >-
  Optimizes JAX workloads on TPU and GPU using XProf, NVIDIA JAX-Toolbox,
  Tokamax, Qwix, jax.pallas (TensorCore, SparseCore, Mosaic GPU, Fuser), CuTe
  DSL, and jax.ffi. Use for profiling bottlenecks, custom kernels,
  MoE/attention ops, and quantization. Do not use for stack selection or legacy
  audits (use jax-advisor), Shardy/shard_map/Refs (use jax-core-sharding),
  Flax NNX/Optax/Orbax/Grain/MaxText/Tunix training (use jax-training-stack),
  or serving and PyTorch/HF interop (use jax-serving-interop).
license: Apache-2.0
---

# JAX Kernels & Performance Engineering (2026)

Optimize JAX 0.12.x workloads by following a **profile-first** workflow and descending the **Continuum of Abstraction** only when verified hardware metrics justify lower-level control.

## 1. Profile-First Discipline (Mandatory First Step)

Never write a custom Pallas, CuTe DSL, or C++/CUDA FFI kernel without first capturing hardware telemetry:

1. **XProf (`openxla.org/xprof`) — Primary Cross-Backend Profiler**:
   - Co-designed TPU hardware hooks capture always-on traces at **< 1% overhead**; supplants legacy `tensorboard_plugin_profile`.
   - Core diagnostic views: **Roofline Analysis** (compute vs. HBM-bandwidth bound), **HLO Op Profile**, **Trace Viewer** (host/device gaps, input stalls), **HLO Graph Viewer**, **Memory Viewer**, and **Megascale Viewer** (multi-pod/DCN collective stragglers).
2. **NVIDIA JAX-Toolbox (`docs.nvidia.com/jax-toolbox/dev/llms.txt`) — GPU Deep Tuning**:
   - Check `/llms.txt` and `.md` docs for CUDA 12.9–13.x flags, Hopper/Blackwell **NVFP4**, **AutoPGLE** (Profile-Guided Latency Estimation), and `nsys-jax` / Nsight Compute (`ncu`).

```python
import jax

# Warm up JIT compilation before profiling to isolate steady-state execution
train_step(state, batch).block_until_ready()

with jax.profiler.trace("/tmp/profile-data"):
  for _ in range(5):
    state = train_step(state, batch)
  jax.block_until_ready(state)
```

```bash
# Launch standalone XProf UI on collected traces
xprof --port=8791 /tmp/profile-data

# GPU AutoPGLE + Nsight Systems (two-step via persistent cache; JAX profiler & nsys cannot co-exist)
export JAX_COMPILATION_CACHE_DIR=/tmp/jax_cache
JAX_ENABLE_PGLE=yes python train.py
JAX_COMPILATION_CACHE_EXPECT_PGLE=yes nsys profile python train.py
```

## 2. Continuum of Abstraction Decision Tree

```text
Workload bottleneck identified in XProf / nsys-jax?
 ├── NO (or unknown) ──▶ Stay High: JAX + XLA / Shardy + O1 + AutoPGLE
 └── YES ──▶ Is it a standard LLM/MoE/Attention op or quantization bottleneck?
      ├── Quantization (PTQ/QAT/QLoRA/ODML) ──▶ Mid: Qwix (0.1.9) [+ AQT QT if quantized bwd]
      ├── Standard SOTA Kernel (MoE/Attn/TopK) ─▶ Mid: Tokamax (openxla/tokamax)
      └── Novel op, bespoke fusion, or existing C++/CUDA lib?
           ├── TPU (TensorCore / SparseCore) or portable GPU ──▶ Low: jax.pallas (+ Fuser API)
           ├── NVIDIA GPU Ampere/Hopper/Blackwell in Python ──▶ Low: CuTe DSL (cutlass_call)
           └── Existing C++/CUDA library / custom runtime ─────▶ Low: jax.ffi (+ HiPrim)
```

| Layer | Technologies | When to Use |
| :--- | :--- | :--- |
| **High** | JAX 0.12.1 + XLA + Shardy | Default for all models; compiler fuses elementwise ops and schedules collectives (`jax_optimization_level="O1"`). |
| **Mid** | **Tokamax** & **Qwix** | Drop-in autotuned MoE (`ragged_dot`), Splash/Paged/Ring Attention, MLA, Gated DeltaNet, TopK, and regex-based quantization. |
| **Low** | **`jax.pallas`**, **CuTe DSL**, **`jax.ffi`** | Explicit VMEM/SMEM/Shared-Memory tiling, SparseCore irregular gather/scatter, warp specialization, or C++/CUDA bindings. |

## 3. Mid-Level Acceleration: Tokamax & Qwix

- **Tokamax (`openxla/tokamax`)**: SOTA OpenXLA kernel collection built on `jax.pallas` (plus PyTorch TPU APIs). Supports MoE (`ragged_dot`, `ragged_gather`, `router_topk`, `fused_moe`), Attention (`splash_attention`, `batched_rpa` paged attention, `mla`, `sparse_mla`, `causal_conv1d_gated_delta_rule`, `kda`), SparseCore `topk`/`csa_gather`, `linear_softmax_xent_loss`, and `@op_fusion.fuse` prologue/epilogue VMEM fusion. Includes `ArgSpecs` regression suites and `xplane_to_bound_args.py` autotuning from XProf traces.
- **Qwix (`google/qwix` `0.1.9`, Nov 2026)**: Intercepts `dot_general`, `einsum`, and `conv_general_dilated` via regex `QuantizationRule` **without rewriting model definitions**. Supports PTQ, QAT (fake quant), LoRA/QLoRA, KV-cache quant, and ODML (LiteRT); native `int4`/`int8`/`fp8` and emulated `nf4`; auto-dispatches to Tokamax quantized kernels. Note: Qwix QAT uses fake quantization in forward with FP backward; use **AQT** heritage / QT mode when true quantized backward passes are required.

```python
import qwix, tokamax
from tokamax.ops import op_fusion

# 1. Regex quantization without modifying Flax NNX/Linen model code
rules = [qwix.QuantizationRule(module_path=".*attn|.*mlp", weight_qtype="int8", act_qtype="int8")]
ptq_model = qwix.quantize_model(model, qwix.PtqProvider(rules), sample_input)

# 2. Tokamax MoE grouped matmul + Pallas Fuser prologue/epilogue in VMEM
@jax.jit
@op_fusion.fuse
def fused_moe_proj(x, rms_w, experts_w, group_sizes):
  x_norm = rms_norm(x, rms_w)
  out = tokamax.ragged_dot(x_norm, experts_w, group_sizes=group_sizes, implementation="mosaic_tpu_v2")
  return jax.nn.silu(out)
```

## 4. Low-Level Kernels: `jax.pallas`, CuTe DSL, & `jax.ffi`

- **`jax.pallas` (top-level in JAX 0.12.1)**:
  - **TPU TensorCore** (`jax.pallas.tpu`): Explicit `VMEM`/`SMEM`/`HBM` DMA pipelining via `pl.kernel` and `pltpu.emit_pipeline(..., _explicit_indices=True)`.
  - **TPU SparseCore** (`jax.pallas.tpu_sc`): Offload irregular gathers/scatters, TopK, histograms, and ragged reductions onto SparseCore subcores (`ScalarSubcoreMesh` / `VectorSubcoreMesh`), overlapping with TensorCore inside `@jax.jit`.
  - **Fuser API** (`jax.pallas.fuser`): Fold surrounding JAX prologues/epilogues directly into VMEM tiles (`@fuser.fuse` / `@fuser.fusible`).
  - **GPU** (`jax.pallas.mosaic_gpu` / Triton): Hopper/Blackwell warp specialization, TMA async copies, and 2CTA collective MMA.
- **NVIDIA CuTe DSL (`nvidia-cutlass-dsl[cu13]`, CUTLASS 4.4+, CUDA 12.9–13.x)**:
  - Author `@cute.kernel` / `@cute.jit` in Python; embed into JAX via `cutlass.jax.cutlass_call`, composable with `@jax.jit`, `jax.shard_map`, `jax.vmap`, and `jax.export`.
- **`jax.ffi` (`jax.ffi.ffi_call`, `register_ffi_target`)**:
  - Standard typed C++/CUDA FFI replacing legacy XLA custom calls (`register_custom_call_target` / `api_version=0`). Pair with `jax.experimental.hijax.HiPrim` + `jax.shard_map` for AD, `vmap`, and multi-device sharding.

## 5. Hardware Targeting Reference (Late 2026)

| Accelerator | Precision & Key Specs | Primary Kernel / Optimization Path |
| :--- | :--- | :--- |
| **TPU v6e (Trillium)** | BF16 / INT8; 32 GB HBM; 2 SparseCores | `jax.pallas.tpu`, Tokamax `mosaic_tpu_v2`, Qwix `int8`/`int4` |
| **TPU v7 Ironwood** | FP8 (42.5 ExaFLOPS/Pod); 192 GB HBM; 2 SparseCores (4 physical) | Tokamax FP8 + `splash_attention`, `tpu_sc` gathers, Qwix `fp8` |
| **TPU 8t / 8i (2026)** | **8t**: training, 121 ExaFLOPS/Superpod (9,600 chips), Virgo Network; **8i**: inference (Apr 2026), **FP4**, 288 GB HBM, 384 MB SRAM | Tokamax `batched_rpa` / MLA / fused MoE, Qwix `fp8`/`int4`, SparseCore |
| **NVIDIA Hopper (SM 9.0)** | FP8 / BF16; TMA + WGMMA; NVLink4 | `jax_optimization_level="O1"`, `NCCL_NVLS_ENABLE=1`, Mosaic GPU, CuTe DSL |
| **NVIDIA Blackwell (SM 10.0)** | **NVFP4** training (with 16x16 RHT); 2CTA MMA | MaxText `te_nvfp4`, CuTe DSL, Mosaic GPU; command buffer for `FUSION,CUSTOM_CALL` |

## 6. Anti-Pattern Checklist

- **Never write custom kernels before profiling**: Check XProf Roofline & HLO Op Profile first; XLA often fixes fusion issues with layout/precision tweaks or `O1` + AutoPGLE.
- **Never import `jax.experimental.pallas` in new JAX 0.12.1+ code**: Use top-level `jax.pallas` (and `jax.pallas.tpu`, `jax.pallas.tpu_sc`, `jax.pallas.mosaic_gpu`, `jax.pallas.fuser`).
- **Never use legacy XLA custom call registration**: Replace `register_custom_call_target` / `api_version=0` with typed `jax.ffi.register_ffi_target` and `jax.ffi.ffi_call`.
- **Never set `CUDA_DEVICE_MAX_CONNECTIONS=1` on Blackwell**: NVIDIA JAX-Toolbox recommends it on Hopper for strict collective ordering, but warns against setting it on Blackwell B200.
- **Never treat Qwix fake-quant QAT as quantized training throughput**: Fake quantization preserves FP backward cost; use Qwix QT mode / AQT heritage for quantized backward passes.
- **Never run `jax.jit` directly inside `fuser.Fusion` paths or install `jax-ai-stack`**: Unwrap JIT on fusible kernels, and pin `jax==0.12.1` + `qwix==0.1.9` individually instead of the frozen `2025.10.28` metapackage.

## 7. Deep-Dive Reference Guides

- [pallas-cute-ffi.md](references/pallas-cute-ffi.md): Top-level `jax.pallas` (TensorCore, SparseCore, Mosaic GPU, Fuser API), NVIDIA CuTe DSL (`cutlass_call`), and `jax.ffi` + `HiPrim` patterns.
- [tokamax-qwix-xprof.md](references/tokamax-qwix-xprof.md): XProf workflows & counters, NVIDIA JAX-Toolbox GPU/PGLE/NVFP4 tuning, Tokamax ops & autotuning, and Qwix PTQ/QAT/QLoRA/ODML recipes.
