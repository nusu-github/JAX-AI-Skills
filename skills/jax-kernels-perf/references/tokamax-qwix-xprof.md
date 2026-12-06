# Profiling & Mid-Level Acceleration: XProf, NVIDIA JAX-Toolbox, Tokamax, & Qwix

Use this reference to measure where time and HBM go before optimizing, tune XLA/PGLE/NVFP4 on NVIDIA GPUs, drop in autotuned **Tokamax** kernels, and apply non-intrusive **Qwix** quantization.

---

## 1. XProf (`openxla.org/xprof`) Diagnostic Playbook

XProf reads TPU hardware performance hooks at **< 1% overhead** and CUPTI traces on NVIDIA GPUs. It supplants legacy `tensorboard_plugin_profile` (though TensorBoard displays the same UI under its **Profile** tab when `xprof` is installed).

### 1.1 Capture Modes

```python
import jax
from xprof.api import continuous_profiling_snapshot

# Option A: Context manager around steady-state steps (always warm up JIT first)
with jax.profiler.trace("/tmp/profile-data"):
  state = train_step(state, batch)
  jax.block_until_ready(state)

# Option B: Fine-grained ProfileOptions (TPU SparseCore / GPU CUPTI counters)
opts = jax.profiler.ProfileOptions()
opts.host_tracer_level = 2       # 0=off, 1=TraceMe, 2=default, 3=verbose XLA ops
opts.device_tracer_level = 1
opts.python_tracer_level = 0
opts.advanced_configuration = {
    "tpu_trace_mode": "TRACE_COMPUTE_AND_SYNC",  # or TRACE_ONLY_XLA / TRACE_ONLY_HOST
    "tpu_num_sparse_cores_to_trace": 2,
    # GPU alternatives:
    # "gpu_enable_cupti_activity_graph_trace": True,
    # "gpu_pm_sample_counters": "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
}
jax.profiler.start_trace("/tmp/profile-data", profiler_options=opts)
state = train_step(state, batch)
jax.block_until_ready(state)
jax.profiler.stop_trace()

# Option C: Live server + continuous snapshot in production jobs
jax.profiler.start_server(9999)
continuous_profiling_snapshot.start_continuous_profiling("localhost:9999", {})
continuous_profiling_snapshot.get_snapshot("localhost:9999", "/tmp/profile-data")
```

```bash
# Serve XProf UI locally
xprof --port=8791 /tmp/profile-data
```

### 1.2 Systematic XProf Analysis Workflow

| XProf Tool | Primary Question Answered | Typical Fix |
| :--- | :--- | :--- |
| **Roofline Analysis** | Is the step MXU/TensorCore compute-bound or HBM memory-bound? | Memory-bound -> fuse ops (`@fuser.fuse` / `@op_fusion.fuse`) or quantize (`qwix`) |
| **HLO Op Profile / Stats** | Which HLO ops consume the most device time? | Replace slow generic MoE/attention with **Tokamax** (`ragged_dot`, `splash_attention`) |
| **Trace Viewer** | Are there host gaps, Grain input stalls, or exposed collectives? | Increase Grain prefetch/workers; enable `O1` / AutoPGLE; click op -> open in Graph Viewer |
| **HLO Graph Viewer** | Did XLA miss a fusion or insert extra copy/reshard ops? | Check `NamedSharding` / `AxisType.Explicit`; fix layout mismatches |
| **Memory Viewer** | What drives peak HBM or OOMs (activations vs. optimizer)? | `jax.remat` / `remat_policy`, `donate_argnums`, lower `kv_cache` precision |
| **Megascale Viewer** | Are multi-pod / DCN collectives stalling specific slices/hosts? | Adjust ICI vs. DCN mesh axes, check stragglers, tune combine thresholds |

---

## 2. NVIDIA JAX-Toolbox (`docs.nvidia.com/jax-toolbox/dev/llms.txt`)

Consult `https://docs.nvidia.com/jax-toolbox/dev/llms.txt` (append `.md` to any doc URL) for the latest CUDA 12.9–13.x, Hopper (SM 9.0), and Blackwell (SM 10.0) settings.

### 2.1 GPU Profiling (`nsys-jax`) and AutoPGLE

The built-in JAX profiler and NVIDIA Nsight Systems (`nsys`) cannot run simultaneously inside one process. Use the **persistent compilation cache** to transfer **AutoPGLE** (Profile-Guided Latency Estimation) schedules into `nsys`:

```bash
export JAX_ENABLE_COMPILATION_CACHE=yes
export JAX_COMPILATION_CACHE_DIR=/tmp/jax_cache

# Step 1: Collect PGLE timings via JAX profiler and save optimized executable to cache
JAX_ENABLE_PGLE=yes python train.py

# Step 2: Run Nsight Systems / nsys-jax reusing the PGLE-optimized cached executable
JAX_COMPILATION_CACHE_EXPECT_PGLE=yes nsys-jax -o trace.nsys-rep python train.py
# Merge multi-host outputs: nsys-jax-combine ... --analysis ANALYSIS
```

### 2.2 High-Impact GPU & XLA Flags

| Knob | Value / Setting | Purpose & Architecture Caveat |
| :--- | :--- | :--- |
| **`jax_optimization_level`** | `jax.config.update("jax_optimization_level", "O1")` | Bundles async collectives, pipelined AR/AG/RS, and while-loop double buffering. |
| **`XLA_PYTHON_CLIENT_MEM_FRACTION`** | `0.85`–`0.9` | Leaves headroom for CUDA/NCCL/cuBLAS workspaces; reduces OOMs with `NCCL_NVLS_ENABLE=1`. |
| **`NCCL_NVLS_ENABLE`** | `1` | Accelerates AllReduce on NVLink4/H100 (consumes extra GPU memory). |
| **`CUDA_DEVICE_MAX_CONNECTIONS`** | `1` (**Hopper only**) | Enforces strict stream ordering on Hopper; **do NOT set on Blackwell (B200)**. |
| **Blackwell Command Buffers** | `--xla_gpu_enable_command_buffer=FUSION,CUSTOM_CALL` | Reduces CPU launch overhead with CUDA Graphs on Blackwell. |
| **Memcpy Local P2P** | `--xla_gpu_use_memcpy_local_p2p=true` | Uses Copy Engine for intra-node single-process P2P transfers. |
| **MaxText NVFP4 (Blackwell)** | `quantization=te_nvfp4` (or `te_nvfp4_no_rht`) | Enables 16x16 Random Hadamard Transform (`te_nvfp4`) for Wgrad convergence; pair with `remat_policy='minimal_with_context_and_quantization'`. |
| **JAX 0.12.1 Emulated BF16** | `DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3` / `_X4` | Emulates BF16 matmul precision using 3 or 4 FP8 products accumulated in FP32. |

---

## 3. Tokamax (`openxla/tokamax`) — Autotuned SOTA Kernels

Tokamax provides production-hardened JAX/Pallas kernels (plus PyTorch TPU APIs) with shared `ArgSpecs` workload catalogs, correctness tests, and autotuning.

### 3.1 Core Operator Portfolio

| Category | Key Operators | Hardware & Notes |
| :--- | :--- | :--- |
| **MoE** | `tokamax.ragged_dot` (drop-in for `jax.lax.ragged_dot`, `mosaic_tpu_v2`), `ragged_gather`, `ragged_gather_reduce`, `router_topk`, `fused_moe`, `fused_moe_rs`, `routing_moe` | TPU & GPU (`ragged_dot`); eliminates token-padding waste in Megablocks-style MoE. |
| **Attention** | `splash_attention`, `batched_rpa` (`batched_ragged_paged_attention`), `attention` (FlashAttention), **Ring Attention** (e.g., MaxDiffusion 2D Ulysses+Ring CP), `flex_attention` (GPU) | `splash_attention` (bwd supported) for training/long context; `batched_rpa` for serving KV caches. |
| **MLA & Sparse Attn** | `mla`, `sparse_mla`, `masked_dense_mla`, `mla_swa`, `lightning_indexer`, `topk` (SparseCore), `csa_gather` (SparseCore), `deepseek_rope`, `moba`, `nsa` | DeepSeek-V3/V4 & GLM-5.2 compressed KV caches; SparseCore offloads `topk` & `csa_gather`. |
| **Linear Attention** | `causal_conv1d_gated_delta_rule` (GDN/KDA), `kda`, `gdn2`, `rwkv7`, `raven` | Hybrid linear-attention LLMs (e.g., Qwen 3.5, Kimi Linear). |
| **Fused Misc** | `linear_softmax_xent_loss`, `gated_linear_unit` (GPU), `normalization` (GPU), `triangle_multiplication` (GPU/TPU), `mhc`, `fused_fp8_matmul` | `linear_softmax_xent_loss` avoids materializing full vocabulary logits in HBM. |

### 3.2 Operator Fusion, Autotuning, & Regression Testing

```python
import jax
import tokamax
from tokamax.ops import op_fusion

# 1. Fuse JAX prologues/epilogues directly into VMEM tiles
@jax.jit
@op_fusion.fuse
def fused_gmm(x, rms_w, experts_w, bias, group_sizes):
  x_norm = rms_norm(x, rms_w)
  y = tokamax.ragged_dot(x_norm, experts_w, group_sizes=group_sizes, implementation="mosaic_tpu_v2")
  return jax.nn.silu(y + bias)

# 2. Autotune from BoundArguments (or extract directly from XProf via xplane_to_bound_args.py)
ba = tokamax.PallasMosaicTpuRaggedDot.bind(x_sample, w_sample, group_sizes_sample)
result = tokamax.autotune([ba])  # Serialize/merge with AutotuningResult.load(...) | other
with result:
  out = fused_gmm(x, rms_w, experts_w, bias, group_sizes)
```

- **Regression Testing**: Every Tokamax op provides a portable pure-JAX reference (`_fwd`) and `ArgSpecs` workload catalogs (`test_base.py`); validate any fused or custom config against the unfused reference with `chex.assert_trees_all_close` / `all_equal`.
- **Serialization Caveat**: Functions exported with Tokamax kernels are bound to the target device hardware (losing cross-device StableHLO portability) and follow JAX's 6-month serialization compatibility window.

---

## 4. Qwix (`google/qwix` `0.1.9`, Nov 2026) — Regex Model-Surgery Quantization

Qwix intercepts `dot_general`, `einsum`, and `conv_general_dilated` using regex `QuantizationRule` paths without rewriting Flax NNX or Linen model code. When weights use `qwix.QArray`, **Tokamax automatically dispatches quantized kernels**.

### 4.1 Supported Capabilities & AQT Distinction

- **Schemas**: Weight-only, Dynamic-Range (DRQ), and Static-Range Quantization (SRQ via `QuantStat` variables).
- **Numerics & Calibration**: Native `int4`, `int8`, `fp8`; emulated `int1`–`int7`, `nf4`; per-channel or sub-channel (`tiled_axes`); calibration via `absmax`, `minmax`, `rms`, `fixed`; algorithms **GPTQ**, **AWQ**, **SmoothQuant**; **KV-cache quantization** (`int8`, `fp8`, `int4`).
- **QAT vs. QT & AQT Heritage**: Qwix QAT uses fake quantization in the forward pass with full-precision STE gradients (improves quantized accuracy; does **not** accelerate training). For true quantized forward + backward **Quantized Training (QT)**, Qwix offers QT mode inspired by **AQT** (`google/aqt` `QTensor` heritage).

### 4.2 Production Patterns (PTQ, QLoRA, ODML LiteRT)

```python
import jax
import qwix
from flax import nnx

# 1. Post-Training Quantization (PTQ) on Flax NNX without OOMing host/device
rules = [qwix.QuantizationRule(module_path=".*", weight_qtype="int8", act_qtype="int8")]
ptq_model = qwix.quantize_model(nnx_model, qwix.PtqProvider(rules), sample_input)

# For huge checkpoints: build abstract template via jax.eval_shape, then quantize params directly
abs_ptq = jax.eval_shape(lambda: qwix.quantize_model(abs_nnx_model, qwix.PtqProvider(rules), sample_input))
# Or for Linen: ptq_params = qwix.quantize_params(fp_params, abs_ptq_params)

# 2. QLoRA (NF4 base weights + trainable LoRA adapters via model surgery)
lora_rules = [qwix.LoraRule(weight_qtype="nf4", rank=16, alpha=0.5)]
qlora_model = qwix.apply_lora_to_model(nnx_model, qwix.LoraProvider(lora_rules), sample_input)

# 3. Edge / ODML (FakeQuant QAT -> Static Conversion -> LiteRT export)
odml_rules = [qwix.QuantizationRule(weight_qtype="int8", act_qtype="int8")]
qat_model = qwix.quantize_model(nnx_model, qwix.OdmlQatProvider(odml_rules, strict=True), sample_input)
# After training, convert with collected params + QuantStat and export via ai_edge_jax.convert(..., _litert_converter_flags={"_experimental_strict_qdq": True})
```
