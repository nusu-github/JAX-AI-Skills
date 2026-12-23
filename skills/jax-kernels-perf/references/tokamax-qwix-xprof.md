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

### 1.3 Ray on GKE Observability + Managed XProf (Nov 30, 2026)

- **Ray 2.56 / 2.58 + KubeRay 1.8 (`RayNodeEventForwarder`)**: Forwards Kubernetes Pod scheduling, eviction, preemption, and OOM events alongside node-level GPU/TPU/host hardware faults into the Ray Dashboard and structured Cloud Logging.
- **Live Worker Profiling -> Managed XProf (`google-cloud-mldiagnostics 1.0.14+`)**: Install **`pip install "google-cloud-mldiagnostics>=1.0.14"`** (`AI-Hypercomputer/google-cloud-mldiagnostics`) to register ML runs, export OTel metrics, and trigger **programmatic or on-demand JAX XLA profiler captures directly on live GKE / Ray TPU workers** (MaxText, Tunix+Pathways RL, vLLM) into **GKE ML Diagnostics Managed XProf** via shareable trace URLs. *(Older `cloud-accelerator-diagnostics 0.1.1` only targets legacy Vertex AI TensorBoard uploads; prefer `google-cloud-mldiagnostics` on GKE and Cluster Director.)*
- **Persistent XLA Compilation Caching**: Always set `JAX_ENABLE_COMPILATION_CACHE=yes` and `JAX_COMPILATION_CACHE_DIR` (`gs://...` or shared NVMe) across TPU/GPU training and real-time streaming jobs for sub-minute worker restarts and AutoPGLE executable reuse.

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
| **MaxText NVFP4 (Blackwell)** | `quantization=te_nvfp4` / `NVFP4BlockScaling` | Enables 16x16 Random Hadamard Transform + automatic backward **Stochastic Rounding (SR)**; pair with `remat_policy='minimal_with_context_and_quantization'`. |
| **JAX 0.12.1+ Emulated BF16** | `DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3` / `_X4` | Emulates BF16 matmul precision using 3 or 4 `float8_e4m3fn` products accumulated in FP32. |
| **JAX 0.12.2+ Block Scaling & Sparsity** | `jax.lax.dot_general_ext` (`BlockScaling`, `StructuredSparsity`) | Extended contraction primitive passing MXFP8/NVFP4 block-scale and structured-sparsity operands directly to XLA. **Differentiation and batching (`vmap`) are NOT supported** (`jax/_src/lax/lax.py`) — inside training loops, use **Qwix** (`QtProvider` / `QtRule`), **`transformer_engine.jax`**, or wrap in `jax.custom_vjp` (or experimental `jax.experimental.hijax.HiPrim`). |

### 2.3 NVIDIA Transformer Engine (`NVIDIA/TransformerEngine`, `transformer-engine-jax 2.22+`)

On Hopper, Ada, Blackwell, and Rubin GPUs, **`transformer_engine.jax`** (`pip install "transformer-engine[jax]>=2.22.0"` / `transformer-engine-jax`) is the upstream engine behind MaxText's `quantization=te_nvfp4`. It manages delayed/current scaling factors, `amax` histories, fused Attention/Linear/RMSNorm/MoE blocks, and TP/CP/EP collective overlap across **FP8**, **MXFP8**, and Blackwell **NVFP4**:

```python
import jax
import jax.numpy as jnp
import transformer_engine.jax as te
from transformer_engine.common import recipe

fp8_recipe = recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID, amax_history_len=16, amax_compute_algo="max")

with te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe):
  # Use te.flax.DenseGeneral / TransformerLayer or te.dense inside @jax.jit / Flax workflows
  y = te.dense(x, kernel, bias=None)
```

- **When to pick `TransformerEngine` vs. `Qwix` vs. `Tokamax`**: Use **`TransformerEngine`** for GPU-specific FP8/MXFP8/NVFP4 Transformer/MoE training with hardware-tuned recipe/amax state and NCCL comm overlap; use **`Qwix`** for non-intrusive regex model-surgery quantization across **both Cloud TPUs and GPUs** (PTQ/QAT/QT/QLoRA/ODML); use **`Tokamax`** for drop-in Pallas/Mosaic TPU & GPU attention/MoE kernels.

---

## 3. Tokamax (`openxla/tokamax` `0.0.19+`, `openxla.org/tokamax`) & TPU Generation Tuning

Tokamax (`0.0.19+`, published docs at `https://openxla.org/tokamax/`) provides production-hardened JAX/Pallas kernels (plus PyTorch TPU APIs) with shared `ArgSpecs` workload catalogs (`xprof 2.24+` trace extraction), correctness tests, and autotuning.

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

### 3.3 Hardware & VMEM/CAE Targeting (`v5p`, `v6e`, `TPU7x` GA; `TPU 8t/8tx`, `TPU 8i/8i Max` Preview)

- **TPU `v5p` (GA)**: 8,960 chips/Pod over a 3D torus, 95 GiB usable (96 GiB physical) HBM, 4 SparseCores/chip, and FP8 support.
- **Ironwood (`TPU7x`, GA Mar 2026)**: First GA TPU with native **FP8 MXU** + hardware SR, 192 GB HBM, and 2 SparseCores (4 physical). Configure **`TP=2`** to saturate its dual-chiplet die-to-die interconnect alongside FSDP + EP + CP, **Tokamax** Splash Attention & Megablox GMM, and explicit **VMEM** pipelining. Follow **`AI-Hypercomputer/tpu-codesign`** (`fetch_jax_docs.py --source tpu-codesign-guide`): align dimensions to **256**, keep **FP8 block size >= 512**, and combine **LatentMoE + Large Shared Expert + Hybrid Attention**.
- **`TPU 8t` & `TPU 8tx` (2026 Preview / Coming Soon)**: **8t** scales 3D Torus Superpods (up to 9,600 chips / 2 PB HBM, 216 GB HBM, 128 MB VMEM, 12.6 PFLOPs native **FP4**, 6,528 GB/s HBM BW, **SparseCore** retained, **Virgo Network**, **TPUDirect RDMA/Storage**, Arm Axion). **8tx** (Nov 2026) adds hardware-isolated confidential computing with **5th Gen AMD EPYC** host CPUs.
- **`TPU 8i` & `TPU 8i Max` (2026 Preview / Coming Soon)**: **8i** uses **`Boardfly`** topology (1,152 chips/Pod, 288 GB HBM, **384 MB on-chip SRAM / VMEM**, 8,601 GB/s HBM BW, 10.1 PFLOPs FP4); **SparseCore is retired on 8i and replaced by the Collectives Acceleration Engine (CAE)** programmed via **Pallas/Mosaic**. **8i Max** (Nov 2026) packages dual 8i chips (**2x compute, 2x SRAM, 2x HBM bandwidth**) for ultra-long-context and multi-agent serving.

---

## 4. Qwix (`google/qwix` `0.1.10+`, Dec 2026) -- Regex Model-Surgery Quantization

Qwix intercepts `dot_general`, `einsum`, and `conv_general_dilated` using regex `QuantizationRule` paths without rewriting Flax NNX or Linen model code. When weights use `qwix.QArray`, **Tokamax automatically dispatches quantized kernels**.

### 4.1 Supported Capabilities & XLA `QtProvider` (QAT vs. QT) vs. ODML `FakeQuant`

- **Schemas**: Weight-only, Dynamic-Range (DRQ), and Static-Range Quantization (SRQ via `QuantStat` variables).
- **Numerics & Calibration**: Native `int4`, `int8`, `fp8`; emulated `int1`-`int7`, `nf4`; BF16 emulation presets (`DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3` and `_X4` in JAX `0.12.1+`); per-channel or sub-channel (`tiled_axes`); calibration via `absmax`, `minmax`, `rms`, `fixed`; algorithms **GPTQ**, **AWQ**, **SmoothQuant**; **KV-cache quantization** (`int8`, `fp8`, `int4`).
- **XLA QAT vs. XLA QT vs. ODML `FakeQuant` (Critical Distinction)**:
  - **XLA QAT (`qwix.QtProvider` with `bwd_qtype=None`)**: Executes **real low-precision integer/FP8 contractions** in the forward pass (`dot_general` / `conv`) while keeping backward gradients in float STE -- making XLA QAT faster and more memory-efficient in forward execution than fake quantization, and safely supporting `grad`/`vmap` (whereas raw `jax.lax.dot_general_ext` has no autodiff or `vmap` rules).
  - **XLA Quantized Training (`QT`, `qwix.QtProvider` with `qwix.QtRule(..., bwd_qtype="int8" | "fp8")`)**: Quantizes **both** forward and backward contractions (**replacing EOL `google/aqt` / `aqtp`** `DEPS-002`; pair backward quantization with **Stochastic Rounding**).
  - **Edge / ODML QAT (`qwix.OdmlQatProvider`)**: Inserts fusion-aware **`FakeQuant`** operations so `OdmlConversionProvider` prepares static-range graphs for **LiteRT** (`.tflite`). *(Note: `ai_edge_jax` shown in Qwix's internal-origin ODML doc is **NOT published on PyPI** [HTTP 404]; in OSS, export via `jax2tf -> SavedModel -> TFLiteConverter` + `litert-quantizer` / `LiteRT-CLI`, or use `jax.export -> IREE` for pure-JAX edge binaries.)*

### 4.2 Production Patterns (PTQ, XLA QAT/QT, QLoRA, ODML LiteRT)

```python
import jax
import qwix
from flax import nnx

# 1. Post-Training Quantization (PTQ) on Flax NNX without OOMing host/device
# Always pass `*model_inputs` (`sample_input`) for Flax NNX so Qwix intercepts contractions with fused
# quantized dot_general (never hand-roll QuantizedLinear classes that materialize `w_q.astype(dt) * scale` before einsum!):
rules = [qwix.QuantizationRule(module_path=".*", weight_qtype="int8", act_qtype="int8")]
ptq_model = qwix.quantize_model(nnx_model, qwix.PtqProvider(rules), sample_input)

# For huge checkpoints: build abstract template via jax.eval_shape, then quantize params directly
abs_ptq = jax.eval_shape(lambda: qwix.quantize_model(abs_nnx_model, qwix.PtqProvider(rules), sample_input))

# 2. XLA QAT (real quantized forward + float STE bwd) or full QT (quantized fwd + bwd)
qat_model = qwix.quantize_model(nnx_model, qwix.QtProvider(rules), sample_input)
qt_rules = [qwix.QtRule(module_path=".*", weight_qtype="fp8", act_qtype="fp8", bwd_qtype="fp8")]
qt_model = qwix.quantize_model(nnx_model, qwix.QtProvider(qt_rules), sample_input)

# 3. QLoRA (NF4 base weights + trainable LoRA adapters via model surgery)
lora_rules = [qwix.LoraRule(weight_qtype="nf4", rank=16, alpha=0.5)]
qlora_model = qwix.apply_lora_to_model(nnx_model, qwix.LoraProvider(lora_rules), sample_input)

# 4. Edge / ODML (FakeQuant QAT -> Static Conversion -> OSS LiteRT 2.5+ export)
odml_rules = [qwix.QuantizationRule(weight_qtype="int8", act_qtype="int8")]
odml_qat_model = qwix.quantize_model(nnx_model, qwix.OdmlQatProvider(odml_rules, strict=True), sample_input)
# After training, apply OdmlConversionProvider(odml_rules, params, quant_stats), then in OSS convert via
# jax2tf -> SavedModel -> TFLiteConverter / litert-quantizer (ai_edge_jax is internal-only and 404 on PyPI).
```

---

## 5. Stochastic Rounding (SR) & Streaming Precision Engineering

### 5.1 Why `O(N)` RTN Fails vs. `E[SR(x)] = x` (`O(sqrt(N))`)

Standard **Round-to-Nearest (RTN)** introduces systematic **`O(N)` rounding bias**: tiny gradient updates below half a ULP are consistently clipped to zero, causing `FP8`, `INT8`, `INT4`, `FP4`, or `NVFP4` training to stall. **Stochastic Rounding (SR)** probabilistically rounds values up or down in proportion to their distance from neighboring grid levels so **`E[SR(x)] = x`**, converting systematic bias into an unbiased **`O(sqrt(N))` random walk**.

### 5.2 Hardware & Framework Support

- **Cloud TPU MXUs**: Support native hardware SR (`INT4`, `INT8`, `FP8`), abstracted seamlessly through **Qwix**.
- **NVIDIA Blackwell (`GB200` / `A4X` VMs)**: Supports native **NVFP4** via the **`NVFP4BlockScaling`** recipe, which automatically applies SR in the backward pass alongside 16x16 Random Hadamard Transforms.

### 5.3 The 3 Production Rules for Stochastic Rounding

1. **Training Only (Use RTN for Inference)**: Never enable SR during serving or evaluation; always deploy deterministic **RTN** for reproducible outputs.
2. **Gradient-Norm Divergence Triage**: Inspect gradient norms on unstable low-precision runs — **vanishing gradient norms** signal RTN update clipping (enable SR); **exploding gradient norms** indicate another bug (learning rate, block scaling, or numerical instability).
3. **Deterministic Randomness (`jax.random.key`)**: Always seed SR globally using typed **`jax.random.key(seed)`** (never legacy `PRNGKey`) for repeatable training and exact checkpoint reproducibility.

```python
import jax

# Seed globally with typed PRNG keys for reproducible "deterministic randomness" under SR
sr_root_key = jax.random.key(42)
step_key, sr_root_key = jax.random.split(sr_root_key)
```

### 5.4 Continuous Real-Time Video & World-Model Streams

For continuous chunked real-time generation (where outputs feed autoregressively into future chunks), keep **native BF16** rather than FP8 to avoid **cross-chunk quantization error drift**, paired with **persistent XLA compilation caching** (`JAX_COMPILATION_CACHE_DIR`) for sub-minute restarts.
