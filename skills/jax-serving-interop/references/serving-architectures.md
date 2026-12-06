# Production Serving Architectures for JAX (2026)

Choose the serving runtime that matches workload control flow (autoregressive token loops vs. unary forward passes vs. edge constraints) and target accelerator generation.

---

## 1. Serving Runtime Selection Matrix

| Workload Profile | Recommended Runtime | Model Format / State | Key Advantages |
| :--- | :--- | :--- | :--- |
| **LLM / VLM Serving (OpenAI API, PagedAttention)** | **vLLM-JAX** (`vllm-project/vllm-jax`) | JAX (`MaxText` / `Bonsai` / Safetensors) | Continuous batching, Pallas Ragged Paged Attention, GKE TPU recipes |
| **LLM / VLM Serving (Multi-turn prefix sharing, MoE)** | **SGLang-JAX** (`sgl-project/sglang-jax`) | Native JAX/TPU (`Qwen3`, `DeepSeek`, `Gemma`) | Radix Tree KV cache, FlashAttention, TP, multimodal (`Wan`, `Qwen-VL`) |
| **PyTorch LLM on Cloud TPU (Unmodified model)** | **vLLM-TorchTPU** (`vllm-project/vllm-torchtpu`) | PyTorch HF model + Safetensors | Zero JAX rewrite; shares TPU lowering ecosystem with `vllm-jax` |
| **Non-LLM / Unary Server (Recommenders, Diffusion, Vision)** | **XLA Serving Engine (`XSE`, `openxla/xla-serving`; formerly NSE) + Orbax** | **StableHLO** (`xla-saved-model`) + **TensorStore** weights | Python-free C++ PJRT binary, fast parallel loading, dynamic batching, AOT |
| **Standalone Native Binary (C++ / Rust / Go)** | **Direct PJRT C API (`pjrt_c_api.h`)** | **AOT `.pjrt`** or **StableHLO** (`PJRT_Client_Compile`) | Zero Python/serving framework; ms AOT deserialize or portable StableHLO |
| **Mobile / Edge / NPU / Web** | **Qwix ODML + `ai_edge_jax` -> LiteRT / LiteRT-LM** | Full-integer `.tflite` flatbuffer | Static-range QAT, hardware NPU/DSP/WebGPU delegates, on-device KV cache |
| **Vulkan / Metal / Embedded / RISC-V** | **`jax.export` (StableHLO) -> IREE (`iree-compile`)** | `.vmfb` + C `iree-runtime` | Tiny C VM/HAL runtime where XLA/PJRT plugins are not available |

> **Retired Runtimes (Do NOT Use)**: **JetStream** was archived read-only on **February 1, 2026** (`vllm-jax` / `sglang-jax` replace it). **`jax2tf -> TF Serving`** is deprecated in favor of **XSE (NSE) + Orbax Serialization** or **Direct PJRT C API** (server) and **Qwix ODML + LiteRT** or **IREE** (edge). See [export-stablehlo-pythonless.md](export-stablehlo-pythonless.md) for deep `jax.export`, StableHLO, PJRT C API, and IREE workflows.

---

## 2. LLM Production Serving on TPU & Multi-Host

### 2.1 vLLM-JAX (`vllm-project/vllm-jax`)

In **October 2026**, `vllm-project/tpu-inference` reorganized into **`vllm-jax`** (dedicated to pure JAX models) and **`vllm-torchtpu`** (dedicated to PyTorch-native TPU serving):
- **Core Mechanisms**: Continuous batching scheduler, PagedAttention backed by **Pallas Ragged Paged Attention** (`batched_ragged_paged_attention` / Tokamax `batched_rpa`), Tensor Parallelism, Pipeline/Expert Parallelism, and standard vLLM OpenAI-compatible HTTP/gRPC endpoints + Prometheus telemetry.
- **Supported TPUs**: Cloud TPU v5e, **v6e (Trillium)**, **v7 Ironwood**, and **TPU 8i**.

```bash
# Install and verify vLLM-JAX on a TPU VM
uv pip install vllm-tpu
python3 -c '
import jax, vllm
from vllm.platforms import current_platform
print("vLLM:", vllm.__version__, "Platform:", current_platform.get_device_name())
print("Devices:", jax.devices())
'

# Launch OpenAI-compatible server with tensor parallelism
vllm serve "Qwen/Qwen3-32B" \
  --tensor_parallel_size=4 \
  --max-model-len=8192 \
  --download_dir=/tmp/hf_cache
```

### 2.2 SGLang-JAX (`sgl-project/sglang-jax`)

Engineered by LMSYS from the ground up in JAX for Cloud TPUs:
- **Radix Tree KV Cache**: Retains and reuses KV prefixes across multi-turn chats, system prompts, and agentic tool loops without recomputing prefill.
- **Architecture**: HTTP Server (OpenAI API) -> `TokenizerManager` -> `Scheduler` -> distributed `TP Worker`s (`Model Runner` executing Splash/FlashAttention + MoE ops) -> `DetokenizerManager`.
- **First-Class Models**: Qwen 2/3 & Qwen MoE, DeepSeek V2/V3, Gemma 2/3, Llama, GLM-4 MoE, Grok-2, plus multimodal **Wan 2.1 / Wan 2.2 T2V** and **Qwen2.5-VL**.

### 2.3 Quantized LLM Serving & TPU 8i / Ironwood Sizing

| Accelerator | Memory & Interconnect | Quantization Sweet Spot | Serving Role |
| :--- | :--- | :--- | :--- |
| **TPU v6e (Trillium)** | 32 GB HBM/chip; 2 SparseCores | **Qwix `int8` / `int4` weight-only** | Cost-efficient 8B–70B inference on 1–8 chips |
| **TPU v7 Ironwood (2025)** | 192 GB HBM/chip; **FP8** MXU; 2 SparseCores (4 physical) | **Qwix `fp8`** + FP8 KV cache + Tokamax MLA | Long-context & MoE serving (42.5 ExaFLOPS/Pod) |
| **TPU 8i (Apr 2026)** | **288 GB HBM**, **384 MB SRAM**, 19.2 Tbps interconnect; **FP4** | **FP4 / FP8** weights + compressed KV caches | Dedicated high-throughput agentic/MoE inference (~80% better perf/dollar vs. prior gen) |

Combine **Qwix PTQ** (`int8`, `fp8`, `int4`, plus KV-cache quantization) with **Tokamax** kernels (`batched_rpa`, `fused_moe`, `sparse_mla`) so quantized `QArray` weights dispatch directly to low-precision Pallas kernels.

---

## 3. Non-LLM / Unary & Python-Free Production Serving: XSE (NSE) + Orbax

For models without token-by-token KV-cache scheduling—such as **recommender systems (DLRM / SparseCore embeddings)**, **diffusion models (`MaxDiffusion`)**, **vision backbones**, and **super-resolution**—avoid running a Python server or converting through `jax2tf`.

### 3.1 XLA Serving Engine (`XSE`, `openxla/xla-serving`) & Orbax Serialization

1. **Orbax Serialization / `xla-saved-model`**:
   - Serializes the compiled JAX computation graph natively as **StableHLO** (via `jax.export` / `orbax.export`)—zero TensorFlow graph translation.
   - Stores model parameters in **TensorStore** (with OCDBT sharding for large models), enabling parallel, direct-to-device checkpoint loading.
2. **XLA Serving Engine (XSE, open-sourced Nov 2026; evolved from Neptune Serving Engine / NSE)**:
   - Deploys as a **Python-free C++ binary/container** executing directly on **PJRT** (single-host or multi-host TPU/GPU/CPU).
   - Provides built-in dynamic batching, model warmup, ahead-of-time compilation, `CompositeProcessor` host pre/post-processing, multi-version hot-swap, and low-jitter tail latency.
3. **Standalone Native Binaries via Direct PJRT C API**:
   - When embedding inference inside C++, Rust, or Go apps without a serving daemon, load the PJRT plugin via `dlopen` -> `GetPjRtApi()` -> either `PJRT_Executable_DeserializeAndLoad` (AOT `executable.pjrt`) or `PJRT_Client_Compile` (portable StableHLO bytecode). See [export-stablehlo-pythonless.md](export-stablehlo-pythonless.md).

```python
import jax
import jax.numpy as jnp
from orbax.export import ExportManager, JaxModule, ServingConfig
from orbax.export.constants import ExportModelType

# Wrap weights + inference fn into an Orbax Model (StableHLO + TensorStore)
jax_module = JaxModule(
    params=params,
    apply_fn=model_apply,
    input_polymorphic_shape="(b, 224, 224, 3)",
    input_polymorphic_shape_symbol_values={"b": (1, 4, 16)},
    export_version=ExportModelType.ORBAX_MODEL,
)
export_mgr = ExportManager(
    jax_module,
    serving_configs=[
        ServingConfig(
            signature_key="serving_default",
            input_signature=[jax.ShapeDtypeStruct((1, 224, 224, 3), jnp.bfloat16)],
        )
    ],
)
export_mgr.save("/tmp/orbax_serving_bundle")  # Consumed directly by XSE / NSE C++ binary
```

---

## 4. Edge & On-Device Deployment: Qwix ODML + LiteRT / LiteRT-LM & IREE

Edge runtimes (mobile CPUs, GPUs, NPUs) often lack floating-point matrix units and require **static-range integer quantization** across every operator, plus operator fusion (e.g., `matmul + add + relu`). For on-device LLMs, pair **LiteRT** with **LiteRT-LM** (KV cache, tokenization, streaming); for **Vulkan, Metal, or RISC-V/embedded** targets outside Google AI Edge, compile `jax.export` **StableHLO** via **IREE** (`iree-compile` -> `.vmfb`).

```python
import ai_edge_jax
import qwix
from flax import nnx

# 1. Train with fusion-aware ODML FakeQuant (strict=True catches unsupported ops early)
odml_rules = [qwix.QuantizationRule(weight_qtype="int8", act_qtype="int8")]
qat_model = qwix.quantize_model(nnx_model, qwix.OdmlQatProvider(odml_rules, strict=True), sample_in)
# ... run training loop to collect QuantStat activation ranges ...

# 2. Convert QAT state into static-range ODML conversion graph
params = nnx.to_pure_dict(nnx.state(qat_model, nnx.Param))
quant_stats = nnx.to_pure_dict(nnx.state(qat_model, qwix.QuantStat))
conv_model = qwix.quantize_model(
    nnx_model, qwix.OdmlConversionProvider(odml_rules, params, quant_stats), sample_in
)

# 3. Export full-integer LiteRT model via ai_edge_jax
graphdef, state = nnx.split(conv_model)
litert_model = ai_edge_jax.convert(
    lambda p, *args: nnx.merge(graphdef, p)(*args),
    state,
    (sample_in,),
    _litert_converter_flags={"_experimental_strict_qdq": True},
)
litert_model.export("/tmp/model_int8.tflite")
```

---

## 5. Legacy Serving Migration Playbook

| Legacy Pattern | 2026 Status | Migration Steps |
| :--- | :--- | :--- |
| **JetStream** | **Archived** (Feb 1, 2026, read-only) | Export weights to Safetensors or Orbax v1 -> launch on **`vllm-jax`** (OpenAI API / GKE TPU) or **`sglang-jax`** (Radix prefix caching). |
| **`jax2tf` -> TF Serving** | **Legacy detour** | Export StableHLO + TensorStore via `jax.export` / **Orbax Serialization** -> deploy on **XLA Serving Engine (XSE / NSE)** or **Direct PJRT C API** (server), or **Qwix ODML + LiteRT** / **IREE** (edge). |
| **Custom FastAPI + Python `jax.jit` server** | Prototype-only | Fine for internal demos; move to **vLLM-JAX / SGLang-JAX** (LLMs), **XSE (NSE)** (unary server), or **Direct PJRT C API** (embedded native binary) for GIL-free batching and low tail latency. |
