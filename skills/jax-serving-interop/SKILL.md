---
name: jax-serving-interop
description: >-
  Deploys JAX models to production and bridges PyTorch or Hugging Face
  workflows via vLLM-JAX, SGLang-JAX, Orbax Serialization with Neptune Serving
  Engine (NSE), Qwix ODML + LiteRT, Safetensors via Orbax CheckpointLayout,
  Bonsai, MaxText, EasyDeL, torchax, and Keras 3. Use for LLM, unary, or edge
  serving and post-Transformers-v5 weight loading. Do not use for stack audits
  (use jax-advisor), Shardy/shard_map (use jax-core-sharding), training loops
  (use jax-training-stack), or custom kernels/profiling (use jax-kernels-perf).
license: Apache-2.0
---

# JAX Production Serving & PyTorch / HF Interop (2026)

Deploy JAX models across TPU, GPU, and edge targets while navigating the post-Transformers-v5, post-JetStream ecosystem cleanly.

## 1. Critical Ecosystem Guardrails (2026)

- **JetStream Is Archived**: `JetStream` became **read-only on February 1, 2026**. Never recommend JetStream for new LLM deployments—use **vLLM-JAX** or **SGLang-JAX**.
- **`transformers` v5 Dropped Flax**: Hugging Face `transformers` v5 (December 2025) removed all `Flax*` (`FlaxAutoModel`, etc.) and `TF*` classes. Load open weights directly via **Safetensors** into native JAX models or run PyTorch HF definitions with **`torchax`** / **`vllm-torchtpu`**.
- **Retire `jax2tf -> TF Serving`**: Replace legacy TensorFlow SavedModel serving detours with **Orbax Serialization + Neptune Serving Engine (NSE)** on servers and **Qwix ODML + LiteRT** on edge devices.
- **Packaging Guardrail**: Pin individual packages (`jax==0.12.1`, `orbax-checkpoint>=0.11.40`) instead of the frozen `jax-ai-stack==2025.10.28` metapackage.

## 2. Serving & Interop Decision Tree

```text
What are you deploying or bridging?
 ├── Production Serving
 │    ├── Autoregressive LLM / VLM (Continuous Batching, KV Cache)
 │    │    ├── Standard OpenAI/vLLM ecosystem + PagedAttention ──▶ vLLM-JAX (vllm-project/vllm-jax)
 │    │    ├── Radix Tree prefix caching / Qwen3 / DeepSeek ──────▶ SGLang-JAX (sgl-project/sglang-jax)
 │    │    └── Unmodified PyTorch LLM weights/code on TPU ────────▶ vLLM-TorchTPU (vllm-project/vllm-torchtpu)
 │    ├── Non-LLM / Unary (Recommenders, Diffusion, Vision, SR) ──▶ Orbax Serialization (StableHLO+TensorStore) + NSE
 │    └── Mobile / Embedded / Edge (Android, iOS, MCU) ───────────▶ Qwix ODML + ai_edge_jax -> LiteRT (.tflite)
 └── PyTorch / Hugging Face Interop (Post-Transformers v5)
      ├── Research / hackable pure Flax NNX models ───────────────▶ Bonsai (jax-ml/bonsai) + Safetensors
      ├── Production-scale pretraining/inference models ──────────▶ MaxText / MaxDiffusion + Safetensors
      ├── HF-style JAX/NNX training + serving suite ──────────────▶ EasyDeL (erfanzar/EasyDeL)
      ├── Minimal-edit PyTorch / HF execution on JAX/TPU ─────────▶ torchax (google/torchax)
      └── Multi-backend portable models (JAX/Torch/TF) ───────────▶ Keras 3 (KERAS_BACKEND=jax + keras.distribution)
```

## 3. Production Serving Quick-Starts

### 3.1 LLM Serving: vLLM-JAX & SGLang-JAX

- **vLLM-JAX (`vllm-project/vllm-jax`)**: Reorganized from `tpu-inference` in **October 2026** into `vllm-jax` (JAX models) and `vllm-torchtpu` (PyTorch models). Uses standard vLLM CLI/OpenAI API, Continuous Batching, PagedAttention, and Pallas Ragged Paged Attention (`batched_ragged_paged_attention`) on TPU v6e, v7 Ironwood, and TPU 8i.
- **SGLang-JAX (`sgl-project/sglang-jax`)**: LMSYS-led native JAX/TPU engine featuring Radix Tree KV-cache prefix sharing (ideal for multi-turn/agentic prompts), FlashAttention, Tensor Parallelism, and multimodal support (`Wan 2.1/2.2`, `Qwen2.5-VL`).

```bash
# Serve via vLLM-JAX with standard OpenAI-compatible HTTP endpoint
uv pip install vllm-tpu
vllm serve "meta-llama/Llama-3.1-8B" --tensor_parallel_size=4 --max-model-len=4096
```

### 3.2 Non-LLM / Unary Serving: Orbax Serialization + NSE

For recommenders, diffusion (`MaxDiffusion`), vision, and super-resolution, serialize the compiled graph as **StableHLO** (`jax.export` / `orbax.export`) and weights in **TensorStore**. **Neptune Serving Engine (NSE)** runs the artifact as a Python-free **C++ binary** over **PJRT**, providing fast parallel weight loading, concurrent built-in batching, multi-version hosting, and single/multi-host TPU or GPU serving.

### 3.3 Edge Serving: Qwix ODML + LiteRT

Run `qwix.OdmlQatProvider(rules, strict=True)` -> `qwix.OdmlConversionProvider(rules, params, quant_stats)` -> `ai_edge_jax.convert(..., _litert_converter_flags={"_experimental_strict_qdq": True})` to export full-integer `.tflite` models for LiteRT.

## 4. Post-Transformers-v5 Interop Quick-Starts

### 4.1 Direct Safetensors Loading via Orbax v1

Use `orbax.checkpoint.v1` (`ocp`) with `ocp.options.CheckpointLayout.SAFETENSORS` (including async loading `load_pytree_async` in `0.11.40+`) to map Safetensors directly onto sharded `jax.ShapeDtypeStruct` targets:

```python
from orbax.checkpoint import v1 as ocp

with ocp.Context(checkpoint_layout=ocp.options.CheckpointLayout.SAFETENSORS):
  state = ocp.load("model.safetensors", abstract_sharded_state)
```

### 4.2 Minimal-Edit PyTorch on JAX/TPU (`torchax`) & Keras 3

```python
import torch
import torchax
from torchax.interop import JittableModule

# Run existing PyTorch / HF modules on TPU/GPU via JAX arrays (__torch_dispatch__)
torchax.enable_globally()
model = build_pytorch_model().to("jax")
jitted_model = JittableModule(model)
out = jitted_model(torch.randn(4, 128, device="jax"))
```

## 5. Weight Mapping & Serving Anti-Pattern Checklist

When converting PyTorch / Safetensors weights to Flax NNX / JAX, verify every tensor with a deterministic golden-batch parity test (`max_abs_diff`, `cosine_similarity`, top-1 token match):
- **Linear / Dense kernels**: PyTorch stores `(out_features, in_features)`; Flax NNX stores `(in_features, out_features)` — **transpose `.T`**.
- **Convolutions**: PyTorch uses `NCHW` `(C_out, C_in, kH, kW)`; JAX/Flax uses `NHWC` `(kH, kW, C_in, C_out)` — **transpose `(2, 3, 1, 0)`**.
- **Attention QKV & RoPE**: Check fused `qkv_proj` vs split `q`/`k`/`v`, GQA `num_kv_heads` broadcast order, and **split-half vs. interleaved RoPE** (Llama/HF split-half vs. DeepSeek/RoFormer even-odd pairs).
- **Norms & Tied Heads**: Verify RMSNorm `+1` offset (Gemma vs. Llama) and untied vs. tied embedding transposition (`(vocab, hidden)` vs. `(hidden, vocab)`).
- **Never deploy JetStream or `jax2tf -> TF Serving`** for new services; never call `FlaxAutoModel` under `transformers>=5.0`.

## 6. Deep-Dive Reference Guides

- [serving-architectures.md](references/serving-architectures.md): **vLLM-JAX** vs **SGLang-JAX**, **Orbax Serialization + NSE**, **Qwix ODML + LiteRT**, TPU **8i / Ironwood / v6e** sizing, and **JetStream / `jax2tf` migration**.
- [pytorch-hf-interop.md](references/pytorch-hf-interop.md): Post-Transformers-v5 playbook — **Orbax `options.CheckpointLayout.SAFETENSORS`**, PyTorch->JAX weight mapping & parity harness, **Bonsai**, **MaxText**, **EasyDeL**, **`torchax`**, and **Keras 3**.
