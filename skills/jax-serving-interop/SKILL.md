---
name: jax-serving-interop
description: >-
  Deploys JAX models to production and bridges PyTorch/Hugging Face workflows via
  jax.export (StableHLO), vLLM-JAX, SGLang-JAX, XLA Serving Engine (XSE/NSE),
  direct PJRT C API runtimes (C++/Rust/Go), Qwix ODML + LiteRT/LiteRT-LM, IREE,
  Safetensors via Orbax CheckpointLayout, Bonsai, MaxText, EasyDeL, torchax, and
  Keras 3. Use for LLM, unary Python-free, or edge serving and post-Transformers-v5
  weight loading. Do not use for stack audits (use jax-advisor), Shardy/shard_map
  (use jax-core-sharding), training loops (use jax-training-stack), or custom
  kernels/profiling (use jax-kernels-perf).
license: Apache-2.0
---

# JAX Export, Serving, Edge & PyTorch / HF Interop (2026)

Export portable **StableHLO** artifacts with `jax.export`, deploy Python-free server or edge runtimes across TPU, GPU, mobile, and Vulkan/Metal, and handle post-Transformers-v5, post-JetStream model interoperability cleanly.

## 1. Critical Ecosystem Guardrails (2026)

- **JetStream Is Archived**: `JetStream` became **read-only on February 1, 2026**. Never recommend JetStream for new LLM deployments—use **vLLM-JAX** or **SGLang-JAX**.
- **`transformers` v5 Dropped Flax**: Hugging Face `transformers` v5 (December 2025) removed all `Flax*` (`FlaxAutoModel`, etc.) and `TF*` classes. Load open weights directly via **Safetensors** into native JAX models or run PyTorch HF definitions with **`torchax`** / **`vllm-torchtpu`**.
- **Use Top-Level `jax.export` (Never `jax.experimental.export` or Raw IR Archival)**: Use `jax.export` for **StableHLO** serialization (6-month backward / 3-week forward `jaxlib` compatibility; 5-year / 2-year for pure StableHLO bytecode). Never archive raw `jax.jit(f).lower(...).compiler_ir()`.
- **Retire `jax2tf -> TF Serving`**: Replace legacy TensorFlow SavedModel serving detours with **XLA Serving Engine (XSE / NSE, `openxla/xla-serving`)** or **Direct PJRT C API** binaries on servers, and **Qwix ODML + LiteRT** or **StableHLO -> IREE** on edge devices.
- **Packaging Guardrail**: Pin individual packages (`jax==0.12.1`, `orbax-checkpoint>=0.11.40`) instead of the frozen `jax-ai-stack==2025.10.28` metapackage.

## 2. Export, Serving & Interop Decision Tree

```text
What are you exporting, deploying, or bridging?
 ├── Model Export & Python-Free / Edge Serving
 │    ├── Autoregressive LLM / VLM (Continuous Batching, KV Cache)
 │    │    ├── Standard OpenAI/vLLM ecosystem + PagedAttention ──▶ vLLM-JAX (vllm-project/vllm-jax)
 │    │    ├── Radix Tree prefix caching / Qwen3 / DeepSeek ──────▶ SGLang-JAX (sgl-project/sglang-jax)
 │    │    └── Unmodified PyTorch LLM weights/code on TPU ────────▶ vLLM-TorchTPU (vllm-project/vllm-torchtpu)
 │    ├── Portable MLIR IR / Cross-Compiler Archival ─────────────▶ jax.export -> StableHLO bytecode (VHLO)
 │    ├── Python-Free Server Unary (Recommenders, Diffusion, SR) ─▶ XLA Serving Engine (XSE / NSE) + Orbax/TensorStore
 │    ├── Standalone Native C++ / Rust / Go Binary ───────────────▶ Direct PJRT C API (AOT .pjrt or StableHLO compile)
 │    ├── Mobile / Embedded / NPU / Web (Android, iOS, MCU) ──────▶ Qwix ODML + ai_edge_jax -> LiteRT / LiteRT-LM
 │    └── Vulkan / Metal / Desktop / RISC-V NPU AOT ──────────────▶ jax.export (StableHLO) -> IREE (.vmfb)
 └── PyTorch / Hugging Face Interop (Post-Transformers v5)
      ├── Research / hackable pure Flax NNX models ───────────────▶ Bonsai (jax-ml/bonsai) + Safetensors
      ├── Production-scale pretraining/inference models ──────────▶ MaxText / MaxDiffusion + Safetensors
      ├── HF-style JAX/NNX training + serving suite ──────────────▶ EasyDeL (erfanzar/EasyDeL)
      ├── Minimal-edit PyTorch / HF execution on JAX/TPU ─────────▶ torchax (google/torchax)
      └── Multi-backend portable models (JAX/Torch/TF) ───────────▶ Keras 3 (KERAS_BACKEND=jax + keras.distribution)
```

## 3. Export & Production Serving Quick-Starts

### 3.1 Portable Export with `jax.export` & StableHLO

```python
import jax
import jax.numpy as jnp
from jax import export

b = export.symbolic_shape("b", constraints=["b >= 1"])[0]
exp = export.export(jax.jit(model_apply), platforms=("cpu", "cuda", "tpu"))(
    params_spec, jax.ShapeDtypeStruct((b, 224, 224, 3), jnp.float16)
)
vhlo_bytes = exp.mlir_module_serialized  # Portable StableHLO bytecode
blob = exp.serialize(vjp_order=0)        # Full Exported FlatBuffers bundle
```

### 3.2 LLM Serving: vLLM-JAX & SGLang-JAX

- **vLLM-JAX (`vllm-project/vllm-jax`)**: Split from `tpu-inference` in **October 2026** alongside `vllm-torchtpu`. Provides OpenAI-compatible HTTP/gRPC endpoints, Continuous Batching, and Pallas Ragged Paged Attention on TPU v6e, v7 Ironwood, and TPU 8i.
- **SGLang-JAX (`sgl-project/sglang-jax`)**: LMSYS-led native JAX/TPU engine with Radix Tree KV prefix sharing and multimodal support (`Wan 2.1/2.2`, `Qwen2.5-VL`).

### 3.3 Python-Free Unary & Native Serving: XSE (NSE), Direct PJRT, LiteRT & IREE

- **XLA Serving Engine (XSE, `openxla/xla-serving`, open-sourced Nov 2026; evolved from Neptune Serving Engine / NSE)**: Pairs `xla-saved-model` / Orbax Serialization (**StableHLO** + **TensorStore**) with a **Python-free C++ PJRT server** featuring dynamic batching, warmup, AOT compilation, and `CompositeProcessor` host pre/post-processing.
- **Direct PJRT C API (`pjrt_c_api.h`) in C++ / Rust / Go**: `dlopen` `xla_cuda_plugin.so` / CPU / `libtpu.so` -> `GetPjRtApi()` -> either load AOT `executable.pjrt` via `PJRT_Executable_DeserializeAndLoad` (ms startup, hardware-pinned) or compile portable StableHLO via `PJRT_Client_Compile`.
- **Edge & Cross-Backend**: Use **Qwix ODML (`OdmlQatProvider` -> `OdmlConversionProvider`) + `ai_edge_jax.convert`** -> **LiteRT / LiteRT-LM** (`.tflite` for mobile/NPU/Web), or **`iree-compile`** lowering `jax.export` StableHLO -> `.vmfb` + C **`iree-runtime`** for Vulkan, Metal, and embedded/RISC-V targets.

## 4. Post-Transformers-v5 Interop Quick-Starts

### 4.1 Direct Safetensors Loading via Orbax v1

```python
from orbax.checkpoint import v1 as ocp

with ocp.Context(checkpoint_layout=ocp.options.CheckpointLayout.SAFETENSORS):
  state = ocp.load("model.safetensors", abstract_sharded_state)
```

### 4.2 Minimal-Edit PyTorch on JAX/TPU (`torchax`)

```python
import torch, torchax
from torchax.interop import JittableModule

torchax.enable_globally()
jitted_model = JittableModule(build_pytorch_model().to("jax"))
out = jitted_model(torch.randn(4, 128, device="jax"))
```

## 5. Weight Mapping & Serving Anti-Pattern Checklist

Verify converted PyTorch/Safetensors weights with golden-batch parity (`max_abs_diff`, `cosine_similarity`, top-1 match):
- **Linear / Dense**: PyTorch `(out, in)` vs. Flax NNX `(in, out)` — **transpose `.T`**.
- **Convolutions**: PyTorch `NCHW` `(C_out, C_in, kH, kW)` vs. JAX/Flax `NHWC` `(kH, kW, C_in, C_out)` — **transpose `(2, 3, 1, 0)`**.
- **Attention QKV & RoPE**: Check fused `qkv_proj` vs. split `q/k/v`, GQA broadcast order, and **split-half vs. interleaved RoPE**; check RMSNorm `+1` offset (Gemma vs. Llama) and tied embedding transposition.
- **Never deploy JetStream or `jax2tf -> TF Serving`** for new services; never call `FlaxAutoModel` under `transformers>=5.0`; never use deprecated `jax.experimental.export`.

## 6. Deep-Dive Reference Guides

- [export-stablehlo-pythonless.md](references/export-stablehlo-pythonless.md): **OpenXLA StableHLO** guarantees (5yr/2yr), **`jax.export`** polymorphism & `jaxlib` windows (6mo/3wk), **XLA Serving Engine (XSE/NSE)**, **Direct PJRT C API** (C++/Rust/Go AOT & StableHLO), **LiteRT/LiteRT-LM**, and **IREE**.
- [serving-architectures.md](references/serving-architectures.md): **vLLM-JAX** vs **SGLang-JAX**, **XSE/NSE**, **Qwix ODML + LiteRT**, TPU **8i / Ironwood / v6e** sizing, and **JetStream / `jax2tf` migration**.
- [pytorch-hf-interop.md](references/pytorch-hf-interop.md): Post-Transformers-v5 playbook — **Orbax `options.CheckpointLayout.SAFETENSORS`**, PyTorch->JAX weight mapping & parity harness, **Bonsai**, **MaxText**, **EasyDeL**, **`torchax`**, and **Keras 3**.
