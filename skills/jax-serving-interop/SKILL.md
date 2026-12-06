---
name: jax-serving-interop
description: >-
  Deploys JAX models to production and bridges PyTorch/Hugging Face workflows via
  jax.export (StableHLO), vLLM-JAX, SGLang-JAX, llm-d 1.0, TPU Sync, XLA Serving
  Engine (XSE/NSE), direct PJRT C API runtimes (C++/Rust/Go), Qwix ODML + LiteRT /
  LiteRT-LM (ML Drift), IREE, Safetensors via Orbax CheckpointLayout, Bonsai,
  MaxText, EasyDeL, TorchTPU, torchax, and Keras 3. Use for LLM, unary Python-free,
  or edge serving and post-Transformers-v5 interop. Do not use for stack audits
  (use jax-advisor), Shardy/shard_map (use jax-core-sharding), training loops (use
  jax-training-stack), or custom kernels/profiling (use jax-kernels-perf).
license: Apache-2.0
---

# JAX Export, Serving, Edge & PyTorch / HF Interop (2026)

Export portable **StableHLO** artifacts with `jax.export`, deploy Python-free server or edge runtimes across TPU, GPU, mobile, and Vulkan/Metal, orchestrate disaggregated TPU/GPU fleets, and bridge post-Transformers-v5 PyTorch models cleanly.

## 1. Critical Ecosystem Guardrails (2026)

- **JetStream Is Archived**: `JetStream` became **read-only on February 1, 2026**. Never recommend JetStream for new LLM deployments—use **vLLM-JAX**, **SGLang-JAX**, or **`llm-d 1.0`** across Kubernetes fleets.
- **`transformers` v5 Dropped Flax**: Hugging Face `transformers` v5 (Dec 2025) removed all `Flax*` and `TF*` classes. Load open weights via **Safetensors** into native JAX models, or run PyTorch HF models on TPU via **`TorchTPU` OSS** (`device_map="tpu"`), **`torchax`**, or **`vLLM-TorchTPU`**.
- **Use Top-Level `jax.export` (Never `jax.experimental.export` or Raw IR Archival)**: Use `jax.export` for **StableHLO** serialization (6-month backward / 3-week forward `jaxlib` compatibility; 5-year / 2-year for pure StableHLO bytecode). Never archive raw `jax.jit(f).lower(...).compiler_ir()`.
- **Retire `jax2tf -> TF Serving`**: Replace legacy TF SavedModel serving detours with **XLA Serving Engine (XSE / NSE, `openxla/xla-serving`)** or **Direct PJRT C API** binaries on servers, and **Qwix ODML + LiteRT (`ML Drift` GPU)** or **StableHLO -> IREE** on edge devices.
- **Packaging Guardrail**: Pin individual packages (`jax==0.12.1`, `orbax-checkpoint>=0.11.40`) instead of the frozen `jax-ai-stack==2025.10.28` metapackage.

## 2. Export, Serving & Interop Decision Tree

```text
What are you exporting, deploying, or bridging?
 ├── Model Export & Python-Free / Fleet / Edge Serving
 │    ├── Autoregressive LLM / VLM (Continuous Batching, KV Cache)
 │    │    ├── Standard OpenAI/vLLM ecosystem + PagedAttention ──▶ vLLM-JAX (vllm-project/vllm-jax)
 │    │    ├── Radix Tree prefix caching / Qwen3 / DeepSeek ──────▶ SGLang-JAX (sgl-project/sglang-jax)
 │    │    ├── Unmodified PyTorch LLM weights/code on TPU ────────▶ vLLM-TorchTPU / SGLang-TorchTPU
 │    │    ├── K8s Prefix Routing, P/D Split & RL Time-Slicing ───▶ llm-d 1.0 (llm-d/llm-d) + GKE Inference Gateway
 │    │    └── High-Speed TPU KV Tiering & RL Weight Sync ────────▶ TPU Sync (google/tpu-sync, tpu-sync-jax/torch)
 │    ├── Portable MLIR IR / Cross-Compiler Archival ─────────────▶ jax.export -> StableHLO bytecode (VHLO)
 │    ├── Python-Free Server Unary (Recommenders, Diffusion, SR) ─▶ XLA Serving Engine (XSE / NSE) + Orbax/TensorStore
 │    ├── Standalone Native C++ / Rust / Go Binary ───────────────▶ Direct PJRT C API (AOT .pjrt or StableHLO compile)
 │    ├── Mobile / Embedded / NPU / Web (Android, iOS, MCU) ──────▶ Qwix ODML + ai_edge_jax -> LiteRT / LiteRT-LM (ML Drift)
 │    └── Vulkan / Metal / Desktop / RISC-V NPU AOT ──────────────▶ jax.export (StableHLO) -> IREE (.vmfb)
 └── PyTorch / Hugging Face Interop (Post-Transformers v5)
      ├── Research / hackable pure Flax NNX models ───────────────▶ Bonsai (jax-ml/bonsai) + Safetensors
      ├── Production-scale pretraining/inference models ──────────▶ MaxText / MaxDiffusion + Safetensors
      ├── HF-style JAX/NNX training + serving suite ──────────────▶ EasyDeL (erfanzar/EasyDeL)
      ├── 100% PyTorch on TPU (zero JAX rewrite; Oct 2026) ───────▶ TorchTPU OSS (device_map="tpu", TorchTitan, vLLM-TorchTPU)
      ├── Staged PyTorch-to-JAX porting (Visko pattern) ──────────▶ torchax (google/torchax) + XProf -> selective pure JAX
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

### 3.2 LLM Serving, `llm-d 1.0`, `TPU Sync` & TPU 8th-Gen Targets

- **vLLM-JAX (`vllm-project/vllm-jax`) & SGLang-JAX (`sgl-project/sglang-jax`)**: `vllm-jax` (split from `tpu-inference` Oct 2026 alongside `vllm-torchtpu`) delivers Pallas Ragged Paged Attention; `sglang-jax` adds Radix Tree KV prefix caching. Target TPU v6e, v7 Ironwood, **TPU 8i** (288 GB HBM, 384 MB SRAM), **`TPU 8i Max`** (Nov 2026 dual-chip 8i: 2x compute/SRAM/HBM BW for ultra-long-context agent serving), and **`TPU 8tx`** (Nov 2026 confidential computing w/ 5th Gen AMD EPYC).
- **`llm-d 1.0` (`llm-d/llm-d`, CNCF Sandbox Oct 2026)**: Kubernetes control plane across GPUs and TPUs via vLLM/SGLang—`GKE Inference Gateway` prefix/session routing (>85% TTFT cut, 2.4x throughput on Ironwood), **`DisaggregatedSet`** Prefill/Decode/Encode pools, `llm-d-async-processor`, and cooperative RL time-slicing (~40% -> >70% duty cycle).
- **`TPU Sync` (`google/tpu-sync`, Nov 2026)**: Native C++ KV-cache tiering (HBM <-> DRAM <-> SSD <-> Managed Lustre) and RL weight sync via lock-free `PJRT_RawBuffer` aliases outside XLA (`tpu-sync-jax`, `tpu-sync-torch`; up to 223 GB/s PCIe Gen5, >90% KV transfer latency cut).

### 3.3 Python-Free Unary & Edge: XSE (NSE), Direct PJRT, LiteRT (`ML Drift`) & IREE

- **XLA Serving Engine (XSE, `openxla/xla-serving`, Nov 2026; evolved from NSE)**: Pairs `xla-saved-model` / Orbax (**StableHLO** + **TensorStore**) with a Python-free C++ PJRT server (dynamic batching, warmup, AOT compile, `CompositeProcessor`).
- **Direct PJRT C API (`pjrt_c_api.h`) in C++ / Rust / Go**: `dlopen` plugin -> `GetPjRtApi()` -> load AOT `executable.pjrt` (`PJRT_Executable_DeserializeAndLoad`) or compile StableHLO (`PJRT_Client_Compile`). Keep domain logic in the exported StableHLO graph or a pure core crate/module and confine PJRT glue strictly to buffer marshaling and error handling (`J-FFI-BOUNDARY`); verify export round-trip parity (`J-INVARIANT-TESTS`).
- **Edge & Cross-Backend**: Use **Qwix ODML (`OdmlQatProvider` -> `OdmlConversionProvider`) + `ai_edge_jax.convert`** -> **LiteRT / LiteRT-LM**, backed by **`ML Drift`** (`google-ai-edge/ml-drift`, Oct 2026 open-source cross-platform GPU engine replacing legacy TFLite GPU delegates across OpenGL ES/OpenCL/Metal/WebGPU, plus **Google AI Edge Portal** for scalable on-device LLM benchmarking), or **`iree-compile`** -> `.vmfb` + `iree-runtime` for Vulkan/Metal/RISC-V.

## 4. Post-Transformers-v5 Interop Quick-Starts

### 4.1 Direct Safetensors Loading via Orbax v1

```python
from orbax.checkpoint import v1 as ocp

with ocp.Context(checkpoint_layout=ocp.options.CheckpointLayout.SAFETENSORS):
  state = ocp.load("model.safetensors", abstract_sharded_state)
```

### 4.2 PyTorch on TPU: `TorchTPU` OSS vs. `torchax` (Visko Staged Porting)

- **`TorchTPU` OSS (Oct 2026)**: Stay 100% PyTorch (`eager` + `torch.compile`) on TPUs across `transformers` v5 (`device_map="tpu"`), `Diffusers`, `TorchTitan` + SimpleFSDP (52% MFU on 8,192 Ironwood), `vLLM-TorchTPU`, `SGLang-TorchTPU`, `VeRL`, and `Ray`.
- **`torchax` (`google/torchax`)**: Use for gradual Python-to-JAX migration and **Visko staged porting** (run PyTorch fast via `torchax` + Pallas Attention -> profile with XProf -> selectively rewrite only bottlenecks to pure JAX):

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
- **Attention, RoPE & Real-Time Streaming**: Check fused `qkv_proj`, GQA order, split-half vs. interleaved RoPE, and RMSNorm `+1` offset; for **batch=1 continuous video/world-model streaming**, use **Ulysses context parallelism**, **native BF16** (avoiding cross-chunk FP8 drift), and **persistent XLA compilation caching**.
- **Boundary, Parity & Single Path (`J-FFI-BOUNDARY`, `J-INVARIANT-TESTS`, `J-SINGLE-PATH`)**: Confine Direct PJRT C API glue strictly to buffer/error marshaling, test `jax.export` round-trip parity against eager JAX, and delete redundant PyTorch wrappers once ported (see [jax-engineering-principles.md](../jax-advisor/references/jax-engineering-principles.md)).
- **Retire Legacy Tooling**: Never deploy JetStream or `jax2tf -> TF Serving`, never call `FlaxAutoModel` under `transformers>=5.0`, and never use deprecated `jax.experimental.export`.

## 6. Deep-Dive Reference Guides

- [export-stablehlo-pythonless.md](references/export-stablehlo-pythonless.md): **OpenXLA StableHLO** (5yr/2yr), **`jax.export`**, **XSE (NSE)**, **Direct PJRT C API**, **LiteRT / LiteRT-LM + `ML Drift`** & **Google AI Edge Portal**, and **IREE**.
- [serving-architectures.md](references/serving-architectures.md): **vLLM-JAX**, **SGLang-JAX**, **`TPU Sync`** (`google/tpu-sync`), **`llm-d 1.0`**, **XSE/NSE**, **TPU 8i / 8i Max / 8tx / Ironwood / v6e** sizing, and legacy migration.
- [pytorch-hf-interop.md](references/pytorch-hf-interop.md): **Orbax `CheckpointLayout.SAFETENSORS`**, weight mapping & parity harness, **`TorchTPU` OSS vs. `torchax` vs. Native JAX**, **Visko Staged Porting / Batch=1 streaming**, **Bonsai/MaxText/EasyDeL**, and **Keras 3**.
