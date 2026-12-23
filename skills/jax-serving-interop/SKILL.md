---
name: jax-serving-interop
description: >-
  Deploys JAX models to production and bridges PyTorch/Hugging Face workflows via
  jax.export (StableHLO), vLLM-JAX, SGLang-JAX, llm-d 1.1, TPU Sync, XLA Serving
  Engine (XSE, xla-saved-model), direct PJRT C API runtimes (C++/Rust/Go), Qwix
  ODML + LiteRT / LiteRT-LM (ML Drift), IREE, Safetensors via Orbax SafetensorsLayout,
  Bonsai, MaxText, EasyDeL, TorchTPU (torch_tpu), torchax, and Keras 3. Use for LLM,
  unary Python-free, or edge serving and post-Transformers-v5 interop. Do not use for
  stack audits (use jax-advisor), Shardy/shard_map (use jax-core-sharding), training
  loops (use jax-training-stack), or custom kernels/profiling (use jax-kernels-perf).
license: Apache-2.0
---

# JAX Export, Serving, Edge & PyTorch / HF Interop (2026)

Export portable **StableHLO** artifacts with `jax.export`, deploy Python-free server or edge runtimes across TPU, GPU, mobile, and Vulkan/Metal, orchestrate disaggregated TPU/GPU fleets, and bridge post-Transformers-v5 PyTorch models cleanly.

## 1. Critical Ecosystem Guardrails (Late 2026)

- **JetStream Archived & `vllm-jax` Migration**: `JetStream` became **read-only Feb 1, 2026** -- use **vLLM-JAX** (`vllm-project/tpu-inference` -> `vllm-project/vllm-jax`; active code/issues/`vllm-tpu>=0.35.0` remain in `tpu-inference` until complete), **SGLang-JAX**, or **`llm-d 1.1`**. PyTorch-native TPU serving is separate: **`vllm-project/vllm-torchtpu`** (`vllm-torchtpu`).
- **`transformers` v5 Dropped Flax & `torch_xla` Deprecated**: HF `transformers` v5 (Dec 2025) removed `Flax*`/`TF*` classes, and Cloud TPU deprecated **`PyTorch/XLA` (`torch_xla`)**. Load Safetensors into native JAX models, or run PyTorch on TPU via **`TorchTPU` OSS** (`pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu` for CPU `torch`; never mix public PyPI with private `--extra-index-url` registries), **`torchax`**, or **`vLLM-TorchTPU`**.
- **Use Top-Level `jax.export` (Never `jax.experimental.export` or Raw IR Archival)**: Use `jax.export` for **StableHLO** serialization (6-month backward / 3-week forward `jaxlib` compatibility; 5-year / 2-year for pure StableHLO bytecode). Never archive raw `jax.jit(f).lower(...).compiler_ir()`.
- **Retire `jax2tf -> TF Serving`, `ai-edge-torch`, & `ai-edge-quantizer`**: Replace legacy TF SavedModel server detours (`API-007` `INFO`) with **XLA Serving Engine (`XSE`, `openxla/xla-serving` + `xla-saved-model`)** or **Direct PJRT C API** binaries on servers, and **`jax.export` -> IREE** or **`jax2tf` + `litert-quantizer` / `LiteRT-CLI` -> LiteRT `2.5+` (`ML Drift` GPU)** on edge devices. PyPI `ai-edge-torch` is renamed to `litert-torch`, `ai-edge-quantizer` is renamed to `litert-quantizer`, and **`ai-edge-jax` is NOT published on PyPI** (`DEPS-002` 404).
- **Packaging Guardrail**: Pin individual packages (`jax>=0.12.2`, `orbax-checkpoint>=0.12.13`) instead of the frozen `jax-ai-stack==2025.10.28` metapackage. *(Note: `xla-saved-model 0.0.13` core allows `jax>=0.4.35`, while its `[test]` extra temporarily caps `jax<0.12.2` because `flax 0.12.12` imported a private JAX symbol removed in `0.12.2`.)* Never install retired/unmanaged `tpu-raiden-jax` or `tpu-raiden-torch` (supply-chain risk).

## 2. Export, Serving & Interop Decision Tree

```text
What are you exporting, deploying, or bridging?
 ├── Model Export & Python-Free / Fleet / Edge Serving
 │    ├── Autoregressive LLM / VLM (Continuous Batching, KV Cache)
 │    │    ├── Standard OpenAI/vLLM ecosystem + PagedAttention ──▶ vLLM-JAX (vllm-project/vllm-jax; active code in tpu-inference)
 │    │    ├── Radix Tree prefix caching / Qwen3 / DeepSeek ──────▶ SGLang-JAX (sgl-project/sglang-jax)
 │    │    ├── Unmodified PyTorch LLM weights/code on TPU ────────▶ vLLM-TorchTPU (vllm-project/vllm-torchtpu) / SGLang-TorchTPU
 │    │    ├── K8s Prefix Routing, E/P/D Split & RL Time-Slicing ─▶ llm-d 1.1 (llm-d/llm-d) + GKE Inference Gateway
 │    │    └── High-Speed TPU KV Tiering & RL Weight Sync ────────▶ TPU Sync (google/tpu-sync 0.1.1+, tpu-sync-jax/torch)
 │    ├── Portable MLIR IR / Cross-Compiler Archival ─────────────▶ jax.export -> StableHLO bytecode (VHLO)
 │    ├── Managed Server Unary (Batching, Multi-Host TPU/GPU) ────▶ XLA Serving Engine (XSE) + xla-saved-model (StableHLO + TensorStore)
 │    ├── Native Binary on Server TPU/CUDA (100% XLA/Pallas Parity)▶ Direct PJRT C API (AOT .pjrt or StableHLO; 100MB+ plugin OK)
 │    ├── Lightweight / Cross-Vendor GPU / Full-StableHLO Binary ─▶ jax.export (StableHLO) -> IREE (.vmfb / static C lib; Vulkan/Metal/ROCm/CPU)
 │    └── Mobile OS / Vendor NPU / Browser Delegate (INT4/INT8) ──▶ jax2tf -> TFLiteConverter + litert-quantizer / LiteRT-CLI -> LiteRT 2.5+ (ML Drift)
 └── PyTorch / Hugging Face Interop (Post-Transformers v5)
      ├── Research / hackable pure Flax NNX models ───────────────▶ Bonsai (jax-ml/bonsai) / Simply / Gemma + Safetensors
      ├── Production-scale pretraining/inference models ──────────▶ MaxText / MaxDiffusion + Safetensors
      ├── HF-style JAX/NNX training + serving suite ──────────────▶ EasyDeL (erfanzar/EasyDeL)
      ├── 100% PyTorch on TPU (replaces deprecated torch_xla) ────▶ TorchTPU OSS (google-pytorch/torch_tpu, TorchTitan, TorchRec)
      ├── Staged PyTorch-to-JAX porting (Visko pattern) ──────────▶ torchax (google/torchax) + XProf -> selective pure JAX
      └── Multi-backend portable models (JAX/Torch/TF) ───────────▶ Keras 3 + KerasHub (keras-hub 0.34+, KERAS_BACKEND=jax)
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

### 3.2 LLM Serving, `llm-d 1.1`, `TPU Sync` & TPU Targets

- **vLLM-JAX (`vllm-project/tpu-inference` -> `vllm-project/vllm-jax`, `vllm-tpu 0.35+`) & SGLang-JAX (`sgl-project/sglang-jax`)**: `vllm-jax` delivers Pallas Ragged Paged Attention (distinct from PyTorch-native **`vllm-project/vllm-torchtpu`**); `sglang-jax` adds Radix Tree KV prefix caching. Target GA Cloud TPUs (`v5e`, **`v5p`**, `v6e` Trillium, **`TPU7x` Ironwood**) as well as 2026 Preview 8th-gen SKUs (**`TPU 8i`** 288 GB HBM / 384 MB SRAM, **SparseCore retired and replaced by CAE**; **`TPU 8i Max`** dual-chip 8i; and **`TPU 8tx`** confidential 5th Gen AMD EPYC).
- **`llm-d 1.1` (`llm-d/llm-d` `v1.1.0`, CNCF Sandbox Dec 2026)**: Kubernetes control plane across GPUs and TPUs via vLLM/SGLang -- `GKE Inference Gateway` + `prefix-cache-aware-admitter` / `qos-contract` / `p2p-syncer`, upstream gRPC **`DisaggregatedSet`** `E/P/D` pools with graduated token-aware P/D autoscaling, Multi-Cluster Hub Routing, Agent Substrate / ThunderAgent, `llm-d-async-processor`, and cooperative RL time-slicing.
- **`TPU Sync` (`google/tpu-sync` `0.1.1+`)**: Native C++ KV-cache tiering (HBM <-> DRAM <-> SSD <-> Managed Lustre) and RL weight sync via lock-free `PJRT_RawBuffer` aliases outside XLA (`tpu-sync-jax`, `tpu-sync-torch`; `~200 GB/s bidirectional PCIe bandwidth`, actively validated on **Cloud TPU `v6e` and `TPU7x` only**). **Strict `jaxlib` ABI lock**: extension headers (`versions.bzl` up to `0.12.0`) must match the installed `jaxlib` or silent delayed memory corruption occurs at runtime. Never use retired/unmanaged `tpu-raiden-jax` / `tpu-raiden-torch` or mix public PyPI with private `--extra-index-url`.

### 3.3 Python-Free Server, Desktop & Edge Tradeoffs: XSE vs. Direct PJRT vs. IREE vs. LiteRT

Never default blindly to `Direct PJRT + LiteRT`; weigh runtime footprint, hardware targets, and StableHLO operator coverage across all four options:
- **XLA Serving Engine (`XSE`, `openxla/xla-serving` + `xla-saved-model`)**:
  - *Pros*: Prebuilt C++ PJRT server with dynamic batching, warmup, AOT compile, TensorStore/OCDBT weights, `CompositeProcessor`, built-in XProf on `--xprof_port=8888`, in-process **`xla-saved-model-runner`** (`ModelRunner`), direct C++ **`xla_serving::Interpreter`** embedding (`Interpreter::Create`, `RunAsyncWithMapReturn`), and multi-host TPU/GPU support. *Cons*: Heavy container footprint; not a lightweight client/edge library; static/short-step graphs rather than paged-KV LLM serving; exporter wheel newer than server image fails startup with `Orchestration: only mime type ... is supported, but got ...`; `0.0.13` `[test]` extra pins `jax<0.12.2` (`flax 0.12.12` private JAX symbol).
- **Direct PJRT C API (`pjrt_c_api.h` in C++/Rust/Go/C#/Swift/Zig)**:
  - *Pros*: Exact XLA parity with `jax.jit` across Cloud TPU, CUDA, ROCm, and CPU; preserves matching-platform `jaxlib`/Pallas/FFI custom calls; fast startup via AOT `.pjrt` or SKU-portable `PJRT_Client_Compile`. *Cons*: Bundles **100s of MB to multi-GB** PJRT/CUDA `.so` plugins (unsuitable for lightweight end-user PC/client downloads); no mobile NPU or consumer Vulkan/Metal GPU backend; requires explicit `PJRT_Client_Create` `preallocate=false`/`memory_fraction` (`must`), bounded headers + checked 64-bit byte-length arithmetic (`must`), donated-buffer lifecycle guards (`must`), pre-`dlopen` / `--check-artifacts` CPU CI validation, and native-vs-Python host-helper tests (`should`).
- **IREE (`iree-compile` -> `.vmfb` / static C lib + `iree-runtime` C API)**:
  - *Pros*: **Compiler-free pure-C runtime (sub-MB to a few MB)** -- orders of magnitude smaller than PJRT plugins; **MLIR/StableHLO-native** (cleanly compiles `lax.scan`/`while_loop`, FFT/STFT audio, dynamic shapes, and SciML `Diffrax` graphs that often fail `.tflite` conversion); **cross-vendor GPU & OS portability without CUDA** (`vulkan-spirv`, `metal-spirv`, AMD `rocm`/HIP, `cuda`, `llvm-cpu`, WebAssembly); supports `dlopen`-free static `.o`/`.a` or `EmitC` linking. *Cons*: No Cloud TPU backend; rejects opaque `jaxlib`/Pallas custom calls unless decomposed to pure StableHLO; lacks turnkey smartphone SoC NPU delegates compared to LiteRT; requires per-target `.vmfb` AOT builds.
- **LiteRT `2.5+` / LiteRT-LM (`ML Drift` + `litert-quantizer` + `LiteRT-CLI`)**:
  - *Pros*: Best turnkey mobile/browser ecosystem -- **`ML Drift`** unified GPU engine (OpenGL ES/OpenCL/Metal/WebGPU), smartphone vendor NPU delegates (Qualcomm, MediaTek, Google Tensor, Core ML), XNNPACK CPU, `LiteRT-LM` on-device LLM orchestration, `litert-quantizer` (`0.13+`), `LiteRT-CLI` (`litert verify` `.npz` parity), `ai-edge-model-explorer`, and **Google AI Edge Portal** device-farm benchmarking. *Cons*: **`ai-edge-jax` is NOT on PyPI** (OSS JAX->LiteRT bridges via `jax2tf -> SavedModel -> TFLiteConverter` or `litert-torch` `jax_bridge`), `.tflite` FlatBuffer lowering can fail on FFT/STFT, complex `scan`/`while_loop`, or SciML ops, and no TPU/multi-GPU server support.

## 4. Post-Transformers-v5 Interop Quick-Starts

### 4.1 Direct Safetensors Loading via Orbax v1 (`0.12.13+`)

```python
from orbax.checkpoint import v1 as ocp

# Supports F8_E8M0 block-scaled FP8 metadata and header-cached parallel streaming
with ocp.Context(checkpoint_layout=ocp.options.CheckpointLayout.SAFETENSORS):
  state = ocp.load("model.safetensors", abstract_sharded_state)
```

### 4.2 PyTorch on TPU: `TorchTPU` OSS (`torch_tpu`) vs. `torchax` (Visko Staged Porting)

- **`TorchTPU` OSS (`google-pytorch/torch_tpu`, `pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu` `0.3.0+`)**: Replaces deprecated **`torch_xla`** for 100% PyTorch (`torch.device("tpu")`, `eager` + `torch.compile`, `tpu_dist`) across `transformers` v5 (`device_map="tpu"`), `Diffusers`, `TorchTitan` + SimpleFSDP, `TorchRec`, `vLLM-TorchTPU`, `SGLang-TorchTPU`, `VeRL`, `Ray`, and Preview `tpu-agent-suite` (`--extra-index-url` pulls CPU `torch` instead of CUDA `torch`; never mix public PyPI with private `--extra-index-url`).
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
- **Linear / Dense**: PyTorch `(out, in)` vs. Flax NNX `(in, out)` -- **transpose `.T`**.
- **Convolutions**: PyTorch `NCHW` `(C_out, C_in, kH, kW)` vs. JAX/Flax `NHWC` `(kH, kW, C_in, C_out)` -- **transpose `(2, 3, 1, 0)`**.
- **Attention, RoPE & Real-Time Streaming**: Check fused `qkv_proj`, GQA order, split-half vs. interleaved RoPE, and RMSNorm `+1` offset; for **batch=1 continuous video/world-model streaming**, use **Ulysses context parallelism**, **native BF16** (avoiding cross-chunk FP8 drift), and **persistent XLA compilation caching**.
- **Python-Free Runtime Hardening & 3-Way Parity (`J-FFI-BOUNDARY`, `J-INVARIANT-TESTS`, `J-SINGLE-PATH`)**: Confine Direct PJRT / C++ / Rust / Go glue to buffer/status marshaling. **Must**: bound `.safetensors`/artifact header JSON size before heap allocation, compute tensor byte length (`prod(shape) * dtype_bytes`) with checked 64-bit multiplication, validate alignment/dtype tags, pass explicit `preallocate=false` or `memory_fraction` to `PJRT_Client_Create` (`XLA_PYTHON_CLIENT_PREALLOCATE` is Python-only), and never read donated buffers or unresolved `PJRT_Event`s. **Should**: parse CLI args/manifests/headers *before* `dlopen`ing PJRT plugins (or expose `--check-artifacts` for CPU CI), test pure-core host helpers against Python references (`ctest`/`cargo test`/`go test`), verify 3-way `jax.jit` <-> `jax.export` <-> native parity, and retire duplicate PyTorch wrappers (see [jax-engineering-principles.md](../jax-advisor/references/jax-engineering-principles.md)).
- **Retire Legacy Tooling**: Never deploy JetStream, `jax2tf -> TF Serving` on servers, deprecated `torch_xla`, archived `torchprime`, retired `tpu-raiden-jax`/`tpu-raiden-torch`, deprecated `ai-edge-torch` (`-> litert-torch`) / `ai-edge-quantizer` (`-> litert-quantizer`), or unpublished `ai-edge-jax`; never call `FlaxAutoModel` under `transformers>=5.0`; and never use deprecated `jax.experimental.export`.

## 6. Deep-Dive Reference Guides

- [export-stablehlo-pythonless.md](references/export-stablehlo-pythonless.md): **OpenXLA StableHLO** (5yr/2yr), **`jax.export`**, **XSE (`xla-saved-model`)**, **Direct PJRT C API**, **Language-Agnostic Python-Free Runtime Hardening & Testability Contract**, **LiteRT `2.5+` / LiteRT-LM + `ML Drift`** & **Google AI Edge Portal**, and **IREE**.
- [serving-architectures.md](references/serving-architectures.md): **vLLM-JAX** (`tpu-inference`), **SGLang-JAX**, **`TPU Sync`** (`0.1.1+`), **`llm-d 1.1`**, **XSE (`xla-saved-model`)**, **TPU7x GA vs. 8th-gen Preview** sizing, and legacy migration.
- [pytorch-hf-interop.md](references/pytorch-hf-interop.md): **Orbax `SafetensorsLayout` (`0.12.13+`)**, weight mapping & parity harness, **`TorchTPU` (`torch_tpu`) vs. `torchax` vs. Native JAX**, **Visko Staged Porting / Batch=1 streaming**, **Bonsai/MaxText/EasyDeL**, and **Keras 3**.
