# JAX Export, StableHLO, Python-Free & Edge Inference (2026)

This guide covers ahead-of-time graph export from JAX into **OpenXLA StableHLO**, compatibility guarantees, Python-free server runtimes (**XLA Serving Engine / XSE** and **Direct PJRT C API** binaries), and on-device edge deployment (**Google LiteRT / LiteRT-LM with `ML Drift`** and **IREE**).

---

## 1. OpenXLA StableHLO Portability Layer

- **Docs & Repo**: [openxla.org/stablehlo](https://openxla.org/stablehlo) | [openxla/stablehlo](https://github.com/openxla/stablehlo)
- **Role**: Framework- and compiler-neutral MLIR opset (~100 fully specified operations with verifiers and shape/type inference) separating frontends (JAX, PyTorch, TensorFlow) from compilers and runtimes (XLA/PJRT, XSE, IREE, LiteRT/Google AI Edge).
- **Serialization & Dialects**:
  - **VHLO (`vhlo`) / MLIR Bytecode**: Versioned portable binary format used when archiving or shipping compiled artifacts across processes or toolchains.
  - **CHLO (`chlo`)**: Client HLO convenience ops decomposed into core StableHLO before serialization.
  - **Dynamism & Quantization**: Supports bounded/unbounded symbolic dimensions (`shape refinement` passes canonicalize dynamic graphs to static shapes at compile time), quantized integer ops, composite ops, and custom calls.
  - **Downstream Lowering & Verification**: Reference interpreter (C++ and Python APIs) plus upstream passes converting StableHLO to MLIR `linalg` or `tosa`.
- **StableHLO Compatibility Guarantees (Spec v1.0+)**:
  - **5 years backward compatibility**: Older `libStablehlo` portable artifacts retain semantics when deserialized by newer `libStablehlo` builds up to 5 years newer.
  - **2 years forward compatibility**: Newer artifacts run on older `libStablehlo` builds up to 2 years older (provided no newer opset features are used).

---

## 2. Exporting from JAX with `jax.export`

Use top-level **`jax.export`** (replacing deprecated `jax.experimental.export`). Export separates **staging/lowering to StableHLO** from **compiling/executing** on target hardware.

> **Never Bypass `jax.export` for Long-Term Storage**: Calling `jax.jit(f).lower(...).compiler_ir()` emits raw MLIR without StableHLO portable-artifact versioning or calling-convention metadata and carries **zero** cross-version compatibility guarantees.

### 2.1 Static, Shape-Polymorphic & Multi-Platform Export

```python
import jax
import jax.numpy as jnp
from jax import export
import numpy as np

@jax.jit
def model_forward(params, x):
    return x @ params["w"] + params["b"]

params_spec = {
    "w": jax.ShapeDtypeStruct((64, 32), jnp.float16),
    "b": jax.ShapeDtypeStruct((32,), jnp.float16),
}

# 1. Dynamic batch & spatial dimensions via shape polymorphism
scope = export.SymbolicScope()
(b, h) = export.symbolic_shape("b, h", constraints=["b >= 1", "h >= 8"], scope=scope)
x_spec = jax.ShapeDtypeStruct((b, h, 64), jnp.float16)

# 2. Multi-platform export (CPU, CUDA, ROCm, TPU) in one portable StableHLO artifact
exported: export.Exported = export.export(
    model_forward,
    platforms=("cpu", "cuda", "tpu"),
)(params_spec, x_spec)

# Inspect StableHLO assembly or extract VHLO portable bytecode
stablehlo_asm: str = exported.mlir_module()
vhlo_bytecode: bytes = exported.mlir_module_serialized

# 3. Serialize to FlatBuffers bytearray (optional reverse-mode AD via vjp_order)
blob: bytearray = exported.serialize(vjp_order=0)

# Later, in a separate process without model source code:
restored = export.deserialize(blob)
out = restored.call(real_params, np.zeros((4, 16, 64), dtype=np.float16))
```

### 2.2 Compatibility Rules: StableHLO vs. `jax.export`

While the underlying **StableHLO opset** guarantees **5yr backward / 2yr forward** compatibility, a full `jax.export.Exported` artifact may also contain **custom calls** referencing C++ kernels inside `jaxlib` (linear algebra, sharding annotations, Pallas kernels). Therefore:

| Layer | Backward Compat | Forward Compat | Key Flags & Escape Hatches |
| :--- | :--- | :--- | :--- |
| **Pure StableHLO Portable Bytecode** (`openxla/stablehlo`) | **5 years** | **2 years** | Use portable bytecode APIs; avoid unversioned custom calls for multi-year edge archives. |
| **`jax.export` Serialized Artifact** (`jaxlib` custom calls + metadata) | **6 months** (newer consumer `jaxlib`) | **3 weeks** (older consumer `jaxlib`) | Calling convention **v10** propagates Shardy partitioner metadata (`--jax_export_calling_convention_version`). |

- **Allowing custom calls / cross-platform compilation**:
  - `export.DisabledSafetyCheck.custom_call("my_target")` opts a specific custom call target into serialization.
  - `export.DisabledSafetyCheck.platform()` allows deserialization/compilation on a platform different from the export target.
  - Emergency overrides: `JAX_EXPORT_IGNORE_FORWARD_COMPATIBILITY=1` (opt into new custom calls immediately) or `JAX_EXPORT_DESERIALIZE_EXPIRED_VERSIONS=1` (temporary window for expired artifacts).
- **Device-polymorphic sharding**: `Exported` stores logical HLO shardings (`in_shardings_hlo`, `out_shardings_hlo`, `nr_devices`), enabling execution across different physical device sets of the **same device count**.

---

## 3. Python-Free Server & Native Binary Inference

Removing the Python interpreter eliminates GIL contention, startup overhead, and runtime packaging bloat for production services and standalone binaries.

### 3.1 XLA Serving Engine (`XSE`, `openxla/xla-serving`) & `xla-saved-model`

Open-sourced by Google in **November 2026**, **XLA Serving Engine (XSE)** (`openxla/xla-serving`) is an all-purpose **C++ inference runtime and packaging toolkit** for the OpenXLA ecosystem:
- **Pipeline**: Author/train in Python (JAX, Flax NNX, Keras 3, or `torchax`) -> package model graph (**StableHLO** via **`pip install xla-saved-model`**, `import xla_saved_model`, evolved from `orbax.export`), weights (**TensorStore** / OCDBT), serving config (`xla_saved_model.ServingConfig`), and optional pre/post-processors (`CompositeProcessor`) -> inspect/smoke-test locally with `xsm-cli` or in-process **`xla-saved-model-runner`** (`from xla_saved_model_runner import model_runner; model_runner.ModelRunner(...)`) -> serve via prebuilt **C++ XSE container binaries** (`us-docker.pkg.dev/xla-serving-engine/xla-serving/*`) over **PJRT** on CPU, GPU, or Cloud TPU, or embed **`xla_serving::Interpreter`** directly in C++ (`Interpreter::Create`, `RunWithMapReturn` / `RunAsyncWithMapReturn`).
- **Profiler, Version Skew & Packaging (`0.0.13`)**: Server exposes an embedded XProf profiler on `--xprof_port` (default `8888`). Keep exporter wheels and server containers in step: if the exporter wheel is newer than the server image, startup exits with `Orchestration: only mime type ... is supported, but got ...`. `xla-saved-model 0.0.13` core `dependencies` allow `jax>=0.4.35`, while its `[test]` extra temporarily pins `jax<0.12.2` / `jaxlib<0.12.2` because `flax 0.12.12` imported a private JAX symbol removed in `jax 0.12.2`.
- **Capabilities**: Dynamic request batching, model warmup, ahead-of-time (AOT) compilation, host pre/post-processing, multi-version model management, and single/multi-host TPU/GPU execution.
- **Best-Fit Scope**: High-QPS recommenders/ranking models, vision/multimodal encoders, diffusion (`MaxDiffusion`), image super-resolution, and fixed short-step decoders. *(For long-context autoregressive LLMs with paged KV caches, use **vLLM-JAX** or **SGLang-JAX**.)*

### 3.2 Direct PJRT C API Native Binaries (C++, Rust, Go)

When embedding JAX models directly inside an existing **C++, Rust, or Go** binary with **zero Python and zero serving framework dependencies**, target OpenXLA's stable **`pjrt_c_api.h` C ABI** directly:

1. **Load PJRT Plugin**: `dlopen("xla_cuda_plugin.so")` (or CPU / ROCm / `libtpu.so` plugin) and resolve `GetPjRtApi()`.
2. **Initialize Client**: Call `PJRT_Client_Create` to bind target devices.
3. **Load Program (Two Strategies)**:
   - **Strategy A -- AOT `executable.pjrt` (`PJRT_Executable_DeserializeAndLoad`)**: Export a pre-compiled `PJRT_Executable` binary alongside `metadata.json` (shapes, dtype, scale). Deserializes onto GPU/TPU in milliseconds with **zero runtime XLA compilation**, ideal for low-latency native CLIs/microservices pinned to a known target GPU/TPU SKU and plugin version.
   - **Strategy B -- Portable StableHLO (`PJRT_Client_Compile`)**: Feed `exported.mlir_module_serialized` (StableHLO bytecode) into `PJRT_Client_Compile` at startup (optionally caching the resulting `PJRT_Executable` locally). Portable across GPU architectures and driver/plugin updates while remaining 100% Python-free.
4. **Execute Zero-Copy / RAII Loops**: Transfer inputs via `PJRT_Client_BufferFromHostBuffer`, run `PJRT_LoadedExecutable_Execute` (preferring static tile/batch shapes + buffer reuse), and read results with `PJRT_Buffer_ToHostBuffer`.
- **FFI Boundary Discipline (`J-FFI-BOUNDARY`)**: Keep domain, preprocessing, and numerical logic inside the exported StableHLO/JAX graph or a pure core C++/Rust/Go library; confine Direct PJRT C API glue strictly to plugin lifecycle, buffer/layout marshaling, and `PJRT_Error` status translation.
- **Export Round-Trip Parity (`J-INVARIANT-TESTS`)**: Verify numerical parity (`allclose` / `max_abs_diff`) between eager/jitted JAX, `export.deserialize(...).call(...)`, and native binary outputs before deploying `.pjrt` or StableHLO artifacts (see [jax-engineering-principles.md](../../jax-advisor/references/jax-engineering-principles.md)).
- **Ecosystem Bindings**: Production C++/Rust PJRT runtimes (e.g., native super-resolution/vision engines) and **`gomlx/gopjrt`** for Go.

### 3.3 Language-Agnostic Python-Free Runtime Hardening & Testability Contract (C++ / Rust / Go)

Regardless of host language (**C++**, **Rust**, **Go**, **Swift/Kotlin**, **C#**, or **WebAssembly/JS**), every standalone Python-free runtime (**Direct PJRT**, **XSE**, **LiteRT / `ML Drift`**, or **IREE**) must enforce these native-runtime invariants (relocated from global Python rules to keep native boundary enforcement localized here and in `J-FFI-BOUNDARY`):

1. **Untrusted Artifact & `.safetensors` Header Hardening (`must`)**:
   - Bound header JSON byte length before heap allocation (reject headers exceeding an explicit maximum cap before reading/deserializing).
   - Compute expected tensor byte length (`prod(shape) * dtype_bytes`) using **checked 64-bit integer multiplication** to prevent integer overflow wraparound before validating `0 <= data_offsets[0] <= data_offsets[1] <= payload_bytes`.
   - Validate pointer alignment before `mmap` / zero-copy `PJRT_Client_BufferFromHostBuffer`, and verify explicit dtype/scale tags (`BF16`, `F16`, `F32`, `F8_E4M3FN`, `F8_E8M0`, `I8`, `I32`).
2. **Explicit Accelerator Memory & Donated-Buffer Lifecycle (`must`)**:
   - `XLA_PYTHON_CLIENT_PREALLOCATE=false` applies only to Python `jaxlib`. Native Direct PJRT binaries **must** pass explicit `PJRT_NamedValue` `create_options` (e.g., `preallocate=false`, bounded `memory_fraction`, or explicit `allocator`) to `PJRT_Client_Create` so co-located services and `pytest` cross-runtime parity harnesses do not OOM.
   - Never read or reuse host/device buffers donated to `PJRT_LoadedExecutable_Execute` or before completion `PJRT_Event`s resolve.
3. **Graph-First Math vs. Plugin-Free Pure-Core Host Helpers (`should`, `J-FFI-BOUNDARY`, `J-SINGLE-PATH`)**:
   - Prefer baking deterministic tensor pre/post-processing (e.g., input normalization, positional ID computation, sampling/Top-K filtering, or static padded reductions) directly into the **`jax.export` StableHLO graph** (or **XSE `CompositeProcessor`**) to eliminate cross-language re-implementation drift.
   - When host-language logic is unavoidable (tokenization, chat templates, media decode, dynamic post-processing, KV-cache ring pointers), isolate it inside a **PJRT-plugin-free pure core library/module** and test it directly against Python reference outputs (`ctest` / `cargo test` / `go test` or FFI bindings).
4. **Pre-`dlopen` Artifact Validation Mode for CPU CI (`should` for architecture; `must` if tests construct parser fixtures)**:
   - **Recommended architecture (`should`)**: Parse CLI arguments, sidecar `metadata.json`, and `.safetensors` / StableHLO headers **before** `dlopen`ing GPU/TPU-only PJRT plugins, or expose a `--check-artifacts` / CPU-PJRT validation subcommand so CI verifies artifact parsing without accelerator hardware.
   - **No dead-input tests (`must`, `J-INVARIANT-TESTS`)**: Any CI test that constructs corrupted `.safetensors` or mismatched metadata **must** pass that fixture to the native parser and assert the parser error status (never substitute a zero-argument CLI `"Usage:"` smoke check that leaves the fixture unread).
5. **Sidecar Calling-Convention Manifest & 3-Way Numerical Parity (`J-INVARIANT-TESTS`)**:
   - Ship an explicit sidecar manifest (or `xla-saved-model` `ServingConfig`) locking down input/output tensor ordering, static shape buckets / `symbolic_shape` bounds, memory layout (`NHWC` vs. `NCHW`), quantization scale dtypes, and donated-input indices.
   - Verify 3-way numerical parity on golden inputs: `jax.jit(fn)` <-> `jax.export.deserialize(blob).call(...)` <-> native runtime (`xla_saved_model_runner`, Direct PJRT binary, `ai_edge_litert` `Interpreter`, or `iree-run-module`).

---

## 4. Cross-Vendor AOT, Mobile & On-Device Deployment (`IREE` vs. `LiteRT 2.5+`)

### 4.1 Google LiteRT `2.5+`, LiteRT-LM & `ML Drift` (`google-ai-edge`)

**LiteRT** (`ai-edge-litert 2.5+`, the evolution of TensorFlow Lite) and **LiteRT-LM** (C++ orchestration for on-device LLMs managing KV caches, tokenization, and streaming) target Android, iOS, embedded Linux, MCUs, and Web (`LiteRT.js` WebGPU/WebGL) via XNNPACK CPU, **`ML Drift`** GPU, Core ML, and smartphone vendor NPU delegates.

- **`ML Drift` (`https://github.com/google-ai-edge/ml-drift`, Oct 2026)**: Open-source cross-platform on-device GPU compute engine inside **LiteRT** replacing legacy TFLite GPU delegate modules across **OpenGL ES**, **OpenCL**, **Metal**, and **WebGPU** with **5D tensor support** and improved on-device **GenAI** throughput.
- **Google AI Edge Portal & Tooling (`LiteRT-CLI`, `litert-quantizer`, `model-explorer`, `litert-samples`)**:
  - **`litert-quantizer` (`0.13.0+`)**: Replaces deprecated/archived **`ai-edge-quantizer`** (`DEPS-002`) for post-conversion PTQ/weight quantization recipes.
  - **`LiteRT-CLI` (`pip install "litert-cli>=0.4.0"`, Preview, `google-ai-edge/LiteRT-CLI`)**: Unified `litert` CLI (`convert`, `quantize`, `compile`, `run`, `benchmark`, `lm`, `verify`) where **`litert verify model.tflite --golden golden.npz`** automates 3-way numerical parity checks against saved JAX `.npz` outputs (`J-INVARIANT-TESTS`).
  - **`Model Explorer` (`pip install "ai-edge-model-explorer>=0.2.0"`, `google-ai-edge/model-explorer`) & `google-ai-edge/litert-samples`**: Hierarchical browser visualizer supporting **MLIR / StableHLO** (`jax.export`) and `.tflite` graphs alongside official on-device LLM/NPU recipes (`litert-samples`).
- **OSS JAX -> LiteRT Conversion Reality (`ai-edge-jax` is NOT on PyPI)**:
  - **`ai-edge-jax` (`import ai_edge_jax`) returns HTTP 404 on PyPI** — it is an internal Google Copybara target (`//litert_compiler/python:ai_edge_jax`) referenced in Qwix's ODML docs (`qwix.OdmlQatProvider` / `OdmlConversionProvider`).
  - In public OSS, pure-JAX edge deployments should prefer **`jax.export` (StableHLO) -> IREE** first; when `.tflite` / mobile NPU / `ML Drift` is required, follow Google's public guide (`https://ai.google.dev/edge/litert/models/convert_jax`) via **`jax2tf.convert` -> SavedModel -> `TFLiteConverter`** + **`litert-quantizer` / `LiteRT-CLI`** (or `litert-torch`'s internal `litert_torch.backend.jax_bridge` in hybrid pipelines; note deprecated `ai-edge-torch` was renamed to `litert-torch`, and `jax2tf -> TF Serving` remains retired on servers).
- **Browser Delivery Note (`LiteRT.js` / `IREE Wasm` vs. `@jax-js/jax`)**: To run Python-trained JAX models in browsers over WebGPU/Wasm, export to **`LiteRT.js` (`ML Drift` WebGPU)** or **`IREE` WebAssembly**; `ekzhang/jax-js` (`@jax-js/jax`) is an independent TypeScript/WebGPU library incompatible with Python `jax.export` artifacts.
- **Strengths & Watchouts**:
  - **Pros**: Unmatched turnkey mobile OS integration (Android/iOS), vendor NPU delegates (Qualcomm QNN, MediaTek NeuroPilot, Google Tensor, Apple Core ML), `LiteRT.js` browser delivery, and `LiteRT-CLI` / AI Edge Portal benchmarking.
  - **Cons**: Lowers through the `.tflite` FlatBuffer operator set -- graphs using FFT/STFT audio transforms, intricate `lax.scan`/`while_loop` control flow, complex dynamic slicing, or SciML ODE solvers (`Diffrax`) frequently hit unsupported-op conversion failures where **IREE** succeeds out of the box.

### 4.2 IREE (`iree.dev`) for Lightweight Single-Binary, Cross-Vendor GPU & Full-StableHLO AOT

**IREE** (`iree-org/iree`) is an **MLIR / StableHLO-native AOT compiler (`iree-compile`) and ultra-lightweight pure-C runtime (`iree-runtime`, `iree/runtime/api.h`)** spanning desktop/workstation GPUs, servers, mobile, WebAssembly, and bare-metal embedded targets. Do **not** treat IREE merely as a niche embedded fallback -- it is often the strongest choice when **PJRT plugins are too heavy/CUDA-locked** or **LiteRT `.tflite` conversion rejects valid StableHLO ops**:

```bash
# 1. Export portable StableHLO bytecode or .mlir from jax.export
# 2. AOT compile to an IREE FlatBuffer module (.vmfb) for Vulkan, Metal, ROCm, CUDA, or CPU
iree-compile model_stablehlo.mlir \
  --iree-input-type=stablehlo \
  --iree-hal-target-backends=vulkan-spirv \
  -o model_vulkan.vmfb

# 3. Execute in any Python-free C/C++/Rust/Zig/C#/Swift/Go app via iree/runtime/api.h
iree-run-module --module=model_vulkan.vmfb --function=main --input="1x224x224x3xf32=0"
```

- **Strengths & Watchouts**:
  - **Pros**:
    1. **Sub-MB to few-MB compiler-free C11 runtime**: Separates the heavy MLIR compiler completely from `iree-runtime`, avoiding the **100s of MB to multi-GB** `.so` footprint of Direct PJRT plugins (`xla_cuda_plugin.so`, `xla_cpu_plugin.so`).
    2. **First-class StableHLO / MLIR fidelity**: Compiles raw `jax.export` StableHLO (including `lax.scan`/`while_loop`, FFT/STFT, dynamic shapes, and SciML graphs) without `.tflite` op-set translation bottlenecks.
    3. **Cross-vendor GPU & OS portability without CUDA**: Targets **Vulkan (`vulkan-spirv`)**, **Apple Metal (`metal-spirv`)**, **AMD ROCm (`rocm`/HIP)**, **CUDA**, **multi-threaded CPU (`llvm-cpu`)**, and **WebAssembly** -- ideal for shipping single-file binaries to Windows, Linux, macOS, AMD Radeon, Intel Arc, or Steam Deck machines without preinstalled CUDA toolkits.
    4. **Zero-`dlopen` static linking & `EmitC`**: Compiles models directly into static `.o`/`.a` object libraries or C source (`emitc`) for single-binary, sandboxed, RTOS, or RISC-V deployments where dynamic plugin loading is impossible.
  - **Cons**:
    1. **No Cloud TPU backend & no opaque `jaxlib`/Pallas custom calls**: Cannot target Cloud TPUs, and rejects `jax.export` graphs containing platform-specific XLA/Pallas/CuTe custom calls unless lowered to pure StableHLO or implemented as custom IREE HAL/VM calls.
    2. **Fewer turnkey mobile SoC NPU delegates than LiteRT**: Does not bundle out-of-the-box smartphone NPU delegates (Qualcomm/MediaTek/Tensor/Core ML) or Google AI Edge Portal integration.
    3. **Per-target `.vmfb` AOT matrix & no built-in serving daemon**: Requires building `.vmfb` artifacts per target HAL/architecture (or bundling multi-target modules) and relies on your host app (or an upper serving layer) for HTTP/gRPC batching and paged-KV scheduling.

---

## 5. Choosing the Right Python-Free or Edge Path: Pros, Cons & Tradeoff Matrix

Evaluate all five production paths against **footprint**, **hardware/vendor reach**, **StableHLO/custom-op fidelity**, and **operational features** before recommending an architecture:

| Runtime Path | Artifact & Runtime Size | Key Pros (Strengths) | Key Cons (Limitations) | Pick This First When... |
| :--- | :--- | :--- | :--- | :--- |
| **XLA Serving Engine (`XSE` + `xla-saved-model`)** | `xla-saved-model` (StableHLO + TensorStore); heavy C++ server container | Built-in dynamic batching, warmup, AOT compile, `CompositeProcessor`, `--xprof_port=8888`, `xla-saved-model-runner`, C++ `xla_serving::Interpreter`, multi-host Cloud TPU & GPU | Container-daemon model (not a lightweight edge/client library); static/short-step graphs; MIME error on exporter > server skew; `0.0.13` `[test]` pins `jax<0.12.2` | Deploying high-QPS non-LLM microservices (recommenders, encoders, diffusion, SR) on Cloud TPU or datacenter GPUs |
| **Direct PJRT C API (`pjrt_c_api.h`, AOT `.pjrt` or StableHLO)** | `.pjrt` or StableHLO + `.safetensors`; **100s of MB–GB** PJRT plugin `.so` | Bit-exact XLA parity with `jax.jit`; supports Cloud TPU, CUDA, ROCm & CPU; keeps matching-platform `jaxlib`/Pallas/FFI custom calls; ms AOT load | Massive plugin/CUDA footprint blocks lightweight end-user downloads; requires `dlopen` + explicit `preallocate=false`; no mobile NPU or Vulkan/Metal | Embedding JAX directly inside a C++/Rust/Go/C#/Swift/Zig server or workstation binary on known TPU or CUDA/ROCm hardware |
| **IREE (`iree-compile` + `iree-runtime` C API)** | `.vmfb` (or static `.a`/`emitc`); **sub-MB to few-MB** pure-C runtime | Tiny compiler-free C runtime; native StableHLO fidelity (FFT/STFT, `scan`, SciML); cross-vendor Vulkan/Metal/ROCm/CPU without CUDA; static-linkable (`no dlopen`) | No Cloud TPU support; cannot run opaque `jaxlib`/Pallas custom calls; lacks turnkey smartphone vendor-NPU delegates; no built-in batching server | Shipping sub-10MB single-file apps, targeting non-CUDA desktop/edge GPUs (Vulkan/Metal/ROCm), static-linking without `dlopen`, or hitting `.tflite` op-lowering limits |
| **LiteRT `2.5+` / LiteRT-LM (`ML Drift` + `litert-quantizer` / `LiteRT-CLI`)** | Quantized `.tflite`; ~few-MB mobile/web runtime + delegates | Turnkey Android/iOS/Web (`LiteRT.js`), **`ML Drift`** GPU (GLES/OpenCL/Metal/WebGPU), smartphone vendor NPUs, `litert-quantizer` (`0.13+`), `LiteRT-CLI` (`litert verify`), AI Edge Portal | `ai-edge-jax` is not on PyPI (OSS bridges via `jax2tf -> TFLiteConverter`); `.tflite` lowering fails on FFT/STFT, intricate `scan`/`while_loop`, or SciML; no TPU/multi-GPU server support | Deploying quantized mobile/browser apps or on-device LLMs (`LiteRT-LM`) leveraging smartphone NPUs and mobile GPUs |
| **`vLLM-JAX` / `SGLang-JAX` (+ `llm-d 1.1` / `TPU Sync`)** | Safetensors / Orbax + Pallas paged-KV kernels; Python + XLA cluster | Continuous batching, PagedAttention / Radix prefix caching, disaggregated E/P/D routing, lock-free `PJRT_RawBuffer` KV tiering | Full Python + XLA server stack; intended for datacenter TPU/GPU clusters rather than standalone native binaries or edge devices | Serving autoregressive long-context LLMs/VLMs or cooperative RL rollout fleets at high throughput |
