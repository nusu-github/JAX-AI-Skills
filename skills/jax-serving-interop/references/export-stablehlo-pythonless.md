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

Open-sourced by Google in **November 2026** (externalizing and evolving **Neptune Serving Engine / NSE**), **XLA Serving Engine (XSE)** is an all-purpose **C++ inference runtime and packaging toolkit** for the OpenXLA ecosystem:
- **Pipeline**: Author/train in Python (JAX, Flax NNX, Keras 3, or `torchax`) -> package model graph (**StableHLO** via **`pip install xla-saved-model`**, `import xla_saved_model`, evolved from `orbax.export`), weights (**TensorStore** / OCDBT), serving config (`xla_saved_model.ServingConfig`), and optional pre/post-processors (`CompositeProcessor`) -> inspect/smoke-test locally with `xsm-cli` / `xla_saved_model_runner` -> serve via prebuilt **C++ XSE container binaries** (`us-docker.pkg.dev/xla-serving-engine/xla-serving/*`) over **PJRT** on CPU, GPU, or Cloud TPU.
- **Packaging Note (`0.0.13`)**: `xla-saved-model 0.0.13` currently pins `jax<0.12.2` in its optional test dependency constraints; check package pins when running `xla-saved-model` in a `jax==0.12.2` export environment.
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

### 3.3 Language-Agnostic Python-Free Runtime Hardening & Testability Contract

Regardless of host language (**C++**, **Rust**, **Go**, **Swift/Kotlin**, **C#**, or **WebAssembly/JS**), every standalone Python-free runtime (**Direct PJRT**, **XSE**, **LiteRT / `ML Drift`**, or **IREE**) must enforce five production invariants:

1. **Untrusted Artifact & `.safetensors` Header Hardening (`must`)**:
   - Bound header JSON byte length before heap allocation (e.g., reject headers exceeding an explicit cap).
   - Compute expected tensor byte length (`prod(shape) * dtype_bytes`) using **checked 64-bit integer multiplication** to prevent overflow wraparound before validating `0 <= data_offsets[0] <= data_offsets[1] <= payload_bytes`.
   - Validate pointer alignment before `mmap` / zero-copy `PJRT_Client_BufferFromHostBuffer`, and verify explicit dtype/scale tags (`BF16`, `F16`, `F32`, `F8_E4M3FN`, `F8_E8M0`, `I8`, `I32`).
2. **Explicit Accelerator Memory & Donated-Buffer Lifecycle (`must`)**:
   - `XLA_PYTHON_CLIENT_PREALLOCATE=false` applies only to Python `jaxlib`. Native Direct PJRT binaries **must** pass explicit `PJRT_NamedValue` `create_options` (e.g., `preallocate=false` or bounded `memory_fraction` / `allocator`) to `PJRT_Client_Create` so co-located services and `pytest` cross-runtime parity harnesses do not OOM.
   - Never read or reuse host/device buffers donated to `PJRT_LoadedExecutable_Execute` or before completion `PJRT_Event`s resolve.
3. **Graph-First Math vs. Plugin-Free Pure-Core Host Helpers (`J-FFI-BOUNDARY`, `J-SINGLE-PATH`)**:
   - Prefer baking deterministic tensor pre/post-processing (image normalization, letterbox math, RoPE / M-RoPE position IDs, box decoding, `static_padded_nms` / Top-K) directly into the **`jax.export` StableHLO graph** (or **XSE `CompositeProcessor`**) to eliminate cross-language re-implementation drift.
   - When host-language logic is unavoidable (tokenization, chat templates, image decode, dynamic host NMS, KV-cache ring pointers), isolate it inside a **PJRT-plugin-free pure core library/module** and test it directly against Python reference outputs (`ctest` / `cargo test` / `go test` or FFI bindings).
4. **Plugin-Free Artifact Validation Mode for CPU CI (`should`, prevents Dead-Input Test Mirages)**:
   - Parse CLI arguments, sidecar `metadata.json`, and `.safetensors` / StableHLO headers **before** `dlopen`ing GPU/TPU-only PJRT plugins, or expose a `--check-artifacts` / CPU-PJRT validation subcommand.
   - This allows GPU-less CI runners to pass corrupted `.safetensors` or mismatched metadata directly into the native binary and assert specific parser failure exit codes (rather than falling back to zero-argument CLI `"Usage:"` smoke checks that leave test fixtures unexercised).
5. **Sidecar Calling-Convention Manifest & 3-Way Numerical Parity (`J-INVARIANT-TESTS`)**:
   - Ship an explicit sidecar manifest (or `xla-saved-model` `ServingConfig`) locking down input/output tensor ordering, static shape buckets / `symbolic_shape` bounds, memory layout (`NHWC` vs. `NCHW`), quantization scale dtypes, and donated-input indices.
   - Verify 3-way numerical parity on golden inputs: `jax.jit(fn)` <-> `jax.export.deserialize(blob).call(...)` <-> native runtime (`xla_saved_model_runner`, Direct PJRT binary, `ai_edge_litert` `Interpreter`, or `iree-run-module`).

---

## 4. Edge & On-Device Deployment

### 4.1 Google LiteRT `2.5+`, LiteRT-LM & `ML Drift` (`google-ai-edge`)

**LiteRT** (`ai-edge-litert 2.5+`, the evolution of TensorFlow Lite) and **LiteRT-LM** (C++ orchestration for on-device LLMs managing KV caches, tokenization, and streaming) power Android, iOS, embedded Linux, MCUs, and Web (`LiteRT.js` WebGPU/WebGL) via XNNPACK CPU, GPU, Core ML, and vendor NPU delegates.

- **`ML Drift` (`https://github.com/google-ai-edge/ml-drift`, Oct 2026)**: Open-source cross-platform on-device GPU compute engine inside **LiteRT** replacing legacy TFLite GPU delegate modules. Abstracts **OpenGL ES**, **OpenCL**, **Metal**, and **WebGPU** under one portable GPU backend with enhanced **5D tensor support** and higher on-device **GenAI** throughput.
- **Google AI Edge Portal**: Managed benchmarking and debugging suite for testing on-device ML & LLM latency, memory, and numerical parity at scale across real mobile hardware targets before release.
- **Recommended JAX Integer Path**: Apply fusion-aware static-range QAT with **`qwix.OdmlQatProvider`** -> convert via **`qwix.OdmlConversionProvider`** -> export full-integer `.tflite` using **`ai_edge_jax.convert(..., _litert_converter_flags={"_experimental_strict_qdq": True})`**.
- **Legacy Fallback (`jax2tf` -> SavedModel -> TFLite)**: Google AI Edge still documents `jax2tf.convert` -> `tf.saved_model.save` -> `TFLiteConverter` for legacy TF pipelines, but avoid introducing `jax2tf` in greenfield JAX projects where Qwix ODML + `ai_edge_jax` (or StableHLO-based tooling) suffices.

### 4.2 IREE (`iree.dev`) for Vulkan, Metal & Embedded / RISC-V NPUs

When deploying outside Google's XLA/LiteRT stack -- such as **Vulkan**, **Apple Metal**, desktop/mobile **bare-metal CPUs**, or custom **RISC-V/embedded NPUs** -- compile JAX's **StableHLO** output ahead-of-time with **IREE**:

```bash
# 1. Export StableHLO bytecode or .mlir from jax.export (static or refined shapes)
# 2. AOT compile to an IREE FlatBuffer module (.vmfb)
iree-compile model_stablehlo.mlir \
  --iree-input-type=stablehlo \
  --iree-hal-target-backends=vulkan \
  -o model_vulkan.vmfb

# 3. Execute in a tiny Python-free C/C++ app via iree-runtime (HAL + VM)
iree-run-module --module=model_vulkan.vmfb --function=main --input="1x3x224x224xf32=0"
```

---

## 5. Choosing the Right Python-Free or Edge Path

| Target Environment | Recommended Path | Artifact Format | Key Tradeoff |
| :--- | :--- | :--- | :--- |
| **Server Non-LLM / High-QPS Microservice** | **XLA Serving Engine (`XSE` / NSE)** | `xla-saved-model` (StableHLO + TensorStore) | Full batching, warmup, multi-host TPU/GPU; zero Python GIL |
| **Standalone C++ / Rust / Go Binary (Known GPU/TPU)** | **Direct PJRT C API (AOT)** | `executable.pjrt` + `metadata.json` | Fastest startup (ms), smallest runtime; tied to target HW/plugin |
| **Standalone Native Binary (Multi-GPU Portability)** | **Direct PJRT C API (Compile + Cache)** | StableHLO bytecode (`jax.export`) | Hardware-portable across SKUs/drivers; first-run compile latency |
| **Android / iOS / Vendor NPU / Web** | **Qwix ODML + `ai_edge_jax` -> LiteRT `2.5+` / LiteRT-LM (`ML Drift`)** | Quantized `.tflite` | Best mobile GPU (`ML Drift`), NPU & XNNPACK coverage; benchmark via Google AI Edge Portal |
| **Vulkan / Metal / Embedded / RISC-V** | **`jax.export` (StableHLO) -> `iree-compile`** | `.vmfb` + C `iree-runtime` | Tiny embedded C VM; works where XLA/PJRT plugins are unavailable |
| **Autoregressive Long-Context LLMs** | **`vLLM-JAX` / `SGLang-JAX` (+ `llm-d 1.1` / `TPU Sync`)** | Safetensors / Orbax + Pallas KV | PagedAttention / Radix KV sharing & lock-free KV tiering beat static-graph engines |
