# Production Serving Architectures for JAX (2026)

Choose the serving runtime that matches workload control flow (autoregressive token loops vs. unary forward passes vs. edge constraints) and target accelerator generation.

---

## 1. Serving Runtime Selection Matrix

| Workload Profile | Recommended Runtime | Model Format / State | Key Advantages |
| :--- | :--- | :--- | :--- |
| **LLM / VLM Serving (OpenAI API, PagedAttention)** | **vLLM-JAX** (`vllm-project/tpu-inference` -> `vllm-project/vllm-jax`) | JAX (`MaxText` / `Bonsai` / Safetensors) | Continuous batching, Pallas Ragged Paged Attention, `vllm-tpu>=0.35.0` GKE recipes |
| **LLM / VLM Serving (Multi-turn prefix sharing, MoE)** | **SGLang-JAX** (`sgl-project/sglang-jax`) | Native JAX/TPU (`Qwen3`, `DeepSeek`, `Gemma`) | Radix Tree KV cache, FlashAttention, TP, multimodal (`Wan`, `Qwen-VL`) |
| **PyTorch LLM on Cloud TPU (Unmodified model)** | **vLLM-TorchTPU** (`vllm-project/vllm-torchtpu`) / **SGLang-TorchTPU** | PyTorch HF model + Safetensors | Zero JAX rewrite (`TorchTPU` OSS `torch_tpu`); separate from JAX `vllm-jax` |
| **Kubernetes Multi-Node Fleet, E/P/D Split & RL Slicing** | **`llm-d 1.1`** (`llm-d/llm-d`, CNCF Sandbox) | vLLM / SGLang pods across GPU & TPU | Prefix/QoS admission, gRPC E/P/D `DisaggregatedSet`, Multi-Cluster Hub, ThunderAgent |
| **High-Speed TPU KV Tiering & RL Weight Sync** | **`TPU Sync`** (`google/tpu-sync` `0.1.1+`, Apache-2.0) | `tpu-sync-jax` / `tpu-sync-torch` (`PJRT_RawBuffer`) | Lock-free native C++ DMA/DCN outside XLA (`v6e` / `TPU7x`); strict `jaxlib` ABI lock |
| **Non-LLM / Unary Server (Recommenders, Diffusion, Vision)** | **XLA Serving Engine (`XSE`, `openxla/xla-serving`)** | **StableHLO** (`xla-saved-model`) + **TensorStore** weights | Python-free C++ PJRT binary, `ModelRunner`, C++ `Interpreter`, `--xprof_port=8888`, AOT |
| **Standalone Native Binary (C++ / Rust / Go)** | **Direct PJRT C API (`pjrt_c_api.h`)** | **AOT `.pjrt`** or **StableHLO** (`PJRT_Client_Compile`) | Zero Python/serving framework; ms AOT deserialize or portable StableHLO |
| **Mobile / Edge / NPU / Web** | **`jax2tf` -> TFLiteConverter + `litert-quantizer` / `LiteRT-CLI` -> LiteRT `2.5+` (`ML Drift`)** | Full-integer `.tflite` flatbuffer | `ML Drift` cross-platform GPU engine, vendor NPU delegates (`ai-edge-jax` is not on PyPI) |
| **Vulkan / Metal / Embedded / RISC-V** | **`jax.export` (StableHLO) -> IREE (`iree-compile`)** | `.vmfb` + C `iree-runtime` | Tiny C VM/HAL runtime where XLA/PJRT plugins are not available |

> **Retired Runtimes (Do NOT Use)**: **JetStream** was archived read-only on **February 1, 2026** (`vllm-jax` / `sglang-jax` / `llm-d 1.1` replace it). **`jax2tf -> TF Serving`** is deprecated in favor of **XSE (`xla-saved-model`)** or **Direct PJRT C API** (server) and **Qwix ODML + LiteRT** or **IREE** (edge). See [export-stablehlo-pythonless.md](export-stablehlo-pythonless.md) for deep `jax.export`, StableHLO, PJRT C API, `ML Drift`, and IREE workflows.

---

## 2. LLM Production Serving on TPU & Multi-Host

### 2.1 vLLM-JAX (`vllm-project/vllm-jax` / `vllm-project/tpu-inference`) vs. `vllm-torchtpu`

`vllm-project/tpu-inference` is renaming/migrating to **`vllm-project/vllm-jax`** (pure JAX models on TPU). Until the migration completes, active source code, issues, PRs, and wheel releases (`vllm-tpu>=0.35.0`) remain hosted in **`vllm-project/tpu-inference`**. PyTorch-native TPU serving is a **separate** project: **`vllm-project/vllm-torchtpu`** (`vllm-torchtpu`).
- **Core Mechanisms**: Continuous batching scheduler, PagedAttention backed by **Pallas Ragged Paged Attention** (`batched_ragged_paged_attention` / Tokamax `batched_rpa`), Tensor Parallelism, Pipeline/Expert Parallelism, and standard vLLM OpenAI-compatible HTTP/gRPC endpoints + Prometheus telemetry.
- **Supported TPUs**: GA Compute Engine TPUs are `v5e`, **`v5p`** *(listed as experimental in `vllm-jax`)*, **`v6e` (Trillium)**, and **`TPU7x` (Ironwood, GA Mar 2026)**; announced 2026 8th-gen SKUs (**`TPU 8i`**, **`TPU 8i Max`**, **`TPU 8tx`**) are in **Preview / Coming Soon**.

```bash
# Install and verify vLLM-JAX (vllm-tpu 0.35+) on a TPU VM
uv pip install "vllm-tpu>=0.35.0"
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
- **First-Class Models**: Qwen 2/3 & Qwen MoE, DeepSeek V2/V3, Gemma 2/3/4, Llama, GLM-4 MoE, Grok-2, plus multimodal **Wan 2.1 / Wan 2.2 T2V** and **Qwen2.5-VL**.

### 2.3 Quantized LLM Serving & TPU SKU Sizing (GA vs. 8th-Gen Preview)

| Accelerator | Availability & Specs | Quantization Sweet Spot | Serving Role |
| :--- | :--- | :--- | :--- |
| **TPU v5p** | **GA**; 95 GiB usable (96 GiB phys) HBM/chip; 8,960 chips/Pod (3D torus); FP8; 4 SparseCores/chip | **Qwix `fp8` / `int8`** | Large multi-host serving & training pods |
| **TPU v6e (Trillium)** | **GA**; 32 GB HBM/chip; 2 SparseCores | **Qwix `int8` / `int4` weight-only** | Cost-efficient 8B-70B inference on 1-8 chips |
| **TPU7x Ironwood** | **GA (Mar 2026)**; 192 GB HBM/chip; dual-chiplet (`TP=2` fast die-to-die); **FP8** MXU; 2 SparseCores (4 physical) | **Qwix `fp8`** + FP8 KV cache + Tokamax MLA | Flagship GA long-context & MoE serving (42.5 ExaFLOPS/Pod) |
| **TPU 8i (2026)** | **Preview / Coming Soon**; **288 GB HBM**, **384 MB SRAM (VMEM)**, **8,601 GB/s** HBM BW, **10.1 PFLOPs FP4**; **Boardfly** (1,152 chips/Pod); **SparseCore retired (replaced by CAE)** | **FP4 / FP8** weights + on-silicon KV caches | Dedicated high-throughput agentic/MoE inference |
| **`TPU 8i Max` (Nov 2026)** | **Preview / Coming Soon**; **Dual TPU 8i chips on one package** -- **2x compute**, **2x SRAM**, and **2x HBM bandwidth** | **FP4 / FP8** + massive on-chip KV residency | **Ultra-long-context** & dense multi-agent inference needing maximum per-package BW/SRAM |
| **`TPU 8tx` (Nov 2026)** | **Preview / Coming Soon**; 8th-gen **confidential computing** TPU with **5th Gen AMD EPYC** host CPUs | **FP4 / FP8 / BF16** (deterministic RTN) | **Hardware-isolated confidential inference** & regulated training/serving workloads |

Combine **Qwix PTQ (`0.1.10+`)** (`int8`, `fp8`, `int4`, plus KV-cache quantization; always use deterministic **RTN** -- never Stochastic Rounding -- at inference) with **Tokamax (`0.0.19+`)** kernels (`batched_rpa`, `fused_moe`, `sparse_mla`) and TPU 8i **Collectives Acceleration Engine (CAE)** via Pallas/Mosaic (SparseCore is retired on 8i). On **Ironwood (`TPU7x`)**, set **`TP=2`** as the inner axis to exploit its dual-chiplet die-to-die link.

### 2.4 High-Speed TPU KV Tiering & RL Transfers: `TPU Sync` (`google/tpu-sync` `0.1.1+`)

Open-sourced in **November 2026** (Apache-2.0), **`TPU Sync`** (`https://github.com/google/tpu-sync`) eliminates XLA graph bottlenecks for KV-cache tiering and RL parameter updates:
- **Zero-XLA Lock-Free Data Path**: Uses raw PJRT buffer aliases (**`PJRT_RawBuffer`**) without acquiring exclusive PJRT usage locks, running in native C++ **outside the XLA graph** (zero runtime XLA compilation in the transfer path).
- **Compute-Overlapped DMA / DCN**: Overlaps asynchronous DMA and multi-NIC DCN transfers with active model compute (with built-in DMA pacing) across tiered storage: **TPU HBM <-> Host DRAM <-> Local SSD <-> Google Cloud Managed Lustre** (`~200 GB/s bidirectional PCIe bandwidth` per `tpu-sync/README.md`).
- **Validated Hardware & Strict `jaxlib` Header ABI Alignment**: Actively validated on **Cloud TPU `v6e` and `TPU7x`** only. `tpu-sync-jax` compiles C++ extensions against specific `jaxlib` headers (`third_party/jax/versions.bzl` currently lists up to `0.12.0`, default `0.11.2`). **If compiled headers disagree with the installed `jaxlib`, import does NOT fail — it causes silent, delayed memory corruption and crashes later elsewhere.**
- **Packaging & Supply-Chain Warning**: Install **`tpu-sync-jax`** (`0.1.1+`) or **`tpu-sync-torch`**. **Never install retired `tpu-raiden-jax` or `tpu-raiden-torch`** (unmanaged on PyPI — supply-chain risk), and never combine public PyPI with `--extra-index-url` pointing at private registries. Acts as the KV-cache / Prefill-Decode connector for **`llm-d 1.1`**, **`vLLM-TorchTPU`**, and **`SGLang-TorchTPU`**, and provides **RL trainer-to-sampler weight synchronization** with automatic tile-aware strided resharding for **Pathways** and multi-controller JAX (**McJAX**) pipelines.

### 2.5 Distributed Inference Control Plane: `llm-d 1.1` (`llm-d/llm-d`)

Entered **CNCF Sandbox in October 2026** and shipped **`llm-d 1.1` (`v1.1.0`) in December 2026** (`https://github.com/llm-d/llm-d`) as the Kubernetes-native distributed inference control plane unifying **NVIDIA/AMD/Intel GPUs and Cloud TPUs** over **vLLM** and **SGLang**:
- **Prefix- & QoS-Aware Admission (`GKE Inference Gateway`, `prefix-cache-aware-admitter`, `qos-contract`, `p2p-syncer`)**: Routes requests to replicas holding warm KV prefixes or active agent sessions while enforcing per-tier QoS contracts on Ironwood and GPU clusters.
- **Upstream gRPC Disaggregated Pools (`DisaggregatedSet` on `LeaderWorkerSet` / LWS)**: Separates **Encode**, **Prefill**, and **Decode** (`E/P/D`) pools over upstream vLLM/SGLang gRPC protocols with **graduated token-aware + uncached-concurrency P/D autoscaling** and **Multi-Cluster Hub Routing**.
- **Agent Substrate / ThunderAgent & Multi-Tier KV Offload**: Coordinates multi-turn agentic KV persistence across vLLM `OffloadingConnector` / Mooncake, SGLang `HiCache`, and **`TPU Sync`** (Host DRAM, SSD, Managed Lustre), while **`llm-d-async-processor`** executes priority-gated offline/batch inference in cluster slack capacity.
- **Cooperative Time-Slicing for RL**: Interleaves async inference into RL rollout and weight-update idle bubbles across TPUs/GPUs without impacting training convergence; pair with **GKE Agent Sandbox (GA)** + RL orchestration SDK and **OpenRL (CNCF Sandbox)** for agentic RL loops.

### 2.6 Open-Model Capability & Serving Throughput Evaluation: `gBench` (`google-deepmind/gbench`, `0.7.1+`)

Use **`gBench`** (`pip install "gbench>=0.7.1"`) to benchmark any OpenAI-compatible `/v1` server (`vLLM-JAX`, `SGLang-JAX`, `vLLM-TorchTPU`, or Cloud Run endpoints via `--remote-endpoint`) across serving latency/throughput and three capability tiers (143 academic evals, 49 Golden Set smoke tests, and agentic quality suites) before promoting new model or quantizer builds.

---

## 3. Non-LLM / Unary & Python-Free Production Serving: XSE (`xla-saved-model`)

For models without token-by-token KV-cache scheduling -- such as **recommender systems (DLRM / SparseCore embeddings)**, **diffusion models (`MaxDiffusion`)**, **vision backbones**, and **super-resolution** -- avoid running a Python server or converting through `jax2tf`.

### 3.1 XLA Serving Engine (`XSE`, `openxla/xla-serving`) & `xla-saved-model`

1. **`xla-saved-model` (`pip install xla-saved-model`, evolved from `orbax.export`)**:
   - Serializes the compiled JAX computation graph natively as **StableHLO** (via `jax.export`) -- zero TensorFlow graph translation -- and stores model parameters in **TensorStore** (with OCDBT sharding for large models) for parallel, direct-to-device loading.
   - Ships `xsm-cli` for bundle inspection and **`xla-saved-model-runner`** (`from xla_saved_model_runner import model_runner; model_runner.ModelRunner(...)`) for local in-process CPU verification through the C++ `Interpreter`. *(Note: `xla-saved-model 0.0.13` core allows `jax>=0.4.35`, while its `[test]` extra temporarily pins `jax<0.12.2` because `flax 0.12.12` imported a private JAX symbol removed in `jax 0.12.2`.)*
2. **XLA Serving Engine (`XSE`, `openxla/xla-serving`, open-sourced Nov 2026)**:
   - Deploys as a prebuilt **Python-free C++ container** (`us-docker.pkg.dev/xla-serving-engine/xla-serving/*`) executing directly on **PJRT** (single-host or multi-host TPU/GPU/CPU), or embeds directly into external C++ services via **`xla_serving::Interpreter`** (`Interpreter::Create`, `RunWithMapReturn`, `RunAsyncWithMapReturn`).
   - Provides built-in dynamic batching, model warmup, ahead-of-time compilation, `CompositeProcessor` host pre/post-processing, multi-version hot-swap, built-in XProf profiling on **`--xprof_port=8888`**, and low-jitter tail latency. Keep exporter wheels and server containers aligned: if an exporter wheel is newer than the server container, startup exits with `Orchestration: only mime type ... is supported, but got ...`.
3. **Standalone Native Binaries (`Direct PJRT C API` vs. `IREE`)**:
   - Use **Direct PJRT C API** (`dlopen` -> `GetPjRtApi()`) when deploying onto known server TPU/CUDA/ROCm hosts where 100% XLA/Pallas custom-call parity matters and bundling a 100MB+ PJRT plugin `.so` is acceptable.
   - Use **IREE** (`jax.export` StableHLO -> `iree-compile` `.vmfb` / static C lib + `iree/runtime/api.h`) when you need a **sub-10MB compiler-free pure-C runtime**, **CUDA-free cross-vendor GPU portability** (Vulkan, Metal, ROCm, CPU), or `dlopen`-free static linking. See the full pros/cons matrix in [export-stablehlo-pythonless.md](export-stablehlo-pythonless.md).

```python
import jax
import jax.numpy as jnp
import xla_saved_model as xsm

# Export weights + inference fn into an XLA SavedModel bundle (StableHLO + TensorStore)
jax_model = xsm.JaxModel(
    apply_fn_bundle=xsm.ApplyFnBundle(default_fn=model_apply),
    params=params,
    input_polymorphic_shape="(b, 224, 224, 3)",
)
xsm.save(
    jax_model,
    export_path="/tmp/xsm_serving_bundle",
    serving_configs=[
        xsm.ServingConfig(
            signature_key="serving_default",
            input_signature=[jax.ShapeDtypeStruct((1, 224, 224, 3), jnp.bfloat16)],
        )
    ],
)
# Inspect locally with `xsm-cli` or serve via XSE C++ container:
# docker run -v /tmp/xsm_serving_bundle:/models/my_model/1 \
#   us-docker.pkg.dev/xla-serving-engine/xla-serving/cpu-jax-only:latest
```

---

## 4. Edge, Desktop & On-Device Deployment: `LiteRT 2.5+` (`ML Drift`) vs. `IREE`

Choose between **IREE** and **LiteRT** based on StableHLO graph generality vs. mobile NPU delegates:
- **`jax.export` (StableHLO) -> IREE (`iree-compile` + `iree-runtime`)**: **OSS first choice for pure-JAX edge & cross-vendor desktop binaries.** Best when `.tflite` lowering fails on rich StableHLO control-flow/FFT/SciML graphs, when shipping sub-10MB **Vulkan / Metal / AMD ROCm / CPU** single-file binaries without CUDA or 100MB+ PJRT plugins, or when static-linking (`.a` / `emitc`) into bare-metal, RTOS, or RISC-V targets (*tradeoff*: no turnkey smartphone vendor-NPU delegates or Cloud TPU support).
- **`jax2tf` -> SavedModel -> TFLiteConverter + `litert-quantizer` (`0.13+`) / `LiteRT-CLI` -> LiteRT `2.5+` / LiteRT-LM (`ML Drift`)**: Best when targeting **Android/iOS/Web (`LiteRT.js`)** with **`ML Drift`** mobile/browser GPUs (`google-ai-edge/ml-drift`: OpenGL ES, OpenCL, Metal, WebGPU), smartphone vendor NPUs (Qualcomm, MediaTek, Google Tensor, Core ML), and **Google AI Edge Portal** device-farm benchmarking.
  - **Critical PyPI Reality (`DEPS-002`, `API-007`)**: **`ai-edge-jax` (`import ai_edge_jax`) is NOT published on PyPI (HTTP 404)** — it is an internal Google Copybara target referenced in Qwix's ODML docs. In public OSS, the documented JAX -> `.tflite` conversion bridge (`https://ai.google.dev/edge/litert/models/convert_jax`) remains **`jax2tf.convert` -> SavedModel -> `tf.lite.TFLiteConverter`** (or `litert-torch`'s internal `litert_torch.backend.jax_bridge`), followed by **`litert-quantizer`** (`0.13+`, replacing archived `ai-edge-quantizer`) and **`LiteRT-CLI`** (`litert verify`) numerical parity checks. *(Deprecated `ai-edge-torch` was renamed to `litert-torch`.)*

```python
import jax
import jax.numpy as jnp
from jax.experimental import jax2tf
import numpy as np
import tensorflow as tf

# 1. OSS JAX -> SavedModel -> LiteRT (.tflite) conversion bridge (API-007 INFO: valid for LiteRT edge, never TF Serving)
tf_fn = tf.function(jax2tf.convert(jitted_apply_fn, with_gradient=False), autograph=False)
concrete_fn = tf_fn.get_concrete_function(
    tf.TensorSpec(shape=(1, 224, 224, 3), dtype=tf.float32)
)
converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_fn])
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_bytes = converter.convert()
with open("/tmp/model_litert.tflite", "wb") as f:
  f.write(tflite_bytes)

# 2. Save JAX golden reference I/O and verify .tflite parity via LiteRT-CLI (`pip install litert-cli`):
np.savez("/tmp/golden_io.npz", input_0=sample_np, output_0=np.asarray(jitted_apply_fn(sample_np)))
# CLI: litert verify /tmp/model_litert.tflite --golden /tmp/golden_io.npz
```

---

## 5. Legacy Serving Migration Playbook

| Legacy Pattern | 2026 Status | Migration Steps |
| :--- | :--- | :--- |
| **JetStream** | **Archived** (Feb 1, 2026, read-only) | Export weights to Safetensors or Orbax v1 -> launch on **`vllm-jax`** (`tpu-inference`) or **`sglang-jax`**, fronted by **`llm-d 1.1`** + **`TPU Sync`** for multi-host E/P/D routing and KV tiering. |
| **Plain K8s Service / ad-hoc TPU KV transfer** | Suboptimal TTFT & utilization | Replace round-robin routing with **`llm-d 1.1`** (`GKE Inference Gateway`, `prefix-cache-aware-admitter`, `DisaggregatedSet`, RL time-slicing) and **`TPU Sync`** (`tpu-sync-jax`). |
| **`jax2tf` -> TF Serving** | **Legacy server detour** (`API-007` `INFO`) | Export StableHLO + TensorStore via **`xla-saved-model`** / `jax.export` -> deploy on **XLA Serving Engine (`XSE`)** or **Direct PJRT C API** (server), or **IREE** / **`jax2tf` -> LiteRT `2.5+` (`ML Drift`)** (edge). |
| **Custom FastAPI + Python `jax.jit` server** | Prototype-only | Fine for internal demos; move to **vLLM-JAX / SGLang-JAX** (LLMs), **XSE** (unary server), or **Direct PJRT C API** (embedded native binary) for GIL-free batching and low tail latency. |
