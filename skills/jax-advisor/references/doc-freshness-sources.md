# Live JAX Documentation & Anti-Staleness Guide

Because core JAX, Flax, Optax, Orbax, Grain, Qwix, and Tunix documentation sites render via Sphinx (`myst_nb`) without root `llms.txt` indexes, rely on the five machine-friendly channels below and the bundled fetcher script before quoting fast-moving API signatures, PyPI versions, or TPU/GPU compiler flags.

## 1. Five Authoritative Live Documentation Channels

### Channel 1: NVIDIA JAX-Toolbox (`/llms.txt` + `.md`)
- **Entry index**: `https://docs.nvidia.com/jax-toolbox/dev/llms.txt`
- **Format**: Clean Markdown index linking directly to `.md` guides.
- **Coverage**: CUDA 12.9-13.x containers, Hopper and Blackwell (**NVFP4**) training recipes, FP8, PGLE (Profile-Guided Latency Estimation), XProf/Nsight GPU profiling, and XLA/NCCL environment variables.

### Channel 2: Google Cloud TPU & AI Hypercomputer Docs (`.md.txt` / Markdown Negotiation)
- **Pattern**: Append `.md.txt` to any `docs.cloud.google.com` page URL, or send the HTTP header `Accept: text/markdown`.
- **High-value endpoints**:
  - `https://docs.cloud.google.com/tpu/docs/jax-ai-stack.md.txt`
  - `https://docs.cloud.google.com/tpu/docs/intro-to-tpu.md.txt` (TPU v5e/v5p/v6e Trillium, TPU7x Ironwood GA, TPU 8t / 8i / 8tx / 8i Max architecture details)
  - `https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu.md.txt` (`TorchTPU` OSS `torch_tpu`, replacing deprecated `PyTorch/XLA`)
  - `https://docs.cloud.google.com/ai-hypercomputer/docs/workloads/pathways-on-cloud/pathways-intro.md.txt` (Cloud Pathways GA single-controller runtime)
- **Coverage**: Cloud TPU topologies, Cloud Pathways GA (`JAX_PLATFORMS=proxy`), GKE/Slurm runtime flags, Ray on GKE + Managed XProf profiling, `TorchTPU`, and official JAX AI Stack cloud guidance.

### Channel 3: Google Developer Knowledge MCP
- **Endpoint**: `https://developerknowledge.googleapis.com/mcp`
- **Usage**: When Developer Knowledge MCP is configured in the host environment, query it for structured, up-to-date Google Cloud TPU, Pathways, and AI Hypercomputer docs rather than scraping HTML pages.

### Channel 4: Upstream GitHub `docs/`, `CHANGELOG.md` & `releases.atom` (Ground Truth)
When verifying exact API promotions, flag removals, or recent releases, inspect raw Markdown/RST docs, changelogs, and GitHub Atom release feeds directly in upstream repositories:

| Project | Canonical Repository | What to Check |
| :--- | :--- | :--- |
| **JAX** | `jax-ml/jax` | `CHANGELOG.md`, `docs/whats-new.md`, `docs/101..601/` (0.12.2: `jax.pallas` [`pallas.ops` stays under `experimental`], `jax.shard_map`, `@executor.jit`, `jax.avals`, `jax.vjp(..., saveable_args=...)`, `jax.fwd_and_bwd`, `unreduced`/`reduced`, `compiler_options`, `jax_allowed_constants_max_bytes`, `memory_kind="pinned_host"`, `jax.copy_to_host_async`, `jax.new_ref`, experimental `hijax.HiPrim`, `F8E4M3FN_F8E4M3FN_F32_X3`/`_X4`, Python `3.14t` + `jax.thread_guard`, Shardy) |
| **Pallas Portal** | `jax-ml/jax` (`https://pallas.jax.dev/`) | Official Pallas kernel language docs (TPU TensorCore/SparseCore, Mosaic GPU, BlockSpecs, pipelining, CPU `interpret=True`) |
| **How To Scale Your Model** | `jax-ml/scaling-book` (`https://jax-ml.github.io/scaling-book/`) | DeepMind textbook on TPU/GPU Roofline, ICI/DCN collective costs, and FSDP/TP/PP/EP LLM scaling math |
| **TPU Model Co-Design Guide** | `AI-Hypercomputer/tpu-codesign` (`https://ai-hypercomputer.github.io/tpu-codesign/`, `docs/guide.md`) | 13 hardware-grounded TPU7x/v6e principles (256-dim alignment, LatentMoE, Large Shared Expert, FP8 block>=512, Hybrid Attention, VMEM pipelining) |
| **TPU / GPU Recipes & Diagnostics** | `AI-Hypercomputer/tpu-recipes`, `AI-Hypercomputer/gpu-recipes`, `AI-Hypercomputer/accelerator-microbenchmarks` (`TPUMS`) | Official Ironwood/Trillium/v5p and GB200/B200 (`a4x`/`a4`) training, RL, serving & Roofline microbenchmark configs (`ml-goodput-measurement`, `google-cloud-mldiagnostics`) |
| **Flax NNX & Metrax** | `google/flax`, `google/metrax` | `docs/`, `CHANGELOG.md` (`nnx`, `nnx.bridge`, `nnx.Rngs`, `[tool.pyrefly]`, `google-metrax` `metrax.nnx` standard eval metrics) |
| **Optax** | `google-deepmind/optax` | `optax/CHANGELOG.md`, `docs/` (Muon, Shampoo, L-BFGS, subnormal `eps` guard) |
| **Orbax** | `google/orbax` | `checkpoint/CHANGELOG.md`, `docs/` (`0.12.x` `orbax.checkpoint.v1`, OCDBT, `CheckpointLayout` Safetensors `F8_E8M0`, Pathways `Snapshotter`) |
| **Grain** | `google/grain` | `CHANGELOG.md`, `docs/` (`0.2.19+` `MapDataset`, `IterDataset`, atomic iterator checkpointing) |
| **Qwix** | `google/qwix` | `releases.atom`, `README.md`, `docs/` (`0.1.10+` `QuantizationRule`, `QtProvider` QAT/QT, LoRA, `OdmlQatProvider`) |
| **Tunix** | `google/tunix` | `releases.atom`, `README.md`, `docs/` (`0.1.8+` GRPO, GSPO, Agentic RL, Gemma 4) |
| **Tokamax, TransformerEngine & Warp** | `openxla/tokamax`, `NVIDIA/TransformerEngine`, `NVIDIA/warp` | `https://openxla.org/tokamax/` (`0.0.19+` Splash/Paged/Ring Attention, MLA, MoE), `transformer_engine.jax` (`2.22+` FP8/MXFP8/NVFP4), and Warp JAX FFI (`wp.jax_kernel` / `wp.jax_callable`, replacing removed `wp.jax_experimental`) |
| **Shardy** | `openxla/shardy` | `https://openxla.org/shardy`, `docs/` |
| **StableHLO** | `openxla/stablehlo` | `https://openxla.org/stablehlo`, `docs/` (5yr/2yr compatibility, CHLO/VHLO bytecode, `jax.export` tutorials) |
| **XLA Serving Engine (XSE)** | `openxla/xla-serving` | `README.md`, `https://xla-serving.readthedocs.io/en/latest/` (`xla-saved-model`, `xla-saved-model-runner`, `xla_serving::Interpreter`, `--xprof_port=8888`, MIME mismatch, `0.0.13` `[test]` `jax<0.12.2` pin) |
| **TPU Sync** | `google/tpu-sync` | `README.md`, `docs/` (`0.1.1+` native C++ KV-cache tiering, `PJRT_RawBuffer`, `tpu-sync-jax` / `tpu-sync-torch`; strict `jaxlib` header ABI alignment on `v6e`/`TPU7x`; retired/unmanaged `tpu-raiden-jax`/`tpu-raiden-torch` warning) |
| **llm-d** | `llm-d/llm-d` | `README.md`, `releases` (`llm-d 1.1` CNCF Sandbox distributed serving, E/P/D `DisaggregatedSet`, prefix/QoS routing, multi-cluster, RL time-slicing) |
| **TorchTPU** | `google-pytorch/torch_tpu` | `README.md`, `https://torchtpu.readthedocs.io/` (`pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu`, native PyTorch on TPU replacing deprecated `torch_xla`) |
| **LiteRT / LiteRT-LM / CLI** | `google-ai-edge/LiteRT`, `google-ai-edge/LiteRT-LM`, `google-ai-edge/LiteRT-CLI`, `google-ai-edge/litert-samples`, `google-ai-edge/model-explorer` | `README.md`, `https://ai.google.dev/edge/litert/models/convert_jax` (`ai-edge-litert 2.5+`, `litert-quantizer 0.13+` replacing archived `ai-edge-quantizer`, `litert-torch` replacing `ai-edge-torch`, `litert-cli` `litert verify`, `ai-edge-model-explorer`; note `ai-edge-jax` is NOT on PyPI) |
| **ML Drift** | `google-ai-edge/ml-drift` | `README.md`, `docs/` (cross-platform on-device GPU compute engine inside LiteRT replacing legacy TFLite GPU delegates) |
| **IREE** | `iree-org/iree` (`https://iree.dev`) | `docs/` (StableHLO -> `iree-compile` `.vmfb` -> C `iree-runtime` for Vulkan/Metal/RISC-V) |
| **vLLM-JAX** | `vllm-project/vllm-jax` | `README.md`, `https://docs.vllm.ai/projects/vllm-jax/en/latest/` (active code/PRs in `vllm-project/tpu-inference`, `vllm-tpu 0.35+` for JAX; PyTorch-native TPU serving uses `vllm-torchtpu`) |
| **SGLang-JAX** | `sgl-project/sglang-jax` | `README.md`, `docs/` |
| **Bonsai** | `jax-ml/bonsai` | `README.md` (NNX Gemma 3, Qwen 3, Mamba-2, DINOv3) |
| **JAX LLM Examples** | `jax-ml/jax-llm-examples` | `README.md` (pure-JAX Gemma 4, DeepSeek R1, Llama 4, Qwen 3, Kimi K2, OpenAI GPT-OSS, Nemotron 3 Nano) |
| **Equinox & `jaxtyping`** | `patrick-kidger/equinox`, `patrick-kidger/jaxtyping` | `releases.atom`, `docs/`, `https://docs.kidger.site/jaxtyping/faq/` (`0.13.8+` / `0.3.11+`; `pyrefly-shape-extensions` vs `jaxtyping`) |

### Channel 5: Official Repo `AGENTS.md` & `.agents/skills/`
Official Google/OpenXLA repositories embed agent-native operational guidance directly in source trees:
- **`AI-Hypercomputer/maxtext`**: `AGENTS.md` and `.agents/skills/` (flagship LLM training workflows, configs, TPU/GPU recipes).
- **`jax-ml/jax-tpu-embedding`**: `AGENTS.md` (SparseCore / TPU embedding conventions).
- **`google/skills`**: GKE TPU troubleshooting and cluster diagnostic skills.

## 2. Using `scripts/fetch_jax_docs.py`

Run [scripts/fetch_jax_docs.py](../scripts/fetch_jax_docs.py) from the `jax-advisor` skill directory (or pass its path) to inspect cataloged endpoints, fetch clean Markdown/text docs, inspect GitHub changelogs / Atom release feeds, or query PyPI release metadata without guessing versions.

```bash
# 1. View all CLI options
python3 scripts/fetch_jax_docs.py --help

# 2. List all built-in doc sources and changelog keys (offline)
python3 scripts/fetch_jax_docs.py --list
python3 scripts/fetch_jax_docs.py --list --json

# 3. Preview target URL without making a network request
python3 scripts/fetch_jax_docs.py --source nvidia-jax-toolbox --dry-run
python3 scripts/fetch_jax_docs.py --source cloud-pathways-intro --dry-run
python3 scripts/fetch_jax_docs.py --source cloud-tpu-pytorch --dry-run
python3 scripts/fetch_jax_docs.py --source pallas-docs --dry-run
python3 scripts/fetch_jax_docs.py --source scaling-book --dry-run
python3 scripts/fetch_jax_docs.py --source jax-whats-new --dry-run
python3 scripts/fetch_jax_docs.py --source jax-llm-examples-readme --dry-run
python3 scripts/fetch_jax_docs.py --source tokamax-docs --dry-run
python3 scripts/fetch_jax_docs.py --source tpu-sync-readme --dry-run
python3 scripts/fetch_jax_docs.py --source llm-d-readme --dry-run
python3 scripts/fetch_jax_docs.py --source ml-drift-readme --dry-run
python3 scripts/fetch_jax_docs.py --source xla-serving-docs --dry-run
python3 scripts/fetch_jax_docs.py --source vllm-jax-docs --dry-run
python3 scripts/fetch_jax_docs.py --source tpu-inference-readme --dry-run
python3 scripts/fetch_jax_docs.py --source torchtpu-docs --dry-run
python3 scripts/fetch_jax_docs.py --source jaxtyping-faq --dry-run
python3 scripts/fetch_jax_docs.py --source tpu-codesign-guide --dry-run
python3 scripts/fetch_jax_docs.py --source tpu-recipes-readme --dry-run
python3 scripts/fetch_jax_docs.py --source gpu-recipes-readme --dry-run
python3 scripts/fetch_jax_docs.py --source transformer-engine-readme --dry-run
python3 scripts/fetch_jax_docs.py --source warp-jax-docs --dry-run
python3 scripts/fetch_jax_docs.py --source metrax-readme --dry-run
python3 scripts/fetch_jax_docs.py --source litert-jax-overview --dry-run
python3 scripts/fetch_jax_docs.py --changelog optax --dry-run
python3 scripts/fetch_jax_docs.py --pypi orbax-checkpoint --dry-run

# 4. Fetch live content (truncated to manage context budget)
python3 scripts/fetch_jax_docs.py --source cloud-tpu-jax-ai-stack --max-chars 8000
python3 scripts/fetch_jax_docs.py --source jax-whats-new --max-chars 8000
python3 scripts/fetch_jax_docs.py --source scaling-book --max-chars 8000
python3 scripts/fetch_jax_docs.py --source pallas-docs --max-chars 8000
python3 scripts/fetch_jax_docs.py --source jax-llm-examples-readme --max-chars 8000
python3 scripts/fetch_jax_docs.py --source xla-serving-readme --max-chars 8000
python3 scripts/fetch_jax_docs.py --source tpu-sync-readme --max-chars 8000
python3 scripts/fetch_jax_docs.py --source llm-d-readme --max-chars 8000
python3 scripts/fetch_jax_docs.py --source torchtpu-readme --max-chars 8000
python3 scripts/fetch_jax_docs.py --changelog jax --max-chars 6000
python3 scripts/fetch_jax_docs.py --changelog equinox --max-chars 6000
python3 scripts/fetch_jax_docs.py --pypi qwix
python3 scripts/fetch_jax_docs.py --pypi torch-tpu
python3 scripts/fetch_jax_docs.py --pypi tpu-sync-jax
python3 scripts/fetch_jax_docs.py --pypi xla-saved-model
python3 scripts/fetch_jax_docs.py --pypi xla-saved-model-runner
python3 scripts/fetch_jax_docs.py --pypi vllm-tpu
python3 scripts/fetch_jax_docs.py --pypi pyrefly-shape-extensions
python3 scripts/fetch_jax_docs.py --pypi ai-edge-litert
python3 scripts/fetch_jax_docs.py --pypi litert-torch
python3 scripts/fetch_jax_docs.py --pypi litert-quantizer
python3 scripts/fetch_jax_docs.py --pypi litert-cli
python3 scripts/fetch_jax_docs.py --pypi google-metrax
python3 scripts/fetch_jax_docs.py --pypi transformer-engine-jax
python3 scripts/fetch_jax_docs.py --pypi warp-lang
python3 scripts/fetch_jax_docs.py --pypi ml-goodput-measurement
python3 scripts/fetch_jax_docs.py --pypi google-cloud-mldiagnostics
python3 scripts/fetch_jax_docs.py --pypi keras-hub
python3 scripts/fetch_jax_docs.py --pypi treescope
python3 scripts/fetch_jax_docs.py --pypi ml-dtypes
```

### Built-in Source Keys
- **Documentation sources (`--source`)**:
  - `nvidia-jax-toolbox` (`https://docs.nvidia.com/jax-toolbox/dev/llms.txt`)
  - `cloud-tpu-jax-ai-stack` (`https://docs.cloud.google.com/tpu/docs/jax-ai-stack.md.txt`)
  - `cloud-tpu-overview` (`https://docs.cloud.google.com/tpu/docs/intro-to-tpu.md.txt`)
  - `cloud-tpu-pytorch` (`https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu.md.txt`)
  - `cloud-pathways-intro` (`https://docs.cloud.google.com/ai-hypercomputer/docs/workloads/pathways-on-cloud/pathways-intro.md.txt`)
  - `shardy-docs` (`https://openxla.org/shardy`)
  - `stablehlo-docs` (`https://openxla.org/stablehlo`)
  - `stablehlo-readme` (`https://raw.githubusercontent.com/openxla/stablehlo/main/README.md`)
  - `xla-serving-readme` (`https://raw.githubusercontent.com/openxla/xla-serving/main/README.md`)
  - `xla-serving-docs` (`https://xla-serving.readthedocs.io/en/latest/`)
  - `tpu-sync-readme` (`https://raw.githubusercontent.com/google/tpu-sync/main/README.md`)
  - `llm-d-readme` (`https://raw.githubusercontent.com/llm-d/llm-d/main/README.md`)
  - `litert-readme` (`https://raw.githubusercontent.com/google-ai-edge/LiteRT/main/README.md`)
  - `ml-drift-readme` (`https://raw.githubusercontent.com/google-ai-edge/ml-drift/main/README.md`)
  - `maxtext-agents` (`https://raw.githubusercontent.com/AI-Hypercomputer/maxtext/main/AGENTS.md`)
  - `jax-tpu-embedding-agents` (`https://raw.githubusercontent.com/jax-ml/jax-tpu-embedding/main/AGENTS.md`)
  - `tokamax-docs` (`https://openxla.org/tokamax/`)
  - `tokamax-readme` (`https://raw.githubusercontent.com/openxla/tokamax/main/README.md`)
  - `pallas-docs` (`https://pallas.jax.dev/`)
  - `vllm-jax-readme` (`https://raw.githubusercontent.com/vllm-project/vllm-jax/main/README.md`)
  - `vllm-jax-docs` (`https://docs.vllm.ai/projects/vllm-jax/en/latest/`)
  - `tpu-inference-readme` (`https://raw.githubusercontent.com/vllm-project/tpu-inference/main/README.md`)
  - `sglang-jax-readme` (`https://raw.githubusercontent.com/sgl-project/sglang-jax/main/README.md`)
  - `torchtpu-readme` (`https://raw.githubusercontent.com/google-pytorch/torch_tpu/main/README.md`)
  - `torchtpu-docs` (`https://torchtpu.readthedocs.io/`)
  - `jaxtyping-faq` (`https://docs.kidger.site/jaxtyping/faq/`)
  - `bonsai-readme` (`https://raw.githubusercontent.com/jax-ml/bonsai/main/README.md`)
  - `jax-llm-examples-readme` (`https://raw.githubusercontent.com/jax-ml/jax-llm-examples/main/README.md`)
  - `scaling-book` (`https://jax-ml.github.io/scaling-book/`)
  - `jax-whats-new` (`https://raw.githubusercontent.com/jax-ml/jax/main/docs/whats-new.md`)
  - `tpu-codesign-guide` (`https://raw.githubusercontent.com/AI-Hypercomputer/tpu-codesign/main/docs/guide.md`)
  - `tpu-recipes-readme` (`https://raw.githubusercontent.com/AI-Hypercomputer/tpu-recipes/main/README.md`)
  - `gpu-recipes-readme` (`https://raw.githubusercontent.com/AI-Hypercomputer/gpu-recipes/main/README.md`)
  - `transformer-engine-readme` (`https://raw.githubusercontent.com/NVIDIA/TransformerEngine/main/README.rst`)
  - `warp-jax-docs` (`https://raw.githubusercontent.com/NVIDIA/warp/main/docs/user_guide/interoperability/jax.rst`)
  - `metrax-readme` (`https://raw.githubusercontent.com/google/metrax/main/README.md`)
  - `litert-jax-overview` (`https://ai.google.dev/edge/litert/models/convert_jax`)
- **Changelog keys (`--changelog`)**: `jax`, `flax`, `optax`, `orbax`, `grain`, `qwix`, `tunix`, `equinox`.

## 3. Anti-Staleness Verification Checklist

Before finalizing an architecture or writing migration code:
1. Check latest PyPI releases (`--pypi jax`, `--pypi ml-dtypes`, `--pypi flax`, `--pypi google-metrax`, `--pypi orbax-checkpoint`, `--pypi qwix`, `--pypi google-tunix`, `--pypi transformer-engine-jax`, `--pypi warp-lang`, `--pypi ml-goodput-measurement`, `--pypi google-cloud-mldiagnostics`, `--pypi keras-hub`, `--pypi treescope`, `--pypi pyrefly`, `--pypi pyrefly-shape-extensions`, `--pypi ruff`, `--pypi torch-tpu`, `--pypi tpu-sync-jax`, `--pypi xla-saved-model`, `--pypi xla-saved-model-runner`, `--pypi vllm-tpu`, `--pypi ai-edge-litert`, `--pypi litert-torch`, `--pypi litert-quantizer`, `--pypi litert-cli`) and never emit frozen `jax-ai-stack`, archived `pytype`, EOL `aqtp`/`aqt`, archived `xpk`, archived `torchprime`, retired/unmanaged `tpu-raiden-jax`/`tpu-raiden-torch`, deprecated `ai-edge-torch`/`ai-edge-quantizer`, unpublished `ai-edge-jax` (404 on PyPI), or deprecated `torch-xla`.
2. Confirm API promotions or removals in `--changelog jax` (for example, `jax.pallas` [`jax.experimental.pallas.ops` stays under `experimental`], `jax.shard_map`, `jax.export`, `jax.executor`, `jax.avals`, `jax.fwd_and_bwd`, `jax_allowed_constants_max_bytes`, `DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3`/`_X4`, `jax.copy_to_host_async`, Python `3.14t` + `jax.thread_guard`, `jax.new_ref`, `jax.ffi`, removal of `pallas.triton`, and Shardy behavior).
3. Verify TPU SKU flags (`v5e`, `v5p`, `v6e`, `TPU7x` Ironwood, `8t`/`8i`/`8tx`/`8i Max`), Cloud Pathways GA, `TorchTPU`, and Hopper/Blackwell CUDA flags against `cloud-tpu-jax-ai-stack`, `cloud-tpu-overview`, `cloud-pathways-intro`, `cloud-tpu-pytorch`, `torchtpu-docs`, and `nvidia-jax-toolbox`.
4. Verify StableHLO compatibility, Python-free XSE (`xla-saved-model` / `xla-serving-docs`) / PJRT runtime changes, KV-cache tiering (`tpu-sync-readme` ABI lock) / `vllm-jax-docs` / `tpu-inference-readme` / `llm-d 1.1` routing, `jaxtyping-faq`, and on-device GPU backends against `stablehlo-docs`, `xla-serving-readme`, `tpu-sync-readme`, `llm-d-readme`, `litert-readme`, and `ml-drift-readme`.
5. Read `maxtext-agents` before modifying or configuring MaxText training jobs.
