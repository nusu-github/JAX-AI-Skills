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
  - `https://docs.cloud.google.com/tpu/docs/intro-to-tpu.md.txt` (TPU v6e Trillium, v7 Ironwood, TPU 8t / 8i / 8tx / 8i Max architecture details)
- **Coverage**: Cloud TPU topologies, Cloud Pathways GA (`JAX_PLATFORMS=proxy`), GKE/Slurm runtime flags, Ray on GKE + Managed XProf profiling, and official JAX AI Stack cloud guidance.

### Channel 3: Google Developer Knowledge MCP
- **Endpoint**: `https://developerknowledge.googleapis.com/mcp`
- **Usage**: When Developer Knowledge MCP is configured in the host environment, query it for structured, up-to-date Google Cloud TPU, Pathways, and AI Hypercomputer docs rather than scraping HTML pages.

### Channel 4: Upstream GitHub `docs/` & `CHANGELOG.md` (Ground Truth)
When verifying exact API promotions, flag removals, or recent releases, inspect raw Markdown/RST docs and changelogs directly in upstream repositories:

| Project | Canonical Repository | What to Check |
| :--- | :--- | :--- |
| **JAX** | `jax-ml/jax` | `CHANGELOG.md`, `docs/` (promotions like `jax.pallas`, `jax.shard_map`, Shardy, `jax.new_ref`, `HiJAX`) |
| **Flax NNX** | `google/flax` | `docs/`, `CHANGELOG.md` (`nnx`, `nnx.bridge`, `nnx.Rngs`) |
| **Optax** | `google-deepmind/optax` | `docs/`, `CHANGELOG.md` (Muon, Shampoo, L-BFGS) |
| **Orbax** | `google/orbax` | `checkpoint/CHANGELOG.md`, `docs/` (`orbax.checkpoint.v1`, OCDBT, `CheckpointLayout` Safetensors, XSE (formerly NSE) export) |
| **Grain** | `google/grain` | `CHANGELOG.md`, `docs/` (`MapDataset`, `IterDataset`, atomic iterator checkpointing) |
| **Qwix** | `google/qwix` | `README.md`, `docs/` (`QuantizationRule`, PTQ/QAT/LoRA/ODML, `fp8`/`int4`/`nf4`) |
| **Tunix** | `google/tunix` | `README.md`, `docs/` (GRPO, GSPO, Agentic RL, Gemma 4) |
| **Tokamax** | `openxla/tokamax` | `README.md`, `docs/` (Splash/Paged/Ring Attention, MLA, MoE Grouped MatMul) |
| **Shardy** | `openxla/shardy` | `https://openxla.org/shardy`, `docs/` |
| **StableHLO** | `openxla/stablehlo` | `https://openxla.org/stablehlo`, `docs/` (5yr/2yr compatibility, CHLO/VHLO bytecode, `jax.export` tutorials) |
| **XLA Serving Engine (XSE)** | `openxla/xla-serving` | `README.md`, `docs/` (`xla-saved-model`, C++ PJRT server containers, dynamic batching, AOT) |
| **TPU Sync** | `google/tpu-sync` | `README.md`, `docs/` (native C++ KV-cache tiering, `PJRT_RawBuffer`, `tpu-sync-jax` / `tpu-sync-torch`, RL weight transfer) |
| **llm-d** | `llm-d/llm-d` | `README.md`, `docs/` (`llm-d 1.0` CNCF Sandbox distributed serving, `DisaggregatedSet`, prefix/session routing, RL time-slicing) |
| **LiteRT / LiteRT-LM** | `google-ai-edge/LiteRT`, `google-ai-edge/LiteRT-LM` | `README.md`, `docs/` (on-device delegates, XNNPACK, mobile NPU, on-device LLMs) |
| **ML Drift** | `google-ai-edge/ml-drift` | `README.md`, `docs/` (cross-platform on-device GPU compute engine inside LiteRT replacing legacy TFLite GPU delegates) |
| **IREE** | `iree-org/iree` (`https://iree.dev`) | `docs/` (StableHLO -> `iree-compile` `.vmfb` -> C `iree-runtime` for Vulkan/Metal/RISC-V) |
| **vLLM-JAX** | `vllm-project/vllm-jax` | `README.md`, `docs/` (reorganized Oct 2026 from `tpu-inference`) |
| **SGLang-JAX** | `sgl-project/sglang-jax` | `README.md`, `docs/` |
| **Bonsai** | `jax-ml/bonsai` | `README.md` (NNX Gemma 3, Qwen 3, Mamba-2, DINOv3) |
| **Equinox** | `patrick-kidger/equinox` | `docs/`, releases |

### Channel 5: Official Repo `AGENTS.md` & `.agents/skills/`
Official Google/OpenXLA repositories embed agent-native operational guidance directly in source trees:
- **`AI-Hypercomputer/maxtext`**: `AGENTS.md` and `.agents/skills/` (flagship LLM training workflows, configs, TPU/GPU recipes).
- **`jax-ml/jax-tpu-embedding`**: `AGENTS.md` (SparseCore / TPU embedding conventions).
- **`google/skills`**: GKE TPU troubleshooting and cluster diagnostic skills.

## 2. Using `scripts/fetch_jax_docs.py`

Run [scripts/fetch_jax_docs.py](../scripts/fetch_jax_docs.py) from the `jax-advisor` skill directory (or pass its path) to inspect cataloged endpoints, fetch clean Markdown/text docs, inspect GitHub changelogs, or query PyPI release metadata without guessing versions.

```bash
# 1. View all CLI options
python3 scripts/fetch_jax_docs.py --help

# 2. List all built-in doc sources and changelog keys (offline)
python3 scripts/fetch_jax_docs.py --list
python3 scripts/fetch_jax_docs.py --list --json

# 3. Preview target URL without making a network request
python3 scripts/fetch_jax_docs.py --source nvidia-jax-toolbox --dry-run
python3 scripts/fetch_jax_docs.py --source stablehlo-docs --dry-run
python3 scripts/fetch_jax_docs.py --source tpu-sync-readme --dry-run
python3 scripts/fetch_jax_docs.py --source llm-d-readme --dry-run
python3 scripts/fetch_jax_docs.py --source ml-drift-readme --dry-run
python3 scripts/fetch_jax_docs.py --changelog jax --dry-run
python3 scripts/fetch_jax_docs.py --pypi orbax-checkpoint --dry-run

# 4. Fetch live content (truncated to manage context budget)
python3 scripts/fetch_jax_docs.py --source cloud-tpu-jax-ai-stack --max-chars 8000
python3 scripts/fetch_jax_docs.py --source xla-serving-readme --max-chars 8000
python3 scripts/fetch_jax_docs.py --source tpu-sync-readme --max-chars 8000
python3 scripts/fetch_jax_docs.py --source llm-d-readme --max-chars 8000
python3 scripts/fetch_jax_docs.py --source ml-drift-readme --max-chars 8000
python3 scripts/fetch_jax_docs.py --changelog jax --max-chars 6000
python3 scripts/fetch_jax_docs.py --pypi qwix
```

### Built-in Source Keys
- **Documentation sources (`--source`)**:
  - `nvidia-jax-toolbox` (`https://docs.nvidia.com/jax-toolbox/dev/llms.txt`)
  - `cloud-tpu-jax-ai-stack` (`https://docs.cloud.google.com/tpu/docs/jax-ai-stack.md.txt`)
  - `cloud-tpu-overview` (`https://docs.cloud.google.com/tpu/docs/intro-to-tpu.md.txt`)
  - `shardy-docs` (`https://openxla.org/shardy`)
  - `stablehlo-docs` (`https://openxla.org/stablehlo`)
  - `stablehlo-readme` (`https://raw.githubusercontent.com/openxla/stablehlo/main/README.md`)
  - `xla-serving-readme` (`https://raw.githubusercontent.com/openxla/xla-serving/main/README.md`)
  - `tpu-sync-readme` (`https://raw.githubusercontent.com/google/tpu-sync/main/README.md`)
  - `llm-d-readme` (`https://raw.githubusercontent.com/llm-d/llm-d/main/README.md`)
  - `litert-readme` (`https://raw.githubusercontent.com/google-ai-edge/LiteRT/main/README.md`)
  - `ml-drift-readme` (`https://raw.githubusercontent.com/google-ai-edge/ml-drift/main/README.md`)
  - `maxtext-agents` (`https://raw.githubusercontent.com/AI-Hypercomputer/maxtext/main/AGENTS.md`)
  - `jax-tpu-embedding-agents` (`https://raw.githubusercontent.com/jax-ml/jax-tpu-embedding/main/AGENTS.md`)
  - `tokamax-readme` (`https://raw.githubusercontent.com/openxla/tokamax/main/README.md`)
  - `vllm-jax-readme` (`https://raw.githubusercontent.com/vllm-project/vllm-jax/main/README.md`)
  - `sglang-jax-readme` (`https://raw.githubusercontent.com/sgl-project/sglang-jax/main/README.md`)
  - `bonsai-readme` (`https://raw.githubusercontent.com/jax-ml/bonsai/main/README.md`)
- **Changelog keys (`--changelog`)**: `jax`, `flax`, `optax`, `orbax`, `grain`, `qwix`, `tunix`, `equinox`.

## 3. Anti-Staleness Verification Checklist

Before finalizing an architecture or writing migration code:
1. Check latest PyPI releases (`--pypi jax`, `--pypi flax`, `--pypi orbax-checkpoint`, `--pypi qwix`, `--pypi google-tunix`) and never emit the frozen `jax-ai-stack` metapackage.
2. Confirm API promotions or removals in `--changelog jax` (for example, `jax.pallas`, `jax.shard_map`, `jax.export`, `jax.new_ref`, `jax.ffi`, and Shardy behavior).
3. Verify TPU SKU flags (`v6e`, Ironwood, `8t`/`8i`/`8tx`/`8i Max`), Cloud Pathways GA, and Hopper/Blackwell CUDA flags against `cloud-tpu-jax-ai-stack`, `cloud-tpu-overview`, and `nvidia-jax-toolbox`.
4. Verify StableHLO compatibility, Python-free XSE / PJRT runtime changes, KV-cache tiering / distributed routing, and on-device GPU backends against `stablehlo-docs`, `xla-serving-readme`, `tpu-sync-readme`, `llm-d-readme`, `litert-readme`, and `ml-drift-readme`.
5. Read `maxtext-agents` before modifying or configuring MaxText training jobs.
