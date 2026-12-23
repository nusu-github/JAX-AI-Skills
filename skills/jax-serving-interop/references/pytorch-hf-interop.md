# Post-Transformers-v5 Interop: Safetensors, Native JAX, `TorchTPU`, `torchax`, & Keras 3

In **December 2025**, Hugging Face `transformers` v5 removed all `Flax*` (`FlaxAutoModel`, `FlaxPreTrainedModel`, etc.) and `TF*` classes. As of late 2026, running on Cloud TPUs no longer mandates rewriting PyTorch into JAX: choose between **100% PyTorch (`TorchTPU` OSS)**, **staged migration (`torchax`)**, **direct Safetensors + Native JAX**, or **Keras 3**.

---

## 1. Post-Transformers-v5 Path Selection

| Path | Best For | Weight Source | Key Tradeoffs |
| :--- | :--- | :--- | :--- |
| **Direct Safetensors + Native JAX** (**Bonsai**, **MaxText**, **MaxDiffusion**, custom NNX) | Maximum TPU/GPU speed, Pathways elasticity, Shardy, Pallas/Qwix/Tokamax | HF `.safetensors` via **Orbax `options.CheckpointLayout.SAFETENSORS`** | Requires verifying weight name & transpose mapping once per architecture |
| **EasyDeL** (`erfanzar/EasyDeL`) | HF-compatible JAX/NNX training, post-training & serving | Direct HF Hub Safetensors auto-conversion | Batteries-included HF ergonomics in JAX NNX |
| **`TorchTPU` OSS** (`google-pytorch/torch_tpu`, `0.3.0+`) | 100% PyTorch on TPU (`transformers` v5, `Diffusers`, `TorchTitan`, `TorchRec`, `VeRL`, `Ray`); **replaces deprecated `PyTorch/XLA` (`torch_xla`)** | Existing PyTorch `state_dict` / `torch.device("tpu")` / `device_map="tpu"` | Zero JAX rewrite; lacks Pathways single-controller & deep JAX compiler control |
| **`torchax`** (`google/torchax`) | Gradual PyTorch-to-JAX migration & **staged porting** (Visko blueprint) | Existing PyTorch `state_dict` / HF `from_pretrained` | Mixes PyTorch modules with `jax.jit`, Shardy & Pallas; check ops registry |
| **Keras 3** (`KERAS_BACKEND=jax`) | Teams targeting JAX, PyTorch, and TF from one model definition | KerasHub / `.weights.h5` / Safetensors | Portable `keras.distribution`; slightly coarser control than raw NNX + Shardy |
| **`vLLM-TorchTPU` / `SGLang-TorchTPU`** | Pure LLM/VLM serving of unmodified PyTorch HF models on TPU (`vllm-project/vllm-torchtpu`, distinct from JAX `vllm-jax`) | Standard HF PyTorch checkpoint | Best if you only need TPU inference without maintaining JAX model code |

### 1.1 `TorchTPU` OSS (`torch_tpu`, Oct 2026) vs. `torchax` vs. Native JAX

Co-developed with Meta and open-sourced in **October 2026** (`https://github.com/google-pytorch/torch_tpu`, `pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu` to pull CPU `torch` rather than CUDA `torch`; never mix public PyPI with private `--extra-index-url` registries), **`TorchTPU` OSS** brings native PyTorch (`eager` debug + `torch.compile`, `torch.device("tpu")`, `tpu_dist` distributed collectives) directly to Cloud TPUs, replacing both **deprecated `PyTorch/XLA` (`torch_xla`)** and **archived `AI-Hypercomputer/torchprime`** (`DEPS-002`, archived Mar 2026), while **`google-pytorch/tpu-agent-suite`** (`https://github.com/google-pytorch/tpu-agent-suite`) bundles onboarding skills for Antigravity, Claude Code, and Codex. Choose the lowest-friction tier that satisfies your compiler and scaling requirements:

| Dimension | `TorchTPU` OSS (`torch_tpu 0.3.0+`) | `torchax` (`google/torchax`) | Native JAX (Flax NNX / MaxText / Bonsai) |
| :--- | :--- | :--- | :--- |
| **Execution Model** | Native PyTorch (`torch.device("tpu")`, `eager` debug + `torch.compile`, `tpu_dist`) | `__torch_dispatch__` tensor wrapper lowering into `jax.jit` / XLA | Pure JAX tracing (`jax.jit`, Shardy SPMD, XLA) |
| **Ecosystem & Frameworks** | HF `transformers` v5 (`device_map="tpu"`), `Diffusers`, **`TorchTitan` + SimpleFSDP**, **`TorchRec`**, **`vLLM-TorchTPU`** (`vllm-project/vllm-torchtpu`), **`SGLang-TorchTPU`**, **`VeRL`**, **`Ray`**, `tpu-sync-torch`, Preview `tpu-agent-suite` | Gradual hybrid PyTorch + `call_jax` (Optax, Shardy, Tokamax/Pallas Attention, `torchax.interop.JittableModule`) | **Cloud Pathways GA** (`JAX_PLATFORMS=proxy`), **Pallas / Tokamax**, **Qwix**, **Orbax**, **Grain**, **MaxText**, `tpu-sync-jax` |
| **Code Migration Effort** | **Zero JAX rewrite** (replaces deprecated `torch_xla` with standard PyTorch APIs) | **Incremental** (swap only hot blocks to JAX via `call_jax` / XProf) | **Full JAX port** (verify weight transposes & parity harness) |
| **Best Fit** | Teams staying 100% PyTorch on TPUs across pretraining, recs (`TorchRec`), RL (`VeRL`/`Ray`), or serving | Multimodal / world-model teams needing fast TPU bring-up + selective JAX kernel tuning | **Pathways** single-controller elasticity, **Pallas/Shardy** vertical integration, **SciML**, lowest per-step latency |

```python
# Install: pip install "torch_tpu>=0.3.0" --extra-index-url https://download.pytorch.org/whl/cpu
import torch
import torch_tpu  # registers the "tpu" device backend and tpu_dist collectives
from transformers import AutoModelForCausalLM

dev = torch.device("tpu")
# Runs unmodified PyTorch weights natively on TPU without JAX code or deprecated torch_xla
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-32B", device_map="tpu")
```

---

## 2. Direct Safetensors Loading via Orbax v1 (`SafetensorsLayout`, `0.12.13+`)

`orbax-checkpoint` (`0.12.13+`, Dec 2026) supports direct Safetensors loading via **`ocp.options.CheckpointLayout.SAFETENSORS`** (`SafetensorsLayout`), including **`F8_E8M0`** block-scaled FP8/MXFP8 scales, header-cached parallel multi-file streaming, and **`ocp.load` / `ocp.load_async`** (replacing deprecated `load_pytree*`) -- streaming directly onto sharded TPU/GPU meshes without materializing full FP weights in host RAM.

```python
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from orbax.checkpoint import v1 as ocp
from safetensors import safe_open

# 1. Inspect Safetensors keys, shapes, and dtypes before building target abstract tree
with safe_open("model.safetensors", framework="np") as f:
  keys = list(f.keys())

# 2. Load directly into sharded abstract ShapeDtypeStruct targets via Orbax v1
mesh = jax.make_mesh((4,), ("tp",))
abstract_state = {
    "model.embed_tokens.weight": jax.ShapeDtypeStruct(
        (vocab, hidden), jnp.bfloat16, sharding=NamedSharding(mesh, P(None, "tp"))
    ),
    # ... remaining parameter specs matching Safetensors tensor layout ...
}
with ocp.Context(checkpoint_layout=ocp.options.CheckpointLayout.SAFETENSORS):
  loaded = ocp.load("model.safetensors", abstract_state)
```

For sharded multi-file checkpoints (`model.safetensors.index.json`), Orbax `0.12.13+` caches parsed headers for parallel loading; apply any required transposes on device and re-save as **Orbax OCDBT / Zarr v3** (`orbax.checkpoint.v1`) for faster distributed restarts during training.

---

## 3. PyTorch -> JAX Weight Mapping & Parity Verification Checklist

Silent layout or math mismatches are the #1 failure mode when porting Hugging Face Safetensors weights to Flax NNX / JAX. Check every item below:

| Layer / Concept | PyTorch Layout / Convention | Flax NNX / JAX Convention | Required Conversion / Check |
| :--- | :--- | :--- | :--- |
| **`Linear` / `Dense`** | `(out_features, in_features)` | `(in_features, out_features)` | **Transpose `.T`** (`jnp.swapaxes(w, -1, -2)`) |
| **`Conv2d`** | `NCHW`: `(C_out, C_in, kH, kW)` | `NHWC`: `(kH, kW, C_in, C_out)` | **Permute `(2, 3, 1, 0)`** (and verify input `NHWC` layout) |
| **`Conv1d`** | `(C_out, C_in, kW)` | `(kW, C_in, C_out)` | **Permute `(2, 1, 0)`** |
| **Embeddings & Tied LM Head** | Embed `(V, D)`; `lm_head` `(V, D)` | Embed `(V, D)`; `nnx.Linear(D, V)` is `(D, V)` | Copy embed; **transpose `lm_head` to `(D, V)`** or contract via `einsum("btd,vd->btv")` |
| **LayerNorm / RMSNorm** | `weight` `(D,)`, `bias` `(D,)` | `scale` `(D,)`, `bias` `(D,)` | Check `eps` (`1e-5` vs `1e-6`) and **Gemma `+1` offset** (`x * (1 + scale)` vs `x * scale`) |
| **Attention QKV & GQA** | Often fused `qkv_proj` or separate `q/k/v` | Often `(D, num_heads, head_dim)` | Verify reshape order `(num_heads, head_dim)` vs `(head_dim, num_heads)` and `num_kv_heads` |
| **RoPE Rotary Pairs** | **Split-half** (`[:d//2]`, `[d//2:]` in Llama/Qwen) vs **interleaved** (`[0::2]`, `[1::2]` in DeepSeek) | Must match checkpoint's pretraining rotation | **Check rotation pairing!** Wrong RoPE parity fails subtly on long contexts |
| **Dtype & Accumulation** | Often stored in `bf16` or `fp16` | `bf16` params with `fp32` softmax/norm/logits | Cast norm stats & softmax logits to `jnp.float32`; verify `jax.lax.Precision` |

### Mandatory Numerical Parity Test Harness

Never deploy a converted checkpoint without comparing forward logits against the PyTorch reference on identical integer token IDs:

```python
import numpy as np

# Compare jax_logits vs pt_logits on fixed deterministic token batch [B, S]
jax_np = np.asarray(jax_logits, dtype=np.float32)
pt_np = pt_logits.float().cpu().numpy()
diff = np.abs(jax_np - pt_np)
cos_sim = float(
    np.sum(jax_np * pt_np) / (np.linalg.norm(jax_np) * np.linalg.norm(pt_np) + 1e-8)
)
top1_match = float(np.mean(np.argmax(jax_np, axis=-1) == np.argmax(pt_np, axis=-1)))
assert cos_sim > 0.9999 and top1_match > 0.99, f"Parity mismatch: cos={cos_sim}, max_diff={diff.max()}"
```

---

## 4. Native JAX Model Sources (Post-Transformers v5)

- **Bonsai (`jax-ml/bonsai`) & `jax-llm-examples` (`jax-ml/jax-llm-examples`)**: Official `jax-ml` repositories — **Bonsai** provides hackable **Flax NNX** models (Qwen 3 in ~400 LOC, Gemma 3, Mamba-2, DINOv3), while **`jax-llm-examples`** provides high-MFU pure-JAX `@jax.shard_map` + Pallas/Tokamax models (Gemma 4, DeepSeek R1, Llama 4, Qwen 3, Kimi K2, GPT-OSS, Nemotron 3 Nano).
- **DeepMind `Gemma` (`google-deepmind/gemma`, `gemma>=4.0.1`) & `Simply` (`google-deepmind/simply`)**: Official DeepMind JAX `gemma` package (`pip install gemma`) for multimodal Gemma inference/SFT, and `simply` for minimal self-contained LLM/RL research (*install `simply` from GitHub, not unrelated PyPI `simply`*).
- **MaxText & MaxDiffusion (`AI-Hypercomputer/maxtext`, `AI-Hypercomputer/maxdiffusion`)**: Google Cloud production-scale pure JAX implementations with built-in HF Safetensors <-> Orbax converters, Shardy/Pathways parallelism, and Tokamax/Qwix integration (Gemma 4, DeepSeek-V3, Qwen 3/3.8, Olmo MoE, Kimi-K2/K3, Llama, Flux/Flux.2-Klein, Wan 2.1/2.2, LTX-2).
- **EasyDeL (`erfanzar/EasyDeL`)**: Community ecosystem bridging HF Hub Safetensors configs directly into Flax NNX models with sharding, training, and inference utilities.

---

## 5. `torchax` (`google/torchax`) — PyTorch Frontend for JAX / TPU

`torchax` subclasses `torch.Tensor` (`torchax.tensor.Tensor`) around a `jax.Array` and intercepts PyTorch operators via `__torch_dispatch__`, lowering them to JAX/XLA without rewriting PyTorch model classes.

```python
import jax
import torch
import torchax
from torchax.interop import JittableModule, call_jax, call_torch

# 1. Global dispatch mode: run any PyTorch / HF module on JAX devices
torchax.enable_globally()
model = MyPyTorchModel().to("jax")

# 2. Wrap stateful nn.Module for @jax.jit compilation (first call traces & compiles)
jitted = JittableModule(model)
out = jitted(torch.ones((2, 64), device="jax"))

# 3. Mix JAX transformations (e.g., Optax, Shardy) with PyTorch modules
# Use call_jax(jax_fn, *torch_args) or call_torch(pt_fn, *jax_args)
```

**`torchax` Best Practices**:
- Wrap execution in `JittableModule` (or `jax.jit`) rather than relying on eager mode inside loops—eager dispatch incurs Python overhead per op.
- Keep static tensor shapes and avoid data-dependent Python branching (`if tensor.sum() > 0:`) inside jitted forward passes.
- Audit unimplemented ops in the `torchax` ops registry early; move hot attention/MoE blocks to `call_jax(tokamax.splash_attention, ...)` if needed.

---

## 6. Staged Porting & Batch=1 Real-Time Streaming Pattern (Visko Blueprint)

When bringing latency-sensitive PyTorch multimodal, audio, or continuous world-model pipelines onto Cloud TPUs, avoid an all-or-nothing rewrite. Follow the **Visko Real-Time World-Model Blueprint (Oct 2026)**:

### 6.1 Three-Stage Porting Workflow (`torchax` -> XProf -> Selective JAX)

1. **Fast TPU Bring-Up (`torchax` + Pallas Attention)**: Execute the PyTorch pipeline on TPU with `torchax` + `JittableModule`, dispatching attention ops to **Pallas Attention** (`tokamax.splash_attention` via `call_jax`).
2. **Profile with XProf**: Capture an XProf trace on the live TPU slice to isolate exact host-to-device gaps, Python dispatch overhead, and unoptimized kernels instead of guessing.
3. **Selective Pure JAX Port (`J-JAX-SHAPED`, `J-SINGLE-PATH`)**: Rewrite *only* the latency-bottleneck components in pure JAX on the TPU slice.
   - **Separate Domain Math from PyTorch Mechanics (`J-JAX-SHAPED`)**: Never port imperative Python loops, hidden mutable state, dynamic branching, or per-step `.item()`/`print()` host syncs 1-to-1; rewrite with `jax.lax.scan` / `lax.fori_loop`, `lax.cond` / `jnp.where`, typed PyTree state + `jax.random.key`, and static shapes.
   - **Retire Duplicate Wrapper Paths (`J-SINGLE-PATH`)**: Treat `torchax` (`call_jax` / `call_torch`) as a staged seam, not a permanent dual codebase—delete the redundant PyTorch wrapper once a module is verified in pure JAX (see [jax-engineering-principles.md](../../jax-advisor/references/jax-engineering-principles.md)).

### 6.2 Batch-Size-1 Continuous Video & World-Model Rules

| Rule | Why It Matters at `batch=1` | Production Configuration |
| :--- | :--- | :--- |
| **Ulysses Context Parallelism** | Beats Tensor Parallelism and Ring Attention on `batch=1` real-time frames | Split sequence/spatiotemporal tokens across devices and swap into head-sharded layout via `all-to-all` |
| **Native `bfloat16` Precision** | Avoids cross-chunk **FP8 quantization drift** across long continuous streams | Keep stream state, residual caches, and chunked generation in native **`jnp.bfloat16`** |
| **Persistent XLA Compilation Cache** | Eliminates multi-minute cold compile stalls on worker restarts/autoscaling | Set `JAX_COMPILATION_CACHE_DIR` (or `jax.config.update("jax_compilation_cache_dir", ...)` / GCS cache) for sub-minute restarts |

```python
import jax

# Enable persistent XLA compilation caching for sub-minute serving worker restarts
jax.config.update("jax_compilation_cache_dir", "gs://my-bucket/xla_cache")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 2.0)
```

> **Complementary Video Diffusion & Migration Verification Tips**: Unit-test sharding specs on **virtual multi-CPU devices** (`jax.config.update("jax_num_cpu_devices", 8)` or `JAX_NUM_CPU_DEVICES=8`, `IDIOM-009` — never a single CPU where `NamedSharding` and collectives degrade to no-ops) before reserving TPU slices, wrap denoising step loops in **`jax.lax.fori_loop`** to shrink XLA compile time and HBM overhead, benchmark MFU against **MaxText**, and gate full PyTorch-to-JAX ports with `torch`-free execution parity harnesses as formalized in **T2J-Bench (`google-research/t2j-bench`, `TWINHARNESS`)** (*targeting **`flax.nnx`** / **`equinox`** rather than T2J-Bench's legacy `flax.linen` training targets*).

---

## 7. Keras 3 & KerasHub on JAX (`keras-hub 0.34+`, `keras.distribution`)

After `transformers` v5 dropped `Flax*`, **`KerasHub`** (`keras-team/keras-hub`, `pip install "keras-hub>=0.34.1"`, unifying former KerasNLP and KerasCV) provides cross-framework pretrained text, vision, and audio models with built-in LoRA/PEFT and `keras.distribution` on JAX. Set `KERAS_BACKEND="jax"` **before importing `keras` or `keras_hub`**:

```python
import os
os.environ["KERAS_BACKEND"] = "jax"

import jax
import keras
import keras_hub

# Distribute seamlessly across TPU/GPU devices backed by JAX SPMD / Shardy
distribution = keras.distribution.DataParallel(devices=jax.devices())
keras.distribution.set_distribution(distribution)

lm = keras_hub.models.CausalLM.from_preset("gemma3_instruct_4b", dtype="bfloat16")
lm.backbone.enable_lora(rank=8)
# Use keras.distribution.ModelParallel + LayoutMap for tensor/pipeline parallelism
```
