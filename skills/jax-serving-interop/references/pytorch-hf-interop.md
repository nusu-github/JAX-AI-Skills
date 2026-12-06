# Post-Transformers-v5 Interop: Safetensors, Native JAX Models, `torchax`, & Keras 3

In **December 2025**, Hugging Face `transformers` v5 removed all `Flax*` (`FlaxAutoModel`, `FlaxPreTrainedModel`, etc.) and `TF*` classes. Choose one of the active 2026 paths below depending on whether you want pure JAX execution, minimal PyTorch code changes, or multi-backend portability.

---

## 1. Post-Transformers-v5 Path Selection

| Path | Best For | Weight Source | Key Tradeoffs |
| :--- | :--- | :--- | :--- |
| **Direct Safetensors + Native JAX** (**Bonsai**, **MaxText**, **MaxDiffusion**, custom NNX) | Maximum TPU/GPU speed, Shardy/Explicit sharding, Qwix/Tokamax | HF `.safetensors` via **Orbax `options.CheckpointLayout.SAFETENSORS`** | Requires verifying weight name & transpose mapping once per architecture |
| **EasyDeL** (`erfanzar/EasyDeL`) | HF-compatible JAX/NNX training, post-training & serving | Direct HF Hub Safetensors auto-conversion | Batteries-included HF ergonomics in JAX NNX |
| **`torchax`** (`google/torchax`) | Running existing PyTorch/HF models on TPU/JAX with minimal edits | Existing PyTorch `state_dict` / HF `from_pretrained` | Fast adoption; requires checking ops registry & avoiding dynamic control flow |
| **Keras 3** (`KERAS_BACKEND=jax`) | Teams targeting JAX, PyTorch, and TF from one model definition | KerasHub / `.weights.h5` / Safetensors | Portable `keras.distribution`; slightly coarser control than raw NNX + Shardy |
| **`vllm-torchtpu`** | Pure LLM serving of unmodified PyTorch HF models on TPU | Standard HF PyTorch checkpoint | Best if you only need TPU inference without maintaining JAX model code |

---

## 2. Direct Safetensors Loading via Orbax v1 (`options.CheckpointLayout.SAFETENSORS`)

`orbax-checkpoint` (`0.11.40+`, Nov 2026) supports direct Safetensors loading via **`ocp.options.CheckpointLayout.SAFETENSORS`** (including `load_pytree_async`), allowing direct device-sharded loading onto TPU/GPU meshes without first materializing full FP weights in host RAM.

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

For sharded multi-file checkpoints (`model.safetensors.index.json`), load shard-by-shard into mapped Flax NNX `nnx.State` leaves, apply any required transposes on device, and re-save as **Orbax OCDBT** (`orbax.checkpoint.v1`) for 2x faster distributed restarts during training.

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

- **Bonsai (`jax-ml/bonsai`)**: Official `jax-ml` repository of minimal, hackable pure **Flax NNX** models (Qwen 3 in ~400 LOC, Gemma 3, Mamba-2, DINOv3, ViT, ConvNeXt, ResNet50). Ideal starting point for research, custom attention variants, and clean Safetensors weight loaders.
- **MaxText & MaxDiffusion (`AI-Hypercomputer/maxtext`, `AI-Hypercomputer/maxdiffusion`)**: Google Cloud production-scale pure JAX implementations with built-in HF Safetensors <-> Orbax converters, Shardy/Pathways parallelism, and Tokamax/Qwix integration (Gemma 4, DeepSeek-V3, Qwen 3/3.8, Kimi-K2, Llama, Flux/Flux.2-Klein, Wan 2.1/2.2, LTX-2).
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

## 6. Keras 3 on JAX (`keras.distribution`)

When cross-framework portability across JAX, PyTorch, and TensorFlow is required, set `KERAS_BACKEND="jax"` **before importing `keras`**:

```python
import os
os.environ["KERAS_BACKEND"] = "jax"

import jax
import keras

# Distribute seamlessly across TPU/GPU devices backed by JAX SPMD / Shardy
distribution = keras.distribution.DataParallel(devices=jax.devices())
keras.distribution.set_distribution(distribution)
# Use keras.distribution.ModelParallel + LayoutMap for tensor/pipeline parallelism
# Use keras_rs.layers.DistributedEmbedding for TPU SparseCore recommendation tables
```
