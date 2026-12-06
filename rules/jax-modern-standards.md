---
trigger: glob
globs: "**/*.py, **/pyproject.toml, **/requirements*.txt"
description: Enforce late-2026 JAX AI Stack standards (JAX 0.12+, Shardy, Flax NNX/Equinox, Optax, Orbax v1, Grain, Pallas, vLLM-JAX/NSE) and guard against deprecated APIs.
---

# Late-2026 JAX AI Stack Standards

Apply these non-negotiable standards whenever generating, editing, or reviewing JAX code and dependency manifests.

## 1. Dependencies & Packaging
- **Do NOT use `jax-ai-stack` metapackage**: It is frozen on PyPI at `2025.10.28` (`jax==0.8.0`). Pin individual packages explicitly instead (e.g., `jax>=0.12.1`, `flax>=0.12.12`, `optax>=0.2.9`, `orbax-checkpoint>=0.11.40`, `grain>=0.2.18`).
- **Do NOT add EOL or archived packages**: Reject `JAXopt` (use Optax or Optimistix), `JetStream` (archived read-only Feb 1, 2026; use `vLLM-JAX` or `SGLang-JAX`), `dm-haiku`, `Trax`, `Objax`, `Elegy`, `T5X`, `PaxML`, and `Praxis`.
- **Do NOT import Hugging Face `transformers` `Flax*` classes**: All `Flax*` and `TF*` classes were removed in `transformers` v5 (Dec 2025). Load Safetensors directly into Flax NNX / MaxText / Bonsai / EasyDeL, or use `torchax` or Keras 3.

## 2. Core JAX (`0.12.1+`) & Sharding
- **Use Shardy (default MLIR partitioner)**: Write global-array code with `jax.jit` + `NamedSharding`/`PartitionSpec`, Explicit Sharding (`AxisType.Explicit`, `jax.typeof(x).sharding`), or top-level `jax.shard_map`. Never reference legacy `GSPMD` or `jax_use_shardy_partitioner` (retired/no-op).
- **Avoid `jax.pmap` in new code**: Since JAX 0.9.2, `pmap` lowers onto `jit` + `shard_map` without implicit input resharding. Use `jax.jit` + `NamedSharding` or `jax.shard_map`.
- **Use top-level APIs**: Import `jax.pallas`, `jax.shard_map`, and `jax.export` directly; never import `jax.experimental.pallas`, `jax.experimental.shard_map`, or `jax.experimental.export`, and never archive raw `jit().lower().compiler_ir()` for cross-version deployment.
- **Use modern callbacks**: Replace removed `jax.experimental.host_callback` with `jax.debug.callback` or `jax.experimental.io_callback`.
- **Use typed PRNG keys**: Prefer `jax.random.key` over legacy untyped `jax.random.PRNGKey`.
- **Mutable buffers**: Prefer `jax.new_ref` / `jax.ref` when scoped in-place state (metrics, KV caches) simplifies `jit`/`grad` code cleanly.

## 3. Modeling, Training & Data
- **Default to Flax NNX or Equinox**: Never author new modules in `flax.linen`, `dm-haiku`, or `Trax`. Use `flax.nnx` (`nnx.bridge` for incremental Linen migration) or pure-functional `equinox`.
- **Standardize training plumbing**: Use `optax` (`optax.chain`, AdamW/Muon/Shampoo, L-BFGS), `orbax.checkpoint.v1` (OCDBT/TensorStore, `CheckpointLayout` for Safetensors), and `grain` (`MapDataset`/`IterDataset` with atomic Orbax iterator checkpointing).

## 4. Kernels, FFI & Serving
- **Respect the Continuum of Abstraction**: Profile first with XProf before optimizing; prefer OpenXLA **Tokamax** kernels and **Qwix** quantization rules before dropping down to `jax.pallas`, NVIDIA CuTe DSL (`cutlass.jax.cutlass_call`), or `jax.ffi`. Never use legacy XLA custom call registration (`register_custom_call_target`).
- **Modern serving & edge targets**: Never build new `jax2tf -> TF Serving` or `JetStream` pipelines. Use `vLLM-JAX` or `SGLang-JAX` for LLMs; **XLA Serving Engine (`XSE`, `openxla/xla-serving`; formerly NSE) + Orbax Serialization** or **Direct PJRT C API** (C++/Rust/Go AOT `.pjrt` or StableHLO) for Python-free unary serving; and **Qwix ODML + LiteRT / LiteRT-LM** or **`jax.export` (StableHLO) -> IREE** (`.vmfb`) for edge deployment.
