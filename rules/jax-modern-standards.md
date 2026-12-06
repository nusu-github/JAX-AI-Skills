---
trigger: glob
globs: "**/*.py, **/pyproject.toml, **/requirements*.txt"
description: Enforce late-2026 JAX AI Stack standards (JAX 0.12+, Shardy, Flax NNX/Equinox, Pathways GA, Optax, Orbax v1, Grain, Stochastic Rounding, TPU Sync, llm-d, J-* engineering hygiene) and guard against deprecated APIs.
---

# Late-2026 JAX AI Stack Standards

**Applicability (Golden Rule)**: Treat **must** rules (removed APIs, trace-time soundness, training-only Stochastic Rounding, host-sync/RNG traps inside `@jit`) as hard blockers in new and edited code; treat **should** rules (defaults, refactoring, structural style) as adaptable guidance. Apply the spirit over the letter—never perform unsolicited repo-wide rewrites during small, targeted bug fixes. See `skills/jax-advisor/references/jax-engineering-principles.md` for complete `J-*` guidance.

## 1. Dependencies & Packaging
- **Do NOT use `jax-ai-stack` metapackage**: It is frozen on PyPI at `2025.10.28` (`jax==0.8.0`). Pin individual packages explicitly instead (e.g., `jax>=0.12.1`, `flax>=0.12.12`, `optax>=0.2.9`, `orbax-checkpoint>=0.11.40`, `grain>=0.2.18`).
- **Do NOT add EOL or archived packages**: Reject `JAXopt` (use Optax or Optimistix), `JetStream` (archived read-only Feb 1, 2026; use `vLLM-JAX`, `SGLang-JAX`, or `llm-d 1.0`), `dm-haiku`, `Trax`, `Objax`, `Elegy`, `T5X`, `PaxML`, and `Praxis`.
- **Do NOT import Hugging Face `transformers` `Flax*` classes**: All `Flax*` and `TF*` classes were removed in `transformers` v5 (Dec 2025). Load Safetensors directly into Flax NNX / MaxText / Bonsai / EasyDeL, or use `TorchTPU` (`device_map="tpu"`), `torchax`, or Keras 3.

## 2. Core JAX (`0.12.1+`), Sharding & Cloud Pathways GA
- **Use Shardy (default MLIR partitioner)**: Write global-array code with `jax.jit` + `NamedSharding`/`PartitionSpec`, Explicit Sharding (`AxisType.Explicit`, `jax.typeof(x).sharding`), or top-level `jax.shard_map`. Never reference legacy `GSPMD` or `jax_use_shardy_partitioner` (retired/no-op).
- **Avoid `jax.pmap` in new code**: Since JAX 0.9.2, `pmap` lowers onto `jit` + `shard_map` without implicit input resharding. Use `jax.jit` + `NamedSharding` or `jax.shard_map`.
- **Use top-level APIs**: Import `jax.pallas`, `jax.shard_map`, and `jax.export` directly; never import `jax.experimental.pallas`, `jax.experimental.shard_map`, or `jax.experimental.export`, and never archive raw `jit().lower().compiler_ir()` for cross-version deployment.
- **Use modern callbacks & typed keys**: Replace removed `jax.experimental.host_callback` with `jax.debug.callback` or `jax.experimental.io_callback`; prefer `jax.random.key` over legacy untyped `jax.random.PRNGKey`, and `jax.new_ref` / `jax.ref` when scoped in-place state simplifies `jit`/`grad` cleanly.
- **Configure Cloud Pathways GA for multi-slice fleets**: Set `JAX_PLATFORMS=proxy` with `pathwaysutils` (built on IFRT) for elastic single-controller runs, persistent GCS compilation caching, colocated Python sidecars (shared-memory Grain/Orbax on TPU hosts), and host-memory snapshots that reshard dynamically down to `N-1` slices on node faults.
- **Test sharding cheap & loop cleanly**: Unit-test sharding logic on a single CPU before allocating TPUs, and prefer `lax.fori_loop` over unrolled loops to reduce compile time and HBM overhead.

## 3. Modeling, Training & Low-Precision Numerics
- **Default to Flax NNX or Equinox**: Never author new modules in `flax.linen`, `dm-haiku`, or `Trax`. Use `flax.nnx` (`nnx.bridge` for incremental Linen migration) or pure-functional `equinox`.
- **Standardize training plumbing**: Use `optax` (`optax.chain`, AdamW/Muon/Shampoo, L-BFGS), `orbax.checkpoint.v1` (OCDBT/TensorStore, `CheckpointLayout` for Safetensors), and `grain` (`MapDataset`/`IterDataset` with atomic Orbax iterator checkpointing).
- **Apply Stochastic Rounding (SR) safely in FP8 / INT4 / FP4**:
  - **Training-only**: Enable SR only during training (via Cloud TPU MXU hardware SR abstracted by **Qwix**, or Blackwell `NVFP4BlockScaling` backward pass); always use deterministic **RTN** for inference.
  - **Reproducibility**: Seed globally with typed `jax.random.key(...)` so SR runs remain reproducible.
  - **Divergence triage**: Inspect gradient norms on unstable low-precision runs — vanishing gradient norms suggest enabling SR, whereas exploding gradients indicate another bug (LR, scaling, or numerical stability). Keep continuous batch=1 video/world-model streams in native BF16 to avoid cross-chunk FP8 quantization drift.

## 4. Kernels, FFI, TPU Fleet Serving & Interop
- **Respect the Continuum of Abstraction**: Profile first with XProf (or GKE Managed XProf on Ray TPU workers) before optimizing; prefer OpenXLA **Tokamax** kernels and **Qwix** quantization rules before dropping down to `jax.pallas`, NVIDIA CuTe DSL (`cutlass.jax.cutlass_call`), or `jax.ffi`. Never use legacy XLA custom call registration (`register_custom_call_target`).
- **TPU Fleet Serving & RL Weight Transfers**: Pair `vLLM-JAX` / `SGLang-JAX` with **`TPU Sync`** (`tpu-sync-jax`, lock-free `PJRT_RawBuffer` KV-cache tiering and RL weight transfers outside XLA) and **`llm-d 1.0`** (`GKE Inference Gateway` prefix/session routing, `DisaggregatedSet` P/D/E disaggregation, and RL cooperative time-slicing).
- **Choose PyTorch vs JAX intentionally**: Use **`TorchTPU`** (`device_map="tpu"`) to stay 100% PyTorch on TPUs; use **`torchax`** + XProf for staged migration (porting only latency bottlenecks to pure JAX); use **Native JAX** for Pathways elasticity, Pallas/Shardy vertical integration, compiler-first SciML, and lowest per-step latency.
- **Python-free & edge targets**: Never build new `jax2tf -> TF Serving` or `JetStream` pipelines. Use **XLA Serving Engine (`XSE`, `openxla/xla-serving`; formerly NSE) + Orbax Serialization** or **Direct PJRT C API** (C++/Rust/Go AOT `.pjrt` or StableHLO) for Python-free unary serving; target **Qwix ODML + `ML Drift`** (`google-ai-edge/ml-drift`, replacing legacy TFLite GPU delegate modules) inside **LiteRT / LiteRT-LM** or **`jax.export` (StableHLO) -> IREE** (`.vmfb`) for edge GPUs.

## 5. JAX-Shaped Engineering & Testing Hygiene (`J-*`)
- **`J-JAX-SHAPED` & `J-ASYNC-HOTPATH`**: Separate domain math from imperative execution mechanics when porting from PyTorch/TF/NumPy. Inside `@jit`, **must** avoid `.item()`, `print()`, `block_until_ready()`, and host RNG (`random.*`, `np.random.*`); use `jax.debug.callback` or cadence-throttled host telemetry, explicit `jax.random.key` + `split`, `lax.scan`/`lax.fori_loop` over unrolled Python loops, `lax.cond`/`jnp.where` over data-dependent branches, and static padding/bucketing (`jax.export.symbolic_shape` at export).
- **`J-STRONG-TYPES`**: Prefer typed PyTrees (`nnx.Module`, `equinox.Module`, `flax.struct.dataclass`, `NamedTuple`) over raw untyped dicts/tuples. Always place `@jax.jit` outermost **above** `@jaxtyped(typechecker=beartype)` so shape validation runs once at trace time with zero runtime overhead; pair `AxisType.Explicit` with `jax.eval_shape` to catch silent all-gathers and shape mismatches statically.
- **`J-SANS-IO-STEP`**: Keep pure compiled step math (`loss_fn`, `train_step`, `eval_step`) strictly separate from Grain data loading, Orbax checkpointing, and GCS/host telemetry I/O so step logic stays deterministic and fast to unit-test. Validate sharding locally on a single CPU using `XLA_FLAGS="--xla_force_host_platform_device_count=8"` (or `chex.set_n_cpu_devices`) before allocating TPUs/GPUs.
- **`J-INVARIANT-TESTS`**: Write tests that verify mathematical, compilation, and sharding invariants—never tautological tests that mirror constants or mocked formulas. Cover 1-device vs. N-device `NamedSharding` numerical parity, `jax.test_util.check_grads`, `chex.assert_max_traces(fn, n=1)`, finite outputs, and eager/`jit`/`jax.export` round-trip parity.
- **`J-SINGLE-PATH`**: Expose one canonical implementation path per capability—avoid permanent duplicate legacy/modern wrappers after refactoring, and retire temporary `nnx.bridge` seams once modules migrate.
- **`J-FFI-BOUNDARY` & `J-DOCUMENTED-MAGIC`**: Keep numerical/domain logic in JAX or pure core modules and restrict `jax.ffi` / PJRT C API / `XSE` glue strictly to buffer descriptors, layout checks, and status translation (`J-FFI-BOUNDARY`). Document why hardware- or compiler-coupled constants (`XLA_FLAGS`, Pallas `block_shape`/VMEM tiles, mesh axes, quantization epsilons, warmup steps) were chosen and what breaks if altered (`J-DOCUMENTED-MAGIC`).
- **`J-NO-META-DOCS`**: Document the current end-state only in code comments, docstrings, and markdown—never leave migration diaries, release-delta recaps, or agent self-reports.
