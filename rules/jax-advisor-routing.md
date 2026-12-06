---
trigger: model_decision
description: Activate when designing JAX ML architectures, choosing JAX libraries, migrating legacy JAX/Flax/TF code, optimizing TPU/GPU performance, or deploying JAX models.
---

# JAX AI Stack Advisor Routing

Follow this progressive workflow whenever a task involves designing, auditing, optimizing, migrating, or deploying JAX systems:

1. **Load the Hub Skill First**: Start with `jax-advisor` (`skills/jax-advisor/SKILL.md`) to map requirements onto the late-2026 JAX AI Stack (`JAX 0.12+`, Shardy, Flax NNX/Equinox, Optax, Orbax v1, Grain, **Cloud Pathways GA**, Tokamax, Qwix, Pallas, MaxText, Tunix, **`TPU Sync`**, **`llm-d 1.0`**, `vLLM-JAX`, **`XSE`**, **`TorchTPU`**, **`ML Drift`**).
2. **Audit Existing Repositories Before Recommending Changes**: Run `python3 skills/jax-advisor/scripts/audit_jax_project.py <target_path>` (add `--json` for structured triage) to surface stale dependencies (`jax-ai-stack`), removed APIs (`host_callback`, `transformers` `Flax*`), retired flags (`jax_use_shardy_partitioner`), legacy idioms (`pmap`, `flax.linen`, `PRNGKey`, `jax2tf`, `jax.experimental.{pallas,shard_map,export}`), and `@jit` anti-patterns (`IDIOM-001..003`).
3. **Consult JAX Engineering Principles (`J-*`)**: Read `skills/jax-advisor/references/jax-engineering-principles.md` during architecture design, PyTorch/TF porting, and code review to uphold native `J-*` standards—applying `must` soundness blockers vs. `should` defaults, separating domain math from execution mechanics, and testing invariants rather than tautologies.
4. **Route to the Targeted Spoke Skill**:
   - **`jax-core-sharding`**: Shardy auto/explicit sharding (`AxisType.Explicit`, `NamedSharding`), `jax.shard_map`, Ironwood `TP=2`, batch=1 Ulysses context parallelism, `jax.new_ref`/`jax.ref`, `jax.experimental.hijax`, callbacks, typed PRNG keys, `Chex`/`jaxtyping`.
   - **`jax-training-stack`**: Flax NNX, Equinox, Optax, Orbax v1, Grain, **Cloud Pathways GA** (`JAX_PLATFORMS=proxy`, `pathwaysutils`, N-1 elasticity, colocated sidecars), 3-layer Goodput, MaxText/MaxDiffusion/Bonsai/Levanter/EasyDeL, Tunix (`tpu-sync-jax`, `llm-d 1.0` RL time-slicing), and SciML domain stacks.
   - **`jax-kernels-perf`**: XProf & **Ray on GKE + Managed XProf** profiling, NVIDIA JAX-Toolbox, Continuum of Abstraction, Tokamax, Qwix quantization & training-only **Stochastic Rounding** (RTN for inference), `jax.pallas`, NVIDIA CuTe DSL (`cutlass.jax.cutlass_call`), `jax.ffi`.
   - **`jax-serving-interop`**: `jax.export` / StableHLO, **`TPU Sync`**, **`llm-d 1.0`**, `vLLM-JAX`, `SGLang-JAX`, **XLA Serving Engine (`XSE`)** + Orbax Serialization / Direct PJRT C API, Qwix ODML + LiteRT / LiteRT-LM (**`ML Drift`**) & IREE, Safetensors loading, **`TorchTPU`** vs. `torchax` staged porting, Keras 3.
5. **Verify Fast-Moving APIs Live**: Run `python3 skills/jax-advisor/scripts/fetch_jax_docs.py` (including `tpu-sync-readme`, `llm-d-readme`, `ml-drift-readme`, `xla-serving-readme`, and `nvidia-jax-toolbox`, or consult official `.md.txt` Cloud TPU docs, Developer Knowledge MCP, or upstream GitHub `docs/` / `CHANGELOG.md` / `AGENTS.md`) before asserting recent flags, TPU hardware capabilities (`TPU 8t`/`8i`/`8tx`/`8i Max`, Ironwood), or kernel signatures.
