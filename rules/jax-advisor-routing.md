---
trigger: model_decision
description: Activate when designing JAX ML architectures, choosing JAX libraries, migrating legacy JAX/Flax/TF code, optimizing TPU/GPU performance, or deploying JAX models.
---

# JAX AI Stack Advisor Routing

Follow this progressive workflow whenever a task involves designing, auditing, optimizing, migrating, or deploying JAX systems:

1. **Load the Hub Skill First**: Start with `jax-advisor` (`skills/jax-advisor/SKILL.md`) to map requirements onto the late-2026 JAX AI Stack (`JAX 0.12+`, Shardy, Flax NNX/Equinox, Optax, Orbax v1, Grain, Pathways, Tokamax, Qwix, Pallas, MaxText, Tunix, vLLM-JAX, NSE).
2. **Audit Existing Repositories Before Recommending Changes**: Run `python3 skills/jax-advisor/scripts/audit_jax_project.py <target_path>` (add `--json` for structured triage) to surface stale dependencies (`jax-ai-stack`), removed APIs (`host_callback`, `transformers` `Flax*`), retired flags (`jax_use_shardy_partitioner`), and legacy idioms (`pmap`, `flax.linen`, `PRNGKey`, `jax2tf`).
3. **Route to the Targeted Spoke Skill**:
   - **`jax-core-sharding`**: Shardy auto/explicit sharding (`AxisType.Explicit`, `NamedSharding`), `jax.shard_map`, `jax.new_ref`/`jax.ref`, `jax.experimental.hijax`, callbacks, typed PRNG keys, `Chex`/`jaxtyping`.
   - **`jax-training-stack`**: Flax NNX, Equinox, Optax, Orbax v1, Grain, Pathways, MaxText/MaxDiffusion/Bonsai/Levanter/EasyDeL, Tunix, and SciML domain stacks.
   - **`jax-kernels-perf`**: XProf profiling, NVIDIA JAX-Toolbox, Continuum of Abstraction, Tokamax, Qwix quantization, `jax.pallas`, NVIDIA CuTe DSL (`cutlass.jax.cutlass_call`), `jax.ffi`.
   - **`jax-serving-interop`**: `vLLM-JAX`, `SGLang-JAX`, Orbax Serialization + Neptune Serving Engine (NSE), Qwix ODML + LiteRT, Safetensors loading, `torchax`, Keras 3.
4. **Verify Fast-Moving APIs Live**: Run `python3 skills/jax-advisor/scripts/fetch_jax_docs.py` (or consult official `.md.txt` Cloud TPU docs, `https://docs.nvidia.com/jax-toolbox/dev/llms.txt`, Developer Knowledge MCP, or upstream GitHub `docs/` / `CHANGELOG.md` / `AGENTS.md`) before asserting recent flags, TPU hardware capabilities, or kernel signatures.
