---
trigger: model_decision
description: Activate when designing JAX ML architectures, choosing JAX libraries, migrating legacy JAX/Flax/TF code, writing JAX tests or debugging JIT re-tracing, optimizing TPU/GPU performance, or deploying JAX models (including Python-free PJRT/XSE/LiteRT/IREE C++/Rust/Go/edge runtimes).
---

# JAX AI Stack Advisor Routing

Follow this progressive workflow whenever a task involves designing, auditing, testing, debugging, optimizing, migrating, or deploying JAX systems:

1. **Activate the Hub Skill First**: Call `lookup_skill` on `jax-advisor` and note its `[Skill directory: <jax-advisor-dir>]` path (or `.agents/skills/jax-advisor` in portable workspace copies; never assume `skills/jax-advisor` exists relative to the user's working directory when installed globally). Map user requirements onto the late-2026 JAX AI Stack using the hub's decision trees and version matrix.
2. **Audit Existing Repositories Before Recommending Changes**: Run `PYTHONDONTWRITEBYTECODE=1 python3 "<jax-advisor-dir>/scripts/audit_jax_project.py" <target_path> --json` to detect legacy or below-floor dependencies (`DEPS-001..006`), removed or deprecated APIs (`API-001..023`), `@jit` / host-sync / `jaxtyping` / Ruff / Grain / `pytest` idioms (`IDIOM-001..012`), and Python/native `modern_signals`.
3. **Consult JAX Engineering Principles (`J-*`)**: Read `"<jax-advisor-dir>/references/jax-engineering-principles.md"` during architecture design, framework porting, typing/linting setup (`Pyrefly` + `Ruff` + `jaxtyping`), Python-free native runtime design, and code review -- separating `must` soundness blockers from `should` structural defaults.
4. **Route to the Targeted Spoke Skill**:
   - **`jax-core-sharding`**: Shardy (`AxisType.Explicit`, `NamedSharding`, `with jax.set_mesh(mesh):`), `jax.shard_map`, `jax.vjp`, `CompilerEffortLevel`, `pinned_host` offloading, `Ref`s, typed PRNG keys, and `Pyrefly` / `Ruff` / `jaxtyping`.
   - **`jax-training-stack`**: Flax NNX / Equinox, Optax, Orbax v1, Grain, Cloud Pathways GA, Goodput & `scaling-book` Roofline math, MaxText / `jax-llm-examples` / Bonsai / Tunix RL, and SciML domain stacks.
   - **`jax-kernels-perf`**: XProf & NVIDIA JAX-Toolbox profiling, Tokamax, Qwix quantization & training-only Stochastic Rounding, `jax.pallas`, `@executor.jit` GPU Schedule Mode, CuTe DSL, and `jax.ffi`.
   - **`jax-serving-interop`**: `jax.export` (StableHLO), `vLLM-JAX` / `SGLang-JAX`, `llm-d`, `TPU Sync`, XSE (`xla-saved-model`), Direct PJRT C API, LiteRT (`ML Drift`) / IREE, Safetensors, and `TorchTPU` / `torchax` / Keras 3.
   - **`jax-testing-debugging`**: Virtual multi-CPU `pytest` (`conftest.py`), anti-mirage invariant tests, `check_grads` (`x64`), `Hypothesis`, `checkify`, Pallas `interpret=True`, resharded Orbax+Grain resume parity, re-trace diagnosis, and microbenchmarking.
5. **Verify Fast-Moving APIs Live**: Run `PYTHONDONTWRITEBYTECODE=1 python3 "<jax-advisor-dir>/scripts/fetch_jax_docs.py" --list` (and query `--source`, `--changelog`, or `--pypi`) before asserting recent flags, Cloud TPU SKU availability (GA vs. Preview), or kernel signatures.
