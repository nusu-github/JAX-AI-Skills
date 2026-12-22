---
trigger: glob
globs: "**/*.py, **/pyproject.toml, **/requirements*.txt"
description: Universal late-2026 JAX AI guardrails and progressive routing to jax-advisor.
---

# Late-2026 JAX Guardrails

**Golden Rule**: Treat **`must`** rules below as hard blockers in new/edited code; treat **`should`** rules as adaptable guidance without unsolicited repo-wide rewrites. Load `jax-advisor` and `<jax-advisor-dir>/references/jax-engineering-principles.md` for `J-*` rules.

## 1. Dependencies & Packaging (`must`)
- **Ban `jax-ai-stack`**: Frozen (`2025.10.28`). Pin packages explicitly on Python `>=3.12`: `jax>=0.12.2`, `ml-dtypes>=0.7.0`, `flax>=0.12.12`, `optax>=0.2.9`, `orbax-checkpoint>=0.12.13`, `grain>=0.2.19`, `qwix>=0.1.10`.
- **Ban EOL/unmanaged**: Reject `pytype`, `JAXopt`, `JetStream`, `torch_xla`, `tpu-raiden-jax`/`torch`, `ai-edge-torch` (`litert-torch`), `dm-haiku`, `Trax`, `Objax`, `Elegy`, `T5X`, `PaxML`/`Praxis`.
- **Declare `scipy`**: `scipy` is optional in `jax>=0.12.2`; declare `scipy` if importing `scipy` or `jax.experimental.sparse.linalg`.
- **Ban `transformers` `Flax*`/`TF*`**: Removed in v5; load `.safetensors` into NNX/MaxText/Bonsai/EasyDeL/Keras 3, or use `TorchTPU`/`torchax`.

## 2. Core JAX (`0.12.2+`), Sharding & Numerics (`must`)
- **Shardy & APIs**: Use `jax.jit` + `NamedSharding`/`PartitionSpec`, `AxisType.Explicit`, `with jax.set_mesh(mesh):` (not `with mesh:`), top-level `jax.pallas` (`jax.experimental.pallas.ops` stays `experimental`), `jax.shard_map`, `jax.export`, `jax.executor`. Ban `GSPMD`, `jax_use_shardy_partitioner`, `pmap`/`device_put_sharded`/`device_put_replicated`/`PmapSharding`, `host_callback`, `pallas.triton`/`jaxlib.triton`, `psend`/`precv`, `register_custom_call_target`, `jax2tf`, `PRNGKey` (use `jax.random.key`), `flax.linen` (new code), `jax_use_simplified_jaxpr_constants` (`jax_embedded_constants_max_bytes=-1`), `jax_accurate_default_erfc`, `qr(mode="full")`, high-dim `jnp.dot` (`a.ndim>=2,b.ndim>2`), and post-donation `donate_argnums` reads.
- **Derivatives & precision**: `jax.grad(..., with_logs=True)` returns **backward-pass** logs (`has_aux=True` = forward aux). `jax.experimental.hijax.HiPrim` is experimental (keep `custom_vjp`/`custom_jvp`). `dot_general_ext` lacks AD/`vmap` (wrap via Qwix/`custom_vjp` in training). Enable **Stochastic Rounding** only in training; use deterministic **RTN** at inference.

## 3. `@jit`, Typing & Testing (`must`)
- **JIT soundness**: Ban `.item()`, `float()`, `np.asarray()`, `block_until_ready()`, `print()` (`IDIOM-001`) and `random.*`/`np.random.*` (`IDIOM-002`) inside `@jit`. Hoist nested `@jit` closures (`IDIOM-005`). Trace scalar `float`s unless governing static shapes or Python branching (`IDIOM-010`).
- **Types & Ruff**: Place `@jax.jit` outermost above `@jaxtyped(typechecker=beartype)`/`@chex.assert_max_traces` (`IDIOM-003`). Omit `from __future__ import annotations` and Ruff `FA` (`IDIOM-004`/`012`; `ignore=["F722","E731","E741"]`, `B023` on). `Pyrefly` is non-SemVer; `@static_jaxtyping` is experimental (`pyrefly-shape-extensions`: `from shape_extensions import static_jaxtyping`, not `jaxtyping`).
- **Step purity**: Keep `train_step` I/O-free; set `jax_num_cpu_devices` in `tests/conftest.py` (`IDIOM-009`).

## 4. Spoke Routing
Route specialized tasks via `jax-advisor` to `jax-core-sharding`, `jax-training-stack`, `jax-kernels-perf`, `jax-serving-interop` (native C++/Rust/Go, `TorchTPU`, `TPU Sync`), and `jax-testing-debugging`.
