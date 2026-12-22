# Portable Multi-Tool Routing Templates

When installing skills portably into a target project (`mkdir -p .agents/skills && cp -r skills/* .agents/skills/`), plugin-specific `rules/` files are not automatically loaded by external agent harnesses. Copy the minimal template for your tool below into your target repository (never at the root of `JAX-AI-Skills` itself, where `validate_plugin.py --strict` forbids root `AGENTS.md` / `GEMINI.md`).

All templates route JAX work to `.agents/skills/jax-advisor/SKILL.md`, [`jax-engineering-principles.md`](jax-engineering-principles.md), and the five spoke skills (`jax-core-sharding`, `jax-training-stack`, `jax-kernels-perf`, `jax-serving-interop`, `jax-testing-debugging`).

---

## 1. Claude Code (`CLAUDE.md`)

```markdown
# JAX AI Stack Routing

For any JAX, Flax, Optax, Orbax, Grain, Pallas, Shardy, TPU/GPU kernel, or deployment task:
1. Read `.agents/skills/jax-advisor/SKILL.md` and `.agents/skills/jax-advisor/references/jax-engineering-principles.md` (`J-*` rules).
2. Audit the repository first with:
   `PYTHONDONTWRITEBYTECODE=1 python3 .agents/skills/jax-advisor/scripts/audit_jax_project.py . --json`
   (checks `DEPS-001..006`, `API-001..022`, `IDIOM-001..012`, and modern signals).
3. Load only the needed spoke skill under `.agents/skills/`:
   - `jax-core-sharding` (Shardy, `shard_map`, VJP `saveable_args`, `Ref`, `Pyrefly`/`jaxtyping`)
   - `jax-training-stack` (Flax NNX, Equinox, Optax, Orbax v1, Grain, Pathways GA, MaxText, Tunix)
   - `jax-kernels-perf` (XProf, Tokamax, Qwix/SR, `jax.pallas`, `@executor.jit`, CuTe DSL, `jax.ffi`)
   - `jax-serving-interop` (`jax.export`, `vLLM-JAX`, `TPU Sync`, `llm-d`, XSE, PJRT, IREE, LiteRT, `TorchTPU`/`torchax`)
   - `jax-testing-debugging` (`pytest` CPU meshes, `check_grads`, `checkify`, Pallas `interpret=True`, benchmarking)
4. Verify fast-moving APIs/PyPI metadata via `PYTHONDONTWRITEBYTECODE=1 python3 .agents/skills/jax-advisor/scripts/fetch_jax_docs.py --list`.
```

---

## 2. Cursor (`.cursor/rules/jax-advisor.mdc`)

```markdown
---
description: Route JAX 0.12.2+ architecture, training, kernel, serving, and testing tasks through .agents/skills/jax-advisor.
globs:
  - "**/*.py"
  - "**/pyproject.toml"
  - "**/requirements*.txt"
alwaysApply: false
---

For JAX ecosystem tasks:
1. Read `.agents/skills/jax-advisor/SKILL.md` and `.agents/skills/jax-advisor/references/jax-engineering-principles.md` (`must` vs `should`).
2. Run `PYTHONDONTWRITEBYTECODE=1 python3 .agents/skills/jax-advisor/scripts/audit_jax_project.py . --json` (`DEPS-001..006`, `API-001..022`, `IDIOM-001..012`) before proposing refactors.
3. Delegate deep work to `.agents/skills/<spoke>/SKILL.md`: `jax-core-sharding`, `jax-training-stack`, `jax-kernels-perf`, `jax-serving-interop`, or `jax-testing-debugging`.
4. Verify live docs/versions with `PYTHONDONTWRITEBYTECODE=1 python3 .agents/skills/jax-advisor/scripts/fetch_jax_docs.py --list`.
```

---

## 3. Codex (`AGENTS.md`)

```markdown
# JAX AI Stack Routing

When working on JAX codebases, dependency manifests, or TPU/GPU/edge deployment:
1. Read `.agents/skills/jax-advisor/SKILL.md` and `.agents/skills/jax-advisor/references/jax-engineering-principles.md`.
2. Run `PYTHONDONTWRITEBYTECODE=1 python3 .agents/skills/jax-advisor/scripts/audit_jax_project.py . --json` to flag `DEPS-001..006`, `API-001..022`, and `IDIOM-001..012` before editing.
3. Open only the relevant spoke skill under `.agents/skills/`: `jax-core-sharding`, `jax-training-stack`, `jax-kernels-perf`, `jax-serving-interop`, or `jax-testing-debugging`.
4. Check fast-moving upstream docs and PyPI floors with `PYTHONDONTWRITEBYTECODE=1 python3 .agents/skills/jax-advisor/scripts/fetch_jax_docs.py --list`.
```

---

## 4. Gemini CLI (`GEMINI.md`)

```markdown
# JAX AI Stack Routing

For JAX 0.12.2+ architecture, modeling, kernel, serving, or testing tasks:
1. Read `.agents/skills/jax-advisor/SKILL.md` and `.agents/skills/jax-advisor/references/jax-engineering-principles.md` (`J-*` principles).
2. Run `PYTHONDONTWRITEBYTECODE=1 python3 .agents/skills/jax-advisor/scripts/audit_jax_project.py . --json` (`DEPS-001..006`, `API-001..022`, `IDIOM-001..012`) before drafting changes.
3. Load the relevant spoke skill under `.agents/skills/`: `jax-core-sharding`, `jax-training-stack`, `jax-kernels-perf`, `jax-serving-interop`, or `jax-testing-debugging`.
4. Verify recent APIs, TPU SKUs, and PyPI floors via `PYTHONDONTWRITEBYTECODE=1 python3 .agents/skills/jax-advisor/scripts/fetch_jax_docs.py --list`.
```
