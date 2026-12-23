#!/usr/bin/env python3
"""Static auditor for modern late-2026 JAX AI Stack compliance.

Scans a Python/JAX repository or single file for deprecated packages, retired
or promoted JAX/Flax/Transformers APIs, legacy flags, and modern 2026 signals.
Uses Python 3.10+ standard library only.
"""

from __future__ import annotations

import argparse
import ast
import configparser
import fnmatch
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

try:
    import tomllib
except ImportError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]


IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        "build",
        "dist",
        "target",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        "site-packages",
    }
)

CONFIG_EXTENSIONS = frozenset(
    {".yaml", ".yml", ".toml", ".json", ".cfg", ".ini", ".env", ".sh"}
)

NATIVE_MANIFEST_NAMES = frozenset(
    {"cmakelists.txt", "go.mod", "build.bazel", "build"}
)
NATIVE_SOURCE_EXTENSIONS = frozenset(
    {".cpp", ".cc", ".cxx", ".c", ".cu", ".cuh", ".h", ".hpp", ".hh", ".rs", ".go"}
)
PYTEST_CONFIG_NAMES = frozenset({"pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini"})

SEVERITY_ORDER = {"error": 3, "warning": 2, "info": 1}

IDIOM_006_ARRAY_RECOMMENDATION = (
    "Unconditional per-batch host array materialization (np.asarray/np.array) on a "
    "@jit return value inside a loop forces a synchronous D2H copy and stalls async "
    "device dispatch every step (J-ASYNC-HOTPATH). Keep arrays on device during "
    "training; for offline evaluation/extraction, consider 1-step async prefetch "
    "(dispatching batch t+1 before jax.device_get on batch t) or on-device Top-K/NMS "
    "reduction before D2H transfer."
)

RULE_RECOMMENDATIONS = {
    "DEPS-001": (
        "Do not rely on the frozen jax-ai-stack metapackage (pinned at 2025.10.28 / "
        "jax==0.8.0). Pin individual packages explicitly (e.g., jax>=0.12.2, "
        "flax>=0.12.12, optax>=0.2.9, orbax-checkpoint>=0.12.13, grain>=0.2.19)."
    ),
    "DEPS-002": (
        "Package is deprecated, retired, or unpublished on PyPI in 2026. Replace "
        "pytype -> pyrefly (default), pyright/basedpyright, or ty; jaxopt -> optax or "
        "optimistix; aqtp/aqt (EOL) -> qwix; jetstream -> vllm-jax, sglang-jax, or "
        "llm-d 1.1; xpk (archived) -> GoogleCloudPlatform/cluster-toolkit; "
        "torchprime (archived) -> TorchTPU (torch_tpu) / TorchTitan; trax/objax/elegy -> "
        "flax.nnx, equinox, or keras 3; t5x/paxml/praxis -> MaxText + flax.nnx; "
        "tpu-raiden-jax/tpu-raiden-torch (retired unmanaged PyPI names) -> "
        "tpu-sync-jax/tpu-sync-torch; ai-edge-torch -> litert-torch (or ai-edge-litert); "
        "ai-edge-quantizer -> litert-quantizer; ai-edge-jax (not on PyPI; internal target) "
        "-> jax.export + IREE or jax2tf + TFLiteConverter / ai-edge-litert."
    ),
    "DEPS-003": (
        "dm-haiku / haiku is in maintenance mode. Use Flax NNX (flax.nnx) or "
        "Equinox for new models."
    ),
    "DEPS-004": (
        "PyTorch/XLA (torch-xla / torch_xla) is deprecated on Cloud TPU (Oct 2026). "
        "Migrate to TorchTPU (torch_tpu) to stay 100% PyTorch on TPUs, torchax for "
        "staged porting, or native JAX."
    ),
    "DEPS-005": (
        "Explicit version constraint is below the recommended late-2026 JAX AI Stack "
        "floor. Upgrade minimum version pins where compatible (jax>=0.12.2 fixing TPU "
        "eigh >256 rows silent wrong eigenvalues/hangs [or jax==0.12.1 when paired "
        "with PyPI flax==0.12.12], jaxlib>=0.12.2 [or 0.12.1 w/ PyPI flax==0.12.12], "
        "flax>=0.12.12, optax>=0.2.9, orbax-checkpoint>=0.12.13, grain>=0.2.19, "
        "qwix>=0.1.10, beartype>=0.23, ai-edge-litert>=2.5.0, ml-dtypes>=0.7.0)."
    ),
    "DEPS-006": (
        "scipy is no longer a required runtime dependency of jax/jaxlib in JAX 0.12.2+. "
        "Code importing scipy or jax.experimental.sparse.linalg must declare scipy "
        "explicitly in project dependencies."
    ),
    "DEPS-007": (
        "PyPI flax==0.12.12 imports removed private symbol jax._src.tree_util._registry "
        "and crashes with ImportError on `from flax import nnx` under jax>=0.12.2. Pair "
        "PyPI flax==0.12.12 with jax==0.12.1 and jaxlib==0.12.1, or install flax>=0.12.13 "
        "(or google/flax Git main) when using jax>=0.12.2."
    ),
    "API-001": (
        "Hugging Face transformers v5 (Dec 2025) removed all Flax* classes. "
        "Load Safetensors directly with Orbax v1 CheckpointLayout, or use MaxText, "
        "Bonsai, EasyDeL, TorchTPU, torchax, or Keras 3."
    ),
    "API-002": (
        "jax.experimental.host_callback has been removed. Migrate to "
        "jax.debug.callback or jax.experimental.io_callback."
    ),
    "API-003": (
        "jax.experimental.pallas was promoted to top-level jax.pallas in JAX 0.12.1. "
        "Update imports and calls to jax.pallas."
    ),
    "API-004": (
        "jax.experimental.shard_map was promoted to top-level jax.shard_map. "
        "Update imports and calls to jax.shard_map."
    ),
    "API-005": (
        "Since JAX 0.9.2, jax.pmap is unified onto jax.jit + jax.shard_map without "
        "implicit input resharding. Prefer jax.jit with NamedSharding or top-level "
        "jax.shard_map."
    ),
    "API-006": (
        "GSPMD is retired and jax_use_shardy_partitioner is a retired/no-op flag. "
        "Remove legacy partitioner flags; Shardy is the standard MLIR partitioner."
    ),
    "API-007": (
        "jax2tf -> TF Serving is a legacy server path (TensorFlow 2.21 entered "
        "maintenance mode in March 2026). Prefer XLA Serving Engine (XSE, "
        "openxla/xla-serving; xla-saved-model) + Orbax Serialization or Direct PJRT C API "
        "for servers, and StableHLO -> IREE for pure-JAX edge; note that jax2tf -> "
        "SavedModel -> TFLiteConverter remains the documented OSS bridge when targeting "
        "LiteRT (ML Drift / mobile NPU .tflite), since ai_edge_jax is not on PyPI."
    ),
    "API-008": (
        "flax.linen is in maintenance mode. Prefer Flax NNX (flax.nnx) for new code "
        "and migrate existing Linen modules incrementally via nnx.bridge."
    ),
    "API-009": (
        "jax.random.PRNGKey creates legacy untyped keys. Prefer typed keys via "
        "jax.random.key()."
    ),
    "API-010": (
        "Legacy XLA custom call registration (register_custom_call_target) is "
        "superseded by jax.ffi (jax.ffi.register_ffi_target / jax.ffi.ffi_call)."
    ),
    "API-011": (
        "jax.experimental.export is deprecated. Migrate to top-level jax.export "
        "for portable StableHLO bytecode serialization (calling convention v10)."
    ),
    "API-012": (
        "Pallas Triton backend (jax.experimental.pallas.triton / jax.pallas.triton) "
        "and jaxlib.triton were removed in JAX 0.12.2. Migrate GPU Pallas kernels to "
        "jax.pallas.mosaic_gpu or official Triton bindings via jax_triton."
    ),
    "API-013": (
        "jax.experimental.thunky was promoted to top-level jax.executor in JAX 0.12.2 "
        "and is deprecated. Import and use jax.executor instead."
    ),
    "API-014": (
        "jax.lax.psend and jax.lax.precv were deprecated in JAX 0.12 for removal. "
        "Use jax.shard_map collectives such as jax.lax.ppermute, all_to_all, or psum_scatter."
    ),
    "API-015": (
        "jax_use_simplified_jaxpr_constants and jax_accurate_default_erfc were removed "
        "in JAX 0.12.2. Use jax_embedded_constants_max_bytes=-1 to embed constants in "
        "HLO, and remove legacy erfc toggles."
    ),
    "API-016": (
        "jax.device_put_sharded, jax.device_put_replicated, and jax.sharding.PmapSharding "
        "were removed in JAX 0.10.0. Use jax.device_put(x, NamedSharding(mesh, P(...))) "
        "or jax.make_array_from_process_local_data."
    ),
    "API-017": (
        "Using `with mesh:` directly as a context manager is deprecated since JAX 0.10.1. "
        "Use `with jax.set_mesh(mesh):` instead."
    ),
    "API-018": (
        "orbax.checkpoint.v1 save_pytree*, load_pytree*, and pytree_metadata are deprecated "
        "in orbax-checkpoint 0.12.13+. Use ocp.save / ocp.save_async, ocp.load / "
        "ocp.load_async, ocp.metadata, or save_checkpointables / load_checkpointables."
    ),
    "API-019": (
        "Legacy Orbax v0 checkpointer API detected (CheckpointManager / PyTreeCheckpointer / "
        "StandardCheckpointer). Prefer orbax.checkpoint.v1 (`from orbax.checkpoint import v1 "
        "as ocp`: ocp.training.Checkpointer, ocp.save, ocp.load)."
    ),
    "API-020": (
        "orbax.checkpoint.experimental.v1 is available at the canonical public "
        "orbax.checkpoint.v1 path in orbax-checkpoint 0.12.13+. Prefer "
        "`from orbax.checkpoint import v1 as ocp`."
    ),
    "API-021": (
        "jnp.linalg.qr(..., mode='full') is deprecated in JAX 0.12.2 (following NumPy 2.6). "
        "Use mode='reduced' (the default) instead."
    ),
    "API-022": (
        "High-dimensional jnp.dot(a, b) with a.ndim >= 2 and b.ndim > 2 is deprecated in "
        "JAX 0.12.2 (following NumPy 2.6). Use jnp.tensordot(a, b, axes=(-1, -2)) or "
        "jnp.matmul(a, b) instead."
    ),
    "API-023": (
        "warp.jax_experimental was deprecated in NVIDIA Warp 1.14 and removed in Warp "
        "1.18.0. Use top-level warp.jax_kernel(), warp.jax_callable(), warp.from_jax(), "
        "and warp.to_jax() (backed by jax.ffi) instead."
    ),
    "API-024": (
        "jax.sharding.SingleDeviceSharding is deprecated in JAX 0.12.1+. Use "
        "jax.sharding.make_single_device_sharding(device) to construct single-device "
        "shardings and jax.sharding.is_single_device_sharding(sharding) for runtime checks."
    ),
    "IDIOM-001": (
        "Host sync, numpy.asarray/array conversion, or print() directly inside a "
        "@jit-decorated function stalls async device dispatch, breaks tracing, or executes "
        "only at trace time (J-ASYNC-HOTPATH, J-JAX-SHAPED). Use jax.numpy.asarray for "
        "device arrays, jax.debug.callback for telemetry, or move .item() and "
        "block_until_ready() outside @jit."
    ),
    "IDIOM-002": (
        "Imperative host RNG (random / numpy.random) called directly inside a "
        "@jit-decorated function freezes trace-time constants on first trace and ignores "
        "step seeds (J-JAX-SHAPED). Pass an explicit jax.random.key and split with "
        "jax.random.split."
    ),
    "IDIOM-003": (
        "@jaxtyped or @chex.assert_max_traces is placed above @jit (J-STRONG-TYPES, "
        "J-INVARIANT-TESTS). Place @jax.jit outermost above @jaxtyped (so shape checks "
        "run once at trace time) and outermost above @chex.assert_max_traces(n=1) (so "
        "XLA traces rather than Python calls are counted)."
    ),
    "IDIOM-004": (
        "from __future__ import annotations stringifies annotations and breaks "
        "runtime/trace-time jaxtyping checks on PyTrees, dataclasses, and "
        "--jaxtyping-packages hooks (J-STRONG-TYPES). Remove __future__.annotations "
        "in jaxtyping-checked packages (Python 3.12-3.14)."
    ),
    "IDIOM-005": (
        "Nested @jit-decorated function defined and called locally inside an outer function "
        "without being returned or cached recreates a new closure on every outer call, "
        "causing repeated JIT cache misses and XLA recompilation (J-JAX-SHAPED, "
        "J-SINGLE-PATH). Hoist the @jit function to module top-level."
    ),
    "IDIOM-006": (
        "Unconditional per-step host scalar conversion (float/int/bool/.item()) on a "
        "@jit return value inside a loop forces a D2H sync and stalls async device "
        "dispatch every iteration (J-ASYNC-HOTPATH). Guard host reads behind a "
        "log_interval_steps cadence check or accumulate metrics on device."
    ),
    "IDIOM-007": (
        "jaxtyping annotations are present without package-wide or module-level "
        "runtime/static activation (--jaxtyping-packages, install_import_hook, "
        "@jaxtyped, or @static_jaxtyping), leaving shape/dtype contracts unchecked "
        "(J-STRONG-TYPES). Add beartype>=0.23 to dev dependencies and configure pytest "
        "--jaxtyping-packages=<pkg>,beartype.beartype."
    ),
    "IDIOM-008": (
        "Suppressing Ruff F821 with `# noqa` on 1D jaxtyping shape annotations hides "
        "real undefined-name bugs (J-STRONG-TYPES). Prepend a leading space in 1D axis "
        'strings (e.g., `Float[Array, " dim"]`) and remove `# noqa: F821`.'
    ),
    "IDIOM-009": (
        "Tests exercise JAX multi-device sharding/mesh APIs without configuring virtual "
        "CPU devices (`jax_num_cpu_devices` / `JAX_NUM_CPU_DEVICES`), causing bare "
        "`pytest` runs to degenerate silently to 1 CPU device (J-INVARIANT-TESTS, "
        'J-SANS-IO-STEP). Set `jax.config.update("jax_num_cpu_devices", 8)` at the top '
        "of `tests/conftest.py` and assert `jax.device_count() > 1`."
    ),
    "IDIOM-010": (
        "Float-typed or float-default parameter included in @jit static_argnames / "
        "static_argnums forces XLA recompilation on every distinct float value "
        "(J-JAX-SHAPED). Keep only shape- or branch-determining arguments (int, bool, "
        "str, Callable, or shape/branch-controlling floats) static and pass other float "
        "thresholds/weights as traced scalars."
    ),
    "IDIOM-011": (
        "Grain `MapDataset.batch(...).to_iter_dataset(...)` batches before iterator "
        "conversion, making `DatasetIterator` checkpoint offsets incompatible with "
        "`.to_iter_dataset(...).batch(...)` branches across worker/thread modes "
        "(J-SANS-IO-STEP). Convert via `.to_iter_dataset(...).batch(...)` uniformly."
    ),
    "IDIOM-012": (
        "`[tool.ruff.lint]` configuration conflicts with `jaxtyping` annotations "
        "(J-STRONG-TYPES). Never enable Ruff `FA` (`flake8-future-annotations`, which "
        "injects `from __future__ import annotations`), and include `\"F722\"` in "
        "`[tool.ruff.lint] ignore` (e.g., `ignore = [\"F722\", \"E731\", \"E741\"]`)."
    ),
    "IDIOM-013": (
        "Test mirage or ephemeral session path detected (J-INVARIANT-TESTS, "
        "J-NO-META-DOCS). Do not use bare early `return` inside `test_*` functions when "
        "optional dependencies, checkpoints, or hardware are absent (which reports false "
        "green `PASSED` instead of `SKIPPED` — use `pytest.skip(...)` or "
        "`pytest.importorskip(...)`), and never hardcode ephemeral agent scratch paths "
        "(e.g., `.gemini/antigravity/brain/`, `.claude/`, `.codex/`)."
    ),
}

ARCHIVED_RESEARCH_RECOMMENDATION = (
    "Package is archived or unmaintained upstream (penzai -> standalone active treescope "
    "for visualization and flax.nnx / equinox for models; jraph -> flax.nnx or equinox "
    "GNN PyTrees; tree-math -> jax.tree, optax.tree, or equinox; neural-tangents -> "
    "archived infinite-width research reference; jax-cfd -> unmaintained, see "
    "JAX-Fluids, PhiFlow, or Exponax)."
)

EOL_PACKAGES = frozenset(
    {
        "jaxopt",
        "jetstream",
        "pytype",
        "trax",
        "objax",
        "elegy",
        "t5x",
        "paxml",
        "praxis",
        "tpu-raiden-jax",
        "tpu-raiden-torch",
        "ai-edge-torch",
        "ai-edge-quantizer",
        "ai-edge-jax",
        "aqtp",
        "aqt",
        "xpk",
        "torchprime",
    }
)
HAIKU_PACKAGES = frozenset({"dm-haiku", "haiku"})
ARCHIVED_RESEARCH_PACKAGES = frozenset(
    {"penzai", "jraph", "tree-math", "neural-tangents", "jax-cfd"}
)
DEPRECATED_TPU_TORCH_PACKAGES = frozenset({"torch-xla"})

MODERN_DEPENDENCY_PACKAGES = {
    "flax": None,
    "equinox": "equinox",
    "optax": "optax",
    "orbax-checkpoint": "orbax",
    "orbax": "orbax",
    "grain": "grain",
    "qwix": "qwix",
    "tokamax": "tokamax",
    "vllm-jax": "vllm_jax",
    "vllm-tpu": "vllm_jax",
    "google-tunix": "tunix",
    "diffrax": "diffrax",
    "optimistix": "optimistix",
    "lineax": "lineax",
    "jaxtyping": "jaxtyping",
    "beartype": "beartype",
    "pyrefly": "pyrefly",
    "pyrefly-shape-extensions": "pyrefly",
    "ruff": "ruff",
    "ty": "ty",
    "chex": "chex",
    "hypothesis": "hypothesis",
    "torchax": "torchax",
    "torch-tpu": "torch_tpu",
    "xla-saved-model": "xla_saved_model",
    "tpu-sync": "tpu_sync",
    "tpu-sync-jax": "tpu_sync",
    "tpu-sync-torch": "tpu_sync",
    "ai-edge-litert": "litert",
    "litert-quantizer": "litert",
    "litert-converter": "litert",
    "litert-cli": "litert",
    "litert-torch": "litert",
    "iree-base-compiler": "iree",
    "iree-base-runtime": "iree",
    "google-metrax": "metrax",
    "metrax": "metrax",
    "treescope": "treescope",
    "jax-tpu-embedding": "jax_tpu_embedding",
    "ml-goodput-measurement": "goodput",
    "google-cloud-mldiagnostics": "mldiagnostics",
    "transformer-engine": "transformer_engine",
    "transformer-engine-jax": "transformer_engine",
    "warp-lang": "warp",
    "keras-hub": "keras_hub",
}

RECOMMENDED_VERSION_FLOORS: dict[str, tuple[int, ...]] = {
    "jax": (0, 12, 2),
    "jaxlib": (0, 12, 2),
    "flax": (0, 12, 12),
    "optax": (0, 2, 9),
    "orbax-checkpoint": (0, 12, 13),
    "grain": (0, 2, 19),
    "qwix": (0, 1, 10),
    "beartype": (0, 23, 0),
    "ai-edge-litert": (2, 5, 0),
    "ml-dtypes": (0, 7, 0),
}

SHARDING_TEST_SYMBOLS = frozenset(
    {
        "jax.make_mesh",
        "jax.sharding.make_mesh",
        "jax.sharding.Mesh",
        "jax.Mesh",
        "jax.sharding.NamedSharding",
        "jax.NamedSharding",
        "jax.shard_map",
        "jax.experimental.shard_map",
        "jax.experimental.shard_map.shard_map",
        "jax.set_mesh",
        "jax.sharding.set_mesh",
        "jax.lax.psum",
        "jax.lax.all_gather",
        "jax.lax.ppermute",
        "jax.lax.psum_scatter",
        "jax.lax.all_to_all",
    }
)


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: str
    file: str
    line: int
    match: str
    recommendation: str


@dataclass
class _ManifestDepTracker:
    """Tracks cross-package JAX/Flax version compatibility across manifests."""

    deferred_jax_specs: list[tuple[str, str, str, int]] = field(default_factory=list)
    allows_flax_01212: bool = False
    flax_capped_01212_anchors: list[tuple[str, int, str]] = field(default_factory=list)
    jax_requires_0122_anchors: list[tuple[str, int, str]] = field(default_factory=list)


@dataclass
class _ProjectTypingTracker:
    """Tracks repository-level jaxtyping activation, Ruff lint rules, and CPU test setup."""

    jaxtyping_anchor: tuple[str, int, str] | None = None
    has_package_wide_hook: bool = False
    has_partial_activation: bool = False
    unchecked_jaxtyping_files: list[tuple[str, int, str]] = field(default_factory=list)
    future_annotations_files: list[tuple[str, int]] = field(default_factory=list)
    sharding_test_anchor: tuple[str, int, str] | None = None
    has_virtual_cpu_config: bool = False
    ruff_config_info: tuple[str, int, set[str], set[str], bool] | None = None
    declares_modern_jax: bool = False
    declares_scipy: bool = False
    scipy_usage_anchors: list[tuple[str, int, str]] = field(default_factory=list)

    def record_jaxtyping(self, rel_file: str, line_no: int, match: str) -> None:
        if self.jaxtyping_anchor is None:
            self.jaxtyping_anchor = (rel_file, line_no, match)

    def record_sharding_test(self, rel_file: str, line_no: int, match: str) -> None:
        if self.sharding_test_anchor is None:
            self.sharding_test_anchor = (rel_file, line_no, match)


def normalize_pkg_name(name: str) -> str:
    """Normalize a Python distribution name according to PEP 503."""
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def extract_pkg_name(spec: str) -> str | None:
    """Extract normalized distribution name from a PEP 508 requirement string."""
    cleaned = spec.strip()
    if not cleaned or cleaned.startswith("#"):
        return None
    if cleaned.startswith(("-", "--")):
        egg_match = re.search(r"#egg=([A-Za-z0-9._-]+)", cleaned)
        if egg_match:
            return normalize_pkg_name(egg_match.group(1))
        return None
    cleaned = re.split(r"\s+#", cleaned, maxsplit=1)[0].strip()
    if " @ " in cleaned:
        cleaned = cleaned.split(" @ ", 1)[0].strip()
    if "#egg=" in cleaned:
        egg_match = re.search(r"#egg=([A-Za-z0-9._-]+)", cleaned)
        if egg_match:
            return normalize_pkg_name(egg_match.group(1))
    match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)", cleaned)
    if not match:
        return None
    return normalize_pkg_name(match.group(1))


def find_line_for_package(lines: list[str], pkg_variants: Iterable[str]) -> int:
    """Find 1-based line number matching a dependency package token in a file."""
    variants = list(pkg_variants)
    strict_patterns: list[re.Pattern[str]] = []
    fallback_patterns: list[re.Pattern[str]] = []
    for variant in variants:
        esc = re.escape(variant)
        strict_patterns.append(
            re.compile(
                rf"""["']\s*{esc}(?:\s*\[[^\]]*\])?\s*(?:[~=!<>@;\s]|["'])""",
                re.I,
            )
        )
        strict_patterns.append(
            re.compile(
                rf"""^\s*["']?{esc}(?:\s*\[[^\]]*\])?["']?\s*(?:=|(?:[~=!<>@;].*)?(?:#.*)?$)""",
                re.I,
            )
        )
        fallback_patterns.append(
            re.compile(rf"(?<![A-Za-z0-9_-]){esc}(?![A-Za-z0-9_-])", re.I)
        )

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        code_part = line.split("#", 1)[0]
        for pat in strict_patterns:
            if pat.search(code_part):
                return idx

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for pat in fallback_patterns:
            if pat.search(line):
                return idx
    return 1


def package_variants(norm_name: str) -> list[str]:
    """Return hyphen and underscore variants for line matching."""
    return list({norm_name, norm_name.replace("-", "_")})


def _pad_version_tuple(
    parts: list[int], width: int, fill: int = 0
) -> tuple[int, ...]:
    if len(parts) >= width:
        return tuple(parts)
    return tuple(parts + [fill] * (width - len(parts)))


def _is_version_spec_below_floor(raw_spec: str, floor: tuple[int, ...]) -> bool:
    """Return True when an explicit PEP 440 version pin/floor is below floor."""
    cleaned = raw_spec.split("#", 1)[0].strip()
    if not cleaned or cleaned.startswith(("-", "--")):
        return False
    without_marker = cleaned.split(";", 1)[0].strip()
    if " @ " in without_marker or "://" in without_marker:
        return False
    rest = re.sub(
        r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[^\]]*\])?\s*",
        "",
        without_marker,
        count=1,
    ).strip("() ")
    if not rest:
        return False

    for clause in rest.split(","):
        token = clause.strip()
        m = re.match(r"^(~=|==|>=|<=|<|>|!=)\s*v?(\d+(?:\.\d+)*(?:\.\*)?)", token)
        if not m:
            continue
        op, ver_str = m.group(1), m.group(2)
        wildcard = ver_str.endswith(".*")
        nums = [int(seg) for seg in ver_str.split(".") if seg.isdigit()]
        if not nums:
            continue
        width = max(len(nums), len(floor))
        floor_padded = _pad_version_tuple(list(floor), width, fill=0)
        ver_padded = _pad_version_tuple(
            nums, width, fill=(999999 if wildcard else 0)
        )
        if op in {">=", "==", "~=", "<="} and ver_padded < floor_padded:
            return True
        if op == "<" and _pad_version_tuple(nums, width, fill=0) <= floor_padded:
            return True
    return False


def _has_jax_cap_below_0122(raw_spec: str) -> bool:
    """Return True if a PEP 440 jax/jaxlib spec caps the version below 0.12.2."""
    cleaned = raw_spec.split("#", 1)[0].strip()
    if not cleaned or cleaned.startswith(("-", "--")):
        return False
    without_marker = cleaned.split(";", 1)[0].strip()
    if " @ " in without_marker or "://" in without_marker:
        return False
    rest = re.sub(
        r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[^\]]*\])?\s*",
        "",
        without_marker,
        count=1,
    ).strip("() ")
    if not rest:
        return False

    target = (0, 12, 2)
    for clause in rest.split(","):
        token = clause.strip()
        m = re.match(r"^(~=|==|>=|<=|<|>|!=)\s*v?(\d+(?:\.\d+)*(?:\.\*)?)", token)
        if not m:
            continue
        op, ver_str = m.group(1), m.group(2)
        wildcard = ver_str.endswith(".*")
        nums = [int(seg) for seg in ver_str.split(".") if seg.isdigit()]
        if not nums:
            continue
        width = max(len(nums), len(target))
        target_padded = _pad_version_tuple(list(target), width, fill=0)
        ver_padded = _pad_version_tuple(
            nums, width, fill=(999999 if wildcard else 0)
        )
        if op == "~=":
            prefix = nums[:-1] if len(nums) >= 2 else nums
            upper_width = max(len(prefix), len(target))
            upper_padded = _pad_version_tuple(prefix, upper_width, fill=999999)
            target_upper_padded = _pad_version_tuple(
                list(target), upper_width, fill=0
            )
            if upper_padded < target_upper_padded:
                return True
            continue
        if op in {"==", "<="} and ver_padded < target_padded:
            return True
        if op == "<" and _pad_version_tuple(nums, width, fill=0) <= target_padded:
            return True
    return False


def _parse_version_clauses(raw_spec: str) -> tuple[bool, list[tuple[str, list[int], bool]]]:
    """Return (is_url_or_vcs, [(op, nums, wildcard), ...]) from a PEP 508 spec."""
    cleaned = raw_spec.split("#", 1)[0].strip()
    if not cleaned or cleaned.startswith(("-", "--")):
        return False, []
    without_marker = cleaned.split(";", 1)[0].strip()
    if " @ " in without_marker or "://" in without_marker:
        return True, []
    rest = re.sub(
        r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:\[[^\]]*\])?\s*",
        "",
        without_marker,
        count=1,
    ).strip("() ")
    if not rest:
        return False, []
    clauses: list[tuple[str, list[int], bool]] = []
    for clause in rest.split(","):
        token = clause.strip()
        m = re.match(r"^(~=|==|>=|<=|<|>|!=)\s*v?(\d+(?:\.\d+)*(?:\.\*)?)", token)
        if not m:
            continue
        op, ver_str = m.group(1), m.group(2)
        wildcard = ver_str.endswith(".*")
        nums = [int(seg) for seg in ver_str.split(".") if seg.isdigit()]
        if nums:
            clauses.append((op, nums, wildcard))
    return False, clauses


def _flax_spec_allows_01212(raw_spec: str) -> bool:
    """Return True if a flax dependency spec permits PyPI flax 0.12.12 (non-VCS)."""
    is_url, clauses = _parse_version_clauses(raw_spec)
    if is_url:
        return False
    target = (0, 12, 12)
    for op, nums, wildcard in clauses:
        width = max(len(nums), len(target))
        t_pad = _pad_version_tuple(list(target), width, fill=0)
        v_low = _pad_version_tuple(nums, width, fill=0)
        v_high = _pad_version_tuple(nums, width, fill=(999999 if wildcard else 0))
        if op == ">=" and v_low > t_pad:
            return False
        if op == ">" and v_high >= t_pad:
            return False
        if op == "==" and not (v_low <= t_pad <= v_high):
            return False
        if op == "~=":
            if v_low > t_pad:
                return False
            prefix = nums[:-1] if len(nums) >= 2 else nums
            u_width = max(len(prefix), len(target))
            if _pad_version_tuple(prefix, u_width, fill=999999) < _pad_version_tuple(
                list(target), u_width, fill=0
            ):
                return False
        if op == "<=" and v_high < t_pad:
            return False
        if op == "<" and v_low <= t_pad:
            return False
        if op == "!=" and (v_low <= t_pad <= v_high):
            return False
    return True


def _flax_spec_caps_at_01212(raw_spec: str) -> bool:
    """Return True if a flax dependency spec hard-pins or caps flax at <= 0.12.12."""
    is_url, clauses = _parse_version_clauses(raw_spec)
    if is_url or not clauses:
        return False
    if not _flax_spec_allows_01212(raw_spec):
        return False
    next_ver = (0, 12, 13)
    for op, nums, wildcard in clauses:
        width = max(len(nums), len(next_ver))
        n_pad = _pad_version_tuple(list(next_ver), width, fill=0)
        v_low = _pad_version_tuple(nums, width, fill=0)
        v_high = _pad_version_tuple(nums, width, fill=(999999 if wildcard else 0))
        if op in {"==", "<="} and v_high < n_pad:
            return True
        if op == "<" and v_low <= n_pad:
            return True
    return False


def _jax_spec_requires_0122_or_higher(raw_spec: str) -> bool:
    """Return True if a jax/jaxlib spec explicitly requires >= 0.12.2."""
    is_url, clauses = _parse_version_clauses(raw_spec)
    if is_url or not clauses or _has_jax_cap_below_0122(raw_spec):
        return False
    target = (0, 12, 2)
    prev = (0, 12, 1)
    for op, nums, wildcard in clauses:
        width = max(len(nums), len(target))
        t_pad = _pad_version_tuple(list(target), width, fill=0)
        p_pad = _pad_version_tuple(list(prev), width, fill=0)
        v_low = _pad_version_tuple(nums, width, fill=0)
        v_high = _pad_version_tuple(nums, width, fill=(999999 if wildcard else 0))
        if op in {">=", "==", "~="} and v_low >= t_pad:
            return True
        if op == ">" and v_high >= p_pad:
            return True
    return False


def check_dependency_spec(
    raw_spec: str,
    rel_file: str,
    line_no: int,
    findings: list[Finding],
    modern_signals: set[str],
    typing_tracker: _ProjectTypingTracker | None = None,
    dep_tracker: _ManifestDepTracker | None = None,
) -> None:
    """Evaluate a single dependency string against DEPS-* rules."""
    pkg = extract_pkg_name(raw_spec)
    if not pkg:
        return
    if typing_tracker is not None:
        if pkg == "jaxtyping":
            typing_tracker.record_jaxtyping(rel_file, line_no, raw_spec.strip())
        elif pkg in {"beartype", "typeguard"}:
            typing_tracker.has_partial_activation = True
        if pkg in {"jax", "jaxlib"} and not _has_jax_cap_below_0122(raw_spec):
            typing_tracker.declares_modern_jax = True
        elif pkg == "scipy":
            typing_tracker.declares_scipy = True
    if pkg == "jax-ai-stack":
        findings.append(
            Finding(
                rule_id="DEPS-001",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_spec.strip(),
                recommendation=RULE_RECOMMENDATIONS["DEPS-001"],
            )
        )
        return
    if pkg in EOL_PACKAGES:
        findings.append(
            Finding(
                rule_id="DEPS-002",
                severity="error",
                file=rel_file,
                line=line_no,
                match=raw_spec.strip(),
                recommendation=RULE_RECOMMENDATIONS["DEPS-002"],
            )
        )
        return
    if pkg in HAIKU_PACKAGES:
        findings.append(
            Finding(
                rule_id="DEPS-003",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_spec.strip(),
                recommendation=RULE_RECOMMENDATIONS["DEPS-003"],
            )
        )
        return
    if pkg in ARCHIVED_RESEARCH_PACKAGES:
        findings.append(
            Finding(
                rule_id="DEPS-003",
                severity="info",
                file=rel_file,
                line=line_no,
                match=raw_spec.strip(),
                recommendation=ARCHIVED_RESEARCH_RECOMMENDATION,
            )
        )
        return
    if pkg in DEPRECATED_TPU_TORCH_PACKAGES:
        findings.append(
            Finding(
                rule_id="DEPS-004",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_spec.strip(),
                recommendation=RULE_RECOMMENDATIONS["DEPS-004"],
            )
        )
        return

    if pkg in MODERN_DEPENDENCY_PACKAGES:
        sig = MODERN_DEPENDENCY_PACKAGES[pkg]
        if sig:
            modern_signals.add(sig)

    if dep_tracker is not None:
        if pkg == "flax":
            if _flax_spec_allows_01212(raw_spec):
                dep_tracker.allows_flax_01212 = True
            if _flax_spec_caps_at_01212(raw_spec):
                dep_tracker.flax_capped_01212_anchors.append(
                    (rel_file, line_no, raw_spec.strip())
                )
        elif pkg in {"jax", "jaxlib"}:
            if _jax_spec_requires_0122_or_higher(raw_spec):
                dep_tracker.jax_requires_0122_anchors.append(
                    (rel_file, line_no, raw_spec.strip())
                )
            dep_tracker.deferred_jax_specs.append((pkg, raw_spec, rel_file, line_no))
            return

    floor = RECOMMENDED_VERSION_FLOORS.get(pkg)
    if floor is not None and _is_version_spec_below_floor(raw_spec, floor):
        floor_str = ".".join(str(x) for x in floor[:2] if floor == (0, 23, 0)) if floor == (0, 23, 0) else ".".join(str(x) for x in floor)
        findings.append(
            Finding(
                rule_id="DEPS-005",
                severity="info",
                file=rel_file,
                line=line_no,
                match=f"{raw_spec.strip()} (recommended >={floor_str})",
                recommendation=RULE_RECOMMENDATIONS["DEPS-005"],
            )
        )


def audit_requirements_txt(
    path: Path,
    rel_file: str,
    findings: list[Finding],
    modern_signals: set[str],
    typing_tracker: _ProjectTypingTracker | None = None,
    dep_tracker: _ManifestDepTracker | None = None,
) -> None:
    """Audit a requirements*.txt file."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        check_dependency_spec(
            stripped,
            rel_file,
            line_no,
            findings,
            modern_signals,
            typing_tracker,
            dep_tracker,
        )


def _extract_pyproject_deps_fallback(text: str) -> list[tuple[int, str]]:
    """Fallback dependency extraction if tomllib is absent or TOML is malformed."""
    results: list[tuple[int, str]] = []
    in_dep_section = False
    in_dep_array = False
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and not in_dep_array:
            section = line.strip("[] ").lower()
            in_dep_section = section.endswith("dependencies") or section in {
                "project.optional-dependencies",
                "dependency-groups",
            }
            continue
        if re.match(r"^(dependencies|requires|dev-dependencies)\s*=\s*\[", line):
            in_dep_array = "]" not in line
            for item in re.findall(r"""["']([^"']+)["']""", line):
                results.append((line_no, item))
            continue
        if in_dep_array:
            for item in re.findall(r"""["']([^"']+)["']""", line):
                results.append((line_no, item))
            if "]" in line:
                in_dep_array = False
            continue
        if in_dep_section and "=" in line:
            key = line.split("=", 1)[0].strip().strip("\"'")
            if key and key.lower() != "python":
                results.append((line_no, key))
    return results


def audit_pyproject_toml(
    path: Path,
    rel_file: str,
    findings: list[Finding],
    modern_signals: set[str],
    typing_tracker: _ProjectTypingTracker | None = None,
    dep_tracker: _ManifestDepTracker | None = None,
) -> None:
    """Audit pyproject.toml using tomllib with safe fallback."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    lines = text.splitlines()

    if tomllib is not None:
        try:
            data = tomllib.loads(text)
        except Exception:
            data = None
    else:
        data = None

    for match in re.finditer(r"^\s*\[tool\.(pyrefly|ruff|ty)(?:\.|\])", text, re.M):
        modern_signals.add(match.group(1))

    if not isinstance(data, dict):
        for line_no, spec in _extract_pyproject_deps_fallback(text):
            check_dependency_spec(
                spec,
                rel_file,
                line_no,
                findings,
                modern_signals,
                typing_tracker,
                dep_tracker,
            )
        return

    specs: list[str] = []

    project = data.get("project")
    if isinstance(project, dict):
        deps = project.get("dependencies")
        if isinstance(deps, list):
            specs.extend(str(item) for item in deps if isinstance(item, str))
        opt_deps = project.get("optional-dependencies")
        if isinstance(opt_deps, dict):
            for group in opt_deps.values():
                if isinstance(group, list):
                    specs.extend(str(item) for item in group if isinstance(item, str))

    build_sys = data.get("build-system")
    if isinstance(build_sys, dict):
        reqs = build_sys.get("requires")
        if isinstance(reqs, list):
            specs.extend(str(item) for item in reqs if isinstance(item, str))

    dep_groups = data.get("dependency-groups")
    if isinstance(dep_groups, dict):
        for group in dep_groups.values():
            if isinstance(group, list):
                specs.extend(str(item) for item in group if isinstance(item, str))

    tool = data.get("tool")
    if isinstance(tool, dict):
        for tool_sig in ("pyrefly", "ruff", "ty"):
            if tool_sig in tool:
                modern_signals.add(tool_sig)
        ruff_tbl = tool.get("ruff")
        if (
            typing_tracker is not None
            and typing_tracker.ruff_config_info is None
            and isinstance(ruff_tbl, dict)
        ):
            lint_tbl = ruff_tbl.get("lint")
            lint_dict = lint_tbl if isinstance(lint_tbl, dict) else {}
            selected: set[str] = set()
            ignored: set[str] = set()
            has_explicit_select = "select" in lint_dict or "select" in ruff_tbl
            for tbl_src in (ruff_tbl, lint_dict):
                for sel_key in ("select", "extend-select"):
                    vals = tbl_src.get(sel_key)
                    if isinstance(vals, list):
                        selected.update(
                            str(v).strip().upper()
                            for v in vals
                            if isinstance(v, str) and v.strip()
                        )
                for ign_key in ("ignore", "extend-ignore"):
                    vals = tbl_src.get(ign_key)
                    if isinstance(vals, list):
                        ignored.update(
                            str(v).strip().upper()
                            for v in vals
                            if isinstance(v, str) and v.strip()
                        )
            ruff_line = 1
            for pat in (
                re.compile(r"^\s*\[tool\.ruff\.lint\]", re.I),
                re.compile(r"^\s*\[tool\.ruff(?:\.|\])", re.I),
            ):
                found_ln = next(
                    (
                        idx
                        for idx, raw_ln in enumerate(lines, start=1)
                        if pat.search(raw_ln)
                    ),
                    0,
                )
                if found_ln:
                    ruff_line = found_ln
                    break
            typing_tracker.ruff_config_info = (
                rel_file,
                ruff_line,
                selected,
                ignored,
                has_explicit_select,
            )
        poetry = tool.get("poetry")
        if isinstance(poetry, dict):
            for key in ("dependencies", "dev-dependencies"):
                tbl = poetry.get(key)
                if isinstance(tbl, dict):
                    specs.extend(
                        str(pkg) for pkg in tbl.keys() if pkg.lower() != "python"
                    )
            groups = poetry.get("group")
            if isinstance(groups, dict):
                for grp in groups.values():
                    if isinstance(grp, dict) and isinstance(
                        grp.get("dependencies"), dict
                    ):
                        specs.extend(
                            str(pkg)
                            for pkg in grp["dependencies"].keys()
                            if pkg.lower() != "python"
                        )
        pdm = tool.get("pdm")
        if isinstance(pdm, dict) and isinstance(pdm.get("dev-dependencies"), dict):
            for grp in pdm["dev-dependencies"].values():
                if isinstance(grp, list):
                    specs.extend(str(item) for item in grp if isinstance(item, str))

    for spec in specs:
        pkg = extract_pkg_name(spec)
        if not pkg:
            continue
        line_no = find_line_for_package(lines, package_variants(pkg))
        check_dependency_spec(
            spec,
            rel_file,
            line_no,
            findings,
            modern_signals,
            typing_tracker,
            dep_tracker,
        )


def audit_setup_cfg(
    path: Path,
    rel_file: str,
    findings: list[Finding],
    modern_signals: set[str],
    typing_tracker: _ProjectTypingTracker | None = None,
    dep_tracker: _ManifestDepTracker | None = None,
) -> None:
    """Audit setup.cfg dependency fields."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    lines = text.splitlines()
    parser = configparser.ConfigParser()
    try:
        parser.read_string(text)
    except configparser.Error:
        return

    raw_specs: list[str] = []
    if parser.has_section("options"):
        for opt in ("install_requires", "setup_requires"):
            if parser.has_option("options", opt):
                raw_specs.extend(parser.get("options", opt).splitlines())
    if parser.has_section("options.extras_require"):
        for _, val in parser.items("options.extras_require"):
            raw_specs.extend(val.splitlines())

    for spec in raw_specs:
        pkg = extract_pkg_name(spec)
        if not pkg:
            continue
        line_no = find_line_for_package(lines, package_variants(pkg))
        check_dependency_spec(
            spec,
            rel_file,
            line_no,
            findings,
            modern_signals,
            typing_tracker,
            dep_tracker,
        )


def audit_setup_py(
    path: Path,
    rel_file: str,
    findings: list[Finding],
    modern_signals: set[str],
    typing_tracker: _ProjectTypingTracker | None = None,
    dep_tracker: _ManifestDepTracker | None = None,
) -> None:
    """Audit setup.py via AST for install_requires/extras_require/setup_requires."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(text, filename=str(path))
    except (OSError, SyntaxError):
        return

    target_kws = {"install_requires", "extras_require", "setup_requires"}

    def _collect_strings(node: ast.AST) -> Iterable[tuple[int, str]]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield (node.lineno, node.value)
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for elt in node.elts:
                yield from _collect_strings(elt)
        elif isinstance(node, ast.Dict):
            for val in node.values:
                yield from _collect_strings(val)

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg in target_kws:
                    for line_no, spec in _collect_strings(kw.value):
                        check_dependency_spec(
                            spec,
                            rel_file,
                            line_no,
                            findings,
                            modern_signals,
                            typing_tracker,
                            dep_tracker,
                        )


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    """Identify AST Constant nodes serving as module/class/function docstrings."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    ids.add(id(val))
    return ids


def _resolve_attr_chain(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """Resolve an ast.Attribute or ast.Name to a canonical dotted path via aliases."""
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    if cur.id not in aliases:
        return None
    parts.reverse()
    base = aliases[cur.id]
    if parts:
        return f"{base}.{'.'.join(parts)}"
    return base


def _check_canonical_symbol(
    symbol: str,
    raw_match: str,
    rel_file: str,
    line_no: int,
    findings: list[Finding],
    modern_signals: set[str],
) -> None:
    """Check a canonical dotted Python symbol against API-* rules and modern signals."""
    # Modern signals
    if symbol == "flax.nnx" or symbol.startswith("flax.nnx."):
        modern_signals.add("flax.nnx")
    elif symbol == "equinox" or symbol.startswith("equinox."):
        modern_signals.add("equinox")
    elif symbol == "optax" or symbol.startswith("optax."):
        modern_signals.add("optax")
    elif symbol == "orbax.checkpoint.v1" or symbol.startswith(
        "orbax.checkpoint.v1."
    ):
        modern_signals.add("orbax")
        modern_signals.add("orbax.checkpoint.v1")
    elif symbol == "orbax.checkpoint.experimental.v1" or symbol.startswith(
        "orbax.checkpoint.experimental.v1."
    ):
        modern_signals.add("orbax")
        modern_signals.add("orbax.checkpoint.experimental.v1")
    elif symbol == "orbax" or symbol.startswith("orbax."):
        modern_signals.add("orbax")
    elif symbol == "grain" or symbol.startswith("grain."):
        modern_signals.add("grain")
    elif (symbol == "jax.pallas" or symbol.startswith("jax.pallas.")) and not (
        symbol == "jax.pallas.triton" or symbol.startswith("jax.pallas.triton.")
    ):
        modern_signals.add("jax.pallas")
    elif symbol == "jax.shard_map" or symbol.startswith("jax.shard_map."):
        modern_signals.add("jax.shard_map")
    elif symbol == "jax.export" or symbol.startswith("jax.export."):
        modern_signals.add("jax.export")
    elif symbol == "jax.executor" or symbol.startswith("jax.executor."):
        modern_signals.add("jax.executor")
    elif symbol == "jax.execution_options" or symbol.startswith(
        "jax.execution_options."
    ):
        modern_signals.add("jax.execution_options")
    elif symbol in {
        "jax.lax.dot_general_ext",
        "jax.lax.BlockScaling",
        "jax.lax.StructuredSparsity",
    } or symbol.startswith(
        (
            "jax.lax.dot_general_ext.",
            "jax.lax.BlockScaling.",
            "jax.lax.StructuredSparsity.",
        )
    ):
        modern_signals.add("jax.lax.dot_general_ext")
    elif symbol == "qwix" or symbol.startswith("qwix."):
        modern_signals.add("qwix")
    elif symbol == "tokamax" or symbol.startswith("tokamax."):
        modern_signals.add("tokamax")
    elif symbol == "vllm_jax" or symbol.startswith("vllm_jax."):
        modern_signals.add("vllm_jax")
    elif symbol == "jax.ffi" or symbol.startswith("jax.ffi."):
        modern_signals.add("jax.ffi")
    elif symbol in {"jax.new_ref", "jax.ref"} or symbol.startswith(
        ("jax.new_ref.", "jax.ref.")
    ):
        modern_signals.add("jax.new_ref")
    elif symbol == "jax.random.key" or symbol.startswith("jax.random.key."):
        modern_signals.add("jax.random.key")
    elif symbol == "jax.debug.callback" or symbol.startswith("jax.debug.callback."):
        modern_signals.add("jax.debug.callback")
    elif symbol == "jax.sharding.NamedSharding" or symbol.startswith(
        "jax.sharding.NamedSharding."
    ):
        modern_signals.add("NamedSharding")
    elif symbol in {
        "jax.sharding.make_single_device_sharding",
        "jax.sharding.is_single_device_sharding",
    } or symbol.startswith(
        (
            "jax.sharding.make_single_device_sharding.",
            "jax.sharding.is_single_device_sharding.",
        )
    ):
        modern_signals.add("make_single_device_sharding")
    elif symbol in {"jax.make_mesh", "jax.sharding.make_mesh"} or symbol.startswith(
        ("jax.make_mesh.", "jax.sharding.make_mesh.")
    ):
        modern_signals.add("jax.make_mesh")
    elif symbol in {
        "jax.sharding.AxisType.Explicit",
        "jax.AxisType.Explicit",
    } or symbol.startswith(
        ("jax.sharding.AxisType.Explicit.", "jax.AxisType.Explicit.")
    ):
        modern_signals.add("AxisType.Explicit")
    elif symbol == "jaxtyping" or symbol.startswith("jaxtyping."):
        modern_signals.add("jaxtyping")
    elif symbol == "beartype" or symbol.startswith("beartype."):
        modern_signals.add("beartype")
    elif symbol == "pyrefly" or symbol.startswith("pyrefly."):
        modern_signals.add("pyrefly")
    elif symbol == "chex" or symbol.startswith("chex."):
        modern_signals.add("chex")
    elif symbol == "torchax" or symbol.startswith("torchax."):
        modern_signals.add("torchax")
    elif symbol == "torch_tpu" or symbol.startswith("torch_tpu."):
        modern_signals.add("torch_tpu")
    elif symbol in {
        "xla_saved_model",
        "xla_saved_model_runner",
    } or symbol.startswith(("xla_saved_model.", "xla_saved_model_runner.")):
        modern_signals.add("xla_saved_model")
    elif symbol in {"tpu_sync", "tpu_sync_jax", "tpu_sync_torch"} or symbol.startswith(
        ("tpu_sync.", "tpu_sync_jax.", "tpu_sync_torch.")
    ):
        modern_signals.add("tpu_sync")
    elif symbol == "tunix" or symbol.startswith("tunix."):
        modern_signals.add("tunix")
    elif symbol == "cutlass.jax" or symbol.startswith("cutlass.jax."):
        modern_signals.add("cutlass.jax")
    elif symbol == "jax.experimental.checkify" or symbol.startswith(
        "jax.experimental.checkify."
    ):
        modern_signals.add("checkify")
    elif symbol == "jax.CompilerEffortLevel" or symbol.startswith(
        "jax.CompilerEffortLevel."
    ):
        modern_signals.add("CompilerEffortLevel")
    elif symbol == "jax.live_devices" or symbol.startswith("jax.live_devices."):
        modern_signals.add("jax.live_devices")
    elif symbol == "jax.thread_guard" or symbol.startswith("jax.thread_guard."):
        modern_signals.add("jax.thread_guard")
    elif symbol == "hypothesis" or symbol.startswith("hypothesis."):
        modern_signals.add("hypothesis")
    elif symbol in {
        "ai_edge_litert",
        "litert_quantizer",
        "litert_converter",
    } or symbol.startswith(
        ("ai_edge_litert.", "litert_quantizer.", "litert_converter.")
    ):
        modern_signals.add("litert")
    elif symbol == "metrax" or symbol.startswith("metrax."):
        modern_signals.add("metrax")
    elif symbol == "treescope" or symbol.startswith("treescope."):
        modern_signals.add("treescope")
    elif symbol == "jax_tpu_embedding" or symbol.startswith("jax_tpu_embedding."):
        modern_signals.add("jax_tpu_embedding")
    elif symbol == "ml_goodput_measurement" or symbol.startswith(
        "ml_goodput_measurement."
    ):
        modern_signals.add("goodput")
    elif symbol in {
        "google_cloud_mldiagnostics",
        "google.cloud.mldiagnostics",
    } or symbol.startswith(
        ("google_cloud_mldiagnostics.", "google.cloud.mldiagnostics.")
    ):
        modern_signals.add("mldiagnostics")
    elif symbol == "transformer_engine.jax" or symbol.startswith(
        "transformer_engine.jax."
    ):
        modern_signals.add("transformer_engine")
    elif symbol in {
        "warp.jax_kernel",
        "warp.jax_callable",
        "warp.from_jax",
        "warp.to_jax",
    } or symbol.startswith(
        ("warp.jax_kernel.", "warp.jax_callable.", "warp.from_jax.", "warp.to_jax.")
    ):
        modern_signals.add("warp")
    elif symbol == "keras_hub" or symbol.startswith("keras_hub."):
        modern_signals.add("keras_hub")
    elif symbol in {"iree.compiler", "iree.runtime"} or symbol.startswith(
        ("iree.compiler.", "iree.runtime.")
    ):
        modern_signals.add("iree")

    # API deprecation rules
    if symbol.startswith("transformers."):
        parts = symbol.split(".")
        if parts[-1].startswith("Flax") or any(
            seg.startswith("modeling_flax_") for seg in parts
        ):
            findings.append(
                Finding(
                    rule_id="API-001",
                    severity="error",
                    file=rel_file,
                    line=line_no,
                    match=raw_match,
                    recommendation=RULE_RECOMMENDATIONS["API-001"],
                )
            )
    elif symbol == "jax.experimental.host_callback" or symbol.startswith(
        "jax.experimental.host_callback."
    ):
        findings.append(
            Finding(
                rule_id="API-002",
                severity="error",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-002"],
            )
        )
    elif symbol in {
        "jax.experimental.pallas.triton",
        "jax.pallas.triton",
        "jaxlib.triton",
    } or symbol.startswith(
        (
            "jax.experimental.pallas.triton.",
            "jax.pallas.triton.",
            "jaxlib.triton.",
        )
    ):
        findings.append(
            Finding(
                rule_id="API-012",
                severity="error",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-012"],
            )
        )
    elif (symbol == "jax.experimental.pallas" or symbol.startswith("jax.experimental.pallas.")) and not (
        symbol == "jax.experimental.pallas.ops"
        or symbol.startswith("jax.experimental.pallas.ops.")
    ):
        findings.append(
            Finding(
                rule_id="API-003",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-003"],
            )
        )
    elif symbol == "jax.experimental.shard_map" or symbol.startswith(
        "jax.experimental.shard_map."
    ):
        findings.append(
            Finding(
                rule_id="API-004",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-004"],
            )
        )
    elif symbol == "jax.experimental.export" or symbol.startswith(
        "jax.experimental.export."
    ):
        findings.append(
            Finding(
                rule_id="API-011",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-011"],
            )
        )
    elif symbol == "jax.experimental.thunky" or symbol.startswith(
        "jax.experimental.thunky."
    ):
        findings.append(
            Finding(
                rule_id="API-013",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-013"],
            )
        )
    elif symbol in {"jax.lax.psend", "jax.lax.precv"} or symbol.startswith(
        ("jax.lax.psend.", "jax.lax.precv.")
    ):
        findings.append(
            Finding(
                rule_id="API-014",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-014"],
            )
        )
    elif symbol in {
        "jax.device_put_sharded",
        "jax.device_put_replicated",
        "jax.sharding.PmapSharding",
        "jax.PmapSharding",
    } or symbol.startswith(
        (
            "jax.device_put_sharded.",
            "jax.device_put_replicated.",
            "jax.sharding.PmapSharding.",
            "jax.PmapSharding.",
        )
    ):
        findings.append(
            Finding(
                rule_id="API-016",
                severity="error",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-016"],
            )
        )
    elif symbol == "jax.pmap" or symbol.startswith("jax.pmap."):
        findings.append(
            Finding(
                rule_id="API-005",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-005"],
            )
        )
    elif (
        symbol == "jax.experimental.jax2tf"
        or symbol.startswith("jax.experimental.jax2tf.")
        or symbol == "jax2tf"
        or symbol.startswith("jax2tf.")
    ):
        findings.append(
            Finding(
                rule_id="API-007",
                severity="info",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-007"],
            )
        )
    elif symbol == "warp.jax_experimental" or symbol.startswith(
        "warp.jax_experimental."
    ):
        findings.append(
            Finding(
                rule_id="API-023",
                severity="error",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-023"],
            )
        )
    elif symbol in {
        "jax.sharding.SingleDeviceSharding",
        "jax.SingleDeviceSharding",
    } or symbol.startswith(
        (
            "jax.sharding.SingleDeviceSharding.",
            "jax.SingleDeviceSharding.",
        )
    ):
        findings.append(
            Finding(
                rule_id="API-024",
                severity="info",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-024"],
            )
        )
    elif symbol == "flax.linen" or symbol.startswith("flax.linen."):
        findings.append(
            Finding(
                rule_id="API-008",
                severity="info",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-008"],
            )
        )
    elif symbol == "jax.random.PRNGKey" or symbol.startswith("jax.random.PRNGKey."):
        findings.append(
            Finding(
                rule_id="API-009",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-009"],
            )
        )
    elif symbol.endswith(".register_custom_call_target") or (
        symbol == "register_custom_call_target"
    ):
        findings.append(
            Finding(
                rule_id="API-010",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-010"],
            )
        )
    elif symbol in {
        "orbax.checkpoint.v1.save_pytree",
        "orbax.checkpoint.v1.save_pytree_async",
        "orbax.checkpoint.v1.load_pytree",
        "orbax.checkpoint.v1.load_pytree_async",
        "orbax.checkpoint.v1.pytree_metadata",
        "orbax.checkpoint.experimental.v1.save_pytree",
        "orbax.checkpoint.experimental.v1.save_pytree_async",
        "orbax.checkpoint.experimental.v1.load_pytree",
        "orbax.checkpoint.experimental.v1.load_pytree_async",
        "orbax.checkpoint.experimental.v1.pytree_metadata",
    } or symbol.startswith(
        (
            "orbax.checkpoint.v1.save_pytree.",
            "orbax.checkpoint.v1.save_pytree_async.",
            "orbax.checkpoint.v1.load_pytree.",
            "orbax.checkpoint.v1.load_pytree_async.",
            "orbax.checkpoint.v1.pytree_metadata.",
            "orbax.checkpoint.experimental.v1.save_pytree.",
            "orbax.checkpoint.experimental.v1.save_pytree_async.",
            "orbax.checkpoint.experimental.v1.load_pytree.",
            "orbax.checkpoint.experimental.v1.load_pytree_async.",
            "orbax.checkpoint.experimental.v1.pytree_metadata.",
        )
    ):
        findings.append(
            Finding(
                rule_id="API-018",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-018"],
            )
        )
    elif symbol in {
        "orbax.checkpoint.CheckpointManager",
        "orbax.checkpoint.PyTreeCheckpointer",
        "orbax.checkpoint.StandardCheckpointer",
        "orbax.checkpoint.AsyncCheckpointer",
        "orbax.checkpoint.v0",
    } or symbol.startswith(
        (
            "orbax.checkpoint.CheckpointManager.",
            "orbax.checkpoint.PyTreeCheckpointer.",
            "orbax.checkpoint.StandardCheckpointer.",
            "orbax.checkpoint.AsyncCheckpointer.",
            "orbax.checkpoint.v0.",
        )
    ):
        findings.append(
            Finding(
                rule_id="API-019",
                severity="info",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["API-019"],
            )
        )


def _check_import_pkg_deprecations(
    root_pkg: str,
    raw_match: str,
    rel_file: str,
    line_no: int,
    findings: list[Finding],
) -> None:
    """Catch direct Python imports of EOL/maintenance-mode packages."""
    norm = normalize_pkg_name(root_pkg)
    if norm in EOL_PACKAGES:
        findings.append(
            Finding(
                rule_id="DEPS-002",
                severity="error",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["DEPS-002"],
            )
        )
    elif norm in {"haiku", "dm-haiku"}:
        findings.append(
            Finding(
                rule_id="DEPS-003",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["DEPS-003"],
            )
        )
    elif norm in ARCHIVED_RESEARCH_PACKAGES:
        findings.append(
            Finding(
                rule_id="DEPS-003",
                severity="info",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=ARCHIVED_RESEARCH_RECOMMENDATION,
            )
        )
    elif norm in DEPRECATED_TPU_TORCH_PACKAGES:
        findings.append(
            Finding(
                rule_id="DEPS-004",
                severity="warning",
                file=rel_file,
                line=line_no,
                match=raw_match,
                recommendation=RULE_RECOMMENDATIONS["DEPS-004"],
            )
        )


def _is_legacy_partitioner_flag_string(value: str) -> bool:
    """Detect retired Shardy toggle or GSPMD flag strings without matching long prose."""
    if len(value) > 160:
        return False
    if "jax_use_shardy_partitioner" in value.lower():
        return True
    if re.search(r"(?:--[A-Za-z0-9_-]*gspmd\b|use_gspmd|enable_gspmd)", value, re.I):
        return True
    if re.fullmatch(r"\s*gspmd\s*", value, re.I):
        return True
    return False


def _is_removed_0122_flag_string(value: str) -> bool:
    """Detect configuration flags removed in JAX 0.12.2."""
    if len(value) > 160:
        return False
    return bool(
        re.search(
            r"(?:jax_use_simplified_jaxpr_constants|jax_accurate_default_erfc)",
            value,
            re.I,
        )
    )


JIT_DECORATOR_SYMBOLS = frozenset(
    {"jax.jit", "flax.nnx.jit", "equinox.filter_jit"}
)


def _is_jit_target(node: ast.AST, aliases: dict[str, str]) -> bool:
    """Return True if node refers to jax.jit, flax.nnx.jit, or equinox.filter_jit."""
    resolved = _resolve_attr_chain(node, aliases)
    if resolved is not None:
        return resolved in JIT_DECORATOR_SYMBOLS
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        root = node.value.id
        if root not in aliases:
            return (root, node.attr) in {
                ("jax", "jit"),
                ("nnx", "jit"),
                ("eqx", "filter_jit"),
            }
    return False


def _is_partial_call(node: ast.Call, aliases: dict[str, str]) -> bool:
    """Return True if node is a call to functools.partial."""
    resolved = _resolve_attr_chain(node.func, aliases)
    if resolved is not None:
        return resolved == "functools.partial"
    return isinstance(node.func, ast.Name) and node.func.id == "partial"


def _is_jit_decorator(dec: ast.AST, aliases: dict[str, str]) -> bool:
    """Return True for @jax.jit, @nnx.jit, @eqx.filter_jit, or partial(jit, ...)."""
    if _is_jit_target(dec, aliases):
        return True
    if isinstance(dec, ast.Call):
        if _is_jit_target(dec.func, aliases):
            return True
        if _is_partial_call(dec, aliases) and dec.args:
            return _is_jit_target(dec.args[0], aliases)
    return False


def _is_jaxtyped_decorator(dec: ast.AST, aliases: dict[str, str]) -> bool:
    """Return True for @jaxtyped or @jaxtyping.jaxtyped."""
    target = dec.func if isinstance(dec, ast.Call) else dec
    resolved = _resolve_attr_chain(target, aliases)
    if resolved is not None:
        return resolved == "jaxtyping.jaxtyped"
    if isinstance(target, ast.Name) and target.id == "jaxtyped":
        return True
    if (
        isinstance(target, ast.Attribute)
        and target.attr == "jaxtyped"
        and isinstance(target.value, ast.Name)
        and target.value.id == "jaxtyping"
    ):
        return True
    return False


def _is_assert_max_traces_decorator(dec: ast.AST, aliases: dict[str, str]) -> bool:
    """Return True for @chex.assert_max_traces(...) or @assert_max_traces(...)."""
    target = dec.func if isinstance(dec, ast.Call) else dec
    resolved = _resolve_attr_chain(target, aliases)
    if resolved is not None:
        return resolved == "chex.assert_max_traces"
    if isinstance(target, ast.Name) and target.id == "assert_max_traces":
        return True
    if (
        isinstance(target, ast.Attribute)
        and target.attr == "assert_max_traces"
        and isinstance(target.value, ast.Name)
        and target.value.id == "chex"
    ):
        return True
    return False


def _extract_jit_static_specs(dec: ast.AST) -> tuple[list[str], list[int]]:
    """Extract literal static_argnames and static_argnums from a @jit / partial(jit) Call."""
    if not isinstance(dec, ast.Call):
        return [], []
    names: list[str] = []
    nums: list[int] = []
    for kw in dec.keywords:
        if kw.arg == "static_argnames":
            val = kw.value
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                names.append(val.value)
            elif isinstance(val, (ast.Tuple, ast.List, ast.Set)):
                for elt in val.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        names.append(elt.value)
        elif kw.arg == "static_argnums":
            val = kw.value
            if (
                isinstance(val, ast.Constant)
                and isinstance(val.value, int)
                and not isinstance(val.value, bool)
            ):
                nums.append(val.value)
            elif isinstance(val, (ast.Tuple, ast.List, ast.Set)):
                for elt in val.elts:
                    if (
                        isinstance(elt, ast.Constant)
                        and isinstance(elt.value, int)
                        and not isinstance(elt.value, bool)
                    ):
                        nums.append(elt.value)
    return names, nums


def _annotation_is_scalar_float(
    ann: ast.AST | None, aliases: dict[str, str]
) -> bool:
    """Return True if annotation is `float`, `Optional[float]`, or `float | None`."""
    if ann is None:
        return False

    def _is_direct_float(node: ast.AST) -> bool:
        if isinstance(node, ast.Name) and node.id == "float":
            return aliases.get("float", "builtins.float") == "builtins.float"
        if isinstance(node, ast.Constant) and node.value == "float":
            return True
        resolved = _resolve_attr_chain(node, aliases)
        return resolved == "builtins.float"

    def _is_none_node(node: ast.AST) -> bool:
        return (isinstance(node, ast.Constant) and node.value is None) or (
            isinstance(node, ast.Name) and node.id == "None"
        )

    if _is_direct_float(ann):
        return True
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        return (_is_direct_float(ann.left) and _is_none_node(ann.right)) or (
            _is_none_node(ann.left) and _is_direct_float(ann.right)
        )
    if isinstance(ann, ast.Subscript):
        base_res = _resolve_attr_chain(ann.value, aliases)
        is_opt = base_res == "typing.Optional" or (
            isinstance(ann.value, ast.Name) and ann.value.id == "Optional"
        )
        if is_opt and _is_direct_float(ann.slice):
            return True
    return False


def _default_is_float_literal(default: ast.AST | None) -> bool:
    """Return True if default expression is a float literal such as 0.25 or -1.0."""
    if default is None:
        return False
    if isinstance(default, ast.Constant) and isinstance(default.value, float):
        return True
    if (
        isinstance(default, ast.UnaryOp)
        and isinstance(default.op, (ast.UAdd, ast.USub))
        and isinstance(default.operand, ast.Constant)
        and isinstance(default.operand.value, float)
    ):
        return True
    return False


def _iter_jit_scope_nodes(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> Iterable[ast.AST]:
    """Yield AST nodes in func_node.body, stopping before nested def/async def/lambda."""
    stack: list[ast.AST] = list(reversed(func_node.body))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        yield cur
        for child in reversed(list(ast.iter_child_nodes(cur))):
            if not isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
            ):
                stack.append(child)


def _check_jit_idioms(
    tree: ast.AST,
    aliases: dict[str, str],
    rel_file: str,
    findings: list[Finding],
) -> None:
    """Check IDIOM-001..003 and IDIOM-010 on @jit-decorated functions."""
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        jit_indices = [
            idx
            for idx, dec in enumerate(node.decorator_list)
            if _is_jit_decorator(dec, aliases)
        ]
        if not jit_indices:
            continue

        # IDIOM-003: @jaxtyped or @chex.assert_max_traces placed above @jit
        jaxtyped_indices = [
            idx
            for idx, dec in enumerate(node.decorator_list)
            if _is_jaxtyped_decorator(dec, aliases)
        ]
        if jaxtyped_indices:
            first_jt = jaxtyped_indices[0]
            later_jits = [idx for idx in jit_indices if idx > first_jt]
            if later_jits:
                jt_dec = node.decorator_list[first_jt]
                jit_dec = node.decorator_list[later_jits[0]]
                jt_src = ast.unparse(jt_dec) if hasattr(ast, "unparse") else "jaxtyped"
                jit_src = ast.unparse(jit_dec) if hasattr(ast, "unparse") else "jit"
                match_text = f"@{jt_src} above @{jit_src}"
                if len(match_text) > 120:
                    match_text = match_text[:117] + "..."
                findings.append(
                    Finding(
                        rule_id="IDIOM-003",
                        severity="warning",
                        file=rel_file,
                        line=jt_dec.lineno,
                        match=match_text,
                        recommendation=RULE_RECOMMENDATIONS["IDIOM-003"],
                    )
                )

        amt_indices = [
            idx
            for idx, dec in enumerate(node.decorator_list)
            if _is_assert_max_traces_decorator(dec, aliases)
        ]
        if amt_indices:
            first_amt = amt_indices[0]
            later_jits_amt = [idx for idx in jit_indices if idx > first_amt]
            if later_jits_amt:
                amt_dec = node.decorator_list[first_amt]
                jit_dec = node.decorator_list[later_jits_amt[0]]
                amt_src = (
                    ast.unparse(amt_dec)
                    if hasattr(ast, "unparse")
                    else "chex.assert_max_traces"
                )
                jit_src = ast.unparse(jit_dec) if hasattr(ast, "unparse") else "jit"
                match_text = f"@{amt_src} above @{jit_src}"
                if len(match_text) > 120:
                    match_text = match_text[:117] + "..."
                findings.append(
                    Finding(
                        rule_id="IDIOM-003",
                        severity="warning",
                        file=rel_file,
                        line=amt_dec.lineno,
                        match=match_text,
                        recommendation=RULE_RECOMMENDATIONS["IDIOM-003"],
                    )
                )

        # IDIOM-010: float-typed or float-default arguments marked static in @jit
        pos_args = [*node.args.posonlyargs, *node.args.args]
        pad_n = max(0, len(pos_args) - len(node.args.defaults))
        pos_defaults: list[ast.AST | None] = [None] * pad_n + list(node.args.defaults)
        param_specs: dict[str, tuple[ast.AST | None, ast.AST | None]] = {}
        for arg_node, def_node in zip(pos_args, pos_defaults):
            param_specs[arg_node.arg] = (arg_node.annotation, def_node)
        for arg_node, def_node in zip(node.args.kwonlyargs, node.args.kw_defaults):
            param_specs[arg_node.arg] = (arg_node.annotation, def_node)

        for jit_idx in jit_indices:
            jit_dec = node.decorator_list[jit_idx]
            st_names, st_nums = _extract_jit_static_specs(jit_dec)
            candidate_names: list[str] = []
            for num in st_nums:
                if 0 <= num < len(pos_args):
                    pname = pos_args[num].arg
                    if pname not in candidate_names:
                        candidate_names.append(pname)
            for sname in st_names:
                if sname not in candidate_names:
                    candidate_names.append(sname)

            bad_float_statics = [
                pname
                for pname in candidate_names
                if pname in param_specs
                and (
                    _annotation_is_scalar_float(param_specs[pname][0], aliases)
                    or _default_is_float_literal(param_specs[pname][1])
                )
            ]
            if bad_float_statics:
                joined = ", ".join(bad_float_statics)
                findings.append(
                    Finding(
                        rule_id="IDIOM-010",
                        severity="warning",
                        file=rel_file,
                        line=jit_dec.lineno,
                        match=f"static float arg(s) in def {node.name}: {joined}",
                        recommendation=RULE_RECOMMENDATIONS["IDIOM-010"],
                    )
                )

        param_names: set[str] = {
            arg.arg
            for arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            )
        }
        if node.args.vararg:
            param_names.add(node.args.vararg.arg)
        if node.args.kwarg:
            param_names.add(node.args.kwarg.arg)
        local_aliases = (
            {k: v for k, v in aliases.items() if k not in param_names}
            if param_names
            else aliases
        )

        for inner in _iter_jit_scope_nodes(node):
            if not isinstance(inner, ast.Call):
                continue
            call_src = ast.unparse(inner) if hasattr(ast, "unparse") else ""
            if len(call_src) > 120:
                call_src = call_src[:117] + "..."

            # IDIOM-001: host sync, numpy array materialization, or print() inside @jit
            is_print_call = (
                isinstance(inner.func, ast.Name)
                and inner.func.id == "print"
                and (
                    "print" not in local_aliases
                    or local_aliases["print"] == "builtins.print"
                )
            )
            is_item_call = (
                isinstance(inner.func, ast.Attribute)
                and inner.func.attr == "item"
            )
            resolved_call = _resolve_attr_chain(inner.func, local_aliases)
            is_block_call = (
                isinstance(inner.func, ast.Attribute)
                and inner.func.attr == "block_until_ready"
            ) or resolved_call == "jax.block_until_ready"
            is_np_array_call = (
                resolved_call in {"numpy.asarray", "numpy.array"}
                and bool(inner.args)
                and not isinstance(
                    inner.args[0], (ast.Constant, ast.List, ast.Tuple, ast.Set)
                )
            )
            if is_print_call or is_item_call or is_block_call or is_np_array_call:
                findings.append(
                    Finding(
                        rule_id="IDIOM-001",
                        severity="error",
                        file=rel_file,
                        line=inner.lineno,
                        match=call_src or "host sync/print inside @jit",
                        recommendation=RULE_RECOMMENDATIONS["IDIOM-001"],
                    )
                )
                continue

            # IDIOM-002: imperative host RNG (random.* or numpy.random.*) inside @jit
            if resolved_call and (
                resolved_call.startswith("random.")
                or resolved_call.startswith("numpy.random.")
            ):
                findings.append(
                    Finding(
                        rule_id="IDIOM-002",
                        severity="error",
                        file=rel_file,
                        line=inner.lineno,
                        match=call_src or resolved_call,
                        recommendation=RULE_RECOMMENDATIONS["IDIOM-002"],
                    )
                )


def _iter_immediate_nested_funcdefs(
    outer_fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> Iterable[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Yield FunctionDef/AsyncFunctionDef nodes defined directly in outer_fn's scope."""
    stack: list[ast.AST] = list(reversed(outer_fn.body))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield cur
            continue
        if isinstance(cur, ast.ClassDef):
            continue
        for child in reversed(list(ast.iter_child_nodes(cur))):
            stack.append(child)


def _expr_exports_function_ref(expr: ast.AST, fn_name: str) -> bool:
    """Return True if expr references fn_name as a value rather than calling fn_name(...)."""
    called_func_ids = {
        id(sub.func) for sub in ast.walk(expr) if isinstance(sub, ast.Call)
    }
    return any(
        isinstance(sub, ast.Name)
        and sub.id == fn_name
        and id(sub) not in called_func_ids
        for sub in ast.walk(expr)
    )


def _check_nested_jit_closures(
    tree: ast.AST,
    aliases: dict[str, str],
    rel_file: str,
    findings: list[Finding],
) -> None:
    """Check IDIOM-005: nested @jit functions called locally without escaping."""
    for outer_fn in ast.walk(tree):
        if not isinstance(outer_fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if outer_fn.name.startswith("test_"):
            continue
        for inner_fn in _iter_immediate_nested_funcdefs(outer_fn):
            jit_decs = [
                dec for dec in inner_fn.decorator_list if _is_jit_decorator(dec, aliases)
            ]
            if not jit_decs:
                continue
            escaped = False
            used_locally = False
            for scope_node in _iter_jit_scope_nodes(outer_fn):
                if (
                    isinstance(scope_node, (ast.Return, ast.Yield, ast.YieldFrom))
                    and scope_node.value is not None
                ):
                    if _expr_exports_function_ref(scope_node.value, inner_fn.name):
                        escaped = True
                elif isinstance(scope_node, ast.Assign):
                    if any(
                        isinstance(t, (ast.Attribute, ast.Subscript))
                        for t in scope_node.targets
                    ) and _expr_exports_function_ref(scope_node.value, inner_fn.name):
                        escaped = True
                elif (
                    isinstance(scope_node, ast.AnnAssign)
                    and isinstance(scope_node.target, (ast.Attribute, ast.Subscript))
                    and scope_node.value is not None
                ):
                    if _expr_exports_function_ref(scope_node.value, inner_fn.name):
                        escaped = True
                if isinstance(scope_node, ast.Name) and scope_node.id == inner_fn.name:
                    used_locally = True
            if used_locally and not escaped:
                findings.append(
                    Finding(
                        rule_id="IDIOM-005",
                        severity="warning",
                        file=rel_file,
                        line=jit_decs[0].lineno,
                        match=f"nested @jit def {inner_fn.name} inside def {outer_fn.name}",
                        recommendation=RULE_RECOMMENDATIONS["IDIOM-005"],
                    )
                )


def _extract_import_aliases(tree: ast.AST) -> dict[str, str]:
    """Extract top-level/module import alias map without emitting findings."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    aliases[top] = top
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module == "__future__":
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                aliases[local] = f"{node.module}.{alias.name}"
    return aliases


def _collect_local_jit_names(tree: ast.AST, aliases: dict[str, str]) -> set[str]:
    """Return function and variable names bound to @jit / jax.jit(...) in tree."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(_is_jit_decorator(dec, aliases) for dec in node.decorator_list):
                names.add(node.name)
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if _is_jit_decorator(node.value.func, aliases) or _is_jit_target(
                node.value.func, aliases
            ):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        names.add(tgt.id)
    return names


def _collect_repo_jit_function_names(files: list[Path]) -> set[str]:
    """Collect module-level @jit function names across all scanned Python files."""
    jit_names: set[str] = set()
    for fpath in files:
        if fpath.suffix.lower() != ".py":
            continue
        try:
            source = fpath.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source, filename=str(fpath))
        except (OSError, SyntaxError):
            continue
        aliases = _extract_import_aliases(tree)
        if not isinstance(tree, ast.Module):
            continue
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if any(_is_jit_decorator(dec, aliases) for dec in stmt.decorator_list):
                    jit_names.add(stmt.name)
    return jit_names


def _iter_unconditional_loop_stmts(stmts: list[ast.stmt]) -> Iterable[ast.stmt]:
    """Yield unconditional statements in a loop body, stopping at branches/nested loops."""
    for stmt in stmts:
        if isinstance(
            stmt,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            continue
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _iter_unconditional_loop_stmts(stmt.body)
        elif isinstance(stmt, ast.Try):
            yield from _iter_unconditional_loop_stmts(stmt.body)
        else:
            yield stmt


def _iter_unconditional_expr_calls(node: ast.AST) -> Iterable[ast.Call]:
    """Yield Call nodes in an expression/statement without crossing ternary IfExp or lambdas."""
    stack: list[ast.AST] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(
            cur, (ast.IfExp, ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        if isinstance(cur, ast.Call):
            yield cur
        for child in reversed(list(ast.iter_child_nodes(cur))):
            stack.append(child)


def _extract_assigned_names(target: ast.AST) -> set[str]:
    """Extract bound variable names from an assignment target, ignoring '_'."""
    if isinstance(target, ast.Name):
        return {target.id} if target.id != "_" else set()
    if isinstance(target, (ast.Tuple, ast.List)):
        out: set[str] = set()
        for elt in target.elts:
            out.update(_extract_assigned_names(elt))
        return out
    return set()


def _check_loop_host_syncs(
    tree: ast.AST,
    aliases: dict[str, str],
    known_jit_funcs: set[str],
    rel_file: str,
    findings: list[Finding],
) -> None:
    """Check IDIOM-006: unconditional per-step host scalar/array sync on @jit outputs."""
    fname = Path(rel_file).name.lower()
    if fname.startswith("test_") or fname.endswith("_test.py") or fname == "conftest.py":
        return

    active_jits = set(known_jit_funcs) | _collect_local_jit_names(tree, aliases)
    if not active_jits:
        return

    def _call_is_known_jit(call_node: ast.Call) -> bool:
        if isinstance(call_node.func, ast.Name) and call_node.func.id in active_jits:
            return True
        if isinstance(call_node.func, ast.Attribute) and (
            call_node.func.attr in known_jit_funcs
        ):
            return True
        resolved = _resolve_attr_chain(call_node.func, aliases)
        if resolved and resolved.rsplit(".", 1)[-1] in known_jit_funcs:
            return True
        return False

    def _expr_uses_jit_output(expr: ast.AST, jit_vars: set[str]) -> bool:
        cur = expr
        while isinstance(cur, (ast.Attribute, ast.Subscript)):
            cur = cur.value
        if isinstance(cur, ast.Name):
            return cur.id in jit_vars
        if isinstance(cur, ast.Call):
            return _call_is_known_jit(cur)
        return False

    def _classify_host_conversion_call(
        call_node: ast.Call, jit_vars: set[str]
    ) -> str | None:
        if (
            isinstance(call_node.func, ast.Name)
            and call_node.func.id in {"float", "int", "bool"}
            and bool(call_node.args)
            and _expr_uses_jit_output(call_node.args[0], jit_vars)
        ):
            return "scalar"
        if (
            isinstance(call_node.func, ast.Attribute)
            and call_node.func.attr == "item"
            and not call_node.args
            and _expr_uses_jit_output(call_node.func.value, jit_vars)
        ):
            return "scalar"
        resolved = _resolve_attr_chain(call_node.func, aliases)
        if (
            resolved in {"numpy.asarray", "numpy.array", "jax.device_get"}
            and bool(call_node.args)
            and _expr_uses_jit_output(call_node.args[0], jit_vars)
        ):
            return "array"
        return None

    scopes: list[list[ast.stmt]] = []
    if isinstance(tree, ast.Module):
        scopes.append(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            low_name = node.name.lower()
            if low_name.startswith(("test_", "bench_", "benchmark_")):
                continue
            if any(_is_jit_decorator(dec, aliases) for dec in node.decorator_list):
                continue
            scopes.append(node.body)

    visited_loops: set[int] = set()
    for body_stmts in scopes:
        stack: list[ast.AST] = list(reversed(body_stmts))
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(cur, (ast.For, ast.AsyncFor, ast.While)) and (
                id(cur) not in visited_loops
            ):
                visited_loops.add(id(cur))
                jit_vars: set[str] = set()
                loop_hits: list[tuple[int, str, str]] = []
                for stmt in _iter_unconditional_loop_stmts(cur.body):
                    converted_in_stmt = False
                    for call in _iter_unconditional_expr_calls(stmt):
                        conv_kind = _classify_host_conversion_call(call, jit_vars)
                        if conv_kind is not None:
                            converted_in_stmt = True
                            call_src = (
                                ast.unparse(call)
                                if hasattr(ast, "unparse")
                                else "host conversion in loop"
                            )
                            if len(call_src) > 100:
                                call_src = call_src[:97] + "..."
                            loop_hits.append((call.lineno, call_src, conv_kind))
                    assigned: set[str] = set()
                    rhs: ast.AST | None = None
                    if isinstance(stmt, ast.Assign):
                        for tgt in stmt.targets:
                            assigned.update(_extract_assigned_names(tgt))
                        rhs = stmt.value
                    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                        assigned.update(_extract_assigned_names(stmt.target))
                        rhs = stmt.value
                    if assigned and rhs is not None:
                        produces_jit = not converted_in_stmt and (
                            (isinstance(rhs, ast.Call) and _call_is_known_jit(rhs))
                            or _expr_uses_jit_output(rhs, jit_vars)
                        )
                        if produces_jit:
                            jit_vars.update(assigned)
                        else:
                            jit_vars.difference_update(assigned)

                if loop_hits:
                    first_line, first_src, _ = loop_hits[0]
                    extra = len(loop_hits) - 1
                    match_str = (
                        f"{first_src} (+{extra} more in loop)"
                        if extra > 0
                        else first_src
                    )
                    has_scalar = any(kind == "scalar" for _, _, kind in loop_hits)
                    rec = (
                        RULE_RECOMMENDATIONS["IDIOM-006"]
                        if has_scalar
                        else IDIOM_006_ARRAY_RECOMMENDATION
                    )
                    findings.append(
                        Finding(
                            rule_id="IDIOM-006",
                            severity="info",
                            file=rel_file,
                            line=first_line,
                            match=match_str,
                            recommendation=rec,
                        )
                    )
            for child in reversed(list(ast.iter_child_nodes(cur))):
                if not isinstance(
                    child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    stack.append(child)


def _is_test_rel_path(rel_file: str) -> bool:
    """Return True if rel_file is a pytest test file or conftest.py."""
    p = Path(rel_file)
    low_name = p.name.lower()
    if (
        low_name == "conftest.py"
        or low_name.startswith("test_")
        or low_name.endswith("_test.py")
    ):
        return True
    return any(part.lower() in {"test", "tests"} for part in p.parts[:-1])


def _type_checking_node_ids(tree: ast.AST) -> set[int]:
    """Return AST node IDs inside `if TYPE_CHECKING:` blocks."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        is_tc = (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
            isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
        )
        if is_tc:
            for stmt in node.body:
                for sub in ast.walk(stmt):
                    ids.add(id(sub))
    return ids


def _is_sharding_test_symbol(symbol: str) -> bool:
    if symbol in SHARDING_TEST_SYMBOLS:
        return True
    return any(symbol.startswith(f"{base}.") for base in SHARDING_TEST_SYMBOLS)


def _scan_native_runtime_signals_text(text: str, modern_signals: set[str]) -> None:
    """Populate zero-noise modern_signals from native sources and build manifests."""
    pjrt_re = re.compile(
        r"(?:\bpjrt_c_api(?:\.h)?\b|xla/pjrt/c[:/]|\bPJRT_INCLUDE_DIR\b|"
        r"\bGetPjRtApi\b|\bPJRT_Client_Create\b|\bgopjrt\b|\bpjrt-rs\b|\bpjrt_rs\b)"
    )
    ffi_re = re.compile(
        r"(?:xla/ffi/api/ffi\.h|\bXLA_FFI_DEFINE_HANDLER(?:_SYMBOL)?\b)"
    )
    iree_re = re.compile(
        r"(?:\biree-compile\b|\biree-runtime\b|\biree_vm\b|iree/runtime[:/])"
    )
    litert_re = re.compile(
        r"(?:\bai-edge-litert\b|\bai_edge_litert\b|\blitert_lm\b|\bml_drift\b|"
        r"\bml-drift\b|litert/cc[:/])",
        re.I,
    )
    for raw in text.splitlines():
        stripped = raw.strip()
        if (
            not stripped
            or stripped.startswith("//")
            or (
                stripped.startswith("#")
                and not stripped.startswith(("#include", "#define"))
            )
        ):
            continue
        if pjrt_re.search(stripped):
            modern_signals.add("pjrt_c_api")
        if ffi_re.search(stripped):
            modern_signals.add("jax.ffi")
        if iree_re.search(stripped):
            modern_signals.add("iree")
        if litert_re.search(stripped):
            modern_signals.add("litert")


def audit_native_runtime_manifest(path: Path, modern_signals: set[str]) -> None:
    """Record native Python-free runtime signals from C++/Rust/Go/Bazel/CMake files."""
    try:
        with path.open("rb") as fh:
            raw_bytes = fh.read(262144)
        text = raw_bytes.decode("utf-8", errors="replace")
    except OSError:
        return
    _scan_native_runtime_signals_text(text, modern_signals)


def _check_jaxtyping_noqa_f821(
    tree: ast.AST,
    source_lines: list[str],
    aliases: dict[str, str],
    rel_file: str,
    findings: list[Finding],
) -> None:
    """Check IDIOM-008: `# noqa: F821` suppressing 1D jaxtyping shape strings."""
    if not any(
        val == "jaxtyping" or val.startswith("jaxtyping.")
        for val in aliases.values()
    ):
        return
    subscript_lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript):
            continue
        resolved = _resolve_attr_chain(node.value, aliases)
        if resolved and resolved.startswith("jaxtyping."):
            end_ln = getattr(node, "end_lineno", None) or node.lineno
            for ln in range(node.lineno, end_ln + 1):
                subscript_lines.add(ln)

    if not subscript_lines:
        return

    noqa_re = re.compile(r"#\s*noqa(?:\s*:\s*([A-Za-z0-9_,\s]+))?", re.I)
    for ln in sorted(subscript_lines):
        if not (1 <= ln <= len(source_lines)):
            continue
        raw_line = source_lines[ln - 1]
        m = noqa_re.search(raw_line)
        if not m:
            continue
        codes = m.group(1)
        if codes is None or re.search(r"\b(?:F821|F)\b", codes, re.I):
            findings.append(
                Finding(
                    rule_id="IDIOM-008",
                    severity="info",
                    file=rel_file,
                    line=ln,
                    match=raw_line.strip()[:120],
                    recommendation=RULE_RECOMMENDATIONS["IDIOM-008"],
                )
            )


def audit_python_file(
    path: Path,
    rel_file: str,
    findings: list[Finding],
    modern_signals: set[str],
    known_jit_funcs: set[str] | None = None,
    typing_tracker: _ProjectTypingTracker | None = None,
) -> None:
    """Audit a single Python source file using ast."""
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        findings.append(
            Finding(
                rule_id="PARSE-001",
                severity="info",
                file=rel_file,
                line=exc.lineno or 1,
                match=f"SyntaxError: {exc.msg}",
                recommendation="Fix Python syntax error so full AST inspection can run.",
            )
        )
        return

    is_test_file = _is_test_rel_path(rel_file)
    if typing_tracker is not None:
        if re.search(
            r"\b(?:jax_num_cpu_devices|JAX_NUM_CPU_DEVICES|set_n_cpu_devices)\b",
            source,
        ) or (
            is_test_file and "xla_force_host_platform_device_count" in source
        ):
            typing_tracker.has_virtual_cpu_config = True

    doc_ids = _docstring_node_ids(tree)
    tc_ids = _type_checking_node_ids(tree)
    aliases: dict[str, str] = {}
    future_annotations_line: int | None = None
    uses_file_jaxtyped = False
    uses_package_import_hook = False
    uses_static_jaxtyping = False
    uses_invalid_static_jaxtyping = False
    imports_typechecker = False
    runtime_jaxtyping_import: tuple[int, str] | None = None

    for node in ast.walk(tree):
        in_type_checking = id(node) in tc_ids
        if isinstance(node, ast.Import):
            for alias in node.names:
                raw_stmt = f"import {alias.name}" + (
                    f" as {alias.asname}" if alias.asname else ""
                )
                top = alias.name.split(".", 1)[0]
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    aliases[top] = top
                if top == "jaxtyping" and not in_type_checking:
                    if runtime_jaxtyping_import is None:
                        runtime_jaxtyping_import = (node.lineno, raw_stmt)
                elif top in {"beartype", "typeguard"}:
                    imports_typechecker = True
                elif top in {"shape_extensions", "pyrefly_extensions"}:
                    uses_static_jaxtyping = True
                if (
                    typing_tracker is not None
                    and not in_type_checking
                    and (
                        top == "scipy"
                        or alias.name == "jax.experimental.sparse.linalg"
                        or alias.name.startswith("jax.experimental.sparse.linalg.")
                    )
                ):
                    typing_tracker.scipy_usage_anchors.append(
                        (rel_file, node.lineno, raw_stmt)
                    )
                if alias.name == "orbax.checkpoint.experimental.v1" or (
                    alias.name.startswith("orbax.checkpoint.experimental.v1.")
                ):
                    findings.append(
                        Finding(
                            rule_id="API-020",
                            severity="info",
                            file=rel_file,
                            line=node.lineno,
                            match=raw_stmt,
                            recommendation=RULE_RECOMMENDATIONS["API-020"],
                        )
                    )
                _check_import_pkg_deprecations(
                    top, raw_stmt, rel_file, node.lineno, findings
                )
                _check_canonical_symbol(
                    alias.name, raw_stmt, rel_file, node.lineno, findings, modern_signals
                )

        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                continue
            mod = node.module
            if mod == "__future__":
                for alias in node.names:
                    if alias.name == "annotations" and future_annotations_line is None:
                        future_annotations_line = node.lineno
                continue
            top = mod.split(".", 1)[0]
            raw_from = f"from {mod} import ..."
            non_star_names = [a.name for a in node.names if a.name != "*"]
            is_only_invalid_static_jaxtyping = (
                mod == "jaxtyping"
                and bool(non_star_names)
                and all(name == "static_jaxtyping" for name in non_star_names)
            )
            if (
                top == "jaxtyping"
                and not in_type_checking
                and not is_only_invalid_static_jaxtyping
            ):
                if runtime_jaxtyping_import is None:
                    runtime_jaxtyping_import = (node.lineno, raw_from)
            elif top in {"beartype", "typeguard"}:
                imports_typechecker = True
            elif top in {"shape_extensions", "pyrefly_extensions"}:
                uses_static_jaxtyping = True

            if (
                typing_tracker is not None
                and not in_type_checking
                and (
                    top == "scipy"
                    or mod == "jax.experimental.sparse.linalg"
                    or mod.startswith("jax.experimental.sparse.linalg.")
                    or (
                        mod == "jax.experimental.sparse"
                        and "linalg" in non_star_names
                    )
                )
            ):
                typing_tracker.scipy_usage_anchors.append(
                    (rel_file, node.lineno, raw_from)
                )

            if mod == "orbax.checkpoint.experimental.v1" or mod.startswith(
                "orbax.checkpoint.experimental.v1."
            ):
                findings.append(
                    Finding(
                        rule_id="API-020",
                        severity="info",
                        file=rel_file,
                        line=node.lineno,
                        match=raw_from,
                        recommendation=RULE_RECOMMENDATIONS["API-020"],
                    )
                )
            elif mod == "orbax.checkpoint.experimental" and any(
                a.name == "v1" for a in node.names
            ):
                findings.append(
                    Finding(
                        rule_id="API-020",
                        severity="info",
                        file=rel_file,
                        line=node.lineno,
                        match="from orbax.checkpoint.experimental import v1",
                        recommendation=RULE_RECOMMENDATIONS["API-020"],
                    )
                )

            _check_import_pkg_deprecations(
                top, raw_from, rel_file, node.lineno, findings
            )
            skip_parent_pallas_check = (
                mod in {"jax.experimental.pallas", "jax.pallas"}
                and bool(non_star_names)
                and all(
                    name == "triton"
                    or name.startswith("triton.")
                    or (
                        mod == "jax.experimental.pallas"
                        and (name == "ops" or name.startswith("ops."))
                    )
                    for name in non_star_names
                )
            )
            if not skip_parent_pallas_check:
                _check_canonical_symbol(
                    mod,
                    raw_from,
                    rel_file,
                    node.lineno,
                    findings,
                    modern_signals,
                )
            for alias in node.names:
                if alias.name == "*":
                    continue
                full = f"{mod}.{alias.name}"
                local = alias.asname or alias.name
                aliases[local] = full
                if full == "jaxtyping.jaxtyped":
                    uses_file_jaxtyped = True
                elif full == "jaxtyping.install_import_hook":
                    uses_package_import_hook = True
                elif full in {
                    "shape_extensions.static_jaxtyping",
                    "pyrefly_extensions.static_jaxtyping",
                }:
                    uses_static_jaxtyping = True
                elif full == "jaxtyping.static_jaxtyping":
                    uses_invalid_static_jaxtyping = True
                    findings.append(
                        Finding(
                            rule_id="IDIOM-007",
                            severity="warning",
                            file=rel_file,
                            line=node.lineno,
                            match=f"from {mod} import {alias.name}",
                            recommendation=(
                                "static_jaxtyping is not exported by jaxtyping; "
                                "install pyrefly-shape-extensions and import from "
                                "shape_extensions."
                            ),
                        )
                    )
                raw_stmt = f"from {mod} import {alias.name}"
                _check_canonical_symbol(
                    full, raw_stmt, rel_file, node.lineno, findings, modern_signals
                )

    resolved_attr_children: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _resolve_attr_chain(node, aliases):
            resolved_attr_children.add(id(node.value))

    removed_flag_re = re.compile(
        r"(?:jax_use_simplified_jaxpr_constants|jax_accurate_default_erfc)", re.I
    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            resolved = _resolve_attr_chain(node, aliases)
            if resolved == "jaxtyping.jaxtyped":
                uses_file_jaxtyped = True
            elif resolved == "jaxtyping.install_import_hook":
                uses_package_import_hook = True
            elif resolved in {
                "shape_extensions.static_jaxtyping",
                "pyrefly_extensions.static_jaxtyping",
            }:
                uses_static_jaxtyping = True
            elif (
                resolved == "jaxtyping.static_jaxtyping"
                and id(node) not in resolved_attr_children
            ):
                uses_invalid_static_jaxtyping = True
                findings.append(
                    Finding(
                        rule_id="IDIOM-007",
                        severity="warning",
                        file=rel_file,
                        line=node.lineno,
                        match=ast.unparse(node) if hasattr(ast, "unparse") else resolved,
                        recommendation=(
                            "static_jaxtyping is not exported by jaxtyping; "
                            "install pyrefly-shape-extensions and import from "
                            "shape_extensions."
                        ),
                    )
                )
            if (
                typing_tracker is not None
                and id(node) not in tc_ids
                and id(node) not in resolved_attr_children
                and resolved
                and (
                    resolved == "jax.experimental.sparse.linalg"
                    or resolved.startswith("jax.experimental.sparse.linalg.")
                )
            ):
                typing_tracker.scipy_usage_anchors.append(
                    (
                        rel_file,
                        node.lineno,
                        ast.unparse(node) if hasattr(ast, "unparse") else resolved,
                    )
                )
            if (
                node.attr == "v1"
                and resolved == "orbax.checkpoint.experimental.v1"
            ):
                findings.append(
                    Finding(
                        rule_id="API-020",
                        severity="info",
                        file=rel_file,
                        line=node.lineno,
                        match=ast.unparse(node) if hasattr(ast, "unparse") else resolved,
                        recommendation=RULE_RECOMMENDATIONS["API-020"],
                    )
                )
            if (
                typing_tracker is not None
                and is_test_file
                and resolved
                and _is_sharding_test_symbol(resolved)
            ):
                typing_tracker.record_sharding_test(
                    rel_file,
                    node.lineno,
                    ast.unparse(node) if hasattr(ast, "unparse") else resolved,
                )
            if id(node) not in resolved_attr_children:
                if resolved:
                    _check_canonical_symbol(
                        resolved,
                        ast.unparse(node) if hasattr(ast, "unparse") else resolved,
                        rel_file,
                        node.lineno,
                        findings,
                        modern_signals,
                    )
                elif node.attr == "register_custom_call_target":
                    findings.append(
                        Finding(
                            rule_id="API-010",
                            severity="warning",
                            file=rel_file,
                            line=node.lineno,
                            match=f"*.{node.attr}",
                            recommendation=RULE_RECOMMENDATIONS["API-010"],
                        )
                    )
            if re.search(
                r"(?:jax_use_shardy_partitioner|use_gspmd|enable_gspmd)", node.attr, re.I
            ):
                findings.append(
                    Finding(
                        rule_id="API-006",
                        severity="warning",
                        file=rel_file,
                        line=node.lineno,
                        match=node.attr,
                        recommendation=RULE_RECOMMENDATIONS["API-006"],
                    )
                )
            elif removed_flag_re.search(node.attr):
                findings.append(
                    Finding(
                        rule_id="API-015",
                        severity="error",
                        file=rel_file,
                        line=node.lineno,
                        match=node.attr,
                        recommendation=RULE_RECOMMENDATIONS["API-015"],
                    )
                )

        elif isinstance(node, ast.Name):
            if node.id == "jaxtyped":
                uses_file_jaxtyped = True
            elif node.id == "install_import_hook":
                uses_package_import_hook = True
            elif node.id in aliases and aliases[node.id] in {
                "shape_extensions.static_jaxtyping",
                "pyrefly_extensions.static_jaxtyping",
            }:
                uses_static_jaxtyping = True
            if (
                typing_tracker is not None
                and id(node) not in tc_ids
                and id(node) not in resolved_attr_children
                and node.id in aliases
                and (
                    aliases[node.id] == "jax.experimental.sparse.linalg"
                    or aliases[node.id].startswith("jax.experimental.sparse.linalg.")
                )
            ):
                typing_tracker.scipy_usage_anchors.append(
                    (rel_file, node.lineno, node.id)
                )
            if (
                typing_tracker is not None
                and is_test_file
                and node.id in aliases
                and _is_sharding_test_symbol(aliases[node.id])
            ):
                typing_tracker.record_sharding_test(rel_file, node.lineno, node.id)
            if node.id == "register_custom_call_target":
                findings.append(
                    Finding(
                        rule_id="API-010",
                        severity="warning",
                        file=rel_file,
                        line=node.lineno,
                        match=node.id,
                        recommendation=RULE_RECOMMENDATIONS["API-010"],
                    )
                )
            elif node.id in aliases and id(node) not in resolved_attr_children:
                _check_canonical_symbol(
                    aliases[node.id],
                    node.id,
                    rel_file,
                    node.lineno,
                    findings,
                    modern_signals,
                )
            if re.search(
                r"(?:jax_use_shardy_partitioner|use_gspmd|enable_gspmd)", node.id, re.I
            ):
                findings.append(
                    Finding(
                        rule_id="API-006",
                        severity="warning",
                        file=rel_file,
                        line=node.lineno,
                        match=node.id,
                        recommendation=RULE_RECOMMENDATIONS["API-006"],
                    )
                )
            elif removed_flag_re.search(node.id):
                findings.append(
                    Finding(
                        rule_id="API-015",
                        severity="error",
                        file=rel_file,
                        line=node.lineno,
                        match=node.id,
                        recommendation=RULE_RECOMMENDATIONS["API-015"],
                    )
                )

        elif isinstance(node, ast.keyword) and node.arg:
            if re.search(
                r"(?:jax_use_shardy_partitioner|use_gspmd|enable_gspmd)", node.arg, re.I
            ):
                findings.append(
                    Finding(
                        rule_id="API-006",
                        severity="warning",
                        file=rel_file,
                        line=node.lineno,
                        match=f"{node.arg}=...",
                        recommendation=RULE_RECOMMENDATIONS["API-006"],
                    )
                )
            elif removed_flag_re.search(node.arg):
                findings.append(
                    Finding(
                        rule_id="API-015",
                        severity="error",
                        file=rel_file,
                        line=node.lineno,
                        match=f"{node.arg}=...",
                        recommendation=RULE_RECOMMENDATIONS["API-015"],
                    )
                )

        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_ids
        ):
            if _is_legacy_partitioner_flag_string(node.value):
                findings.append(
                    Finding(
                        rule_id="API-006",
                        severity="warning",
                        file=rel_file,
                        line=node.lineno,
                        match=node.value.strip(),
                        recommendation=RULE_RECOMMENDATIONS["API-006"],
                    )
                )
            elif _is_removed_0122_flag_string(node.value):
                findings.append(
                    Finding(
                        rule_id="API-015",
                        severity="error",
                        file=rel_file,
                        line=node.lineno,
                        match=node.value.strip(),
                        recommendation=RULE_RECOMMENDATIONS["API-015"],
                    )
                )

    file_has_jaxtyping_check = (
        uses_file_jaxtyped or uses_package_import_hook or uses_static_jaxtyping
    )
    if typing_tracker is not None:
        if (
            runtime_jaxtyping_import is not None
            and not uses_invalid_static_jaxtyping
        ):
            typing_tracker.record_jaxtyping(rel_file, *runtime_jaxtyping_import)
        if uses_package_import_hook or uses_static_jaxtyping:
            typing_tracker.has_package_wide_hook = True
        if uses_file_jaxtyped or imports_typechecker:
            typing_tracker.has_partial_activation = True
        if (
            runtime_jaxtyping_import is not None
            and not is_test_file
            and not file_has_jaxtyping_check
            and not uses_invalid_static_jaxtyping
        ):
            jt_ln, jt_stmt = runtime_jaxtyping_import
            typing_tracker.unchecked_jaxtyping_files.append((rel_file, jt_ln, jt_stmt))

    if future_annotations_line is not None:
        if (
            uses_file_jaxtyped
            or uses_package_import_hook
            or runtime_jaxtyping_import is not None
        ):
            findings.append(
                Finding(
                    rule_id="IDIOM-004",
                    severity="warning",
                    file=rel_file,
                    line=future_annotations_line,
                    match="from __future__ import annotations with runtime jaxtyping",
                    recommendation=RULE_RECOMMENDATIONS["IDIOM-004"],
                )
            )
        elif typing_tracker is not None and not is_test_file:
            typing_tracker.future_annotations_files.append(
                (rel_file, future_annotations_line)
            )

    _check_jaxtyping_noqa_f821(
        tree, source.splitlines(), aliases, rel_file, findings
    )

    mesh_constructor_symbols = {
        "jax.sharding.Mesh",
        "jax.Mesh",
        "jax.make_mesh",
        "jax.sharding.make_mesh",
    }
    mesh_type_symbols = {"jax.sharding.Mesh", "jax.Mesh"}
    mesh_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if _resolve_attr_chain(node.value.func, aliases) in mesh_constructor_symbols:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        mesh_vars.add(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            is_mesh_call = (
                isinstance(node.value, ast.Call)
                and _resolve_attr_chain(node.value.func, aliases)
                in mesh_constructor_symbols
            )
            is_mesh_ann = (
                node.annotation is not None
                and _resolve_attr_chain(node.annotation, aliases) in mesh_type_symbols
            )
            if is_mesh_call or is_mesh_ann:
                mesh_vars.add(node.target.id)
        elif isinstance(node, ast.arg) and node.annotation is not None:
            if _resolve_attr_chain(node.annotation, aliases) in mesh_type_symbols:
                mesh_vars.add(node.arg)

    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                ctx = item.context_expr
                is_direct_mesh_call = (
                    isinstance(ctx, ast.Call)
                    and _resolve_attr_chain(ctx.func, aliases)
                    in mesh_constructor_symbols
                )
                is_mesh_var = isinstance(ctx, ast.Name) and ctx.id in mesh_vars
                if is_direct_mesh_call or is_mesh_var:
                    ctx_src = (
                        ast.unparse(ctx) if hasattr(ast, "unparse") else "mesh"
                    )
                    findings.append(
                        Finding(
                            rule_id="API-017",
                            severity="warning",
                            file=rel_file,
                            line=node.lineno,
                            match=f"with {ctx_src}:",
                            recommendation=RULE_RECOMMENDATIONS["API-017"],
                        )
                    )

    _check_jit_idioms(tree, aliases, rel_file, findings)
    _check_nested_jit_closures(tree, aliases, rel_file, findings)
    _check_loop_host_syncs(
        tree, aliases, known_jit_funcs or set(), rel_file, findings
    )
    _check_grain_batch_order(tree, aliases, rel_file, findings)
    _check_jax_0122_api_deprecations(tree, aliases, rel_file, findings)
    _check_test_mirages_and_ephemeral_paths(
        tree, doc_ids, is_test_file, rel_file, findings
    )


_EPHEMERAL_AGENT_PATH_RE = re.compile(
    r"(?:[/\\]\.gemini[/\\]antigravity[/\\]brain[/\\]|"
    r"[/\\]\.claude[/\\](?:projects|todos|teams)[/\\]|"
    r"[/\\]\.codex[/\\]sessions[/\\])"
)


def _block_has_skip_or_assert_or_raise(stmts: list[ast.stmt]) -> bool:
    """Return True if stmts raise, assert, or call a skip/fail helper."""
    for stmt in stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, (ast.Assert, ast.Raise)):
                return True
            if isinstance(sub, ast.Call):
                fn = sub.func
                if isinstance(fn, ast.Attribute) and fn.attr in {
                    "skip",
                    "skipTest",
                    "importorskip",
                    "fail",
                    "xfail",
                }:
                    return True
                if isinstance(fn, ast.Name) and fn.id in {
                    "skip",
                    "skipTest",
                    "importorskip",
                    "fail",
                    "xfail",
                }:
                    return True
    return False


def _scan_test_body_for_silent_returns(
    stmts: list[ast.stmt],
    fn_name: str,
    rel_file: str,
    findings: list[Finding],
) -> None:
    """Flag bare early `return` inside top-level `if` or `except` guards of `test_*`."""
    for stmt in stmts:
        if isinstance(
            stmt,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.For,
                ast.AsyncFor,
                ast.While,
            ),
        ):
            continue
        if isinstance(stmt, ast.If):
            if (
                stmt.body
                and isinstance(stmt.body[-1], ast.Return)
                and stmt.body[-1].value is None
                and not _block_has_skip_or_assert_or_raise(stmt.body)
            ):
                ret_node = stmt.body[-1]
                cond_src = (
                    ast.unparse(stmt.test) if hasattr(ast, "unparse") else "..."
                )
                if len(cond_src) > 72:
                    cond_src = cond_src[:69] + "..."
                findings.append(
                    Finding(
                        rule_id="IDIOM-013",
                        severity="warning",
                        file=rel_file,
                        line=ret_node.lineno,
                        match=f"silent `return` in {fn_name} (`if {cond_src}: return`)",
                        recommendation=RULE_RECOMMENDATIONS["IDIOM-013"],
                    )
                )
            else:
                _scan_test_body_for_silent_returns(
                    stmt.body, fn_name, rel_file, findings
                )
            _scan_test_body_for_silent_returns(
                stmt.orelse, fn_name, rel_file, findings
            )
        elif isinstance(stmt, ast.Try):
            _scan_test_body_for_silent_returns(
                stmt.body, fn_name, rel_file, findings
            )
            for handler in stmt.handlers:
                if (
                    handler.body
                    and isinstance(handler.body[-1], ast.Return)
                    and handler.body[-1].value is None
                    and not _block_has_skip_or_assert_or_raise(handler.body)
                ):
                    ret_node = handler.body[-1]
                    exc_src = (
                        ast.unparse(handler.type)
                        if (handler.type is not None and hasattr(ast, "unparse"))
                        else "Exception"
                    )
                    findings.append(
                        Finding(
                            rule_id="IDIOM-013",
                            severity="warning",
                            file=rel_file,
                            line=ret_node.lineno,
                            match=f"silent `return` in {fn_name} (`except {exc_src}: return`)",
                            recommendation=RULE_RECOMMENDATIONS["IDIOM-013"],
                        )
                    )
            _scan_test_body_for_silent_returns(
                stmt.orelse, fn_name, rel_file, findings
            )
            _scan_test_body_for_silent_returns(
                stmt.finalbody, fn_name, rel_file, findings
            )
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            _scan_test_body_for_silent_returns(
                stmt.body, fn_name, rel_file, findings
            )


def _check_test_mirages_and_ephemeral_paths(
    tree: ast.AST,
    doc_ids: set[int],
    is_test_file: bool,
    rel_file: str,
    findings: list[Finding],
) -> None:
    """Check IDIOM-013: hardcoded ephemeral agent scratch paths & silent test returns."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_ids
            and _EPHEMERAL_AGENT_PATH_RE.search(node.value)
        ):
            snippet = node.value.strip()
            if len(snippet) > 96:
                snippet = snippet[:93] + "..."
            findings.append(
                Finding(
                    rule_id="IDIOM-013",
                    severity="warning",
                    file=rel_file,
                    line=node.lineno,
                    match=f"hardcoded ephemeral agent path: {snippet!r}",
                    recommendation=RULE_RECOMMENDATIONS["IDIOM-013"],
                )
            )

    if not is_test_file:
        return

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name.startswith("test_")
        ):
            _scan_test_body_for_silent_returns(
                node.body, node.name, rel_file, findings
            )


def _check_grain_batch_order(
    tree: ast.AST,
    aliases: dict[str, str],
    rel_file: str,
    findings: list[Finding],
) -> None:
    """Check IDIOM-011: Grain `.batch(...).to_iter_dataset(...)` inverted chain."""
    if not any(
        val == "grain" or val.startswith("grain.") for val in aliases.values()
    ):
        return
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "to_iter_dataset"
            and isinstance(node.func.value, ast.Call)
            and isinstance(node.func.value.func, ast.Attribute)
            and node.func.value.func.attr == "batch"
        ):
            call_src = (
                ast.unparse(node)
                if hasattr(ast, "unparse")
                else "*.batch(...).to_iter_dataset(...)"
            )
            if len(call_src) > 120:
                call_src = call_src[:117] + "..."
            findings.append(
                Finding(
                    rule_id="IDIOM-011",
                    severity="info",
                    file=rel_file,
                    line=node.lineno,
                    match=call_src,
                    recommendation=RULE_RECOMMENDATIONS["IDIOM-011"],
                )
            )


def _jaxtyping_annotation_rank(
    ann: ast.AST | None, aliases: dict[str, str]
) -> int | None:
    """Return static rank from a jaxtyping subscript annotation, or None if unknown."""
    if not isinstance(ann, ast.Subscript):
        return None
    resolved = _resolve_attr_chain(ann.value, aliases)
    if not (resolved and resolved.startswith("jaxtyping.")):
        return None
    if not isinstance(ann.slice, ast.Tuple) or len(ann.slice.elts) < 2:
        return None
    shape_node = ann.slice.elts[1]
    if isinstance(shape_node, ast.Constant) and isinstance(shape_node.value, str):
        tokens = [
            tok
            for tok in shape_node.value.strip().split()
            if not (tok.startswith("*") or "..." in tok)
        ]
        return len(tokens)
    return None


def _rank_from_shape_expr(node: ast.AST | None) -> int | None:
    """Return static rank from a literal shape tuple/list or scalar int."""
    if node is None:
        return None
    if isinstance(node, (ast.Tuple, ast.List)):
        if any(isinstance(elt, ast.Starred) for elt in node.elts):
            return None
        return len(node.elts)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    ):
        return 1
    return None


def _infer_expr_rank(
    expr: ast.AST | None,
    var_ranks: dict[str, int | None],
    aliases: dict[str, str],
) -> int | None:
    """Conservatively infer static array rank for an expression."""
    if expr is None:
        return None
    if isinstance(expr, ast.Name):
        return var_ranks.get(expr.id)
    if isinstance(expr, ast.Call):
        resolved = _resolve_attr_chain(expr.func, aliases)
        if resolved in {
            "jax.numpy.zeros",
            "jax.numpy.ones",
            "jax.numpy.empty",
            "jax.numpy.full",
            "jax.ShapeDtypeStruct",
        }:
            shape_node = next(
                (kw.value for kw in expr.keywords if kw.arg == "shape"), None
            )
            if shape_node is None and expr.args:
                shape_node = expr.args[0]
            return _rank_from_shape_expr(shape_node)
        if resolved == "jax.numpy.reshape":
            shape_node = next(
                (kw.value for kw in expr.keywords if kw.arg in {"newshape", "shape"}),
                None,
            )
            if shape_node is None and len(expr.args) >= 2:
                shape_node = expr.args[1]
            return _rank_from_shape_expr(shape_node)
        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "reshape":
            shape_node = next(
                (kw.value for kw in expr.keywords if kw.arg in {"newshape", "shape"}),
                None,
            )
            if shape_node is not None:
                return _rank_from_shape_expr(shape_node)
            if len(expr.args) == 1:
                return _rank_from_shape_expr(expr.args[0])
            if len(expr.args) > 1:
                if any(isinstance(arg, ast.Starred) for arg in expr.args):
                    return None
                return len(expr.args)
    return None


def _check_dot_calls_in_expr(
    expr: ast.AST,
    var_ranks: dict[str, int | None],
    aliases: dict[str, str],
    rel_file: str,
    findings: list[Finding],
) -> None:
    """Inspect expression AST for high-dimensional jnp.dot(a, b) calls."""
    if isinstance(expr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return
    if isinstance(expr, ast.Lambda):
        lam_ranks = dict(var_ranks)
        for arg in (
            *expr.args.posonlyargs,
            *expr.args.args,
            *expr.args.kwonlyargs,
        ):
            lam_ranks[arg.arg] = None
        if expr.args.vararg:
            lam_ranks[expr.args.vararg.arg] = None
        if expr.args.kwarg:
            lam_ranks[expr.args.kwarg.arg] = None
        _check_dot_calls_in_expr(expr.body, lam_ranks, aliases, rel_file, findings)
        return
    if isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        comp_ranks = dict(var_ranks)
        for gen in expr.generators:
            for name in _extract_assigned_names(gen.target):
                comp_ranks[name] = None
        for child in ast.iter_child_nodes(expr):
            _check_dot_calls_in_expr(child, comp_ranks, aliases, rel_file, findings)
        return
    if isinstance(expr, ast.Call):
        resolved = _resolve_attr_chain(expr.func, aliases)
        if resolved == "jax.numpy.dot":
            a_node: ast.AST | None = expr.args[0] if len(expr.args) >= 1 else None
            b_node: ast.AST | None = expr.args[1] if len(expr.args) >= 2 else None
            for kw in expr.keywords:
                if kw.arg == "a" and a_node is None:
                    a_node = kw.value
                elif kw.arg == "b" and b_node is None:
                    b_node = kw.value
            if a_node is not None and b_node is not None:
                rank_a = _infer_expr_rank(a_node, var_ranks, aliases)
                rank_b = _infer_expr_rank(b_node, var_ranks, aliases)
                if rank_a is not None and rank_b is not None and rank_a >= 2 and rank_b > 2:
                    call_src = (
                        ast.unparse(expr)
                        if hasattr(ast, "unparse")
                        else "jnp.dot(...)"
                    )
                    if len(call_src) > 120:
                        call_src = call_src[:117] + "..."
                    findings.append(
                        Finding(
                            rule_id="API-022",
                            severity="warning",
                            file=rel_file,
                            line=expr.lineno,
                            match=call_src,
                            recommendation=RULE_RECOMMENDATIONS["API-022"],
                        )
                    )
    for child in ast.iter_child_nodes(expr):
        _check_dot_calls_in_expr(child, var_ranks, aliases, rel_file, findings)


def _scan_dot_stmt_list(
    stmts: list[ast.stmt],
    var_ranks: dict[str, int | None],
    aliases: dict[str, str],
    rel_file: str,
    findings: list[Finding],
) -> None:
    """Linearly track variable ranks across statements and flag API-022."""
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                _check_dot_calls_in_expr(dec, var_ranks, aliases, rel_file, findings)
            _scan_dot_func_scope(stmt, aliases, rel_file, findings)
        elif isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                _check_dot_calls_in_expr(dec, var_ranks, aliases, rel_file, findings)
            for base in stmt.bases:
                _check_dot_calls_in_expr(base, var_ranks, aliases, rel_file, findings)
            _scan_dot_stmt_list(stmt.body, {}, aliases, rel_file, findings)
        elif isinstance(stmt, ast.Assign):
            _check_dot_calls_in_expr(stmt.value, var_ranks, aliases, rel_file, findings)
            rhs_rank = _infer_expr_rank(stmt.value, var_ranks, aliases)
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    var_ranks[tgt.id] = rhs_rank
                else:
                    for name in _extract_assigned_names(tgt):
                        var_ranks[name] = None
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                _check_dot_calls_in_expr(
                    stmt.value, var_ranks, aliases, rel_file, findings
                )
            ann_rank = _jaxtyping_annotation_rank(stmt.annotation, aliases)
            rhs_rank = (
                _infer_expr_rank(stmt.value, var_ranks, aliases)
                if stmt.value is not None
                else None
            )
            final_rank = rhs_rank if rhs_rank is not None else ann_rank
            if isinstance(stmt.target, ast.Name):
                var_ranks[stmt.target.id] = final_rank
            else:
                for name in _extract_assigned_names(stmt.target):
                    var_ranks[name] = None
        elif isinstance(stmt, ast.AugAssign):
            _check_dot_calls_in_expr(stmt.value, var_ranks, aliases, rel_file, findings)
            if isinstance(stmt.target, ast.Name):
                var_ranks[stmt.target.id] = None
        elif isinstance(stmt, ast.Delete):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    var_ranks.pop(tgt.id, None)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                _check_dot_calls_in_expr(
                    item.context_expr, var_ranks, aliases, rel_file, findings
                )
                if item.optional_vars is not None:
                    for name in _extract_assigned_names(item.optional_vars):
                        var_ranks[name] = None
            _scan_dot_stmt_list(stmt.body, var_ranks, aliases, rel_file, findings)
        elif isinstance(stmt, ast.If):
            _check_dot_calls_in_expr(stmt.test, var_ranks, aliases, rel_file, findings)
            body_ranks = dict(var_ranks)
            _scan_dot_stmt_list(stmt.body, body_ranks, aliases, rel_file, findings)
            else_ranks = dict(var_ranks)
            _scan_dot_stmt_list(stmt.orelse, else_ranks, aliases, rel_file, findings)
            for key in set(body_ranks) | set(else_ranks):
                if body_ranks.get(key) == else_ranks.get(key):
                    var_ranks[key] = body_ranks.get(key)
                else:
                    var_ranks[key] = None
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            _check_dot_calls_in_expr(stmt.iter, var_ranks, aliases, rel_file, findings)
            loop_ranks = dict(var_ranks)
            for name in _extract_assigned_names(stmt.target):
                loop_ranks[name] = None
                var_ranks[name] = None
            _scan_dot_stmt_list(stmt.body, loop_ranks, aliases, rel_file, findings)
            else_ranks = dict(var_ranks)
            _scan_dot_stmt_list(stmt.orelse, else_ranks, aliases, rel_file, findings)
            for key in set(loop_ranks) | set(else_ranks):
                if (
                    loop_ranks.get(key) != var_ranks.get(key)
                    or else_ranks.get(key) != var_ranks.get(key)
                ):
                    var_ranks[key] = None
        elif isinstance(stmt, ast.While):
            _check_dot_calls_in_expr(stmt.test, var_ranks, aliases, rel_file, findings)
            loop_ranks = dict(var_ranks)
            _scan_dot_stmt_list(stmt.body, loop_ranks, aliases, rel_file, findings)
            else_ranks = dict(var_ranks)
            _scan_dot_stmt_list(stmt.orelse, else_ranks, aliases, rel_file, findings)
            for key in set(loop_ranks) | set(else_ranks):
                if (
                    loop_ranks.get(key) != var_ranks.get(key)
                    or else_ranks.get(key) != var_ranks.get(key)
                ):
                    var_ranks[key] = None
        elif isinstance(stmt, ast.Try):
            try_ranks = dict(var_ranks)
            _scan_dot_stmt_list(stmt.body, try_ranks, aliases, rel_file, findings)
            branch_maps = [try_ranks]
            for handler in stmt.handlers:
                h_ranks = dict(var_ranks)
                if handler.name:
                    h_ranks[handler.name] = None
                _scan_dot_stmt_list(handler.body, h_ranks, aliases, rel_file, findings)
                branch_maps.append(h_ranks)
            if stmt.orelse:
                o_ranks = dict(try_ranks)
                _scan_dot_stmt_list(stmt.orelse, o_ranks, aliases, rel_file, findings)
                branch_maps.append(o_ranks)
            for key in {k for m in branch_maps for k in m}:
                vals = {m.get(key) for m in branch_maps}
                var_ranks[key] = next(iter(vals)) if len(vals) == 1 else None
            if stmt.finalbody:
                _scan_dot_stmt_list(
                    stmt.finalbody, var_ranks, aliases, rel_file, findings
                )
        else:
            for child in ast.iter_child_nodes(stmt):
                _check_dot_calls_in_expr(child, var_ranks, aliases, rel_file, findings)


def _scan_dot_func_scope(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    aliases: dict[str, str],
    rel_file: str,
    findings: list[Finding],
) -> None:
    """Scan a single function scope with parameter annotations for API-022."""
    all_args = [
        *func_node.args.posonlyargs,
        *func_node.args.args,
        *func_node.args.kwonlyargs,
    ]
    param_names = {arg.arg for arg in all_args}
    if func_node.args.vararg:
        param_names.add(func_node.args.vararg.arg)
    if func_node.args.kwarg:
        param_names.add(func_node.args.kwarg.arg)
    local_aliases = (
        {k: v for k, v in aliases.items() if k not in param_names}
        if param_names
        else aliases
    )
    var_ranks: dict[str, int | None] = {}
    for arg in all_args:
        rank = _jaxtyping_annotation_rank(arg.annotation, local_aliases)
        if rank is not None:
            var_ranks[arg.arg] = rank
    _scan_dot_stmt_list(func_node.body, var_ranks, local_aliases, rel_file, findings)


def _check_jax_0122_api_deprecations(
    tree: ast.AST,
    aliases: dict[str, str],
    rel_file: str,
    findings: list[Finding],
) -> None:
    """Check API-021 (qr mode='full') and API-022 (high-dim jnp.dot)."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        resolved = _resolve_attr_chain(node.func, aliases)
        if resolved == "jax.numpy.linalg.qr":
            mode_kw = next((kw for kw in node.keywords if kw.arg == "mode"), None)
            if mode_kw is not None:
                is_full = (
                    isinstance(mode_kw.value, ast.Constant)
                    and mode_kw.value.value == "full"
                )
            elif len(node.args) >= 2:
                is_full = (
                    isinstance(node.args[1], ast.Constant)
                    and node.args[1].value == "full"
                )
            else:
                is_full = False
            if is_full:
                call_src = (
                    ast.unparse(node)
                    if hasattr(ast, "unparse")
                    else "jnp.linalg.qr(..., mode='full')"
                )
                if len(call_src) > 120:
                    call_src = call_src[:117] + "..."
                findings.append(
                    Finding(
                        rule_id="API-021",
                        severity="warning",
                        file=rel_file,
                        line=node.lineno,
                        match=call_src,
                        recommendation=RULE_RECOMMENDATIONS["API-021"],
                    )
                )

    if isinstance(tree, ast.Module):
        _scan_dot_stmt_list(tree.body, {}, aliases, rel_file, findings)


def audit_config_flags(
    path: Path,
    rel_file: str,
    findings: list[Finding],
    modern_signals: set[str],
    typing_tracker: _ProjectTypingTracker | None = None,
) -> None:
    """Scan non-Python config/shell files for retired or removed JAX flags."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    _scan_native_runtime_signals_text(text, modern_signals)
    is_pytest_cfg = Path(rel_file).name.lower() in PYTEST_CONFIG_NAMES
    flag_pat = re.compile(
        r"(?:jax_use_shardy_partitioner|--[A-Za-z0-9_-]*gspmd\b|use_gspmd|enable_gspmd|"
        r"""["']\s*gspmd\s*["']|[:=]\s*gspmd\b)""",
        re.I,
    )
    removed_0122_pat = re.compile(
        r"(?:jax_use_simplified_jaxpr_constants|jax_accurate_default_erfc)",
        re.I,
    )
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith(("#", "//")):
            continue
        if typing_tracker is not None:
            if "jaxtyping-packages" in stripped:
                typing_tracker.has_package_wide_hook = True
            if is_pytest_cfg and re.search(
                r"\b(?:jax_num_cpu_devices|JAX_NUM_CPU_DEVICES|xla_force_host_platform_device_count)\b",
                stripped,
            ):
                typing_tracker.has_virtual_cpu_config = True
        if flag_pat.search(stripped):
            findings.append(
                Finding(
                    rule_id="API-006",
                    severity="warning",
                    file=rel_file,
                    line=line_no,
                    match=stripped[:120],
                    recommendation=RULE_RECOMMENDATIONS["API-006"],
                )
            )
        if removed_0122_pat.search(stripped):
            findings.append(
                Finding(
                    rule_id="API-015",
                    severity="error",
                    file=rel_file,
                    line=line_no,
                    match=stripped[:120],
                    recommendation=RULE_RECOMMENDATIONS["API-015"],
                )
            )


def _is_requirements_file(path: Path) -> bool:
    name = path.name.lower()
    if fnmatch.fnmatch(name, "requirements*.txt"):
        return True
    if path.parent.name.lower() == "requirements" and name.endswith(".txt"):
        return True
    return False


def _should_scan_file(path: Path) -> bool:
    name = path.name.lower()
    suffix = path.suffix.lower()
    if suffix == ".py":
        return True
    if name in {"pyproject.toml", "setup.cfg", "setup.py"} or _is_requirements_file(
        path
    ):
        return True
    if name in NATIVE_MANIFEST_NAMES or suffix in NATIVE_SOURCE_EXTENSIONS:
        return True
    if suffix in CONFIG_EXTENSIONS:
        return True
    return False


def collect_target_files(target: Path) -> list[Path]:
    """Collect scannable files from a file or directory target."""
    if target.is_file():
        return [target]
    files: list[Path] = []
    for root, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(
            d for d in dirnames if d not in IGNORED_DIRS and not d.endswith(".egg-info")
        )
        for fname in sorted(filenames):
            fpath = Path(root) / fname
            if _should_scan_file(fpath):
                files.append(fpath)
    return files


def audit_target(target: Path) -> tuple[int, list[Finding], list[str]]:
    """Run all audit checks on target file or directory."""
    files = collect_target_files(target)
    findings: list[Finding] = []
    modern_signals: set[str] = set()
    base_dir = target.parent if target.is_file() else target
    repo_jit_funcs = _collect_repo_jit_function_names(files)
    typing_tracker = _ProjectTypingTracker() if target.is_dir() else None
    dep_tracker = _ManifestDepTracker()

    for fpath in files:
        try:
            rel_file = fpath.relative_to(base_dir).as_posix()
        except ValueError:
            rel_file = fpath.name
        name = fpath.name.lower()
        suffix = fpath.suffix.lower()

        if name == "pyproject.toml":
            audit_pyproject_toml(
                fpath, rel_file, findings, modern_signals, typing_tracker, dep_tracker
            )
        elif _is_requirements_file(fpath):
            audit_requirements_txt(
                fpath, rel_file, findings, modern_signals, typing_tracker, dep_tracker
            )
        elif name == "setup.cfg":
            audit_setup_cfg(
                fpath, rel_file, findings, modern_signals, typing_tracker, dep_tracker
            )
        elif name == "setup.py":
            audit_setup_py(
                fpath, rel_file, findings, modern_signals, typing_tracker, dep_tracker
            )
        elif name in NATIVE_MANIFEST_NAMES or suffix in NATIVE_SOURCE_EXTENSIONS:
            audit_native_runtime_manifest(fpath, modern_signals)

        if suffix == ".py":
            audit_python_file(
                fpath,
                rel_file,
                findings,
                modern_signals,
                known_jit_funcs=repo_jit_funcs,
                typing_tracker=typing_tracker,
            )

        if suffix in CONFIG_EXTENSIONS:
            audit_config_flags(
                fpath, rel_file, findings, modern_signals, typing_tracker
            )

    jax_floor = (0, 12, 1) if dep_tracker.flax_capped_01212_anchors else (0, 12, 2)
    jax_floor_str = ".".join(str(x) for x in jax_floor)
    for _pkg, raw_spec, rel_f, line_n in dep_tracker.deferred_jax_specs:
        if _is_version_spec_below_floor(raw_spec, jax_floor):
            findings.append(
                Finding(
                    rule_id="DEPS-005",
                    severity="info",
                    file=rel_f,
                    line=line_n,
                    match=f"{raw_spec.strip()} (recommended >={jax_floor_str})",
                    recommendation=RULE_RECOMMENDATIONS["DEPS-005"],
                )
            )

    if dep_tracker.flax_capped_01212_anchors and dep_tracker.jax_requires_0122_anchors:
        jax_match_example = dep_tracker.jax_requires_0122_anchors[0][2]
        for fl_file, fl_line, fl_spec in dep_tracker.flax_capped_01212_anchors:
            findings.append(
                Finding(
                    rule_id="DEPS-007",
                    severity="warning",
                    file=fl_file,
                    line=fl_line,
                    match=f"{fl_spec} paired with {jax_match_example}",
                    recommendation=RULE_RECOMMENDATIONS["DEPS-007"],
                )
            )

    if typing_tracker is not None:
        if (
            typing_tracker.jaxtyping_anchor is not None
            and not typing_tracker.has_package_wide_hook
        ):
            if not typing_tracker.has_partial_activation:
                rel_f, line_n, match_s = typing_tracker.jaxtyping_anchor
                findings.append(
                    Finding(
                        rule_id="IDIOM-007",
                        severity="info",
                        file=rel_f,
                        line=line_n,
                        match=match_s,
                        recommendation=RULE_RECOMMENDATIONS["IDIOM-007"],
                    )
                )
            else:
                for rel_f, line_n, match_s in typing_tracker.unchecked_jaxtyping_files:
                    findings.append(
                        Finding(
                            rule_id="IDIOM-007",
                            severity="info",
                            file=rel_f,
                            line=line_n,
                            match=(
                                f"{match_s} (unchecked without @jaxtyped or "
                                "--jaxtyping-packages)"
                            ),
                            recommendation=RULE_RECOMMENDATIONS["IDIOM-007"],
                        )
                    )

        if (
            typing_tracker.has_package_wide_hook
            or typing_tracker.jaxtyping_anchor is not None
        ):
            fa_match = (
                "from __future__ import annotations in --jaxtyping-packages repository"
                if typing_tracker.has_package_wide_hook
                else "from __future__ import annotations in repository using jaxtyping"
            )
            for rel_f, fa_ln in typing_tracker.future_annotations_files:
                findings.append(
                    Finding(
                        rule_id="IDIOM-004",
                        severity="warning",
                        file=rel_f,
                        line=fa_ln,
                        match=fa_match,
                        recommendation=RULE_RECOMMENDATIONS["IDIOM-004"],
                    )
                )

        if (
            typing_tracker.sharding_test_anchor is not None
            and not typing_tracker.has_virtual_cpu_config
        ):
            sh_file, sh_line, sh_match = typing_tracker.sharding_test_anchor
            findings.append(
                Finding(
                    rule_id="IDIOM-009",
                    severity="warning",
                    file=sh_file,
                    line=sh_line,
                    match=f"{sh_match} without jax_num_cpu_devices in tests/conftest.py",
                    recommendation=RULE_RECOMMENDATIONS["IDIOM-009"],
                )
            )

        if (
            typing_tracker.declares_modern_jax
            and not typing_tracker.declares_scipy
            and typing_tracker.scipy_usage_anchors
        ):
            for sc_file, sc_line, sc_match in typing_tracker.scipy_usage_anchors:
                findings.append(
                    Finding(
                        rule_id="DEPS-006",
                        severity="warning",
                        file=sc_file,
                        line=sc_line,
                        match=sc_match,
                        recommendation=RULE_RECOMMENDATIONS["DEPS-006"],
                    )
                )

        if (
            typing_tracker.jaxtyping_anchor is not None
            and typing_tracker.ruff_config_info is not None
        ):
            (
                rf_file,
                rf_line,
                rf_selected,
                rf_ignored,
                rf_explicit_select,
            ) = typing_tracker.ruff_config_info
            fa_selected = any(
                code == "FA" or code.startswith("FA") for code in rf_selected
            ) or ("ALL" in rf_selected and "FA" not in rf_ignored)
            if fa_selected and "FA" not in rf_ignored:
                findings.append(
                    Finding(
                        rule_id="IDIOM-012",
                        severity="warning",
                        file=rf_file,
                        line=rf_line,
                        match="[tool.ruff.lint] enables FA (flake8-future-annotations) with jaxtyping",
                        recommendation=RULE_RECOMMENDATIONS["IDIOM-012"],
                    )
                )
            else:
                f722_active = (not rf_explicit_select) or any(
                    code in {"F", "F7", "F722", "ALL"} for code in rf_selected
                )
                f722_ignored = any(
                    code in {"F", "F7", "F722"} for code in rf_ignored
                )
                if f722_active and not f722_ignored:
                    findings.append(
                        Finding(
                            rule_id="IDIOM-012",
                            severity="info",
                            file=rf_file,
                            line=rf_line,
                            match='[tool.ruff.lint] missing "F722" in ignore for jaxtyping annotations',
                            recommendation=RULE_RECOMMENDATIONS["IDIOM-012"],
                        )
                    )

    # Deduplicate findings by (rule_id, file, line) while preserving deterministic order
    seen: set[tuple[str, str, int]] = set()
    deduped: list[Finding] = []
    for finding in sorted(findings, key=lambda f: (f.file, f.line, f.rule_id)):
        key = (finding.rule_id, finding.file, finding.line)
        if key not in seen:
            seen.add(key)
            deduped.append(finding)

    return len(files), deduped, sorted(modern_signals)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audit_jax_project.py",
        description=(
            "Audit a Python/JAX repository or file against late-2026 JAX AI Stack "
            "standards (JAX 0.12+, Shardy, Flax NNX, Optax, Orbax v1, Grain, Pallas)."
        ),
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=".",
        help="Path to a repository directory or single file to audit (default: .).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit audit report as JSON.",
    )
    parser.add_argument(
        "--severity",
        choices=["error", "warning", "info"],
        default="info",
        help="Minimum finding severity to include in output (default: info).",
    )
    parser.add_argument(
        "--fail-on",
        choices=["error", "warning", "none"],
        default="none",
        help=(
            "Exit with code 1 when findings at or above this severity exist "
            "(default: none)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    target = Path(args.path)
    if not target.exists():
        print(f"Error: target path does not exist: {target}", file=sys.stderr)
        return 2

    files_scanned, all_findings, modern_signals = audit_target(target)
    min_level = SEVERITY_ORDER[args.severity]
    filtered = [
        f for f in all_findings if SEVERITY_ORDER[f.severity] >= min_level
    ]

    summary = {
        "error": sum(1 for f in filtered if f.severity == "error"),
        "warning": sum(1 for f in filtered if f.severity == "warning"),
        "info": sum(1 for f in filtered if f.severity == "info"),
    }

    if args.json:
        payload = {
            "target": str(target),
            "files_scanned": files_scanned,
            "summary": summary,
            "modern_signals": modern_signals,
            "findings": [asdict(f) for f in filtered],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"JAX 2026 Audit Target: {target}")
        print(f"Files scanned: {files_scanned}")
        print(
            f"Summary: {summary['error']} error(s), "
            f"{summary['warning']} warning(s), {summary['info']} info"
        )
        if modern_signals:
            print(f"Modern signals detected: {', '.join(modern_signals)}")
        if not filtered:
            print("No deprecated patterns or legacy dependencies found.")
        else:
            print("\nFindings:")
            for item in filtered:
                print(
                    f"  [{item.severity.upper()}] {item.rule_id} "
                    f"{item.file}:{item.line} -> {item.match}"
                )
                print(f"    Recommendation: {item.recommendation}")

    if args.fail_on == "error" and summary["error"] > 0:
        return 1
    if args.fail_on == "warning" and (summary["error"] > 0 or summary["warning"] > 0):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
