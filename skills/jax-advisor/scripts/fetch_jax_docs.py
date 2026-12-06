#!/usr/bin/env python3
"""Fetch up-to-date 2026 JAX AI Stack documentation, changelogs, and PyPI metadata.

Supports offline inspection (--list, --dry-run) and live HTTP retrieval via
Python 3.10+ standard library urllib.request.
"""

from __future__ import annotations

import argparse
import html.parser
import json
import re
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass


USER_AGENT = "JAX-AI-Skills-DocFetcher/1.0 (+https://github.com/nusu-github/JAX-AI-Skills)"
DEFAULT_TIMEOUT = 15.0
DEFAULT_MAX_CHARS = 12000

DEPRECATED_PYPI_WARNINGS = {
    "jax-ai-stack": (
        "WARNING: jax-ai-stack metapackage is frozen at 2025.10.28 (jax==0.8.0). "
        "Install and pin individual packages for JAX 0.12.x+."
    ),
    "jaxopt": "WARNING: jaxopt is EOL/unmaintained. Use optax or optimistix instead.",
    "jetstream": "WARNING: jetstream was archived read-only on Feb 1, 2026. Use vllm-jax or sglang-jax.",
    "dm-haiku": "WARNING: dm-haiku is in maintenance mode. Prefer flax (NNX) or equinox.",
    "haiku": "WARNING: haiku is in maintenance mode. Prefer flax (NNX) or equinox.",
    "trax": "WARNING: trax is stalled/legacy. Prefer flax (NNX), equinox, or keras.",
    "objax": "WARNING: objax is stalled/legacy. Prefer flax (NNX), equinox, or keras.",
    "elegy": "WARNING: elegy is stalled/legacy. Prefer flax (NNX), equinox, or keras.",
    "t5x": "WARNING: t5x is legacy Google infra. Prefer MaxText + Flax NNX.",
    "paxml": "WARNING: paxml is legacy Google infra. Prefer MaxText + Flax NNX.",
    "praxis": "WARNING: praxis is legacy Google infra. Prefer MaxText + Flax NNX.",
}


@dataclass(frozen=True)
class DocSource:
    key: str
    url: str
    category: str
    description: str


@dataclass(frozen=True)
class ChangelogSource:
    key: str
    repo: str
    url: str
    fallback_urls: tuple[str, ...]
    description: str


DOCS_SOURCES: dict[str, DocSource] = {
    "nvidia-jax-toolbox": DocSource(
        key="nvidia-jax-toolbox",
        url="https://docs.nvidia.com/jax-toolbox/dev/llms.txt",
        category="gpu-docs",
        description="NVIDIA JAX-Toolbox llms.txt index (CUDA 12.9-13.x, Hopper/Blackwell, NVFP4, PGLE).",
    ),
    "cloud-tpu-jax-ai-stack": DocSource(
        key="cloud-tpu-jax-ai-stack",
        url="https://docs.cloud.google.com/tpu/docs/jax-ai-stack.md.txt",
        category="tpu-docs",
        description="Google Cloud TPU official JAX AI Stack documentation in Markdown.",
    ),
    "cloud-tpu-overview": DocSource(
        key="cloud-tpu-overview",
        url="https://docs.cloud.google.com/tpu/docs/intro-to-tpu.md.txt",
        category="tpu-docs",
        description="Google Cloud TPU hardware overview in Markdown (v6e, Ironwood, TPU 8t/8i/8tx/8i Max).",
    ),
    "shardy-docs": DocSource(
        key="shardy-docs",
        url="https://openxla.org/shardy",
        category="compiler-docs",
        description="OpenXLA Shardy MLIR tensor partitioning documentation.",
    ),
    "stablehlo-docs": DocSource(
        key="stablehlo-docs",
        url="https://openxla.org/stablehlo",
        category="compiler-docs",
        description="OpenXLA StableHLO specification, compatibility guarantees, and export guides.",
    ),
    "stablehlo-readme": DocSource(
        key="stablehlo-readme",
        url="https://raw.githubusercontent.com/openxla/stablehlo/main/README.md",
        category="compiler-docs",
        description="openxla/stablehlo repository README and build/compatibility overview.",
    ),
    "xla-serving-readme": DocSource(
        key="xla-serving-readme",
        url="https://raw.githubusercontent.com/openxla/xla-serving/main/README.md",
        category="serving",
        description="OpenXLA XLA Serving Engine (XSE / NSE) Python-free C++ serving README.",
    ),
    "litert-readme": DocSource(
        key="litert-readme",
        url="https://raw.githubusercontent.com/google-ai-edge/LiteRT/main/README.md",
        category="edge",
        description="Google AI Edge LiteRT on-device inference runtime README.",
    ),
    "ml-drift-readme": DocSource(
        key="ml-drift-readme",
        url="https://raw.githubusercontent.com/google-ai-edge/ml-drift/main/README.md",
        category="edge",
        description="Google AI Edge ML Drift cross-platform on-device GPU inference engine README.",
    ),
    "maxtext-agents": DocSource(
        key="maxtext-agents",
        url="https://raw.githubusercontent.com/AI-Hypercomputer/maxtext/main/AGENTS.md",
        category="repo-agents",
        description="AI-Hypercomputer MaxText agent instructions and conventions.",
    ),
    "jax-tpu-embedding-agents": DocSource(
        key="jax-tpu-embedding-agents",
        url="https://raw.githubusercontent.com/jax-ml/jax-tpu-embedding/main/AGENTS.md",
        category="repo-agents",
        description="jax-ml/jax-tpu-embedding SparseCore agent instructions.",
    ),
    "tokamax-readme": DocSource(
        key="tokamax-readme",
        url="https://raw.githubusercontent.com/openxla/tokamax/main/README.md",
        category="kernels",
        description="OpenXLA Tokamax kernel library README (Attention, MoE, MLA, DeltaNet).",
    ),
    "tpu-sync-readme": DocSource(
        key="tpu-sync-readme",
        url="https://raw.githubusercontent.com/google/tpu-sync/main/README.md",
        category="serving",
        description="Google TPU Sync native C++ KV cache tiering and RL weight transfer README.",
    ),
    "llm-d-readme": DocSource(
        key="llm-d-readme",
        url="https://raw.githubusercontent.com/llm-d/llm-d/main/README.md",
        category="serving",
        description="llm-d Kubernetes-native distributed LLM inference control plane README.",
    ),
    "vllm-jax-readme": DocSource(
        key="vllm-jax-readme",
        url="https://raw.githubusercontent.com/vllm-project/vllm-jax/main/README.md",
        category="serving",
        description="vLLM-JAX production LLM serving README.",
    ),
    "sglang-jax-readme": DocSource(
        key="sglang-jax-readme",
        url="https://raw.githubusercontent.com/sgl-project/sglang-jax/main/README.md",
        category="serving",
        description="SGLang-JAX native LLM inference engine README.",
    ),
    "bonsai-readme": DocSource(
        key="bonsai-readme",
        url="https://raw.githubusercontent.com/jax-ml/bonsai/main/README.md",
        category="models",
        description="jax-ml Bonsai lightweight Flax NNX model collection README.",
    ),
}

CHANGELOG_SOURCES: dict[str, ChangelogSource] = {
    "jax": ChangelogSource(
        key="jax",
        repo="jax-ml/jax",
        url="https://raw.githubusercontent.com/jax-ml/jax/main/CHANGELOG.md",
        fallback_urls=(
            "https://raw.githubusercontent.com/jax-ml/jax/main/docs/changelog.md",
        ),
        description="JAX core & jaxlib release notes (0.12.x era).",
    ),
    "flax": ChangelogSource(
        key="flax",
        repo="google/flax",
        url="https://raw.githubusercontent.com/google/flax/main/CHANGELOG.md",
        fallback_urls=(
            "https://raw.githubusercontent.com/google/flax/main/docs/changelog.md",
        ),
        description="Flax NNX and bridge release changelog.",
    ),
    "optax": ChangelogSource(
        key="optax",
        repo="google-deepmind/optax",
        url="https://raw.githubusercontent.com/google-deepmind/optax/main/CHANGELOG.md",
        fallback_urls=(
            "https://raw.githubusercontent.com/google-deepmind/optax/main/docs/changelog.md",
        ),
        description="Optax optimizers, Muon/Shampoo, and schedules changelog.",
    ),
    "orbax": ChangelogSource(
        key="orbax",
        repo="google/orbax",
        url="https://raw.githubusercontent.com/google/orbax/main/checkpoint/CHANGELOG.md",
        fallback_urls=(
            "https://raw.githubusercontent.com/google/orbax/main/CHANGELOG.md",
        ),
        description="Orbax Checkpoint (v1 API, OCDBT, Safetensors) changelog.",
    ),
    "grain": ChangelogSource(
        key="grain",
        repo="google/grain",
        url="https://raw.githubusercontent.com/google/grain/main/CHANGELOG.md",
        fallback_urls=(
            "https://raw.githubusercontent.com/google/grain/main/docs/changelog.md",
        ),
        description="Grain deterministic data pipeline changelog.",
    ),
    "qwix": ChangelogSource(
        key="qwix",
        repo="google/qwix",
        url="https://raw.githubusercontent.com/google/qwix/main/CHANGELOG.md",
        fallback_urls=(
            "https://raw.githubusercontent.com/google/qwix/main/README.md",
        ),
        description="Qwix JAX quantization and ODML release notes.",
    ),
    "tunix": ChangelogSource(
        key="tunix",
        repo="google/tunix",
        url="https://raw.githubusercontent.com/google/tunix/main/CHANGELOG.md",
        fallback_urls=(
            "https://raw.githubusercontent.com/google/tunix/main/README.md",
        ),
        description="Tunix post-training & Agentic RL changelog.",
    ),
    "equinox": ChangelogSource(
        key="equinox",
        repo="patrick-kidger/equinox",
        url="https://raw.githubusercontent.com/patrick-kidger/equinox/main/CHANGELOG.md",
        fallback_urls=(
            "https://raw.githubusercontent.com/patrick-kidger/equinox/main/docs/misc/changelog.md",
        ),
        description="Equinox callable PyTree library changelog.",
    ),
}


class _HTMLTextExtractor(html.parser.HTMLParser):
    """Minimal HTML-to-text converter using stdlib html.parser."""

    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip_depth += 1
        elif tag.lower() in {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"}:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


def _http_get(url: str, timeout: float, accept: str) -> tuple[str, str]:
    """Perform HTTP GET with User-Agent and timeout, returning (content_type, body)."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": accept,
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        charset = resp.headers.get_content_charset() or "utf-8"
        content_type = resp.headers.get("Content-Type", "")
        raw_bytes = resp.read()
    return content_type, raw_bytes.decode(charset, errors="replace")


def _truncate_text(text: str, max_chars: int) -> str:
    if max_chars > 0 and len(text) > max_chars:
        return (
            text[:max_chars].rstrip()
            + f"\n\n[Truncated at {max_chars} chars; total {len(text)} chars]"
        )
    return text


def _maybe_clean_html(content_type: str, text: str) -> str:
    lower_ct = content_type.lower()
    if "text/html" in lower_ct or text.lstrip()[:64].lower().startswith(
        ("<!doctype html", "<html")
    ):
        parser = _HTMLTextExtractor()
        parser.feed(text)
        parser.close()
        return parser.get_text()
    return text


def handle_list(as_json: bool) -> int:
    """List all built-in documentation sources and changelogs."""
    if as_json:
        payload = {
            "sources": {k: asdict(v) for k, v in DOCS_SOURCES.items()},
            "changelogs": {k: asdict(v) for k, v in CHANGELOG_SOURCES.items()},
            "pypi_template": "https://pypi.org/pypi/<package>/json",
        }
        print(json.dumps(payload, indent=2))
        return 0

    print("Authoritative 2026 JAX Documentation Sources (--source <key>):")
    for src in DOCS_SOURCES.values():
        print(f"  {src.key:<26} [{src.category}] {src.url}")
        print(f"      {src.description}")

    print("\nUpstream Library Changelogs (--changelog <repo-key>):")
    for chg in CHANGELOG_SOURCES.values():
        print(f"  {chg.key:<14} ({chg.repo}) {chg.url}")
        print(f"      {chg.description}")

    print("\nPyPI Live Version Lookup (--pypi <package>):")
    print("  https://pypi.org/pypi/<package>/json")
    return 0


def handle_source(
    key: str, dry_run: bool, max_chars: int, timeout: float
) -> int:
    """Resolve and optionally fetch a built-in documentation source."""
    if key not in DOCS_SOURCES:
        valid = ", ".join(sorted(DOCS_SOURCES))
        print(
            f"Error: unknown source key '{key}'. Valid sources: {valid}",
            file=sys.stderr,
        )
        return 1

    src = DOCS_SOURCES[key]
    if dry_run:
        print(f"[DRY-RUN] source={src.key} url={src.url}")
        print(f"Description: {src.description}")
        return 0

    try:
        content_type, body = _http_get(
            src.url,
            timeout=timeout,
            accept="text/markdown, text/plain;q=0.9, text/html;q=0.5, */*;q=0.1",
        )
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"Network error fetching {src.url}: {exc}", file=sys.stderr)
        return 1

    cleaned = _maybe_clean_html(content_type, body)
    print(f"# Source: {src.key} ({src.url})\n")
    print(_truncate_text(cleaned, max_chars))
    return 0


def handle_changelog(
    key: str, dry_run: bool, max_chars: int, timeout: float
) -> int:
    """Resolve and optionally fetch an upstream GitHub changelog."""
    if key not in CHANGELOG_SOURCES:
        valid = ", ".join(sorted(CHANGELOG_SOURCES))
        print(
            f"Error: unknown changelog key '{key}'. Valid keys: {valid}",
            file=sys.stderr,
        )
        return 1

    chg = CHANGELOG_SOURCES[key]
    if dry_run:
        print(f"[DRY-RUN] changelog={chg.key} repo={chg.repo} url={chg.url}")
        if chg.fallback_urls:
            print(f"Fallback URLs: {', '.join(chg.fallback_urls)}")
        return 0

    urls = (chg.url, *chg.fallback_urls)
    last_err: Exception | None = None
    for candidate in urls:
        try:
            _, body = _http_get(
                candidate,
                timeout=timeout,
                accept="text/markdown, text/plain;q=0.9, */*;q=0.1",
            )
            print(f"# Changelog: {chg.key} ({candidate})\n")
            print(_truncate_text(body, max_chars))
            return 0
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            OSError,
        ) as exc:
            last_err = exc

    print(
        f"Network error fetching changelog for '{chg.key}' ({chg.repo}): {last_err}",
        file=sys.stderr,
    )
    return 1


def handle_pypi(package: str, dry_run: bool, timeout: float) -> int:
    """Resolve and optionally fetch PyPI package metadata."""
    cleaned_pkg = package.strip()
    if not cleaned_pkg or not re.fullmatch(r"[A-Za-z0-9._-]+", cleaned_pkg):
        print(
            f"Error: invalid PyPI package name '{package}'.",
            file=sys.stderr,
        )
        return 1

    norm_pkg = re.sub(r"[-_.]+", "-", cleaned_pkg).lower()
    url = f"https://pypi.org/pypi/{cleaned_pkg}/json"

    if dry_run:
        print(f"[DRY-RUN] pypi={cleaned_pkg} url={url}")
        if norm_pkg in DEPRECATED_PYPI_WARNINGS:
            print(DEPRECATED_PYPI_WARNINGS[norm_pkg])
        return 0

    try:
        _, raw_json = _http_get(
            url,
            timeout=timeout,
            accept="application/json",
        )
        data = json.loads(raw_json)
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        print(f"Error fetching PyPI metadata from {url}: {exc}", file=sys.stderr)
        return 1

    info = data.get("info", {})
    version = info.get("version", "unknown")
    summary = info.get("summary", "")
    req_py = info.get("requires_python") or "unspecified"
    home = info.get("home_page") or info.get("project_url") or ""

    releases = data.get("releases", {})
    upload_time = "unknown"
    if isinstance(releases, dict) and isinstance(releases.get(version), list):
        files = releases[version]
        if files and isinstance(files[0], dict):
            upload_time = files[0].get("upload_time_iso_8601") or files[0].get(
                "upload_time", "unknown"
            )

    print(f"Package: {info.get('name', cleaned_pkg)}")
    print(f"Latest version: {version}")
    print(f"Uploaded: {upload_time}")
    print(f"Requires-Python: {req_py}")
    if summary:
        print(f"Summary: {summary}")
    if home:
        print(f"URL: {home}")
    if norm_pkg in DEPRECATED_PYPI_WARNINGS:
        print(f"\n{DEPRECATED_PYPI_WARNINGS[norm_pkg]}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fetch_jax_docs.py",
        description=(
            "Inspect or fetch authoritative 2026 JAX AI Stack documentation, "
            "upstream GitHub changelogs, and PyPI package metadata."
        ),
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--list",
        action="store_true",
        help="List all built-in documentation sources and changelog keys.",
    )
    group.add_argument(
        "--source",
        metavar="KEY",
        help="Fetch or preview a built-in documentation source by key.",
    )
    group.add_argument(
        "--changelog",
        metavar="REPO_KEY",
        help="Fetch or preview an upstream library changelog by key.",
    )
    group.add_argument(
        "--pypi",
        metavar="PACKAGE",
        help="Fetch or preview live PyPI metadata for a package.",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Output --list catalog as JSON.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print target URL without making any network requests.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        metavar="N",
        help=(
            f"Truncate fetched text output after N chars; 0 disables truncation "
            f"(default: {DEFAULT_MAX_CHARS})."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        metavar="SECONDS",
        help=f"HTTP request timeout in seconds (default: {DEFAULT_TIMEOUT}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.max_chars < 0:
        parser.error("--max-chars must be >= 0")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")

    if args.list:
        return handle_list(args.json)
    if args.source is not None:
        return handle_source(args.source, args.dry_run, args.max_chars, args.timeout)
    if args.changelog is not None:
        return handle_changelog(
            args.changelog, args.dry_run, args.max_chars, args.timeout
        )
    if args.pypi is not None:
        return handle_pypi(args.pypi, args.dry_run, args.timeout)
    return 1


if __name__ == "__main__":
    sys.exit(main())
