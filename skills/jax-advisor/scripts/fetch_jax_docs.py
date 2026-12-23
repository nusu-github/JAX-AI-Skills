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
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass


USER_AGENT = "JAX-AI-Skills-DocFetcher/1.5 (+https://github.com/nusu-github/JAX-AI-Skills)"
DEFAULT_TIMEOUT = 15.0
DEFAULT_MAX_CHARS = 12000

DEPRECATED_PYPI_WARNINGS = {
    "jax-ai-stack": (
        "WARNING: jax-ai-stack metapackage is frozen at 2025.10.28 (jax==0.8.0). "
        "Install and pin individual packages for JAX 0.12.2+."
    ),
    "jaxopt": "WARNING: jaxopt is EOL/unmaintained. Use optax or optimistix instead.",
    "jetstream": (
        "WARNING: jetstream was archived read-only on Feb 1, 2026. "
        "Use vllm-jax, sglang-jax, or llm-d 1.1."
    ),
    "pytype": (
        "WARNING: pytype was archived in March 2026 (frozen at 2024.10.11, Python <=3.12). "
        "Use pyrefly (default), pyright/basedpyright, or ty with jaxtyping."
    ),
    "torch-xla": (
        "WARNING: PyTorch/XLA (torch_xla) is deprecated on Cloud TPU. "
        "Use TorchTPU (torch_tpu), torchax, or native JAX."
    ),
    "dm-haiku": "WARNING: dm-haiku is in maintenance mode. Prefer flax (NNX) or equinox.",
    "haiku": "WARNING: haiku is in maintenance mode. Prefer flax (NNX) or equinox.",
    "trax": "WARNING: trax is stalled/legacy. Prefer flax (NNX), equinox, or keras.",
    "objax": "WARNING: objax is stalled/legacy. Prefer flax (NNX), equinox, or keras.",
    "elegy": "WARNING: elegy is stalled/legacy. Prefer flax (NNX), equinox, or keras.",
    "t5x": "WARNING: t5x is legacy Google infra. Prefer MaxText + Flax NNX.",
    "paxml": "WARNING: paxml is legacy Google infra. Prefer MaxText + Flax NNX.",
    "praxis": "WARNING: praxis is legacy Google infra. Prefer MaxText + Flax NNX.",
    "tpu-raiden-jax": (
        "WARNING: tpu-raiden-jax is retired and NOT controlled by Google's TPU Sync "
        "project on PyPI. Use tpu-sync-jax instead."
    ),
    "tpu-raiden-torch": (
        "WARNING: tpu-raiden-torch is retired and NOT controlled by Google's TPU Sync "
        "project on PyPI. Use tpu-sync-torch instead."
    ),
    "ai-edge-torch": (
        "WARNING: ai-edge-torch is deprecated and renamed to litert-torch. Migrate to "
        "litert-torch (or jax.export -> IREE / jax2tf -> ai-edge-litert for JAX)."
    ),
    "ai-edge-quantizer": (
        "WARNING: ai-edge-quantizer is deprecated and archived (Nov 2026). Migrate to "
        "litert-quantizer."
    ),
    "ai-edge-jax": (
        "WARNING: ai-edge-jax is NOT published on PyPI (internal Google build target). "
        "Use jax.export -> IREE or jax2tf -> SavedModel -> TFLiteConverter "
        "(ai-edge-litert / litert-quantizer) in OSS."
    ),
    "aqtp": (
        "WARNING: Google AQT (aqtp) is end-of-life. Migrate to Qwix (qwix>=0.1.10)."
    ),
    "aqt": (
        "WARNING: PyPI 'aqt' is an unrelated Anki GUI package, and Google AQT (aqtp) "
        "is end-of-life. Use Qwix (qwix>=0.1.10) for JAX quantization."
    ),
    "xpk": (
        "WARNING: XPK (AI-Hypercomputer/xpk) was deprecated and archived in Nov 2026. "
        "Migrate to Google Cloud Cluster Toolkit (GoogleCloudPlatform/cluster-toolkit)."
    ),
    "torchprime": (
        "WARNING: torchprime was archived in March 2026 (not on PyPI). Migrate to "
        "TorchTPU (torch-tpu) / TorchTitan."
    ),
    "penzai": (
        "WARNING: google-deepmind/penzai was archived in June 2025 (frozen at 0.2.5). "
        "Use standalone active treescope (0.1.11+) for visualization and flax.nnx or "
        "equinox for models."
    ),
    "jraph": (
        "WARNING: google-deepmind/jraph was archived in March 2024. Implement GNNs in "
        "Flax NNX or Equinox."
    ),
    "tree-math": (
        "WARNING: google/tree-math was archived in Dec 2024. Use jax.tree, optax.tree, "
        "or equinox tree utilities."
    ),
    "neural-tangents": (
        "WARNING: google/neural-tangents was archived in March 2024 (infinite-width "
        "research reference only)."
    ),
    "jax-cfd": (
        "WARNING: google/jax-cfd is officially unmaintained (see JAX-Fluids, PhiFlow, "
        "or Exponax)."
    ),
    "simply": (
        "WARNING: PyPI 'simply' (2016) is unrelated to google-deepmind/simply. Install "
        "DeepMind Simply from https://github.com/google-deepmind/simply."
    ),
    "bayeux": (
        "WARNING: PyPI 'bayeux' is unrelated to jax-ml/bayeux. Query or install "
        "'bayeux-ml' on PyPI instead."
    ),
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
        description="Google Cloud TPU hardware overview in Markdown (v6e, TPU7x Ironwood, TPU 8t/8i/8tx/8i Max).",
    ),
    "cloud-tpu-pytorch": DocSource(
        key="cloud-tpu-pytorch",
        url="https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu.md.txt",
        category="tpu-docs",
        description="Google Cloud TPU PyTorch and TorchTPU official documentation in Markdown.",
    ),
    "cloud-pathways-intro": DocSource(
        key="cloud-pathways-intro",
        url="https://docs.cloud.google.com/ai-hypercomputer/docs/workloads/pathways-on-cloud/pathways-intro.md.txt",
        category="tpu-docs",
        description="Google Cloud Pathways GA single-controller distributed runtime documentation in Markdown.",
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
        description="OpenXLA XLA Serving Engine (XSE / xla-saved-model) Python-free C++ serving README.",
    ),
    "xla-serving-docs": DocSource(
        key="xla-serving-docs",
        url="https://xla-serving.readthedocs.io/en/latest/",
        category="serving",
        description="OpenXLA XLA Serving Engine (XSE) official documentation (xla-saved-model-runner, C++ Interpreter, XProf).",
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
    "tokamax-docs": DocSource(
        key="tokamax-docs",
        url="https://openxla.org/tokamax/",
        category="kernels",
        description="OpenXLA Tokamax official documentation site (supported ops, autotuning, benchmarking).",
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
        description="llm-d 1.1 Kubernetes-native distributed LLM inference control plane README.",
    ),
    "vllm-jax-readme": DocSource(
        key="vllm-jax-readme",
        url="https://raw.githubusercontent.com/vllm-project/vllm-jax/main/README.md",
        category="serving",
        description="vLLM-JAX production LLM serving README.",
    ),
    "vllm-jax-docs": DocSource(
        key="vllm-jax-docs",
        url="https://docs.vllm.ai/projects/vllm-jax/en/latest/",
        category="serving",
        description="vLLM-JAX official TPU inference documentation.",
    ),
    "tpu-inference-readme": DocSource(
        key="tpu-inference-readme",
        url="https://raw.githubusercontent.com/vllm-project/tpu-inference/main/README.md",
        category="serving",
        description="vllm-project/tpu-inference (active source migrating to vllm-jax; vllm-tpu wheels) README.",
    ),
    "sglang-jax-readme": DocSource(
        key="sglang-jax-readme",
        url="https://raw.githubusercontent.com/sgl-project/sglang-jax/main/README.md",
        category="serving",
        description="SGLang-JAX native LLM inference engine README.",
    ),
    "torchtpu-readme": DocSource(
        key="torchtpu-readme",
        url="https://raw.githubusercontent.com/google-pytorch/torch_tpu/main/README.md",
        category="interop",
        description="TorchTPU (google-pytorch/torch_tpu) native PyTorch backend for Cloud TPU README.",
    ),
    "torchtpu-docs": DocSource(
        key="torchtpu-docs",
        url="https://torchtpu.readthedocs.io/",
        category="interop",
        description="TorchTPU official ReadTheDocs documentation (installation, PyTorch-on-TPU APIs).",
    ),
    "bonsai-readme": DocSource(
        key="bonsai-readme",
        url="https://raw.githubusercontent.com/jax-ml/bonsai/main/README.md",
        category="models",
        description="jax-ml Bonsai lightweight Flax NNX model collection README.",
    ),
    "jax-llm-examples-readme": DocSource(
        key="jax-llm-examples-readme",
        url="https://raw.githubusercontent.com/jax-ml/jax-llm-examples/main/README.md",
        category="models",
        description="jax-ml high-performance pure-JAX LLM examples (Gemma 4, DeepSeek R1, Llama 4, Qwen 3, Kimi K2, GPT-OSS, Nemotron 3).",
    ),
    "scaling-book": DocSource(
        key="scaling-book",
        url="https://jax-ml.github.io/scaling-book/",
        category="architecture",
        description="Google DeepMind 'How To Scale Your Model' textbook on TPU/GPU Roofline, ICI/DCN comms, and LLM sharding math.",
    ),
    "pallas-docs": DocSource(
        key="pallas-docs",
        url="https://pallas.jax.dev/",
        category="kernels",
        description="Official Pallas kernel language portal covering TPU TensorCore/SparseCore, Mosaic GPU, BlockSpecs, and pipelining.",
    ),
    "jax-whats-new": DocSource(
        key="jax-whats-new",
        url="https://raw.githubusercontent.com/jax-ml/jax/main/docs/whats-new.md",
        category="core",
        description="Upstream JAX newly documented 101-601 guides (first-class VJPs, saveable_args, sharding-ad, HiPrim derivatives, compiler_options).",
    ),
    "jaxtyping-faq": DocSource(
        key="jaxtyping-faq",
        url="https://docs.kidger.site/jaxtyping/faq/",
        category="typing",
        description="jaxtyping FAQ (1D leading-space axis syntax, __future__.annotations pitfalls, Ruff F722, typechecker hooks).",
    ),
    "tpu-codesign-guide": DocSource(
        key="tpu-codesign-guide",
        url="https://raw.githubusercontent.com/AI-Hypercomputer/tpu-codesign/main/docs/guide.md",
        category="architecture",
        description="Google Cloud AI-Hypercomputer TPU Co-Design living guide (13 principles for Ironwood TPU7x & Trillium v6e, LatentMoE, FP8, VMEM).",
    ),
    "tpu-recipes-readme": DocSource(
        key="tpu-recipes-readme",
        url="https://raw.githubusercontent.com/AI-Hypercomputer/tpu-recipes/main/README.md",
        category="tpu-docs",
        description="AI-Hypercomputer Cloud TPU training, inference, RL, and microbenchmark reproduction recipes (Ironwood, Trillium, v5p, v5e).",
    ),
    "gpu-recipes-readme": DocSource(
        key="gpu-recipes-readme",
        url="https://raw.githubusercontent.com/AI-Hypercomputer/gpu-recipes/main/README.md",
        category="gpu-docs",
        description="AI-Hypercomputer Cloud GPU (A4X/GB200, A4/B200, A3 Ultra/Mega) reproducible JAX/MaxText training and serving recipes.",
    ),
    "transformer-engine-readme": DocSource(
        key="transformer-engine-readme",
        url="https://raw.githubusercontent.com/NVIDIA/TransformerEngine/main/README.rst",
        category="kernels",
        description="NVIDIA Transformer Engine (transformer_engine.jax) overview for Hopper/Blackwell FP8, MXFP8, NVFP4, and comm overlap.",
    ),
    "warp-jax-docs": DocSource(
        key="warp-jax-docs",
        url="https://raw.githubusercontent.com/NVIDIA/warp/main/docs/user_guide/interoperability/jax.rst",
        category="kernels",
        description="NVIDIA Warp official JAX FFI interoperability guide (wp.jax_kernel, wp.jax_callable, wp.from_jax; replaces removed wp.jax_experimental).",
    ),
    "metrax-readme": DocSource(
        key="metrax-readme",
        url="https://raw.githubusercontent.com/google/metrax/main/README.md",
        category="training",
        description="Google Metrax (google-metrax) JAX-native evaluation metrics library README (functional & metrax.nnx APIs).",
    ),
    "litert-jax-overview": DocSource(
        key="litert-jax-overview",
        url="https://ai.google.dev/edge/litert/models/convert_jax",
        category="edge",
        description="Official Google AI Edge LiteRT JAX conversion overview (OSS jax2tf -> SavedModel -> TFLiteConverter workflow).",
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
        description="JAX core & jaxlib release notes (0.12.2+ era).",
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
        url="https://raw.githubusercontent.com/google-deepmind/optax/main/optax/CHANGELOG.md",
        fallback_urls=(
            "https://raw.githubusercontent.com/google-deepmind/optax/main/CHANGELOG.md",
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
        description="Orbax Checkpoint (0.12.x v1 API, OCDBT, Safetensors) changelog.",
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
        url="https://github.com/google/qwix/releases.atom",
        fallback_urls=(
            "https://raw.githubusercontent.com/google/qwix/main/README.md",
        ),
        description="Qwix JAX quantization and ODML release notes.",
    ),
    "tunix": ChangelogSource(
        key="tunix",
        repo="google/tunix",
        url="https://github.com/google/tunix/releases.atom",
        fallback_urls=(
            "https://raw.githubusercontent.com/google/tunix/main/README.md",
        ),
        description="Tunix post-training & Agentic RL release notes.",
    ),
    "equinox": ChangelogSource(
        key="equinox",
        repo="patrick-kidger/equinox",
        url="https://github.com/patrick-kidger/equinox/releases.atom",
        fallback_urls=(
            "https://raw.githubusercontent.com/patrick-kidger/equinox/main/README.md",
        ),
        description="Equinox callable PyTree library release notes.",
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


def _maybe_format_atom_feed(content_type: str, text: str) -> str:
    """Format an Atom XML release feed (e.g., GitHub releases.atom) as readable Markdown."""
    lower_ct = content_type.lower()
    head = text.lstrip()[:512].lower()
    is_atom = "atom+xml" in lower_ct or (
        "<feed" in head and ("xml" in lower_ct or head.startswith(("<?xml", "<feed")))
    )
    if not is_atom:
        return _maybe_clean_html(content_type, text)

    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return _maybe_clean_html(content_type, text)

    if root.tag.rsplit("}", 1)[-1].lower() != "feed":
        return _maybe_clean_html(content_type, text)

    sections: list[str] = []
    for elem in root:
        if elem.tag.rsplit("}", 1)[-1].lower() != "entry":
            continue
        title = ""
        updated = ""
        link_href = ""
        raw_body = ""
        for child in elem:
            ctag = child.tag.rsplit("}", 1)[-1].lower()
            if ctag == "title" and child.text:
                title = child.text.strip()
            elif ctag == "updated" and child.text:
                updated = child.text.strip()[:10]
            elif ctag == "link" and not link_href:
                href = child.attrib.get("href", "").strip()
                if href.startswith("https://"):
                    link_href = href
            elif ctag in {"content", "summary"} and child.text and not raw_body:
                raw_body = child.text
        parser = _HTMLTextExtractor()
        parser.feed(raw_body)
        parser.close()
        body_text = parser.get_text()
        heading = f"## {title} ({updated})" if updated else f"## {title}"
        if link_href:
            heading = f"{heading}\nRelease: {link_href}"
        sections.append(f"{heading}\n\n{body_text}" if body_text else heading)

    if sections:
        return "\n\n".join(sections)
    return _maybe_clean_html(content_type, text)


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
            content_type, body = _http_get(
                candidate,
                timeout=timeout,
                accept=(
                    "text/markdown, text/plain;q=0.9, application/atom+xml;q=0.8, "
                    "application/xml;q=0.7, */*;q=0.1"
                ),
            )
            cleaned = _maybe_format_atom_feed(content_type, body)
            print(f"# Changelog: {chg.key} ({candidate})\n")
            print(_truncate_text(cleaned, max_chars))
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
