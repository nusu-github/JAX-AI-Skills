#!/usr/bin/env python3
"""Strict Antigravity plugin validator using Python 3.10+ standard library only.

Validates plugin.json, root accidental/multi-tool files, skills/*/SKILL.md
(frontmatter, size budgets, relative links, executable scripts), rules/*.md,
and agents/*.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ALLOWED_PLUGIN_KEYS = frozenset(
    {
        "$schema",
        "name",
        "displayName",
        "description",
        "version",
        "disabled",
        "logo",
        "suggestedPrompts",
        "skills",
        "author",
        "homepage",
        "repository",
        "license",
        "keywords",
        "extensions",
    }
)

SLUG_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
SEMVER_RE = re.compile(
    r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)
FORBIDDEN_DISPLAY_PREFIX_RE = re.compile(
    r"^(?:antigravity|gemini|claude|cursor)(?:\b|[-_]|$)", re.IGNORECASE
)
FORBIDDEN_DISPLAY_SUFFIX_RE = re.compile(
    r"(?:^|\b)(?:plugin|mcp)\s*$", re.IGNORECASE
)

VALID_RULE_TRIGGERS = frozenset({"always_on", "model_decision", "glob", "manual"})
ALWAYS_ON_RULE_FILENAMES = frozenset({"AGENTS.md", "GEMINI.md"})
ALLOWED_AUTHOR_KEYS = frozenset({"name", "email", "url"})
VALID_AGENT_MODELS = frozenset({"inherit", "flash_lite", "flash", "pro"})
VALID_EXEC_POLICIES = frozenset({"off", "auto", "eager", "sandbox"})
VALID_AGENT_BOOL_FIELDS = (
    "mainAgent",
    "subagent",
    "inheritMcp",
    "inheritCustomizations",
    "excludeDefaultComponents",
)

MULTI_TOOL_WARNING_PATHS = (
    ("AGENTS.md", "file"),
    ("GEMINI.md", "file"),
    (".mcp.json", "file"),
    ("mcp.json", "file"),
    ("commands", "dir"),
    ("hooks/hooks.json", "file"),
)

SKILL_MAX_LINES = 500
SKILL_WARN_LINES = 320
SKILL_MAX_BYTES = 24000
SKILL_WARN_BYTES = 16000
SKILL_MAX_DESC_CHARS = 1024
RULE_MAX_BYTES = 24000
TOTAL_DESC_WARN_CHARS = 12000
TOTAL_DESC_ERROR_CHARS = 20000


@dataclass(frozen=True)
class ValidationFinding:
    level: str  # "error" | "warning" | "note"
    location: str
    message: str


def _strip_inline_comment(text: str) -> str:
    """Strip an unquoted # comment from a YAML line."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or text[idx - 1].isspace():
                return text[:idx].rstrip()
    return text.rstrip()


def _unquote_scalar(raw: str) -> Any:
    """Parse a single YAML scalar token (handles quotes, bools, null, strings)."""
    val = raw.strip()
    if not val:
        return ""
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        inner = val[1:-1]
        inner = (
            inner.replace("\\\\", "\x00")
            .replace('\\"', '"')
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace("\x00", "\\")
        )
        return inner
    if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
        return val[1:-1].replace("''", "'")

    lower = val.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in {"null", "~"}:
        return None
    return val


def _split_flow_items(inner: str) -> list[str]:
    """Split top-level comma-separated items inside [...] or {...}."""
    items: list[str] = []
    cur: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    for ch in inner:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            cur.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            cur.append(ch)
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            cur.append(ch)
            continue
        if not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                token = "".join(cur).strip()
                if token:
                    items.append(token)
                cur = []
                continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        items.append(tail)
    return items


def _find_matching_delimiter(text: str, open_ch: str, close_ch: str) -> int:
    """Return index of matching close delimiter or -1 if unclosed."""
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return idx
    return -1


def parse_yaml_frontmatter(
    text: str,
) -> tuple[dict[str, Any] | None, str, list[str]]:
    """Parse YAML frontmatter from Markdown text using stdlib only.

    Returns (mapping_or_none, body_text, parse_errors).
    Supports scalars, quoted strings, multiline > / >- / | / |- blocks,
    block lists (- item), flow lists ([a, b]), and nested mappings.
    """
    cleaned = text.lstrip("\ufeff")
    lines = cleaned.splitlines()
    if not lines or not re.match(r"^---\s*$", lines[0]):
        return None, cleaned, ["Missing opening YAML frontmatter delimiter '---' on line 1."]

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if re.match(r"^(?:---|\.\.\.)\s*$", lines[idx]):
            end_idx = idx
            break
    if end_idx is None:
        return None, cleaned, ["Unclosed YAML frontmatter: missing closing '---'."]

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :])
    errors: list[str] = []

    def _indent_of(line: str) -> int:
        return len(line) - len(line.lstrip(" "))

    def _is_skippable(line: str) -> bool:
        stripped = line.strip()
        return not stripped or stripped.startswith("#")

    def _parse_block_scalar(
        start: int, indicator: str, min_indent: int
    ) -> tuple[str, int]:
        is_folded = indicator.startswith(">")
        chomp = "strip" if "-" in indicator else ("keep" if "+" in indicator else "clip")
        raw_block: list[str] = []
        base_indent: int | None = None
        i = start
        while i < len(fm_lines):
            ln = fm_lines[i]
            if not ln.strip():
                raw_block.append("")
                i += 1
                continue
            ind = _indent_of(ln)
            if ind <= min_indent:
                break
            if base_indent is None:
                base_indent = ind
            raw_block.append(ln[min(base_indent, len(ln)) :])
            i += 1

        while raw_block and raw_block[-1] == "" and chomp != "keep":
            raw_block.pop()

        if is_folded:
            paragraphs: list[str] = []
            cur_para: list[str] = []
            for item in raw_block:
                if item == "":
                    if cur_para:
                        paragraphs.append(" ".join(cur_para))
                        cur_para = []
                    else:
                        paragraphs.append("")
                else:
                    cur_para.append(item.strip())
            if cur_para:
                paragraphs.append(" ".join(cur_para))
            result = "\n".join(paragraphs)
        else:
            result = "\n".join(raw_block)

        if chomp == "clip" and result:
            result += "\n"
        elif chomp == "strip":
            result = result.rstrip("\n")
        return result, i

    def _parse_sequence(start: int, seq_indent: int) -> tuple[list[Any], int]:
        items: list[Any] = []
        i = start
        while i < len(fm_lines):
            ln = fm_lines[i]
            if _is_skippable(ln):
                i += 1
                continue
            ind = _indent_of(ln)
            if ind < seq_indent:
                break
            stripped = ln.strip()
            if ind == seq_indent and stripped.startswith("-"):
                item_raw = _strip_inline_comment(stripped[1:].strip())
                if item_raw.startswith("["):
                    close_pos = _find_matching_delimiter(item_raw, "[", "]")
                    if close_pos != -1:
                        inner = item_raw[1:close_pos]
                        items.append(
                            [_unquote_scalar(t) for t in _split_flow_items(inner)]
                        )
                    else:
                        items.append(item_raw)
                else:
                    items.append(_unquote_scalar(item_raw))
                i += 1
            else:
                break
        return items, i

    def _parse_mapping(start: int, base_indent: int) -> tuple[dict[str, Any], int]:
        mapping: dict[str, Any] = {}
        i = start
        while i < len(fm_lines):
            ln = fm_lines[i]
            if _is_skippable(ln):
                i += 1
                continue
            ind = _indent_of(ln)
            if ind < base_indent:
                break
            if ind > base_indent:
                errors.append(
                    f"Unexpected indentation in frontmatter near: {ln.strip()!r}"
                )
                i += 1
                continue
            kv = re.match(r"^\s*([A-Za-z0-9_.-]+)\s*:(.*)$", ln)
            if not kv:
                errors.append(f"Invalid YAML mapping entry near: {ln.strip()!r}")
                i += 1
                continue
            key = kv.group(1)
            raw_rest = kv.group(2)
            rest = _strip_inline_comment(raw_rest).strip()
            i += 1

            # Multiline block scalar (> / >- / | / |-)
            if re.fullmatch(r"[|>][+-]?\d*", rest):
                val, i = _parse_block_scalar(i, rest, base_indent)
                mapping[key] = val
                continue

            # Flow sequence [...]
            if rest.startswith("["):
                buf = rest
                while _find_matching_delimiter(buf, "[", "]") == -1 and i < len(
                    fm_lines
                ):
                    buf += " " + _strip_inline_comment(fm_lines[i]).strip()
                    i += 1
                close_pos = _find_matching_delimiter(buf, "[", "]")
                if close_pos == -1:
                    errors.append(f"Unclosed flow list '[' for key '{key}'.")
                    mapping[key] = []
                else:
                    inner = buf[1:close_pos]
                    mapping[key] = [
                        _unquote_scalar(tok) for tok in _split_flow_items(inner)
                    ]
                continue

            # Flow mapping {...}
            if rest.startswith("{"):
                buf = rest
                while _find_matching_delimiter(buf, "{", "}") == -1 and i < len(
                    fm_lines
                ):
                    buf += " " + _strip_inline_comment(fm_lines[i]).strip()
                    i += 1
                close_pos = _find_matching_delimiter(buf, "{", "}")
                if close_pos == -1:
                    errors.append(f"Unclosed flow mapping '{{' for key '{key}'.")
                    mapping[key] = {}
                else:
                    sub: dict[str, Any] = {}
                    for pair in _split_flow_items(buf[1:close_pos]):
                        if ":" in pair:
                            sk, sv = pair.split(":", 1)
                            sub[sk.strip().strip("\"'")] = _unquote_scalar(sv)
                    mapping[key] = sub
                continue

            # Empty value: peek next non-empty line for sequence or nested map
            if rest == "":
                peek = i
                while peek < len(fm_lines) and _is_skippable(fm_lines[peek]):
                    peek += 1
                if peek < len(fm_lines):
                    next_ln = fm_lines[peek]
                    next_ind = _indent_of(next_ln)
                    next_stripped = next_ln.strip()
                    if next_ind >= base_indent and (
                        next_stripped == "-" or next_stripped.startswith("- ")
                    ):
                        seq, i = _parse_sequence(peek, next_ind)
                        mapping[key] = seq
                        continue
                    if next_ind > base_indent and re.match(
                        r"^\s*[A-Za-z0-9_.-]+\s*:", next_ln
                    ):
                        nested, i = _parse_mapping(peek, next_ind)
                        mapping[key] = nested
                        continue
                mapping[key] = ""
                continue

            # Plain/quoted scalar (plus optional indented plain continuation)
            if not rest.startswith(('"', "'")):
                cont_parts = [rest]
                while i < len(fm_lines):
                    nxt = fm_lines[i]
                    if not nxt.strip() or nxt.strip().startswith("#"):
                        break
                    nxt_ind = _indent_of(nxt)
                    nxt_str = nxt.strip()
                    if nxt_ind > base_indent and not (
                        nxt_str.startswith("-")
                        or re.match(r"^[A-Za-z0-9_.-]+\s*:", nxt_str)
                    ):
                        cont_parts.append(_strip_inline_comment(nxt_str))
                        i += 1
                    else:
                        break
                mapping[key] = _unquote_scalar(" ".join(cont_parts))
            else:
                mapping[key] = _unquote_scalar(rest)
        return mapping, i

    first_non_empty = 0
    while first_non_empty < len(fm_lines) and _is_skippable(fm_lines[first_non_empty]):
        first_non_empty += 1
    if first_non_empty >= len(fm_lines):
        return {}, body, errors

    parsed, _ = _parse_mapping(first_non_empty, _indent_of(fm_lines[first_non_empty]))
    return parsed, body, errors


def _strip_code_spans_and_fences(markdown: str) -> str:
    """Remove fenced code blocks and inline code spans before scanning links."""
    out_lines: list[str] = []
    in_fence = False
    fence_marker = ""
    for line in markdown.splitlines():
        stripped = line.lstrip()
        m = re.match(r"^(`{3,}|~{3,})", stripped)
        if m:
            marker = m.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker[0]
            elif marker[0] == fence_marker:
                in_fence = False
                fence_marker = ""
            continue
        if not in_fence:
            out_lines.append(line)
    no_fences = "\n".join(out_lines)
    return re.sub(r"`+[^`\n]*`+", "", no_fences)


def extract_relative_markdown_links(markdown: str) -> list[str]:
    """Extract relative link targets from Markdown outside code fences/spans."""
    cleaned = _strip_code_spans_and_fences(markdown)
    targets: list[str] = []
    for match in re.finditer(r"!?\[[^\]]*\]\(([^)\n]+)\)", cleaned):
        raw = match.group(1).strip()
        if not raw:
            continue
        if raw.startswith("<") and ">" in raw:
            target = raw[1 : raw.index(">")].strip()
        else:
            target = raw.split()[0].strip()
        if not target or target.startswith("#"):
            continue
        lower = target.lower()
        if lower.startswith(
            (
                "http://",
                "https://",
                "mailto:",
                "tel:",
                "file://",
                "conversation://",
                "data:",
            )
        ):
            continue
        target_no_frag = target.split("#", 1)[0].split("?", 1)[0].strip()
        if target_no_frag:
            targets.append(target_no_frag)
    return targets


def validate_svg_square(svg_path: Path, findings: list[ValidationFinding]) -> None:
    """Verify an SVG logo has a valid 1:1 square viewBox."""
    rel = svg_path.name
    try:
        tree = ET.parse(svg_path)
    except (ET.ParseError, OSError) as exc:
        findings.append(
            ValidationFinding("error", rel, f"Invalid SVG XML in logo: {exc}")
        )
        return
    root = tree.getroot()
    local_tag = root.tag.rsplit("}", 1)[-1].lower()
    if local_tag != "svg":
        findings.append(
            ValidationFinding("error", rel, f"Logo root tag must be <svg>, got <{local_tag}>.")
        )
        return
    view_box = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if not view_box:
        findings.append(
            ValidationFinding("error", rel, "SVG logo must define a square viewBox attribute.")
        )
        return
    parts = [p for p in re.split(r"[\s,]+", view_box.strip()) if p]
    if len(parts) != 4:
        findings.append(
            ValidationFinding(
                "error", rel, f"SVG viewBox must have 4 numeric values, got {view_box!r}."
            )
        )
        return
    try:
        _, _, width, height = (float(p) for p in parts)
    except ValueError:
        findings.append(
            ValidationFinding(
                "error", rel, f"SVG viewBox contains non-numeric values: {view_box!r}."
            )
        )
        return
    if width <= 0 or height <= 0 or abs(width - height) > 1e-6:
        findings.append(
            ValidationFinding(
                "error",
                rel,
                f"SVG viewBox must be 1:1 square (width == height > 0), got {width}x{height}.",
            )
        )


def _check_https_url(
    url_val: Any, location: str, field_name: str, findings: list[ValidationFinding]
) -> None:
    if not isinstance(url_val, str) or not url_val.startswith("https://"):
        findings.append(
            ValidationFinding(
                "error",
                location,
                f"Field '{field_name}' must be an https:// URL, got {url_val!r}.",
            )
        )


def validate_plugin_json(
    plugin_dir: Path, findings: list[ValidationFinding]
) -> dict[str, Any] | None:
    """Validate plugin.json (or .antigravity-plugin/plugin.json) against the Antigravity plugin specification."""
    alt_pjson = plugin_dir / ".antigravity-plugin" / "plugin.json"
    root_pjson = plugin_dir / "plugin.json"
    if alt_pjson.is_file():
        pjson_path = alt_pjson
        loc = ".antigravity-plugin/plugin.json"
    elif root_pjson.is_file():
        pjson_path = root_pjson
        loc = "plugin.json"
    else:
        findings.append(
            ValidationFinding("error", "plugin.json", "Missing required plugin.json at plugin root.")
        )
        return None

    try:
        data = json.loads(pjson_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        findings.append(
            ValidationFinding("error", loc, f"Invalid JSON in {loc}: {exc}")
        )
        return None

    if not isinstance(data, dict):
        findings.append(
            ValidationFinding("error", loc, f"{loc} root must be a JSON object.")
        )
        return None

    unknown_keys = sorted(set(data.keys()) - ALLOWED_PLUGIN_KEYS)
    for key in unknown_keys:
        findings.append(
            ValidationFinding(
                "error",
                loc,
                f"Unknown property '{key}' is forbidden (additionalProperties: false).",
            )
        )

    if "$schema" in data:
        _check_https_url(data["$schema"], loc, "$schema", findings)

    name = data.get("name")
    if not isinstance(name, str) or not SLUG_RE.fullmatch(name):
        findings.append(
            ValidationFinding(
                "error",
                loc,
                f"'name' is required and must match ^[a-z0-9]+(-[a-z0-9]+)*$, got {name!r}.",
            )
        )

    display_name = data.get("displayName")
    if not isinstance(display_name, str) or not display_name.strip():
        findings.append(
            ValidationFinding(
                "error",
                loc,
                "'displayName' is required and must be a non-empty string.",
            )
        )
    else:
        if FORBIDDEN_DISPLAY_PREFIX_RE.match(display_name.strip()):
            findings.append(
                ValidationFinding(
                    "error",
                    loc,
                    f"'displayName' must not start with Antigravity/Gemini/Claude/Cursor: {display_name!r}.",
                )
            )
        if FORBIDDEN_DISPLAY_SUFFIX_RE.search(display_name.strip()):
            findings.append(
                ValidationFinding(
                    "error",
                    loc,
                    f"'displayName' must not end with 'Plugin' or 'MCP': {display_name!r}.",
                )
            )

    description = data.get("description")
    if not isinstance(description, str) or not description.strip():
        findings.append(
            ValidationFinding(
                "error",
                loc,
                "'description' is required and must be a non-empty string.",
            )
        )
    elif len(description) > 240:
        findings.append(
            ValidationFinding(
                "error",
                loc,
                f"'description' exceeds 240 chars ({len(description)} chars).",
            )
        )
    elif len(description) > 160:
        findings.append(
            ValidationFinding(
                "note",
                loc,
                f"'description' is {len(description)} chars (120-160 chars recommended for Marketplace cards).",
            )
        )

    version = data.get("version")
    if not isinstance(version, str) or not SEMVER_RE.fullmatch(version):
        findings.append(
            ValidationFinding(
                "error",
                loc,
                f"'version' is required and must be valid SemVer (X.Y.Z), got {version!r}.",
            )
        )

    if "disabled" in data and not isinstance(data["disabled"], bool):
        findings.append(
            ValidationFinding("error", loc, "'disabled' must be a boolean.")
        )

    if "suggestedPrompts" in data:
        prompts = data["suggestedPrompts"]
        if not isinstance(prompts, list):
            findings.append(
                ValidationFinding(
                    "error", loc, "'suggestedPrompts' must be an array of strings."
                )
            )
        else:
            if len(prompts) > 3:
                findings.append(
                    ValidationFinding(
                        "error",
                        loc,
                        f"'suggestedPrompts' allows at most 3 items (found {len(prompts)}).",
                    )
                )
            for idx, item in enumerate(prompts):
                if not isinstance(item, str) or not item.strip():
                    findings.append(
                        ValidationFinding(
                            "error",
                            loc,
                            f"'suggestedPrompts[{idx}]' must be a non-empty string.",
                        )
                    )

    if "logo" in data:
        logo = data["logo"]
        if not isinstance(logo, str) or not logo.strip():
            findings.append(
                ValidationFinding("error", loc, "'logo' must be a non-empty path string.")
            )
        else:
            logo_path = plugin_dir / logo
            if not logo_path.is_file():
                findings.append(
                    ValidationFinding(
                        "error", loc, f"Logo file does not exist on disk: {logo}"
                    )
                )
            elif logo_path.suffix.lower() == ".svg":
                validate_svg_square(logo_path, findings)
    else:
        findings.append(
            ValidationFinding("note", loc, "Optional 'logo' field not specified.")
        )

    if "homepage" in data:
        _check_https_url(data["homepage"], loc, "homepage", findings)

    if "repository" in data:
        repo = data["repository"]
        if isinstance(repo, str):
            _check_https_url(repo, loc, "repository", findings)
        elif isinstance(repo, dict):
            _check_https_url(repo.get("url"), loc, "repository.url", findings)
        else:
            findings.append(
                ValidationFinding(
                    "error",
                    loc,
                    "'repository' must be an https:// URL string or object with 'url'.",
                )
            )

    if "author" in data:
        author = data["author"]
        if isinstance(author, str):
            if not author.strip():
                findings.append(
                    ValidationFinding("error", loc, "'author' must not be empty.")
                )
        elif isinstance(author, dict):
            for bad_key in sorted(set(author.keys()) - ALLOWED_AUTHOR_KEYS):
                findings.append(
                    ValidationFinding(
                        "error",
                        loc,
                        f"Unknown author property '{bad_key}' is forbidden (additionalProperties: false).",
                    )
                )
            aname = author.get("name")
            if not isinstance(aname, str) or not aname.strip():
                findings.append(
                    ValidationFinding(
                        "error", loc, "'author.name' must be a non-empty string."
                    )
                )
            if "email" in author:
                email = author["email"]
                if not isinstance(email, str) or "@" not in email.strip():
                    findings.append(
                        ValidationFinding(
                            "error", loc, "'author.email' must be a valid email string."
                        )
                    )
            if "url" in author:
                _check_https_url(author["url"], loc, "author.url", findings)
        else:
            findings.append(
                ValidationFinding("error", loc, "'author' must be a string or object.")
            )

    if "license" in data:
        if not isinstance(data["license"], str) or not data["license"].strip():
            findings.append(
                ValidationFinding("error", loc, "'license' must be a non-empty string.")
            )

    if "keywords" in data:
        kws = data["keywords"]
        if not isinstance(kws, list) or not all(
            isinstance(k, str) and k.strip() for k in kws
        ):
            findings.append(
                ValidationFinding(
                    "error", loc, "'keywords' must be an array of non-empty strings."
                )
            )

    if "skills" in data:
        skills_field = data["skills"]
        if isinstance(skills_field, str):
            skill_paths = [skills_field]
        elif isinstance(skills_field, list) and all(
            isinstance(s, str) and s.strip() for s in skills_field
        ):
            skill_paths = skills_field
        else:
            skill_paths = []
            findings.append(
                ValidationFinding(
                    "error", loc, "'skills' must be a path string or array of strings."
                )
            )
        for sp in skill_paths:
            if not (plugin_dir / sp).exists():
                findings.append(
                    ValidationFinding(
                        "error", loc, f"Configured skills path does not exist: {sp}"
                    )
                )

    return data


def validate_multi_tool_files(
    plugin_dir: Path, findings: list[ValidationFinding]
) -> None:
    """Warn on multi-tool or accidental root configuration files."""
    for rel_str, kind in MULTI_TOOL_WARNING_PATHS:
        target = plugin_dir / rel_str
        if (kind == "file" and target.is_file()) or (kind == "dir" and target.exists()):
            findings.append(
                ValidationFinding(
                    "warning",
                    rel_str,
                    f"Accidental/multi-tool artifact '{rel_str}' found at plugin root; "
                    "remove it for clean Antigravity plugin packaging.",
                )
            )


def validate_skills(
    plugin_dir: Path, findings: list[ValidationFinding]
) -> tuple[int, int]:
    """Validate all skills/*/SKILL.md files, scripts, and links."""
    skills_root = plugin_dir / "skills"
    if not skills_root.is_dir():
        findings.append(
            ValidationFinding("warning", "skills/", "No skills/ directory found.")
        )
        return 0, 0

    skill_dirs = sorted(
        d
        for d in skills_root.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name != "__pycache__"
    )
    if not skill_dirs:
        findings.append(
            ValidationFinding("warning", "skills/", "No skill directories found under skills/.")
        )
        return 0, 0

    total_desc_chars = 0
    for skill_dir in skill_dirs:
        rel_dir = skill_dir.relative_to(plugin_dir).as_posix()
        skill_md = skill_dir / "SKILL.md"
        if not skill_md.is_file():
            findings.append(
                ValidationFinding("error", rel_dir, f"Missing SKILL.md in {rel_dir}/.")
            )
            continue

        rel_md = skill_md.relative_to(plugin_dir).as_posix()
        try:
            text = skill_md.read_text(encoding="utf-8")
        except OSError as exc:
            findings.append(
                ValidationFinding("error", rel_md, f"Cannot read SKILL.md: {exc}")
            )
            continue

        fm, body, parse_errors = parse_yaml_frontmatter(text)
        for err in parse_errors:
            findings.append(ValidationFinding("error", rel_md, err))
        if fm is None:
            continue

        name = fm.get("name")
        if not isinstance(name, str) or not name.strip():
            findings.append(
                ValidationFinding("error", rel_md, "Frontmatter missing required 'name'.")
            )
        else:
            if name != skill_dir.name:
                findings.append(
                    ValidationFinding(
                        "error",
                        rel_md,
                        f"Frontmatter 'name' ({name!r}) must match directory name ({skill_dir.name!r}).",
                    )
                )
            if not (1 <= len(name) <= 64) or not SLUG_RE.fullmatch(name):
                findings.append(
                    ValidationFinding(
                        "error",
                        rel_md,
                        f"Skill 'name' must be 1-64 lowercase hyphenated chars, got {name!r}.",
                    )
                )

        desc = fm.get("description")
        if not isinstance(desc, str) or not desc.strip():
            findings.append(
                ValidationFinding(
                    "error", rel_md, "Frontmatter missing required non-empty 'description'."
                )
            )
        else:
            if len(desc) > SKILL_MAX_DESC_CHARS:
                findings.append(
                    ValidationFinding(
                        "error",
                        rel_md,
                        f"Skill 'description' exceeds {SKILL_MAX_DESC_CHARS} chars ({len(desc)} chars).",
                    )
                )
            total_desc_chars += len(desc) + (len(name) if isinstance(name, str) else 0)

        body_lines = len(body.splitlines())
        body_bytes = len(body.encode("utf-8"))
        if body_lines >= SKILL_MAX_LINES:
            findings.append(
                ValidationFinding(
                    "error",
                    rel_md,
                    f"SKILL.md body must be < {SKILL_MAX_LINES} lines (found {body_lines}).",
                )
            )
        elif body_lines >= SKILL_WARN_LINES:
            findings.append(
                ValidationFinding(
                    "note",
                    rel_md,
                    f"SKILL.md body has {body_lines} lines (target < {SKILL_WARN_LINES} lines).",
                )
            )

        if body_bytes >= SKILL_MAX_BYTES:
            findings.append(
                ValidationFinding(
                    "error",
                    rel_md,
                    f"SKILL.md body must be < {SKILL_MAX_BYTES} bytes (found {body_bytes}).",
                )
            )
        elif body_bytes >= SKILL_WARN_BYTES:
            findings.append(
                ValidationFinding(
                    "note",
                    rel_md,
                    f"SKILL.md body has {body_bytes} bytes (target < {SKILL_WARN_BYTES} bytes).",
                )
            )

        # Validate relative Markdown links in SKILL.md
        for target in extract_relative_markdown_links(body):
            resolved = (skill_dir / target).resolve()
            if not resolved.exists():
                findings.append(
                    ValidationFinding(
                        "error",
                        rel_md,
                        f"Broken relative link target '{target}' (resolved {resolved} does not exist).",
                    )
                )

        # Validate relative Markdown links in references/*.md if present
        refs_dir = skill_dir / "references"
        if refs_dir.is_dir():
            for ref_md in sorted(refs_dir.glob("*.md")):
                rel_ref = ref_md.relative_to(plugin_dir).as_posix()
                try:
                    ref_text = ref_md.read_text(encoding="utf-8")
                except OSError:
                    continue
                for target in extract_relative_markdown_links(ref_text):
                    resolved = (ref_md.parent / target).resolve()
                    if not resolved.exists():
                        findings.append(
                            ValidationFinding(
                                "error",
                                rel_ref,
                                f"Broken relative link target '{target}'.",
                            )
                        )

        # Validate scripts/*.py executable permissions
        scripts_dir = skill_dir / "scripts"
        if scripts_dir.is_dir():
            for py_script in sorted(scripts_dir.glob("*.py")):
                rel_py = py_script.relative_to(plugin_dir).as_posix()
                mode = py_script.stat().st_mode
                if (mode & 0o111) == 0:
                    findings.append(
                        ValidationFinding(
                            "error",
                            rel_py,
                            f"Skill script must have executable permissions (e.g. chmod 0755): {rel_py}",
                        )
                    )
                try:
                    first_line = py_script.read_text(encoding="utf-8").splitlines()[0]
                except (OSError, IndexError):
                    first_line = ""
                if first_line != "#!/usr/bin/env python3":
                    findings.append(
                        ValidationFinding(
                            "warning",
                            rel_py,
                            "Skill Python script should start with '#!/usr/bin/env python3'.",
                        )
                    )

    est_tokens = (total_desc_chars + 3) // 4
    findings.append(
        ValidationFinding(
            "note",
            "skills/",
            f"Customization description budget across {len(skill_dirs)} skill(s): "
            f"{total_desc_chars} chars (~{est_tokens} tokens).",
        )
    )
    if total_desc_chars > TOTAL_DESC_ERROR_CHARS:
        findings.append(
            ValidationFinding(
                "error",
                "skills/",
                f"Total skill description budget exceeds {TOTAL_DESC_ERROR_CHARS} chars ({total_desc_chars}).",
            )
        )
    elif total_desc_chars > TOTAL_DESC_WARN_CHARS:
        findings.append(
            ValidationFinding(
                "warning",
                "skills/",
                f"Total skill description budget exceeds {TOTAL_DESC_WARN_CHARS} chars ({total_desc_chars}).",
            )
        )

    return len(skill_dirs), total_desc_chars


def _validate_markdown_file_links(
    md_path: Path, rel_loc: str, markdown_body: str, findings: list[ValidationFinding]
) -> None:
    """Validate relative Markdown links inside md_path against its parent directory."""
    for target in extract_relative_markdown_links(markdown_body):
        resolved = (md_path.parent / target).resolve()
        if not resolved.exists():
            findings.append(
                ValidationFinding(
                    "error",
                    rel_loc,
                    f"Broken relative link target '{target}' (resolved {resolved} does not exist).",
                )
            )


def validate_readme_links(
    plugin_dir: Path, findings: list[ValidationFinding]
) -> None:
    """Validate relative Markdown links in README.md and .antigravity-plugin/README.md."""
    for candidate in (
        plugin_dir / "README.md",
        plugin_dir / ".antigravity-plugin" / "README.md",
    ):
        if not candidate.is_file():
            continue
        rel = candidate.relative_to(plugin_dir).as_posix()
        try:
            text = candidate.read_text(encoding="utf-8")
        except OSError:
            continue
        _validate_markdown_file_links(candidate, rel, text, findings)


def validate_rules(plugin_dir: Path, findings: list[ValidationFinding]) -> int:
    """Validate rules/*.md frontmatter, 24KB size cap, body, and relative links."""
    rules_dir = plugin_dir / "rules"
    if not rules_dir.is_dir():
        return 0
    rule_files = sorted(rules_dir.glob("*.md"))
    for rule_file in rule_files:
        rel = rule_file.relative_to(plugin_dir).as_posix()
        try:
            text = rule_file.read_text(encoding="utf-8")
        except OSError as exc:
            findings.append(ValidationFinding("error", rel, f"Cannot read rule: {exc}"))
            continue

        rule_bytes = len(text.encode("utf-8"))
        if rule_bytes > RULE_MAX_BYTES:
            findings.append(
                ValidationFinding(
                    "error",
                    rel,
                    f"Rule file must be <= {RULE_MAX_BYTES} bytes (found {rule_bytes} bytes).",
                )
            )

        cleaned = text.lstrip("\ufeff")
        first_line = cleaned.splitlines()[0] if cleaned.splitlines() else ""
        has_frontmatter = bool(re.match(r"^---\s*$", first_line))

        # rules/AGENTS.md and rules/GEMINI.md are always-on plugin rules and do not require frontmatter
        if rule_file.name in ALWAYS_ON_RULE_FILENAMES and not has_frontmatter:
            if not cleaned.strip():
                findings.append(
                    ValidationFinding("warning", rel, "Rule Markdown body is empty.")
                )
            _validate_markdown_file_links(rule_file, rel, cleaned, findings)
            continue

        fm, body, parse_errors = parse_yaml_frontmatter(text)
        for err in parse_errors:
            findings.append(ValidationFinding("error", rel, err))
        if fm is None:
            continue

        trigger = fm.get("trigger")
        if rule_file.name in ALWAYS_ON_RULE_FILENAMES and trigger is None:
            pass
        elif not isinstance(trigger, str) or trigger not in VALID_RULE_TRIGGERS:
            findings.append(
                ValidationFinding(
                    "error",
                    rel,
                    f"Rule 'trigger' must be one of {sorted(VALID_RULE_TRIGGERS)}, got {trigger!r}.",
                )
            )
        elif trigger == "glob":
            globs = fm.get("globs")
            if not isinstance(globs, str) or not globs.strip():
                findings.append(
                    ValidationFinding(
                        "error",
                        rel,
                        f"Rule with trigger='glob' requires 'globs' as a non-empty comma-separated string (not {type(globs).__name__}).",
                    )
                )
        elif trigger == "model_decision":
            desc = fm.get("description")
            if not isinstance(desc, str) or not desc.strip():
                findings.append(
                    ValidationFinding(
                        "error",
                        rel,
                        "Rule with trigger='model_decision' requires a non-empty 'description'.",
                    )
                )

        if not body.strip():
            findings.append(
                ValidationFinding("warning", rel, "Rule Markdown body is empty.")
            )
        _validate_markdown_file_links(rule_file, rel, body, findings)
    return len(rule_files)


def validate_agents(plugin_dir: Path, findings: list[ValidationFinding]) -> int:
    """Validate agents/*.md frontmatter, policies, skill references, and relative links."""
    agents_dir = plugin_dir / "agents"
    if not agents_dir.is_dir():
        return 0
    agent_files = sorted(agents_dir.glob("*.md"))
    for agent_file in agent_files:
        rel = agent_file.relative_to(plugin_dir).as_posix()
        try:
            text = agent_file.read_text(encoding="utf-8")
        except OSError as exc:
            findings.append(ValidationFinding("error", rel, f"Cannot read agent: {exc}"))
            continue
        fm, body, parse_errors = parse_yaml_frontmatter(text)
        for err in parse_errors:
            findings.append(ValidationFinding("error", rel, err))
        if fm is None:
            continue

        name = fm.get("name")
        if not isinstance(name, str) or not name.strip() or not SLUG_RE.fullmatch(name):
            findings.append(
                ValidationFinding(
                    "error",
                    rel,
                    f"Agent 'name' is required and must be a lowercase hyphenated slug, got {name!r}.",
                )
            )

        desc = fm.get("description")
        if not isinstance(desc, str) or not desc.strip():
            findings.append(
                ValidationFinding(
                    "error", rel, "Agent 'description' is required and must be non-empty."
                )
            )

        if "model" in fm:
            model = fm["model"]
            if not isinstance(model, str) or model not in VALID_AGENT_MODELS:
                findings.append(
                    ValidationFinding(
                        "error",
                        rel,
                        f"Agent 'model' must be one of {sorted(VALID_AGENT_MODELS)}, got {model!r}.",
                    )
                )

        if "commandExecutionPolicy" in fm:
            pol = fm["commandExecutionPolicy"]
            if not isinstance(pol, str) or pol not in VALID_EXEC_POLICIES:
                findings.append(
                    ValidationFinding(
                        "error",
                        rel,
                        f"Agent 'commandExecutionPolicy' must be one of {sorted(VALID_EXEC_POLICIES)}, got {pol!r}.",
                    )
                )

        for bool_field in VALID_AGENT_BOOL_FIELDS:
            if bool_field in fm and not isinstance(fm[bool_field], bool):
                findings.append(
                    ValidationFinding(
                        "error",
                        rel,
                        f"Agent '{bool_field}' must be a boolean, got {type(fm[bool_field]).__name__}.",
                    )
                )

        if "tools" in fm:
            tools = fm["tools"]
            if not isinstance(tools, list) or not all(
                isinstance(t, str) and t.strip() for t in tools
            ):
                findings.append(
                    ValidationFinding(
                        "error", rel, "Agent 'tools' must be a list of tool name strings."
                    )
                )

        if "skills" in fm:
            skills_list = fm["skills"]
            if not isinstance(skills_list, list) or not all(
                isinstance(s, str) and s.strip() for s in skills_list
            ):
                findings.append(
                    ValidationFinding(
                        "error", rel, "Agent 'skills' must be a list of skill directory paths."
                    )
                )
            else:
                for skill_ref in skills_list:
                    resolved = (plugin_dir / skill_ref).resolve()
                    if not resolved.is_dir():
                        findings.append(
                            ValidationFinding(
                                "error",
                                rel,
                                f"Agent skill reference '{skill_ref}' does not resolve to an existing directory.",
                            )
                        )

        if not body.strip():
            findings.append(
                ValidationFinding("warning", rel, "Agent Markdown body is empty.")
            )
        _validate_markdown_file_links(agent_file, rel, body, findings)
    return len(agent_files)


def validate_root_scripts(plugin_dir: Path, findings: list[ValidationFinding]) -> None:
    """Check root scripts/*.py executable bit and shebang."""
    scripts_dir = plugin_dir / "scripts"
    if not scripts_dir.is_dir():
        return
    for py_script in sorted(scripts_dir.glob("*.py")):
        rel = py_script.relative_to(plugin_dir).as_posix()
        if (py_script.stat().st_mode & 0o111) == 0:
            findings.append(
                ValidationFinding(
                    "warning",
                    rel,
                    f"Root script should have executable permissions (chmod 0755): {rel}",
                )
            )
        try:
            first_line = py_script.read_text(encoding="utf-8").splitlines()[0]
        except (OSError, IndexError):
            first_line = ""
        if first_line != "#!/usr/bin/env python3":
            findings.append(
                ValidationFinding(
                    "warning",
                    rel,
                    "Root Python script should start with '#!/usr/bin/env python3'.",
                )
            )


def validate_plugin(plugin_dir: Path) -> tuple[list[ValidationFinding], dict[str, int]]:
    """Run all plugin validation checks and return (findings, metrics)."""
    findings: list[ValidationFinding] = []
    validate_plugin_json(plugin_dir, findings)
    validate_multi_tool_files(plugin_dir, findings)
    validate_readme_links(plugin_dir, findings)
    skills_count, total_desc_chars = validate_skills(plugin_dir, findings)
    rules_count = validate_rules(plugin_dir, findings)
    agents_count = validate_agents(plugin_dir, findings)
    validate_root_scripts(plugin_dir, findings)

    metrics = {
        "skills_count": skills_count,
        "rules_count": rules_count,
        "agents_count": agents_count,
        "total_skill_description_chars": total_desc_chars,
        "total_skill_description_tokens_est": (total_desc_chars + 3) // 4,
    }
    return findings, metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="validate_plugin.py",
        description=(
            "Validate an Antigravity plugin repository (plugin.json, skills/*/SKILL.md, "
            "rules/*.md, agents/*.md, scripts, and multi-tool hygiene)."
        ),
    )
    parser.add_argument(
        "plugin_dir",
        nargs="?",
        default=".",
        help="Path to plugin root directory (default: .).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failures (exit 1 if any error or warning exists).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit validation results as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    plugin_dir = Path(args.plugin_dir)
    if not plugin_dir.is_dir():
        print(
            f"Error: plugin directory does not exist: {plugin_dir}",
            file=sys.stderr,
        )
        return 2

    findings, metrics = validate_plugin(plugin_dir)
    summary = {
        "error": sum(1 for f in findings if f.level == "error"),
        "warning": sum(1 for f in findings if f.level == "warning"),
        "note": sum(1 for f in findings if f.level == "note"),
    }
    is_valid = summary["error"] == 0 and (not args.strict or summary["warning"] == 0)

    if args.json:
        payload = {
            "plugin_dir": str(plugin_dir),
            "valid": is_valid,
            "strict": args.strict,
            "summary": summary,
            "metrics": metrics,
            "findings": [asdict(f) for f in findings],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"Antigravity Plugin Validation: {plugin_dir}")
        print(
            f"Discovered: {metrics['skills_count']} skill(s), "
            f"{metrics['rules_count']} rule(s), {metrics['agents_count']} agent(s)"
        )
        print(
            f"Summary: {summary['error']} error(s), "
            f"{summary['warning']} warning(s), {summary['note']} note(s)"
        )
        for item in findings:
            print(f"  [{item.level.upper()}] {item.location}: {item.message}")
        print(f"Result: {'PASS' if is_valid else 'FAIL'}")

    return 0 if is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
