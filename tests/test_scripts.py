#!/usr/bin/env python3
"""Unit tests for JAX-AI-Skills validation, audit, and doc-fetcher scripts.

Uses Python 3.10+ standard library unittest only and runs completely offline.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import ModuleType
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parent.parent
VALIDATE_SCRIPT = REPO_ROOT / "scripts" / "validate_plugin.py"
AUDIT_SCRIPT = REPO_ROOT / "skills" / "jax-advisor" / "scripts" / "audit_jax_project.py"
FETCH_SCRIPT = REPO_ROOT / "skills" / "jax-advisor" / "scripts" / "fetch_jax_docs.py"
DOC_FRESHNESS_MD = (
    REPO_ROOT / "skills" / "jax-advisor" / "references" / "doc-freshness-sources.md"
)
TEST_FILE = Path(__file__).resolve()

CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")


def run_cli(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run a CLI script as a subprocess and capture stdout/stderr."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def load_fetch_jax_docs_module() -> ModuleType:
    """Import fetch_jax_docs.py without emitting __pycache__ bytecode."""
    prev_flag = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("fetch_jax_docs", FETCH_SCRIPT)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load module spec from {FETCH_SCRIPT}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = prev_flag


def create_minimal_valid_plugin(root: Path) -> Path:
    """Create a minimal valid Antigravity plugin fixture in root."""
    (root / "assets").mkdir(parents=True, exist_ok=True)
    (root / "assets" / "logo.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" '
        'viewBox="0 0 128 128"><circle cx="64" cy="64" r="48" fill="#2563eb"/></svg>\n',
        encoding="utf-8",
    )

    plugin_json = {
        "$schema": "https://antigravity.google/schemas/v1/plugin.json",
        "name": "sample-jax-plugin",
        "displayName": "Sample JAX Stack",
        "description": "Concise JAX AI Stack skills plugin fixture for validation tests.",
        "version": "1.0.0",
        "logo": "assets/logo.svg",
        "suggestedPrompts": [
            "Audit this JAX repo for 2026 compatibility.",
            "Choose between Flax NNX and Equinox.",
        ],
        "author": {"name": "tester", "url": "https://github.com/example"},
        "homepage": "https://github.com/example/sample-jax-plugin",
        "repository": "https://github.com/example/sample-jax-plugin",
        "license": "Apache-2.0",
        "keywords": ["jax", "flax-nnx"],
    }
    (root / "plugin.json").write_text(
        json.dumps(plugin_json, indent=2) + "\n", encoding="utf-8"
    )

    skill_dir = root / "skills" / "sample-skill"
    (skill_dir / "references").mkdir(parents=True, exist_ok=True)
    (skill_dir / "scripts").mkdir(parents=True, exist_ok=True)

    (skill_dir / "references" / "guide.md").write_text(
        "# Guide\n\nSee [SKILL](../SKILL.md).\n", encoding="utf-8"
    )
    helper_py = skill_dir / "scripts" / "helper.py"
    helper_py.write_text(
        "#!/usr/bin/env python3\nprint('ok')\n", encoding="utf-8"
    )
    os.chmod(helper_py, 0o755)

    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: sample-skill\n"
        "description: >-\n"
        "  Valid sample skill for testing YAML multiline parsing,\n"
        "  relative links, and script permissions.\n"
        "license: Apache-2.0\n"
        "---\n\n"
        "# Sample Skill\n\n"
        "Read [the guide](references/guide.md) or run [helper](scripts/helper.py).\n\n"
        "```markdown\n"
        "Ignore broken links inside code blocks like [fake](does-not-exist.md).\n"
        "```\n",
        encoding="utf-8",
    )

    (root / "rules").mkdir(parents=True, exist_ok=True)
    (root / "rules" / "style.md").write_text(
        "---\n"
        "trigger: glob\n"
        'globs: "**/*.py, **/pyproject.toml"\n'
        "description: Enforce modern JAX coding patterns.\n"
        "---\n\n"
        "Use `jax.jit` and `NamedSharding`.\n",
        encoding="utf-8",
    )
    (root / "rules" / "routing.md").write_text(
        "---\n"
        "trigger: model_decision\n"
        "description: Activate when advising on JAX architectures.\n"
        "---\n\n"
        "Load `sample-skill` first.\n",
        encoding="utf-8",
    )

    (root / "agents").mkdir(parents=True, exist_ok=True)
    (root / "agents" / "reviewer.md").write_text(
        "---\n"
        "name: jax-reviewer\n"
        "description: Read-only JAX architecture reviewer.\n"
        "model: inherit\n"
        "mainAgent: true\n"
        "subagent: true\n"
        "commandExecutionPolicy: sandbox\n"
        "tools:\n"
        "  - view_file\n"
        "  - grep_search\n"
        "skills:\n"
        "  - skills/sample-skill\n"
        "inheritMcp: true\n"
        "---\n\n"
        "Review JAX code read-only.\n",
        encoding="utf-8",
    )
    return root


class TestScriptMetadata(unittest.TestCase):
    def test_scripts_executable_shebang_and_english_only(self) -> None:
        for script in (VALIDATE_SCRIPT, AUDIT_SCRIPT, FETCH_SCRIPT):
            self.assertTrue(script.is_file(), f"Missing script: {script}")
            mode = script.stat().st_mode
            self.assertEqual(
                mode & 0o111,
                0o111,
                f"Expected chmod 0755 executable bits on {script}",
            )
            content = script.read_text(encoding="utf-8")
            self.assertTrue(
                content.startswith("#!/usr/bin/env python3\n"),
                f"Missing python3 shebang in {script}",
            )
            self.assertIsNone(
                CJK_RE.search(content), f"Unexpected CJK characters in {script}"
            )

        test_content = TEST_FILE.read_text(encoding="utf-8")
        self.assertIsNone(
            CJK_RE.search(test_content), "Unexpected CJK characters in test_scripts.py"
        )

    def test_repository_markdown_and_scripts_english_only(self) -> None:
        checked = 0
        for root, dirnames, filenames in os.walk(REPO_ROOT):
            dirnames[:] = sorted(d for d in dirnames if d != ".git")
            for fname in sorted(filenames):
                fpath = Path(root) / fname
                if fpath.suffix.lower() not in {".md", ".py", ".json"}:
                    continue
                checked += 1
                rel = fpath.relative_to(REPO_ROOT).as_posix()
                text = fpath.read_text(encoding="utf-8")
                self.assertIsNone(
                    CJK_RE.search(text),
                    f"Unexpected CJK characters in {rel}",
                )
        self.assertGreater(checked, 0)

    def test_r2_modern_standards_budget_and_portable_templates(self) -> None:
        rules_file = REPO_ROOT / "rules" / "jax-modern-standards.md"
        self.assertTrue(rules_file.is_file(), f"Missing {rules_file}")
        rules_text = rules_file.read_text(encoding="utf-8")
        rules_bytes = len(rules_text.encode("utf-8"))
        rules_words = len(rules_text.split())
        self.assertLessEqual(
            rules_bytes,
            3500,
            f"rules/jax-modern-standards.md too large: {rules_bytes} bytes",
        )
        self.assertLessEqual(
            rules_words,
            650,
            f"rules/jax-modern-standards.md too wordy: {rules_words} words",
        )
        self.assertIsNone(CJK_RE.search(rules_text))

        templates_file = (
            REPO_ROOT
            / "skills"
            / "jax-advisor"
            / "references"
            / "portable-routing-templates.md"
        )
        self.assertTrue(templates_file.is_file(), f"Missing {templates_file}")
        templates_text = templates_file.read_text(encoding="utf-8")
        for expected in (
            "CLAUDE.md",
            ".cursor/rules/jax-advisor.mdc",
            "AGENTS.md",
            "GEMINI.md",
            "DEPS-001..007",
            "API-001..024",
            "IDIOM-001..013",
        ):
            self.assertIn(expected, templates_text)


class TestValidatePlugin(unittest.TestCase):
    def test_help_flag(self) -> None:
        res = run_cli(VALIDATE_SCRIPT, "--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--strict", res.stdout)
        self.assertIn("--json", res.stdout)

    def test_real_repository_passes_strict_validation(self) -> None:
        res = run_cli(VALIDATE_SCRIPT, "--strict", "--json", str(REPO_ROOT))
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        data = json.loads(res.stdout)
        self.assertTrue(data["valid"])
        self.assertEqual(data["summary"]["error"], 0)
        self.assertEqual(data["summary"]["warning"], 0)
        self.assertEqual(data["metrics"]["skills_count"], 6)
        self.assertEqual(data["metrics"]["rules_count"], 2)
        self.assertEqual(data["metrics"]["agents_count"], 1)

    def test_minimal_valid_fixture_passes_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_dir = create_minimal_valid_plugin(Path(tmp))
            res = run_cli(VALIDATE_SCRIPT, "--strict", "--json", str(plugin_dir))
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            data = json.loads(res.stdout)
            self.assertTrue(data["valid"])
            self.assertEqual(data["summary"]["error"], 0)
            self.assertEqual(data["summary"]["warning"], 0)
            self.assertEqual(data["metrics"]["skills_count"], 1)
            self.assertEqual(data["metrics"]["rules_count"], 2)
            self.assertEqual(data["metrics"]["agents_count"], 1)

    def test_unknown_plugin_json_field_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_dir = create_minimal_valid_plugin(Path(tmp))
            pjson_path = plugin_dir / "plugin.json"
            data = json.loads(pjson_path.read_text(encoding="utf-8"))
            data["category"] = "machine-learning"
            pjson_path.write_text(json.dumps(data), encoding="utf-8")

            res = run_cli(VALIDATE_SCRIPT, "--json", str(plugin_dir))
            self.assertEqual(res.returncode, 1)
            out = json.loads(res.stdout)
            self.assertFalse(out["valid"])
            self.assertTrue(
                any("category" in f["message"] for f in out["findings"])
            )

    def test_display_name_and_description_and_prompts_constraints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_dir = create_minimal_valid_plugin(Path(tmp))
            pjson_path = plugin_dir / "plugin.json"
            data = json.loads(pjson_path.read_text(encoding="utf-8"))
            data["displayName"] = "Antigravity JAX Plugin"
            data["description"] = "x" * 241
            data["suggestedPrompts"] = ["p1", "p2", "p3", "p4"]
            data["homepage"] = "http://insecure.example.com"
            pjson_path.write_text(json.dumps(data), encoding="utf-8")

            res = run_cli(VALIDATE_SCRIPT, "--json", str(plugin_dir))
            self.assertEqual(res.returncode, 1)
            out = json.loads(res.stdout)
            msgs = " | ".join(f["message"] for f in out["findings"])
            self.assertIn("Antigravity", msgs)
            self.assertIn("Plugin", msgs)
            self.assertIn("240", msgs)
            self.assertIn("at most 3", msgs)
            self.assertIn("https://", msgs)

    def test_non_square_svg_logo_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_dir = create_minimal_valid_plugin(Path(tmp))
            (plugin_dir / "assets" / "logo.svg").write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100"></svg>',
                encoding="utf-8",
            )
            res = run_cli(VALIDATE_SCRIPT, "--json", str(plugin_dir))
            self.assertEqual(res.returncode, 1)
            out = json.loads(res.stdout)
            self.assertTrue(any("1:1 square" in f["message"] for f in out["findings"]))

    def test_yaml_list_globs_in_rules_rejected(self) -> None:
        for bad_globs in ('globs:\n  - "**/*.py"\n', 'globs: ["**/*.py", "*.toml"]\n'):
            with tempfile.TemporaryDirectory() as tmp:
                plugin_dir = create_minimal_valid_plugin(Path(tmp))
                (plugin_dir / "rules" / "style.md").write_text(
                    "---\n"
                    "trigger: glob\n"
                    f"{bad_globs}"
                    "description: Bad globs list.\n"
                    "---\n\n"
                    "Body text.\n",
                    encoding="utf-8",
                )
                res = run_cli(VALIDATE_SCRIPT, "--json", str(plugin_dir))
                self.assertEqual(res.returncode, 1)
                out = json.loads(res.stdout)
                self.assertTrue(
                    any("not list" in f["message"] for f in out["findings"]),
                    out,
                )

    def test_skill_name_mismatch_body_size_and_broken_link(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_dir = create_minimal_valid_plugin(Path(tmp))
            skill_md = plugin_dir / "skills" / "sample-skill" / "SKILL.md"
            huge_body = "x" * 24500
            skill_md.write_text(
                "---\n"
                "name: wrong-name\n"
                "description: Valid description.\n"
                "---\n\n"
                "Broken link: [missing](references/missing.md)\n\n"
                f"{huge_body}\n",
                encoding="utf-8",
            )
            res = run_cli(VALIDATE_SCRIPT, "--json", str(plugin_dir))
            self.assertEqual(res.returncode, 1)
            out = json.loads(res.stdout)
            msgs = " | ".join(f["message"] for f in out["findings"])
            self.assertIn("must match directory name", msgs)
            self.assertIn("24000 bytes", msgs)
            self.assertIn("Broken relative link", msgs)

    def test_non_executable_skill_script_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_dir = create_minimal_valid_plugin(Path(tmp))
            helper_py = plugin_dir / "skills" / "sample-skill" / "scripts" / "helper.py"
            os.chmod(helper_py, 0o644)
            res = run_cli(VALIDATE_SCRIPT, "--json", str(plugin_dir))
            self.assertEqual(res.returncode, 1)
            out = json.loads(res.stdout)
            self.assertTrue(any("executable" in f["message"] for f in out["findings"]))

    def test_multi_tool_files_warn_and_fail_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_dir = create_minimal_valid_plugin(Path(tmp))
            (plugin_dir / "AGENTS.md").write_text("# Root agents\n", encoding="utf-8")
            (plugin_dir / "hooks").mkdir()
            (plugin_dir / "hooks" / "hooks.json").write_text("{}", encoding="utf-8")

            res_normal = run_cli(VALIDATE_SCRIPT, str(plugin_dir))
            self.assertEqual(res_normal.returncode, 0, res_normal.stdout)

            res_strict = run_cli(VALIDATE_SCRIPT, "--strict", str(plugin_dir))
            self.assertEqual(res_strict.returncode, 1, res_strict.stdout)

    def test_agent_invalid_fields_and_missing_skill_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_dir = create_minimal_valid_plugin(Path(tmp))
            (plugin_dir / "agents" / "reviewer.md").write_text(
                "---\n"
                "name: jax-reviewer\n"
                "description: Reviewer.\n"
                "model: unknown_model\n"
                "commandExecutionPolicy: unrestricted\n"
                "skills:\n"
                "  - skills/does-not-exist\n"
                "---\n\n"
                "Body.\n",
                encoding="utf-8",
            )
            res = run_cli(VALIDATE_SCRIPT, "--json", str(plugin_dir))
            self.assertEqual(res.returncode, 1)
            out = json.loads(res.stdout)
            msgs = " | ".join(f["message"] for f in out["findings"])
            self.assertIn("unknown_model", msgs)
            self.assertIn("unrestricted", msgs)
            self.assertIn("does-not-exist", msgs)

    def test_frontmatterless_rules_agents_and_gemini_pass_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_dir = create_minimal_valid_plugin(Path(tmp))
            (plugin_dir / "rules" / "AGENTS.md").write_text(
                "# Workspace Agent Guidance\n\nSee [README](../README.md).\n",
                encoding="utf-8",
            )
            (plugin_dir / "rules" / "GEMINI.md").write_text(
                "# Gemini Instructions\n\nPrefer `Pyrefly` and `Ruff`.\n",
                encoding="utf-8",
            )
            (plugin_dir / "README.md").write_text(
                "# Sample Plugin\n\nRead [skill](skills/sample-skill/SKILL.md).\n",
                encoding="utf-8",
            )
            res = run_cli(VALIDATE_SCRIPT, "--strict", "--json", str(plugin_dir))
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            out = json.loads(res.stdout)
            self.assertTrue(out["valid"])
            self.assertEqual(out["metrics"]["rules_count"], 4)

            # Regular rule files without frontmatter must still fail
            (plugin_dir / "rules" / "no-frontmatter.md").write_text(
                "Missing YAML frontmatter.\n", encoding="utf-8"
            )
            res_bad = run_cli(VALIDATE_SCRIPT, "--json", str(plugin_dir))
            self.assertEqual(res_bad.returncode, 1)

    def test_rule_size_author_schema_agent_booleans_and_broken_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_dir = create_minimal_valid_plugin(Path(tmp))
            pjson_path = plugin_dir / "plugin.json"
            pdata = json.loads(pjson_path.read_text(encoding="utf-8"))
            pdata["author"] = {
                "name": "tester",
                "email": "not-an-email",
                "github": "extra-key",
            }
            pjson_path.write_text(json.dumps(pdata), encoding="utf-8")

            (plugin_dir / "README.md").write_text(
                "Broken root link: [missing](docs/missing.md)\n", encoding="utf-8"
            )
            (plugin_dir / "rules" / "AGENTS.md").write_text(
                "Broken rule link: [missing](nope.md)\n" + ("x" * 24100),
                encoding="utf-8",
            )
            (plugin_dir / "agents" / "reviewer.md").write_text(
                "---\n"
                "name: jax-reviewer\n"
                "description: Reviewer.\n"
                "inheritCustomizations: yes_string\n"
                "excludeDefaultComponents: 123\n"
                "---\n\n"
                "Broken agent link: [missing](../missing-agent-doc.md)\n",
                encoding="utf-8",
            )

            res = run_cli(VALIDATE_SCRIPT, "--json", str(plugin_dir))
            self.assertEqual(res.returncode, 1)
            out = json.loads(res.stdout)
            msgs = " | ".join(f["message"] for f in out["findings"])
            self.assertIn("github", msgs)
            self.assertIn("author.email", msgs)
            self.assertIn("24000 bytes", msgs)
            self.assertIn("inheritCustomizations", msgs)
            self.assertIn("excludeDefaultComponents", msgs)
            self.assertIn("docs/missing.md", msgs)
            self.assertIn("nope.md", msgs)
            self.assertIn("../missing-agent-doc.md", msgs)

    def test_antigravity_plugin_subdir_manifest_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plugin_dir = create_minimal_valid_plugin(Path(tmp))
            subdir = plugin_dir / ".antigravity-plugin"
            subdir.mkdir()
            valid_manifest = (plugin_dir / "plugin.json").read_text(encoding="utf-8")
            (subdir / "plugin.json").write_text(valid_manifest, encoding="utf-8")
            # Break root plugin.json to prove .antigravity-plugin/plugin.json takes precedence
            (plugin_dir / "plugin.json").write_text("{invalid json", encoding="utf-8")

            res = run_cli(VALIDATE_SCRIPT, "--strict", "--json", str(plugin_dir))
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            out = json.loads(res.stdout)
            self.assertTrue(out["valid"])


class TestAuditJaxProject(unittest.TestCase):
    def test_help_flag(self) -> None:
        res = run_cli(AUDIT_SCRIPT, "--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--fail-on", res.stdout)
        self.assertIn("--severity", res.stdout)
        self.assertIn("--json", res.stdout)

    def test_legacy_fixture_catches_all_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "legacy-jax-app"\n'
                'version = "0.1.0"\n'
                "dependencies = [\n"
                '  "jax-ai-stack==2025.10.28",\n'
                '  "jaxopt>=0.8",\n'
                '  "dm-haiku>=0.0.12",\n'
                "]\n",
                encoding="utf-8",
            )
            (repo / "requirements-serving.txt").write_text(
                "jetstream==0.2.0\ntrax\n", encoding="utf-8"
            )
            (repo / "setup.cfg").write_text(
                "[options]\ninstall_requires =\n    t5x\n    objax\n",
                encoding="utf-8",
            )
            (repo / "setup.py").write_text(
                "from setuptools import setup\n"
                'setup(name="x", install_requires=["paxml", "praxis", "elegy"])\n',
                encoding="utf-8",
            )
            (repo / "legacy_code.py").write_text(
                "import jax\n"
                "import jax as j\n"
                "import flax.linen as nn\n"
                "from transformers import FlaxAutoModel, FlaxPreTrainedModel\n"
                "from jax.experimental import host_callback, pallas, shard_map, jax2tf\n"
                "from jax.experimental import export as exp_export\n"
                "from jax.lib import xla_client\n\n"
                'jax.config.update("jax_use_shardy_partitioner", False)\n'
                "key = jax.random.PRNGKey(0)\n"
                "step = jax.pmap(lambda x: x)\n"
                "host_callback.id_tap(lambda x, _: print(x), key)\n"
                'xla_client.register_custom_call_target("my_op", object())\n'
                "fn = jax2tf.convert(lambda x: x)\n"
                "p_call = pallas.pallas_call\n"
                "s_map = shard_map.shard_map\n"
                "_ = exp_export.export\n",
                encoding="utf-8",
            )
            (repo / "train.sh").write_text(
                'export XLA_FLAGS="--xla_gpu_enable_gspmd=true"\n',
                encoding="utf-8",
            )
            # Ignored virtualenv dir should not be scanned
            (repo / ".venv" / "lib").mkdir(parents=True)
            (repo / ".venv" / "lib" / "ignored.py").write_text(
                "import jaxopt\n", encoding="utf-8"
            )

            res = run_cli(AUDIT_SCRIPT, str(repo), "--json")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)

            self.assertEqual(
                set(data.keys()),
                {"target", "files_scanned", "summary", "modern_signals", "findings"},
            )
            found_rules = {item["rule_id"] for item in data["findings"]}
            expected_rules = {
                "DEPS-001",
                "DEPS-002",
                "DEPS-003",
                "API-001",
                "API-002",
                "API-003",
                "API-004",
                "API-005",
                "API-006",
                "API-007",
                "API-008",
                "API-009",
                "API-010",
                "API-011",
            }
            self.assertTrue(
                expected_rules.issubset(found_rules),
                f"Missing rules: {sorted(expected_rules - found_rules)}",
            )
            by_rule = {
                item["rule_id"]: item["recommendation"] for item in data["findings"]
            }
            self.assertIn("llm-d 1.1", by_rule["DEPS-002"])
            self.assertIn("TorchTPU", by_rule["API-001"])
            self.assertIn("XLA Serving Engine (XSE", by_rule["API-007"])
            self.assertIn("Direct PJRT C API", by_rule["API-007"])
            self.assertIn("ML Drift", by_rule["API-007"])
            self.assertIn("IREE", by_rule["API-007"])
            self.assertNotIn("Neptune Serving Engine", by_rule["API-007"])
            self.assertFalse(
                any(".venv" in item["file"] for item in data["findings"]),
                "Ignored .venv directory was scanned",
            )

            # Check --fail-on behavior
            res_err = run_cli(AUDIT_SCRIPT, str(repo), "--fail-on", "error")
            self.assertEqual(res_err.returncode, 1)
            res_warn = run_cli(AUDIT_SCRIPT, str(repo), "--fail-on", "warning")
            self.assertEqual(res_warn.returncode, 1)

            # Check --severity filtering
            res_sev = run_cli(
                AUDIT_SCRIPT, str(repo), "--severity", "error", "--json"
            )
            sev_data = json.loads(res_sev.stdout)
            self.assertTrue(
                all(f["severity"] == "error" for f in sev_data["findings"])
            )
            self.assertEqual(sev_data["summary"]["warning"], 0)
            self.assertEqual(sev_data["summary"]["info"], 0)

    def test_modern_2026_fixture_reports_zero_findings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "modern-jax-2026"\n'
                'version = "0.1.0"\n'
                'requires-python = ">=3.12"\n'
                "dependencies = [\n"
                '  "jax>=0.12.2",\n'
                '  "flax>=0.12.12",\n'
                '  "optax>=0.2.9",\n'
                '  "orbax-checkpoint>=0.12.13",\n'
                '  "grain>=0.2.19",\n'
                '  "qwix>=0.1.10",\n'
                "]\n\n"
                "[tool.pyrefly]\n"
                'project-includes = ["train.py"]\n\n'
                "[tool.ruff.lint]\n"
                'ignore = ["F722", "E731", "E741"]\n',
                encoding="utf-8",
            )
            (repo / "train.py").write_text(
                "import jax\n"
                "import jax.executor\n"
                "import jax.numpy as jnp\n"
                "from jax import export\n"
                "from jax.experimental import checkify\n"
                "from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P\n"
                "from flax import nnx\n"
                "import optax\n"
                "import orbax.checkpoint.v1 as ocp\n"
                "import grain.python as grain\n"
                "import chex\n"
                "import hypothesis\n"
                "import torch_tpu\n"
                "import torchax\n"
                "import tpu_sync_jax\n"
                "import xla_saved_model\n"
                "from beartype import beartype\n"
                "from jaxtyping import Array, Float, jaxtyped\n\n"
                "class MLP(nnx.Module):\n"
                "    def __init__(self, rngs: nnx.Rngs):\n"
                "        self.linear = nnx.Linear(8, 8, rngs=rngs)\n\n"
                "@jax.jit\n"
                "@jaxtyped(typechecker=beartype)\n"
                "def forward(x: Float[Array, 'b d']) -> Float[Array, 'b d']:\n"
                "    return x\n\n"
                "def run_modern() -> None:\n"
                "    mesh = jax.make_mesh((2,), ('dp',), axis_types=(AxisType.Explicit,))\n"
                "    with jax.set_mesh(mesh):\n"
                "        pass\n"
                "    with open(__file__, encoding='utf-8') as _fh:\n"
                "        pass\n"
                "    key = jax.random.key(42)\n"
                "    ref = jax.new_ref(jnp.zeros((4,)), grad=False, reread=True)\n"
                "    jax.debug.callback(lambda v: None, ref[...])\n"
                "    _ = (jax.jit, jax.shard_map, jax.pallas, jax.ffi, jax.executor, export, key, mesh)\n"
                "    _ = (jax.execution_options, jax.lax.dot_general_ext, torch_tpu, xla_saved_model)\n"
                "    _ = (checkify, jax.CompilerEffortLevel, jax.live_devices, jax.thread_guard, hypothesis)\n"
                "    _ = (Mesh, NamedSharding, P, optax, ocp, grain, chex, torchax, tpu_sync_jax)\n",
                encoding="utf-8",
            )

            res = run_cli(
                AUDIT_SCRIPT, str(repo), "--json", "--fail-on", "warning"
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["summary"], {"error": 0, "warning": 0, "info": 0})
            self.assertEqual(data["findings"], [])
            for signal in (
                "flax.nnx",
                "optax",
                "orbax",
                "orbax.checkpoint.v1",
                "grain",
                "jax.export",
                "jax.pallas",
                "jax.shard_map",
                "jax.ffi",
                "jax.executor",
                "jax.execution_options",
                "jax.lax.dot_general_ext",
                "jax.new_ref",
                "jax.random.key",
                "jax.debug.callback",
                "NamedSharding",
                "qwix",
                "jax.make_mesh",
                "AxisType.Explicit",
                "jaxtyping",
                "beartype",
                "pyrefly",
                "ruff",
                "chex",
                "hypothesis",
                "checkify",
                "CompilerEffortLevel",
                "jax.live_devices",
                "jax.thread_guard",
                "torch_tpu",
                "torchax",
                "tpu_sync",
                "xla_saved_model",
            ):
                self.assertIn(signal, data["modern_signals"])

            # Also verify dependency-file detection for chex, hypothesis, torchax, tpu-sync, ty
            deps_only = Path(tmp) / "deps_only"
            deps_only.mkdir()
            (deps_only / "requirements.txt").write_text(
                "chex>=0.1.90\nhypothesis>=6.115\ntorchax>=0.0.10\ntpu-sync-jax>=0.1.1\n"
                "torch-tpu>=0.3.0\nxla-saved-model>=0.0.13\nty>=1.5.0\n",
                encoding="utf-8",
            )
            deps_res = run_cli(AUDIT_SCRIPT, str(deps_only), "--json")
            self.assertEqual(deps_res.returncode, 0, deps_res.stderr)
            deps_data = json.loads(deps_res.stdout)
            self.assertEqual(deps_data["findings"], [])
            for signal in (
                "chex",
                "hypothesis",
                "torchax",
                "tpu_sync",
                "torch_tpu",
                "xla_saved_model",
                "ty",
            ):
                self.assertIn(signal, deps_data["modern_signals"])

    def test_api_016_and_api_017_pmap_helpers_and_with_mesh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_py = Path(tmp) / "pmap_and_mesh.py"
            bad_py.write_text(
                "import contextlib\n"
                "import jax\n"
                "from jax.sharding import Mesh, PmapSharding\n\n"
                "def bad_placement(shards, x, devs):\n"
                "    a = jax.device_put_sharded(shards, devs)\n"
                "    b = jax.device_put_replicated(x, devs)\n"
                "    return a, b, PmapSharding\n\n"
                "def bad_mesh_contexts(devs, annotated_mesh: Mesh):\n"
                "    mesh = jax.make_mesh((2,), ('dp',))\n"
                "    with mesh:\n"
                "        pass\n"
                "    with Mesh(devs, ('dp',)):\n"
                "        pass\n"
                "    with annotated_mesh:\n"
                "        pass\n"
                "    with jax.set_mesh(mesh):\n"
                "        pass\n"
                "    with contextlib.nullcontext():\n"
                "        pass\n",
                encoding="utf-8",
            )
            res = run_cli(AUDIT_SCRIPT, str(bad_py), "--json")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)

            api_016 = [f for f in data["findings"] if f["rule_id"] == "API-016"]
            api_017 = [f for f in data["findings"] if f["rule_id"] == "API-017"]
            self.assertGreaterEqual(len(api_016), 3, data["findings"])
            self.assertEqual(
                [f["line"] for f in api_017],
                [12, 14, 16],
                data["findings"],
            )
            self.assertTrue(all(f["severity"] == "error" for f in api_016))
            self.assertTrue(all(f["severity"] == "warning" for f in api_017))
            self.assertIn("NamedSharding", api_016[0]["recommendation"])
            self.assertIn("jax.set_mesh", api_017[0]["recommendation"])

    def test_late_2026_new_rules_and_multiline_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "stale-late-2026"\n'
                'version = "0.1.0"\n'
                "dependencies = [\n"
                '  "pytype>=2024.10.11",\n'
                '  "torch-xla>=2.5.0",\n'
                "]\n",
                encoding="utf-8",
            )
            (repo / "triton_and_flags.py").write_text(
                "from __future__ import annotations\n"
                "import jax\n"
                "import jaxlib.triton\n"
                "import torch_xla.core.xla_model as xm\n"
                "from jax.experimental import thunky\n"
                "from jax.experimental.pallas import triton as pltriton\n"
                "import flax.linen as nn\n"
                "from beartype import beartype\n"
                "from jaxtyping import Array, Float, jaxtyped\n\n"
                'jax.config.update("jax_use_simplified_jaxpr_constants", True)\n'
                "layer = (\n"
                "    nn.\n"
                "    Dense(8)\n"
                ")\n\n"
                "@jax.jit\n"
                "@jaxtyped(typechecker=beartype)\n"
                "def bad_future_ann(x: Float[Array, 'b d']) -> Float[Array, 'b d']:\n"
                "    _ = jax.lax.psend(x, axis_name='p', perm=[(0, 1)])\n"
                "    return jax.lax.precv(x, axis_name='p', perm=[(0, 1)])\n",
                encoding="utf-8",
            )
            (repo / "launch.sh").write_text(
                'export JAX_FLAGS="--jax_accurate_default_erfc=true"\n',
                encoding="utf-8",
            )

            res = run_cli(AUDIT_SCRIPT, str(repo), "--json")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)

            rule_ids = [f["rule_id"] for f in data["findings"]]
            for expected_rule in (
                "DEPS-002",
                "DEPS-004",
                "API-008",
                "API-012",
                "API-013",
                "API-014",
                "API-015",
                "IDIOM-004",
            ):
                self.assertIn(expected_rule, rule_ids, data["findings"])

            # pallas.triton must map to API-012 (removed Triton), NOT API-003 or modern jax.pallas
            self.assertNotIn("API-003", rule_ids)
            self.assertNotIn("jax.pallas", data["modern_signals"])

            # Multiline `nn.\nDense(8)` must emit only 2 API-008 findings total:
            # 1 for `import flax.linen as nn` and 1 for `nn.\nDense`, never duplicate child chain hits
            api_008_hits = [f for f in data["findings"] if f["rule_id"] == "API-008"]
            self.assertEqual(len(api_008_hits), 2, api_008_hits)

            recs_by_rule: dict[str, str] = {}
            for item in data["findings"]:
                recs_by_rule.setdefault(item["rule_id"], item["recommendation"])
            self.assertIn("pyrefly", recs_by_rule["DEPS-002"].lower())
            self.assertIn("torch_tpu", recs_by_rule["DEPS-004"])
            self.assertIn("jax.pallas.mosaic_gpu", recs_by_rule["API-012"])
            self.assertIn("jax.executor", recs_by_rule["API-013"])
            self.assertIn("ppermute", recs_by_rule["API-014"])
            self.assertIn("jax_embedded_constants_max_bytes", recs_by_rule["API-015"])
            self.assertIn("__future__", recs_by_rule["IDIOM-004"])
            idiom_004_hits = [f for f in data["findings"] if f["rule_id"] == "IDIOM-004"]
            self.assertTrue(all(f["severity"] == "warning" for f in idiom_004_hits))

    def test_idiom_rules_positive_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_py = Path(tmp) / "idiom_bad.py"
            bad_py.write_text(
                "from functools import partial\n"
                "import random\n"
                "import numpy as np\n"
                "import jax\n"
                "from flax import nnx\n"
                "import equinox as eqx\n"
                "import jaxtyping\n"
                "from jaxtyping import jaxtyped\n"
                "from beartype import beartype\n\n"
                "@jax.jit\n"
                "def bad_sync_and_rng(x):\n"
                "    print(x)\n"
                "    val = x.item()\n"
                "    jax.block_until_ready(x)\n"
                "    y = x.block_until_ready()\n"
                "    noise = np.random.normal(size=(2,))\n"
                "    r = random.random()\n"
                "    return y + val + noise + r\n\n"
                "@nnx.jit(donate_argnums=(0,))\n"
                "def bad_nnx_sync(y):\n"
                "    return y.item()\n\n"
                "@eqx.filter_jit\n"
                "def bad_eqx_sync(z):\n"
                "    return z.block_until_ready()\n\n"
                "@jaxtyped(typechecker=beartype)\n"
                "@jax.jit\n"
                "def bad_decorator_order(x):\n"
                "    return x\n\n"
                "@jaxtyping.jaxtyped(typechecker=beartype)\n"
                "@partial(jax.jit, static_argnums=(1,))\n"
                "def bad_partial_order(x, n):\n"
                "    print(n)\n"
                "    return x\n",
                encoding="utf-8",
            )
            res = run_cli(AUDIT_SCRIPT, str(bad_py), "--json")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)

            by_line = {(f["rule_id"], f["line"]): f for f in data["findings"]}
            expected = {
                ("IDIOM-001", 13): "error",    # print(x)
                ("IDIOM-001", 14): "error",    # x.item()
                ("IDIOM-001", 15): "error",    # jax.block_until_ready(x)
                ("IDIOM-001", 16): "error",    # x.block_until_ready()
                ("IDIOM-002", 17): "error",    # np.random.normal(...)
                ("IDIOM-002", 18): "error",    # random.random()
                ("IDIOM-001", 23): "error",    # @nnx.jit y.item()
                ("IDIOM-001", 27): "error",    # @eqx.filter_jit z.block_until_ready()
                ("IDIOM-003", 29): "warning",  # @jaxtyped above @jax.jit
                ("IDIOM-003", 34): "warning",  # @jaxtyping.jaxtyped above @partial(jax.jit, ...)
                ("IDIOM-001", 37): "error",    # print(n) inside @partial(jax.jit, ...)
            }
            self.assertEqual(set(by_line.keys()), set(expected.keys()), data["findings"])
            for key, sev in expected.items():
                self.assertEqual(by_line[key]["severity"], sev)
            self.assertIn("J-ASYNC-HOTPATH", by_line[("IDIOM-001", 13)]["recommendation"])
            self.assertIn("J-JAX-SHAPED", by_line[("IDIOM-001", 13)]["recommendation"])
            self.assertIn("J-JAX-SHAPED", by_line[("IDIOM-002", 17)]["recommendation"])
            self.assertIn("J-STRONG-TYPES", by_line[("IDIOM-003", 29)]["recommendation"])

    def test_idiom_rules_negative_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "idiom_good.py").write_text(
                "from functools import partial\n"
                "import random\n"
                "import numpy as np\n"
                "import jax\n"
                "from jaxtyping import Array, Float, jaxtyped\n"
                "from beartype import beartype\n\n"
                "@jax.jit\n"
                "@jaxtyped(typechecker=beartype)\n"
                "def good_step(key: jax.Array, x: Float[Array, 'n']) -> jax.Array:\n"
                "    jax.debug.callback(lambda v: print(v), x)\n"
                "    jax.debug.print('x={}', x)\n"
                "    def _nested_cb(v):\n"
                "        print(v)\n"
                "        return v.item()\n"
                "    jax.debug.callback(_nested_cb, x)\n"
                "    return x + jax.random.normal(key, x.shape)\n\n"
                "@partial(jax.jit, static_argnums=(1,))\n"
                "@jaxtyped(typechecker=beartype)\n"
                "def good_partial(x: Float[Array, 'n'], axis: int) -> Float[Array, 'n']:\n"
                "    return jax.numpy.flip(x, axis=axis)\n\n"
                "@jax.jit\n"
                "def shadowed_param(x, random):\n"
                "    return x + random.normal(x)\n\n"
                "def host_caller(key: jax.Array) -> None:\n"
                "    arr = np.random.normal(size=(4,))\n"
                "    _ = random.random()\n"
                "    out = good_step(key, jax.numpy.asarray(arr))\n"
                "    out.block_until_ready()\n"
                "    print(out[0].item())\n",
                encoding="utf-8",
            )
            (repo / "jax_random_alias.py").write_text(
                "import jax\n"
                "from jax import random\n\n"
                "@jax.jit\n"
                "def sample_with_jax_random(key: jax.Array, x: jax.Array) -> jax.Array:\n"
                "    return x + random.normal(key, x.shape)\n",
                encoding="utf-8",
            )

            res = run_cli(AUDIT_SCRIPT, str(repo), "--json", "--fail-on", "warning")
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["summary"], {"error": 0, "warning": 0, "info": 0})
            self.assertEqual(data["findings"], [])

    def test_syntax_error_and_single_file_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_py = Path(tmp) / "broken.py"
            bad_py.write_text("def broken(:\n    pass\n", encoding="utf-8")
            res = run_cli(AUDIT_SCRIPT, str(bad_py), "--json")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            self.assertEqual(data["files_scanned"], 1)
            self.assertEqual(data["summary"]["error"], 0)
            self.assertEqual(data["findings"][0]["rule_id"], "PARSE-001")

    def test_orbax_experimental_v1_and_api_018_019(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            canonical_py = Path(tmp) / "canonical_orbax.py"
            canonical_py.write_text(
                "from orbax.checkpoint import v1 as ocp\n\n"
                "def save_and_load(path: str, state, abstract_state):\n"
                "    ocp.save(path, state)\n"
                "    return ocp.load(path, abstract_state)\n",
                encoding="utf-8",
            )
            res_canon = run_cli(AUDIT_SCRIPT, str(canonical_py), "--json")
            self.assertEqual(res_canon.returncode, 0, res_canon.stderr)
            canon_data = json.loads(res_canon.stdout)
            self.assertEqual(canon_data["findings"], [])
            self.assertIn("orbax", canon_data["modern_signals"])
            self.assertIn("orbax.checkpoint.v1", canon_data["modern_signals"])
            self.assertNotIn(
                "orbax.checkpoint.experimental.v1", canon_data["modern_signals"]
            )

            exp_py = Path(tmp) / "exp_orbax.py"
            exp_py.write_text(
                "import orbax.checkpoint.experimental.v1 as ocp\n\n"
                "def save_and_load(path: str, state, abstract_state):\n"
                "    ocp.save(path, state)\n"
                "    return ocp.load(path, abstract_state)\n",
                encoding="utf-8",
            )
            res_exp = run_cli(AUDIT_SCRIPT, str(exp_py), "--json")
            self.assertEqual(res_exp.returncode, 0, res_exp.stderr)
            exp_data = json.loads(res_exp.stdout)
            self.assertIn("orbax", exp_data["modern_signals"])
            self.assertIn(
                "orbax.checkpoint.experimental.v1", exp_data["modern_signals"]
            )
            self.assertNotIn("orbax.checkpoint.v1", exp_data["modern_signals"])
            self.assertEqual(
                [(f["rule_id"], f["line"], f["severity"]) for f in exp_data["findings"]],
                [("API-020", 1, "info")],
                exp_data["findings"],
            )

            legacy_py = Path(tmp) / "legacy_orbax.py"
            legacy_py.write_text(
                "import orbax.checkpoint as ocp_v0\n"
                "import orbax.checkpoint.experimental.v1 as ocp_exp\n"
                "from orbax.checkpoint import v1 as ocp_v1\n\n"
                "def run_ckpts(path: str, state, abstract_state):\n"
                "    ocp_exp.save_pytree(path, state)\n"
                "    _ = ocp_v1.load_pytree(path, abstract_state)\n"
                "    mgr = ocp_v0.CheckpointManager(path)\n"
                "    return mgr\n",
                encoding="utf-8",
            )
            res_leg = run_cli(AUDIT_SCRIPT, str(legacy_py), "--json")
            self.assertEqual(res_leg.returncode, 0, res_leg.stderr)
            leg_data = json.loads(res_leg.stdout)
            api_018 = [f for f in leg_data["findings"] if f["rule_id"] == "API-018"]
            api_019 = [f for f in leg_data["findings"] if f["rule_id"] == "API-019"]
            api_020 = [f for f in leg_data["findings"] if f["rule_id"] == "API-020"]
            self.assertEqual([f["line"] for f in api_018], [6, 7], leg_data["findings"])
            self.assertEqual([f["line"] for f in api_019], [8], leg_data["findings"])
            self.assertEqual([f["line"] for f in api_020], [2], leg_data["findings"])
            self.assertTrue(all(f["severity"] == "warning" for f in api_018))
            self.assertTrue(all(f["severity"] == "info" for f in api_019))
            self.assertTrue(all(f["severity"] == "info" for f in api_020))
            self.assertIn("ocp.save", api_018[0]["recommendation"])
            self.assertIn("orbax.checkpoint.v1", api_019[0]["recommendation"])
            self.assertIn("from orbax.checkpoint import v1 as ocp", api_020[0]["recommendation"])

    def test_field_trial_idioms_001_005_006_007(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "birefnet-like"\n'
                'version = "0.1.0"\n'
                "dependencies = [\n"
                '  "jax>=0.12.2",\n'
                '  "jaxtyping>=0.3.11",\n'
                "]\n",
                encoding="utf-8",
            )
            (repo / "types.py").write_text(
                "from jaxtyping import Array, Float\n\n"
                "MaskNHWC = Float[Array, 'batch height width 1']\n",
                encoding="utf-8",
            )
            (repo / "_steps.py").write_text(
                "import numpy as np\n"
                "import jax\n"
                "from flax import nnx\n\n"
                "@nnx.jit\n"
                "def birefnet_train_step(model, batch):\n"
                "    _ = np.asarray([1, 2, 3])\n"
                "    bad_host = np.asarray(batch)\n"
                "    return model(bad_host)\n\n"
                "def evaluate_birefnet(model, eval_loader):\n"
                "    @jax.jit\n"
                "    def _eval_probs_step(m, images):\n"
                "        return m(images)\n"
                "    return [_eval_probs_step(model, b) for b in eval_loader]\n\n"
                "def make_step_factory():\n"
                "    @jax.jit\n"
                "    def _returned_step(x):\n"
                "        return x + 1\n"
                "    return _returned_step\n\n"
                "class CachedRunner:\n"
                "    def __init__(self):\n"
                "        @jax.jit\n"
                "        def _cached_step(x):\n"
                "            return x * 2\n"
                "        self._step = _cached_step\n\n"
                "def test_inline_jit_allowed_in_unit_tests():\n"
                "    @jax.jit\n"
                "    def _helper(x):\n"
                "        return x\n"
                "    return _helper(1)\n",
                encoding="utf-8",
            )
            (repo / "_trainer.py").write_text(
                "import jax\n"
                "from ._steps import birefnet_train_step\n\n"
                "def train_bad(model, batches):\n"
                "    for step, batch in enumerate(batches, start=1):\n"
                "        with jax.profiler.StepTraceAnnotation('train', step_num=step):\n"
                "            metrics = birefnet_train_step(model, batch)\n"
                "        loss_val = float(metrics.total_loss)\n"
                "    return loss_val\n\n"
                "def train_good(model, batches, log_interval_steps: int = 10):\n"
                "    loss_val = 0.0\n"
                "    for step, batch in enumerate(batches, start=1):\n"
                "        metrics = birefnet_train_step(model, batch)\n"
                "        if step % log_interval_steps == 0:\n"
                "            loss_val = float(metrics.total_loss)\n"
                "        maybe = float(metrics.total_loss) if step % 10 == 0 else None\n"
                "        _ = maybe\n"
                "    return loss_val\n\n"
                "def benchmark_step(model, batch):\n"
                "    for _ in range(5):\n"
                "        m = birefnet_train_step(model, batch)\n"
                "        _ = float(m.total_loss)\n",
                encoding="utf-8",
            )

            # Single-file scan on types.py must NOT emit repo-level IDIOM-007
            res_single = run_cli(AUDIT_SCRIPT, str(repo / "types.py"), "--json")
            self.assertEqual(res_single.returncode, 0, res_single.stderr)
            self.assertEqual(json.loads(res_single.stdout)["findings"], [])

            # Full directory scan catches IDIOM-001, IDIOM-005, IDIOM-006, and IDIOM-007
            res = run_cli(AUDIT_SCRIPT, str(repo), "--json")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)
            got = {(f["rule_id"], f["file"], f["line"]): f for f in data["findings"]}
            expected = {
                ("IDIOM-007", "pyproject.toml", 6): "info",
                ("IDIOM-001", "_steps.py", 8): "error",
                ("IDIOM-005", "_steps.py", 12): "warning",
                ("IDIOM-006", "_trainer.py", 8): "info",
            }
            self.assertEqual(set(got.keys()), set(expected.keys()), data["findings"])
            for key, sev in expected.items():
                self.assertEqual(got[key]["severity"], sev)

            # Configuring --jaxtyping-packages clears IDIOM-007
            (repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "birefnet-like"\n'
                'version = "0.1.0"\n'
                "dependencies = [\n"
                '  "jax>=0.12.2",\n'
                '  "jaxtyping>=0.3.11",\n'
                "]\n\n"
                "[tool.pytest.ini_options]\n"
                'addopts = "--jaxtyping-packages=birefnet_jax,beartype.beartype"\n',
                encoding="utf-8",
            )
            res_configured = run_cli(AUDIT_SCRIPT, str(repo), "--json")
            configured_rules = {
                f["rule_id"] for f in json.loads(res_configured.stdout)["findings"]
            }
            self.assertNotIn("IDIOM-007", configured_rules)

    def test_v152_wedetect_field_trial_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "src" / "wedetect_jax" / "eval").mkdir(parents=True)
            (repo / "cpp_pjrt").mkdir(parents=True)
            (repo / "go_runner").mkdir(parents=True)
            (repo / "tests").mkdir(parents=True)

            # 1. Below-floor dependencies (DEPS-005) + partial beartype dependency
            (repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "wedetect-like"\n'
                'version = "0.1.0"\n'
                "dependencies = [\n"
                '  "jax>=0.12.1",\n'
                '  "orbax-checkpoint>=0.11.40",\n'
                '  "grain>=0.2.18",\n'
                '  "beartype>=0.20",\n'
                '  "ai-edge-litert>=2.3.0",\n'
                '  "optax",\n'
                '  "flax ; python_version >= \'3.12\'",\n'
                '  "jaxtyping>=0.3.11",\n'
                "]\n",
                encoding="utf-8",
            )

            # 2. Native runtime manifests (zero findings, populate modern_signals)
            (repo / "cpp_pjrt" / "CMakeLists.txt").write_text(
                "add_executable(runner runner.cpp)\n"
                "target_compile_definitions(runner PRIVATE HAS_PJRT=pjrt_c_api)\n",
                encoding="utf-8",
            )
            (repo / "go_runner" / "go.mod").write_text(
                "module example.com/runner\n"
                "require github.com/gomlx/gopjrt v0.8.0\n",
                encoding="utf-8",
            )
            (repo / "Cargo.toml").write_text(
                "[package]\nname = 'edge-vm'\n[dependencies]\niree-runtime = '3.1'\n",
                encoding="utf-8",
            )

            # 3. Decorated module vs unchecked module + # noqa: F821 (IDIOM-007 & IDIOM-008)
            (repo / "src" / "wedetect_jax" / "postprocess.py").write_text(
                "import jax\n"
                "from beartype import beartype\n"
                "from jaxtyping import Array, Float, jaxtyped\n\n"
                "@jax.jit\n"
                "@jaxtyped(typechecker=beartype)\n"
                "def match_boxes(scores: Float[Array, ' max_dets']) -> Float[Array, ' max_dets']:\n"
                "    return scores\n",
                encoding="utf-8",
            )
            (repo / "src" / "wedetect_jax" / "types.py").write_text(
                "from jaxtyping import Array, Bool, Float\n\n"
                "Scores1D = Float[Array, 'max_dets']  # noqa: F821\n"
                "CleanMask = Bool[Array, ' r_pad']\n"
                "Other = object()  # noqa: F821\n",
                encoding="utf-8",
            )
            # 4. Sibling module with lingering __future__.annotations (IDIOM-004)
            (repo / "src" / "wedetect_jax" / "eval" / "coco_eval.py").write_text(
                "from __future__ import annotations\n"
                "import jax.numpy as jnp\n\n"
                "def summarize(x):\n"
                "    return jnp.mean(x)\n",
                encoding="utf-8",
            )
            # 5. Sharding test without tests/conftest.py jax_num_cpu_devices (IDIOM-009)
            (repo / "tests" / "test_invariants.py").write_text(
                "import jax\n"
                "from jax.sharding import AxisType, NamedSharding, PartitionSpec as P\n\n"
                "def test_spmd_step():\n"
                "    mesh = jax.make_mesh((1,), ('dp',), axis_types=(AxisType.Explicit,))\n"
                "    with jax.set_mesh(mesh):\n"
                "        _ = NamedSharding(mesh, P('dp'))\n",
                encoding="utf-8",
            )

            res = run_cli(AUDIT_SCRIPT, str(repo), "--json")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)

            for sig in ("pjrt_c_api", "iree", "litert"):
                self.assertIn(sig, data["modern_signals"])

            by_key = {(f["rule_id"], f["file"], f["line"]): f for f in data["findings"]}
            expected = {
                ("DEPS-005", "pyproject.toml", 5): "info",   # jax>=0.12.1
                ("DEPS-005", "pyproject.toml", 6): "info",   # orbax-checkpoint>=0.11.40
                ("DEPS-005", "pyproject.toml", 7): "info",   # grain>=0.2.18
                ("DEPS-005", "pyproject.toml", 8): "info",   # beartype>=0.20
                ("DEPS-005", "pyproject.toml", 9): "info",   # ai-edge-litert>=2.3.0
                ("IDIOM-004", "src/wedetect_jax/eval/coco_eval.py", 1): "warning",
                ("IDIOM-007", "src/wedetect_jax/types.py", 1): "info",
                ("IDIOM-008", "src/wedetect_jax/types.py", 3): "info",
                ("IDIOM-009", "tests/test_invariants.py", 5): "warning",
            }
            self.assertEqual(set(by_key.keys()), set(expected.keys()), data["findings"])
            for key, sev in expected.items():
                self.assertEqual(by_key[key]["severity"], sev)

            # Remediation pass: upgrade floors, wire --jaxtyping-packages, drop __future__,
            # use leading-space 1D shape, and add tests/conftest.py jax_num_cpu_devices
            (repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "wedetect-like"\n'
                'version = "0.1.0"\n'
                "dependencies = [\n"
                '  "jax>=0.12.2",\n'
                '  "orbax-checkpoint>=0.12.13",\n'
                '  "grain>=0.2.19",\n'
                '  "beartype>=0.23",\n'
                '  "ai-edge-litert>=2.5.0",\n'
                '  "jaxtyping>=0.3.11",\n'
                "]\n\n"
                "[tool.pytest.ini_options]\n"
                'addopts = "--jaxtyping-packages=wedetect_jax,beartype.beartype"\n',
                encoding="utf-8",
            )
            (repo / "src" / "wedetect_jax" / "types.py").write_text(
                "from jaxtyping import Array, Bool, Float\n\n"
                "Scores1D = Float[Array, ' max_dets']\n"
                "CleanMask = Bool[Array, ' r_pad']\n",
                encoding="utf-8",
            )
            (repo / "src" / "wedetect_jax" / "eval" / "coco_eval.py").write_text(
                "import jax.numpy as jnp\n\n"
                "def summarize(x):\n"
                "    return jnp.mean(x)\n",
                encoding="utf-8",
            )
            (repo / "tests" / "conftest.py").write_text(
                "import jax\n\n"
                'jax.config.update("jax_num_cpu_devices", 4)\n',
                encoding="utf-8",
            )

            res_clean = run_cli(AUDIT_SCRIPT, str(repo), "--json")
            self.assertEqual(res_clean.returncode, 0, res_clean.stderr)
            clean_data = json.loads(res_clean.stdout)
            self.assertEqual(clean_data["findings"], [], clean_data["findings"])

    def test_v160_meta_feedback_fixes_and_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "src" / "meta_pkg").mkdir(parents=True)
            (repo / "cpp_pjrt").mkdir(parents=True)
            (repo / "rust_runner" / "src").mkdir(parents=True)

            # 1. pyproject.toml with "JAX 0.12" in description (line 4), jax>=0.12.1 on line 6,
            #    and [tool.ruff.lint] with "FA" selected + missing "F722" ignore (IDIOM-012)
            (repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "meta-audit-pkg"\n'
                'version = "0.1.0"\n'
                'description = "Complete pure JAX 0.12 stack for native PJRT"\n'
                "dependencies = [\n"
                '  "jax>=0.12.1",\n'
                '  "jaxtyping>=0.3.11",\n'
                '  "beartype>=0.23",\n'
                "]\n"
                "[tool.pytest.ini_options]\n"
                'addopts = "--jaxtyping-packages=meta_pkg,beartype.beartype"\n'
                "[tool.ruff.lint]\n"
                'select = ["E", "F", "FA"]\n'
                'ignore = ["E731"]\n',
                encoding="utf-8",
            )

            # 2. Native C++, CMake, Rust, and Bazel files (zero findings, populate modern_signals)
            cpp_file = repo / "cpp_pjrt" / "runner.cpp"
            cpp_file.write_text(
                "// Native Direct PJRT runner\n"
                '#include "xla/pjrt/c/pjrt_c_api.h"\n'
                "int main() { return 0; }\n",
                encoding="utf-8",
            )
            (repo / "cpp_pjrt" / "CMakeLists.txt").write_text(
                'set(PJRT_INCLUDE_DIR "/opt/xla/include")\n'
                "add_executable(runner runner.cpp)\n",
                encoding="utf-8",
            )
            (repo / "rust_runner" / "src" / "main.rs").write_text(
                "// Rust PJRT wrapper\n"
                "fn main() { let _ = \"pjrt-rs\"; }\n",
                encoding="utf-8",
            )
            (repo / "BUILD.bazel").write_text(
                'cc_binary(name = "edge_vm", deps = ["//iree/runtime:vm", "//litert/cc:model"])\n',
                encoding="utf-8",
            )

            # Verify standalone .cpp scan detects pjrt_c_api from #include with zero findings
            res_cpp = run_cli(AUDIT_SCRIPT, str(cpp_file), "--json")
            self.assertEqual(res_cpp.returncode, 0, res_cpp.stderr)
            cpp_data = json.loads(res_cpp.stdout)
            self.assertEqual(cpp_data["findings"], [])
            self.assertIn("pjrt_c_api", cpp_data["modern_signals"])

            # 3. Extended IDIOM-003 (assert_max_traces above jit) + IDIOM-010 (static float args)
            (repo / "src" / "meta_pkg" / "postprocess.py").write_text(
                "from functools import partial\n"
                "import chex\n"
                "import jax\n"
                "from jaxtyping import Array, Float\n\n"
                "@chex.assert_max_traces(n=1)\n"
                "@jax.jit\n"
                "def bad_trace_guard(x: Float[Array, ' n']) -> Float[Array, ' n']:\n"
                "    return x + 1.0\n\n"
                "@jax.jit\n"
                "@chex.assert_max_traces(n=1)\n"
                "def good_trace_guard(x: Float[Array, ' n']) -> Float[Array, ' n']:\n"
                "    return x + 1.0\n\n"
                '@partial(jax.jit, static_argnames=("obj_thr", "keep_top_k", "match_thr"))\n'
                "def filter_items(\n"
                "    x: jax.Array, obj_thr: float = 0.25, keep_top_k: int = 300, match_thr=0.5\n"
                ") -> jax.Array:\n"
                "    return x[:keep_top_k]\n\n"
                "@partial(jax.jit, static_argnums=(1,))\n"
                "def scale_optional(x: jax.Array, alpha: float | None = None) -> jax.Array:\n"
                "    return x\n",
                encoding="utf-8",
            )

            # 4. IDIOM-011: Grain .batch(...).to_iter_dataset(...) inverted chain
            (repo / "src" / "meta_pkg" / "data_loader.py").write_text(
                "import grain.python as grain\n\n"
                "def make_bad_iter(source):\n"
                "    ds = grain.MapDataset.source(source)\n"
                "    return ds.batch(batch_size=8, drop_remainder=True).to_iter_dataset()\n\n"
                "def make_good_iter(source):\n"
                "    ds = grain.MapDataset.source(source)\n"
                "    return ds.to_iter_dataset().batch(batch_size=8, drop_remainder=True)\n",
                encoding="utf-8",
            )

            # 5. IDIOM-006: Per-loop deduplication + array vs scalar guidance
            (repo / "src" / "meta_pkg" / "eval_runner.py").write_text(
                "import jax\n"
                "import numpy as np\n\n"
                "def eval_batches(model_fn, batches):\n"
                "    forward_jit = jax.jit(model_fn)\n"
                "    out = []\n"
                "    for batch in batches:\n"
                "        boxes, scores, embeds = forward_jit(batch)\n"
                "        b_np = np.asarray(boxes)\n"
                "        s_np = np.asarray(scores)\n"
                "        e_np = np.asarray(embeds)\n"
                "        out.append((b_np, s_np, e_np))\n"
                "    return out\n\n"
                "def train_batches(step_fn, batches):\n"
                "    step_jit = jax.jit(step_fn)\n"
                "    last = 0.0\n"
                "    for batch in batches:\n"
                "        loss, count = step_jit(batch)\n"
                "        last = float(loss)\n"
                "        _ = int(count)\n"
                "    return last\n",
                encoding="utf-8",
            )

            res = run_cli(AUDIT_SCRIPT, str(repo), "--json")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)

            for sig in ("pjrt_c_api", "iree", "litert", "grain", "chex", "jaxtyping"):
                self.assertIn(sig, data["modern_signals"])

            # Verify DEPS-005 anchors on dependency line 6 (never description line 4)
            deps_005 = [f for f in data["findings"] if f["rule_id"] == "DEPS-005"]
            self.assertEqual(len(deps_005), 1, deps_005)
            self.assertEqual((deps_005[0]["file"], deps_005[0]["line"]), ("pyproject.toml", 6))

            # Verify IDIOM-003 flags outer @chex.assert_max_traces only once (line 6)
            idiom_003 = [f for f in data["findings"] if f["rule_id"] == "IDIOM-003"]
            self.assertEqual(
                [(f["file"], f["line"], f["severity"]) for f in idiom_003],
                [("src/meta_pkg/postprocess.py", 6, "warning")],
            )

            # Verify IDIOM-010 flags obj_thr, match_thr (line 16), and alpha (line 22), skipping keep_top_k
            idiom_010 = [f for f in data["findings"] if f["rule_id"] == "IDIOM-010"]
            self.assertEqual(
                [(f["line"], f["match"], f["severity"]) for f in idiom_010],
                [
                    (16, "static float arg(s) in def filter_items: obj_thr, match_thr", "warning"),
                    (22, "static float arg(s) in def scale_optional: alpha", "warning"),
                ],
            )

            # Verify IDIOM-011 flags only ds.batch(...).to_iter_dataset() on line 5
            idiom_011 = [f for f in data["findings"] if f["rule_id"] == "IDIOM-011"]
            self.assertEqual(
                [(f["file"], f["line"], f["severity"]) for f in idiom_011],
                [("src/meta_pkg/data_loader.py", 5, "info")],
            )

            # Verify IDIOM-006 emits 1 finding per loop with distinct array vs scalar guidance
            idiom_006 = [f for f in data["findings"] if f["rule_id"] == "IDIOM-006"]
            self.assertEqual(len(idiom_006), 2, idiom_006)
            eval_hit, train_hit = sorted(idiom_006, key=lambda f: f["line"])
            self.assertEqual(eval_hit["line"], 9)
            self.assertIn("(+2 more in loop)", eval_hit["match"])
            self.assertIn("1-step async prefetch", eval_hit["recommendation"])
            self.assertEqual(train_hit["line"], 20)
            self.assertIn("(+1 more in loop)", train_hit["match"])
            self.assertIn("log_interval_steps", train_hit["recommendation"])

            # Verify IDIOM-012 flags "FA" as warning first
            idiom_012 = [f for f in data["findings"] if f["rule_id"] == "IDIOM-012"]
            self.assertEqual(
                [(f["severity"], "FA" in f["match"]) for f in idiom_012],
                [("warning", True)],
                idiom_012,
            )

            # Removing "FA" while still missing "F722" ignore downgrades IDIOM-012 to info
            (repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "meta-audit-pkg"\n'
                'version = "0.1.0"\n'
                'description = "Complete pure JAX 0.12 stack for native PJRT"\n'
                "dependencies = [\n"
                '  "jax>=0.12.2",\n'
                '  "jaxtyping>=0.3.11",\n'
                '  "beartype>=0.23",\n'
                "]\n"
                "[tool.pytest.ini_options]\n"
                'addopts = "--jaxtyping-packages=meta_pkg,beartype.beartype"\n'
                "[tool.ruff.lint]\n"
                'select = ["E", "F", "I", "UP", "B"]\n'
                'ignore = ["E731"]\n',
                encoding="utf-8",
            )
            res_no_f722 = run_cli(AUDIT_SCRIPT, str(repo), "--json")
            self.assertEqual(res_no_f722.returncode, 0, res_no_f722.stderr)
            idiom_012_info = [
                f
                for f in json.loads(res_no_f722.stdout)["findings"]
                if f["rule_id"] == "IDIOM-012"
            ]
            self.assertEqual(
                [(f["severity"], "F722" in f["match"]) for f in idiom_012_info],
                [("info", True)],
                idiom_012_info,
            )

            # Adding "F722" to ignore clears IDIOM-012 completely (alongside DEPS-005)
            (repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "meta-audit-pkg"\n'
                'version = "0.1.0"\n'
                'description = "Complete pure JAX 0.12 stack for native PJRT"\n'
                "dependencies = [\n"
                '  "jax>=0.12.2",\n'
                '  "jaxtyping>=0.3.11",\n'
                '  "beartype>=0.23",\n'
                "]\n"
                "[tool.pytest.ini_options]\n"
                'addopts = "--jaxtyping-packages=meta_pkg,beartype.beartype"\n'
                "[tool.ruff.lint]\n"
                'select = ["E", "F", "I", "UP", "B"]\n'
                'ignore = ["F722", "E731", "E741"]\n',
                encoding="utf-8",
            )
            res_fixed = run_cli(AUDIT_SCRIPT, str(repo), "--json")
            self.assertEqual(res_fixed.returncode, 0, res_fixed.stderr)
            fixed_rules = {f["rule_id"] for f in json.loads(res_fixed.stdout)["findings"]}
            self.assertNotIn("DEPS-005", fixed_rules)
            self.assertNotIn("IDIOM-012", fixed_rules)

    def test_r3_deps_002_005_006_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. DEPS-002 retired/unmanaged packages (manifests + Python imports) and DEPS-005 ml-dtypes
            repo = Path(tmp) / "deps_checks"
            repo.mkdir()
            (repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "r3-deps-audit"\n'
                'version = "0.1.0"\n'
                "dependencies = [\n"
                '  "jax>=0.12.2",\n'
                '  "tpu-raiden-jax>=0.1.0",\n'
                '  "ai-edge-torch>=0.7.0",\n'
                '  "ml-dtypes<0.7.0",\n'
                "]\n",
                encoding="utf-8",
            )
            (repo / "requirements-extra.txt").write_text(
                "tpu-raiden-torch>=0.1.0\nml_dtypes>=0.5.0\n",
                encoding="utf-8",
            )
            (repo / "imports.py").write_text(
                "import tpu_raiden_jax\n"
                "from tpu_raiden_torch import sync\n"
                "import ai_edge_torch\n",
                encoding="utf-8",
            )
            res = run_cli(AUDIT_SCRIPT, str(repo), "--json")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)

            deps_002 = [f for f in data["findings"] if f["rule_id"] == "DEPS-002"]
            self.assertEqual(len(deps_002), 6, deps_002)
            self.assertTrue(all(f["severity"] == "error" for f in deps_002))
            deps_002_matches = " | ".join(f["match"] for f in deps_002)
            for token in (
                "tpu-raiden-jax",
                "tpu-raiden-torch",
                "ai-edge-torch",
                "tpu_raiden_jax",
                "tpu_raiden_torch",
                "ai_edge_torch",
            ):
                self.assertIn(token, deps_002_matches)
            self.assertIn("tpu-sync-jax", deps_002[0]["recommendation"])
            self.assertIn("litert-torch", deps_002[0]["recommendation"])

            deps_005 = [f for f in data["findings"] if f["rule_id"] == "DEPS-005"]
            self.assertEqual(len(deps_005), 2, deps_005)
            self.assertTrue(all(f["severity"] == "info" for f in deps_005))
            self.assertIn("ml-dtypes>=0.7.0", deps_005[0]["recommendation"])
            self.assertIn("eigh", deps_005[0]["recommendation"])
            self.assertIn(">256 rows", deps_005[0]["recommendation"])

            # 2. DEPS-006 positive: jax>=0.12.2 without scipy + runtime scipy / sparse.linalg
            scipy_missing = Path(tmp) / "scipy_missing"
            scipy_missing.mkdir()
            (scipy_missing / "pyproject.toml").write_text(
                "[project]\n"
                'name = "scipy-missing"\n'
                'version = "0.1.0"\n'
                'dependencies = ["jax>=0.12.2", "ml-dtypes>=0.7.0"]\n',
                encoding="utf-8",
            )
            (scipy_missing / "solver.py").write_text(
                "import scipy\n"
                "from scipy import linalg\n"
                "import jax.experimental.sparse.linalg\n"
                "from jax.experimental.sparse import linalg as sp_linalg\n"
                "from jax.experimental import sparse\n\n"
                "def solve(mat, vec):\n"
                "    _ = sparse.linalg.cg(mat, vec)\n"
                "    return sp_linalg.cg(mat, vec)\n",
                encoding="utf-8",
            )
            res_006 = run_cli(AUDIT_SCRIPT, str(scipy_missing), "--json")
            self.assertEqual(res_006.returncode, 0, res_006.stderr)
            data_006 = json.loads(res_006.stdout)
            deps_006 = [f for f in data_006["findings"] if f["rule_id"] == "DEPS-006"]
            self.assertEqual(
                [f["line"] for f in deps_006],
                [1, 2, 3, 4, 8, 9],
                data_006["findings"],
            )
            self.assertTrue(all(f["severity"] == "warning" for f in deps_006))

            # 3. DEPS-006 negative: scipy declared -> 0 findings
            scipy_declared = Path(tmp) / "scipy_declared"
            scipy_declared.mkdir()
            (scipy_declared / "pyproject.toml").write_text(
                "[project]\n"
                'name = "scipy-ok"\n'
                'version = "0.1.0"\n'
                'dependencies = ["jax>=0.12.2", "scipy>=1.14", "ml-dtypes>=0.7.0"]\n',
                encoding="utf-8",
            )
            (scipy_declared / "solver.py").write_text(
                "import scipy\nfrom jax.experimental.sparse import linalg\n",
                encoding="utf-8",
            )
            res_ok = run_cli(AUDIT_SCRIPT, str(scipy_declared), "--json")
            self.assertEqual(json.loads(res_ok.stdout)["findings"], [])

            # 4. DEPS-006 negative: jax.scipy.special & TYPE_CHECKING scipy without scipy dep -> 0
            jax_scipy_only = Path(tmp) / "jax_scipy_only"
            jax_scipy_only.mkdir()
            (jax_scipy_only / "pyproject.toml").write_text(
                "[project]\n"
                'name = "jax-scipy-ok"\n'
                'version = "0.1.0"\n'
                'dependencies = ["jax>=0.12.2"]\n',
                encoding="utf-8",
            )
            (jax_scipy_only / "ops.py").write_text(
                "from typing import TYPE_CHECKING\n"
                "import jax.scipy.special as jsp\n\n"
                "if TYPE_CHECKING:\n"
                "    import scipy\n"
                "    from jax.experimental.sparse import linalg\n\n"
                "def fn(x):\n"
                "    return jsp.erf(x)\n",
                encoding="utf-8",
            )
            res_jsp = run_cli(AUDIT_SCRIPT, str(jax_scipy_only), "--json")
            self.assertEqual(json.loads(res_jsp.stdout)["findings"], [])

            # 5. DEPS-006 PEP 440 cap checks (~= and == wildcard vs capped < 0.12.2)
            for idx, jax_spec in enumerate(
                ("jax~=0.12.0", "jax~=0.12.1", "jax==0.12.*")
            ):
                modern_jax = Path(tmp) / f"modern_spec_{idx}"
                modern_jax.mkdir()
                (modern_jax / "requirements.txt").write_text(
                    f"{jax_spec}\n", encoding="utf-8"
                )
                (modern_jax / "use_scipy.py").write_text(
                    "import scipy\n", encoding="utf-8"
                )
                res_mod = run_cli(AUDIT_SCRIPT, str(modern_jax), "--json")
                self.assertEqual(res_mod.returncode, 0, res_mod.stderr)
                mod_006 = [
                    f
                    for f in json.loads(res_mod.stdout)["findings"]
                    if f["rule_id"] == "DEPS-006"
                ]
                self.assertEqual(len(mod_006), 1, (jax_spec, mod_006))
                self.assertEqual(mod_006[0]["severity"], "warning")

            for idx, jax_spec in enumerate(
                (
                    "jax<0.12.2",
                    "jax==0.8.0",
                    "jax~=0.11.0",
                    "jax~=0.12.1.0",
                    "jax==0.11.*",
                )
            ):
                legacy_jax = Path(tmp) / f"legacy_spec_{idx}"
                legacy_jax.mkdir()
                (legacy_jax / "requirements.txt").write_text(
                    f"{jax_spec}\n", encoding="utf-8"
                )
                (legacy_jax / "use_scipy.py").write_text(
                    "import scipy\n", encoding="utf-8"
                )
                res_leg = run_cli(AUDIT_SCRIPT, str(legacy_jax), "--json")
                self.assertEqual(res_leg.returncode, 0, res_leg.stderr)
                leg_rules = [
                    f["rule_id"] for f in json.loads(res_leg.stdout)["findings"]
                ]
                self.assertNotIn("DEPS-006", leg_rules, (jax_spec, leg_rules))

    def test_r3_api_003_exclusion_021_022_and_static_jaxtyping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. API-003 exclusion for jax.experimental.pallas.ops, plus API-021 and API-022
            mod_py = Path(tmp) / "jax_0122_checks.py"
            mod_py.write_text(
                "import jax\n"
                "import jax.numpy as jnp\n"
                "from jax.experimental import pallas as pl_exp\n"
                "from jax.experimental.pallas import ops as pl_ops\n"
                "import jax.experimental.pallas.ops.tpu.splash_attention as splash\n"
                "from jaxtyping import Array, Float\n\n"
                "def pallas_and_qr(a, b):\n"
                "    _ = (pl_exp.pallas_call, pl_ops, splash)\n"
                "    q1 = jnp.linalg.qr(a, mode='full')\n"
                "    q2 = jnp.linalg.qr(a, 'full')\n"
                "    q_ok = jnp.linalg.qr(a, mode='reduced')\n"
                "    corr_ok = jnp.correlate(a, b, mode='full')\n"
                "    return q1, q2, q_ok, corr_ok\n\n"
                "def dot_checks(\n"
                "    a: Float[Array, 'b 2*k d'],\n"
                "    b: Float[Array, 'b d m'],\n"
                "    x: Float[Array, 'm k'],\n"
                "    w: Float[Array, 'k n'],\n"
                "    u,\n"
                "    v,\n"
                "):\n"
                "    bad1 = jnp.dot(a, b)\n"
                "    bad2 = jnp.dot(a=x, b=b)\n"
                "    bad3 = jnp.dot(jnp.ones((2, 3, 4)), jnp.zeros(shape=[2, 4, 5]))\n"
                "    r = u.reshape(2, 3, 4)\n"
                "    bad4 = jnp.dot(x, r)\n"
                "    r = jnp.ones((2, 3))\n"
                "    ok_reassigned = jnp.dot(x, r)\n"
                "    ok_2d = jnp.dot(x, w)\n"
                "    ok_unknown = jnp.dot(u, v)\n"
                "    return bad1, bad2, bad3, bad4, ok_reassigned, ok_2d, ok_unknown\n",
                encoding="utf-8",
            )
            res = run_cli(AUDIT_SCRIPT, str(mod_py), "--json")
            self.assertEqual(res.returncode, 0, res.stderr)
            data = json.loads(res.stdout)

            api_003 = [f for f in data["findings"] if f["rule_id"] == "API-003"]
            self.assertEqual(
                [(f["line"], f["severity"]) for f in api_003],
                [(3, "warning"), (9, "warning")],
                api_003,
            )

            api_021 = [f for f in data["findings"] if f["rule_id"] == "API-021"]
            self.assertEqual(
                [(f["line"], f["severity"]) for f in api_021],
                [(10, "warning"), (11, "warning")],
                api_021,
            )

            api_022 = [f for f in data["findings"] if f["rule_id"] == "API-022"]
            self.assertEqual(
                [(f["line"], f["severity"]) for f in api_022],
                [(24, "warning"), (25, "warning"), (26, "warning"), (28, "warning")],
                api_022,
            )

            # 2. Pure pallas.ops file emits zero findings
            ops_only_py = Path(tmp) / "pallas_ops_only.py"
            ops_only_py.write_text(
                "from jax.experimental.pallas import ops\n"
                "import jax.experimental.pallas.ops.tpu.splash_attention as sa\n"
                "_ = (ops, sa)\n",
                encoding="utf-8",
            )
            res_ops = run_cli(AUDIT_SCRIPT, str(ops_only_py), "--json")
            self.assertEqual(json.loads(res_ops.stdout)["findings"], [])

            # 3. shape_extensions.static_jaxtyping activates jaxtyping (0 IDIOM-007)
            static_ok_repo = Path(tmp) / "static_jt_ok"
            static_ok_repo.mkdir()
            (static_ok_repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "static-jt-ok"\n'
                'version = "0.1.0"\n'
                'dependencies = ["jax>=0.12.2", "jaxtyping>=0.3.11", "pyrefly-shape-extensions>=1.5.3"]\n',
                encoding="utf-8",
            )
            (static_ok_repo / "model.py").write_text(
                "from jaxtyping import Array, Float\n"
                "from shape_extensions import static_jaxtyping\n\n"
                "@static_jaxtyping\n"
                "def step(x: Float[Array, 'b d']) -> Float[Array, 'b d']:\n"
                "    return x\n",
                encoding="utf-8",
            )
            res_static_ok = run_cli(AUDIT_SCRIPT, str(static_ok_repo), "--json")
            static_ok_data = json.loads(res_static_ok.stdout)
            self.assertEqual(static_ok_data["findings"], [])
            self.assertIn("pyrefly", static_ok_data["modern_signals"])

            # 4. Invalid jaxtyping.static_jaxtyping variants emit IDIOM-007 (warning)
            invalid_jt_py = Path(tmp) / "invalid_static_jt.py"
            invalid_jt_py.write_text(
                "import jaxtyping\n"
                "import jaxtyping as jt\n"
                "from jaxtyping import static_jaxtyping\n\n"
                "@jaxtyping.static_jaxtyping\n"
                "def f1(x):\n"
                "    return x\n\n"
                "@jt.static_jaxtyping\n"
                "def f2(x):\n"
                "    return x\n\n"
                "@static_jaxtyping\n"
                "def f3(x):\n"
                "    return x\n",
                encoding="utf-8",
            )
            res_inv = run_cli(AUDIT_SCRIPT, str(invalid_jt_py), "--json")
            inv_findings = json.loads(res_inv.stdout)["findings"]
            self.assertEqual(
                [(f["rule_id"], f["line"], f["severity"]) for f in inv_findings],
                [
                    ("IDIOM-007", 3, "warning"),
                    ("IDIOM-007", 5, "warning"),
                    ("IDIOM-007", 9, "warning"),
                ],
                inv_findings,
            )
            self.assertTrue(
                all("shape_extensions" in f["recommendation"] for f in inv_findings)
            )

    def test_v180_ecosystem_audit_rules_and_signals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. DEPS-002 (aqtp/aqt, xpk, ai-edge-quantizer, torchprime, ai-edge-jax) & API-023 (warp.jax_experimental)
            eol_repo = Path(tmp) / "eol_and_warp"
            eol_repo.mkdir()
            (eol_repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "eol-v180"\n'
                'version = "0.1.0"\n'
                "dependencies = [\n"
                '  "jax>=0.12.2",\n'
                '  "ml-dtypes>=0.7.0",\n'
                '  "aqtp>=0.9.0",\n'
                '  "xpk>=1.16.0",\n'
                '  "ai-edge-quantizer>=0.10.0",\n'
                '  "torchprime",\n'
                '  "ai-edge-jax",\n'
                "]\n",
                encoding="utf-8",
            )
            (eol_repo / "legacy_ops.py").write_text(
                "import aqt\n"
                "import ai_edge_jax\n"
                "import warp as wp\n"
                "from warp import jax_experimental\n\n"
                "def bad_warp(k):\n"
                "    _ = jax_experimental\n"
                "    return wp.jax_experimental.jax_kernel(k)\n",
                encoding="utf-8",
            )
            res_eol = run_cli(AUDIT_SCRIPT, str(eol_repo), "--json")
            self.assertEqual(res_eol.returncode, 0, res_eol.stderr)
            data_eol = json.loads(res_eol.stdout)
            self.assertNotIn("litert", data_eol["modern_signals"])

            deps_002 = [f for f in data_eol["findings"] if f["rule_id"] == "DEPS-002"]
            self.assertEqual(len(deps_002), 7, deps_002)
            self.assertTrue(all(f["severity"] == "error" for f in deps_002))

            api_023 = [f for f in data_eol["findings"] if f["rule_id"] == "API-023"]
            self.assertGreaterEqual(len(api_023), 2, api_023)
            self.assertTrue(all(f["severity"] == "error" for f in api_023))
            self.assertIn("warp.jax_kernel", api_023[0]["recommendation"])

            # 2. Archived research packages (DEPS-003 INFO) + jax2tf LiteRT OSS bridge (API-007 INFO) pass --fail-on warning
            info_repo = Path(tmp) / "archived_and_litert_bridge"
            info_repo.mkdir()
            (info_repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "info-only"\n'
                'version = "0.1.0"\n'
                "dependencies = [\n"
                '  "jax>=0.12.2",\n'
                '  "ml-dtypes>=0.7.0",\n'
                '  "penzai==0.2.5",\n'
                '  "jraph",\n'
                '  "tree-math",\n'
                '  "neural-tangents",\n'
                '  "jax-cfd",\n'
                "]\n",
                encoding="utf-8",
            )
            (info_repo / "bridge.py").write_text(
                "import penzai\n"
                "import tree_math\n"
                "import jax_cfd\n"
                "from jax.experimental import jax2tf\n\n"
                "def to_tf(fn):\n"
                "    return jax2tf.convert(fn, with_gradient=False)\n",
                encoding="utf-8",
            )
            res_info = run_cli(
                AUDIT_SCRIPT, str(info_repo), "--json", "--fail-on", "warning"
            )
            self.assertEqual(res_info.returncode, 0, res_info.stdout + res_info.stderr)
            data_info = json.loads(res_info.stdout)
            deps_003 = [f for f in data_info["findings"] if f["rule_id"] == "DEPS-003"]
            api_007 = [f for f in data_info["findings"] if f["rule_id"] == "API-007"]
            self.assertEqual(len(deps_003), 8, deps_003)
            self.assertTrue(all(f["severity"] == "info" for f in deps_003))
            self.assertIn("treescope", deps_003[0]["recommendation"])
            self.assertGreaterEqual(len(api_007), 1, api_007)
            self.assertTrue(all(f["severity"] == "info" for f in api_007))
            self.assertIn("TFLiteConverter", api_007[0]["recommendation"])

            # 3. Modern v1.8.0 ecosystem packages & symbols emit 0 findings and populate modern_signals
            mod_repo = Path(tmp) / "modern_v180"
            mod_repo.mkdir()
            (mod_repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "modern-v180"\n'
                'version = "0.1.0"\n'
                "dependencies = [\n"
                '  "jax>=0.12.2",\n'
                '  "ml-dtypes>=0.7.0",\n'
                '  "google-metrax>=0.2.4",\n'
                '  "treescope>=0.1.11",\n'
                '  "jax-tpu-embedding>=0.2.0",\n'
                '  "ml-goodput-measurement>=0.3.0",\n'
                '  "google-cloud-mldiagnostics>=1.0.14",\n'
                '  "transformer-engine-jax>=2.22.0",\n'
                '  "warp-lang>=1.20.1",\n'
                '  "keras-hub>=0.34.1",\n'
                '  "litert-quantizer>=0.13.0",\n'
                '  "litert-cli>=0.4.0",\n'
                "]\n",
                encoding="utf-8",
            )
            (mod_repo / "stack.py").write_text(
                "import metrax.nnx as mnnx\n"
                "import treescope\n"
                "import jax_tpu_embedding\n"
                "from ml_goodput_measurement import goodput\n"
                "import google.cloud.mldiagnostics as mldiag\n"
                "import transformer_engine.jax as te\n"
                "import warp as wp\n"
                "import keras_hub\n"
                "import litert_quantizer\n\n"
                "def bind_kernel(k):\n"
                "    _ = (mnnx, treescope, jax_tpu_embedding, goodput, mldiag, te, keras_hub, litert_quantizer)\n"
                "    return wp.jax_kernel(k)\n",
                encoding="utf-8",
            )
            res_mod = run_cli(AUDIT_SCRIPT, str(mod_repo), "--json")
            self.assertEqual(res_mod.returncode, 0, res_mod.stderr)
            data_mod = json.loads(res_mod.stdout)
            self.assertEqual(data_mod["findings"], [])
            for expected_sig in (
                "metrax",
                "treescope",
                "jax_tpu_embedding",
                "goodput",
                "mldiagnostics",
                "transformer_engine",
                "warp",
                "keras_hub",
                "litert",
            ):
                self.assertIn(expected_sig, data_mod["modern_signals"])

    def test_v190_irodori_field_trial_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. PyPI flax==0.12.12 paired with jax==0.12.1 emits 0 DEPS-005 / DEPS-007 findings,
            #    ignores Rust target/ & .pytest_cache/, and extracts jax.ffi from .cu + make_single_device_sharding
            clean_repo = Path(tmp) / "flax_01212_lock"
            (clean_repo / "native").mkdir(parents=True)
            (clean_repo / "target" / "debug" / "build").mkdir(parents=True)
            (clean_repo / ".pytest_cache").mkdir(parents=True)
            (clean_repo / "tests").mkdir(parents=True)
            (clean_repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "irodori-like"\n'
                'version = "0.1.0"\n'
                "dependencies = [\n"
                '  "jax[cuda13]==0.12.1",\n'
                '  "jaxlib==0.12.1",\n'
                '  "flax==0.12.12",\n'
                '  "optax>=0.2.9",\n'
                '  "orbax-checkpoint>=0.12.13",\n'
                '  "grain>=0.2.19",\n'
                '  "qwix>=0.1.10",\n'
                "]\n",
                encoding="utf-8",
            )
            (clean_repo / "target" / "debug" / "build" / "gen.py").write_text(
                "import jaxopt\n",
                encoding="utf-8",
            )
            (clean_repo / ".pytest_cache" / "stale.py").write_text(
                "import pytype\n",
                encoding="utf-8",
            )
            (clean_repo / "native" / "kernels.cu").write_text(
                '#include "xla/ffi/api/ffi.h"\n'
                "XLA_FFI_DEFINE_HANDLER_SYMBOL(MyOp, Impl, ffi::Ffi::Bind());\n",
                encoding="utf-8",
            )
            (clean_repo / "placement.py").write_text(
                "import jax\n"
                "from jax.sharding import is_single_device_sharding, make_single_device_sharding\n\n"
                "def put_dev0(x):\n"
                "    sh = make_single_device_sharding(jax.devices()[0])\n"
                "    assert is_single_device_sharding(sh)\n"
                "    return jax.device_put(x, sh)\n",
                encoding="utf-8",
            )
            (clean_repo / "tests" / "test_clean.py").write_text(
                "import pytest\n\n"
                "def test_properly_skipped(tmp_path):\n"
                "    def _helper(v):\n"
                "        if v < 0:\n"
                "            return\n"
                "    _helper(-1)\n"
                "    if not (tmp_path / 'weights.safetensors').is_file():\n"
                "        pytest.skip('weights not cached')\n",
                encoding="utf-8",
            )
            res_clean = run_cli(AUDIT_SCRIPT, str(clean_repo), "--json")
            self.assertEqual(res_clean.returncode, 0, res_clean.stderr)
            data_clean = json.loads(res_clean.stdout)
            self.assertEqual(data_clean["findings"], [], data_clean["findings"])
            self.assertIn("jax.ffi", data_clean["modern_signals"])
            self.assertIn("make_single_device_sharding", data_clean["modern_signals"])

            # 2. DEPS-007 (flax==0.12.12 + jax>=0.12.2), API-024 (SingleDeviceSharding),
            #    IDIOM-006 (jax.device_get in loop), and IDIOM-013 (silent test returns + ephemeral brain path)
            bad_repo = Path(tmp) / "field_trial_issues"
            (bad_repo / "tests").mkdir(parents=True)
            (bad_repo / "pyproject.toml").write_text(
                "[project]\n"
                'name = "broken-combo"\n'
                'version = "0.1.0"\n'
                "dependencies = [\n"
                '  "jax>=0.12.2",\n'
                '  "flax==0.12.12",\n'
                "]\n",
                encoding="utf-8",
            )
            (bad_repo / "eval_loop.py").write_text(
                "import jax\n"
                "from jax.sharding import SingleDeviceSharding\n\n"
                "@jax.jit\n"
                "def eval_step(x):\n"
                "    return {'loss': x * 2.0}\n\n"
                "def run_eval(batches):\n"
                "    _ = SingleDeviceSharding(jax.devices()[0])\n"
                "    total = 0.0\n"
                "    for b in batches:\n"
                "        m = eval_step(b)\n"
                "        host_m = jax.device_get(m)\n"
                "        total += float(host_m['loss'])\n"
                "    return total\n",
                encoding="utf-8",
            )
            (bad_repo / "tests" / "test_mirage.py").write_text(
                "from pathlib import Path\n\n"
                "UPSTREAM = Path('/home/dev/.gemini/antigravity/brain/1234/scratch/Irodori-TTS')\n\n"
                "def test_pytorch_parity():\n"
                "    if not UPSTREAM.is_dir():\n"
                "        return\n"
                "    try:\n"
                "        import torch  # noqa: F401\n"
                "    except ImportError:\n"
                "        return\n"
                "    assert True\n",
                encoding="utf-8",
            )
            res_bad = run_cli(AUDIT_SCRIPT, str(bad_repo), "--json")
            self.assertEqual(res_bad.returncode, 0, res_bad.stderr)
            data_bad = json.loads(res_bad.stdout)
            findings = data_bad["findings"]

            deps_007 = [f for f in findings if f["rule_id"] == "DEPS-007"]
            self.assertEqual(len(deps_007), 1, deps_007)
            self.assertEqual(deps_007[0]["severity"], "warning")
            self.assertIn("_registry", deps_007[0]["recommendation"])

            api_024 = [f for f in findings if f["rule_id"] == "API-024"]
            self.assertEqual(len(api_024), 2, api_024)
            self.assertTrue(all(f["severity"] == "info" for f in api_024))
            self.assertIn("make_single_device_sharding", api_024[0]["recommendation"])

            idiom_006 = [f for f in findings if f["rule_id"] == "IDIOM-006"]
            self.assertEqual(len(idiom_006), 1, idiom_006)
            self.assertIn("jax.device_get", idiom_006[0]["match"])

            idiom_013 = [f for f in findings if f["rule_id"] == "IDIOM-013"]
            self.assertEqual(len(idiom_013), 3, idiom_013)
            self.assertTrue(all(f["severity"] == "warning" for f in idiom_013))
            matches_013 = " | ".join(f["match"] for f in idiom_013)
            self.assertIn("hardcoded ephemeral agent path", matches_013)
            self.assertIn("if not UPSTREAM.is_dir(): return", matches_013)
            self.assertIn("except ImportError: return", matches_013)


def _make_mock_http_response(
    body: bytes, content_type: str = "application/json", charset: str = "utf-8"
) -> mock.MagicMock:
    """Create a context-manager mock compatible with urllib.request.urlopen."""
    headers = mock.MagicMock()
    headers.get_content_charset.return_value = charset
    headers.get.side_effect = lambda key, default="": (
        content_type if key.lower() == "content-type" else default
    )
    resp = mock.MagicMock()
    resp.headers = headers
    resp.read.return_value = body
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


class TestFetchJaxDocs(unittest.TestCase):
    def test_help_flag(self) -> None:
        res = run_cli(FETCH_SCRIPT, "--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--list", res.stdout)
        self.assertIn("--source", res.stdout)
        self.assertIn("--changelog", res.stdout)
        self.assertIn("--pypi", res.stdout)
        self.assertIn("--dry-run", res.stdout)

    def test_catalog_invariants_and_all_dry_runs(self) -> None:
        res_text = run_cli(FETCH_SCRIPT, "--list")
        self.assertEqual(res_text.returncode, 0, res_text.stderr)

        res_json = run_cli(FETCH_SCRIPT, "--list", "--json")
        self.assertEqual(res_json.returncode, 0, res_json.stderr)
        catalog = json.loads(res_json.stdout)
        self.assertEqual(
            set(catalog.keys()), {"sources", "changelogs", "pypi_template"}
        )

        sources = catalog["sources"]
        changelogs = catalog["changelogs"]
        self.assertGreaterEqual(len(sources), 37)
        self.assertGreater(len(changelogs), 0)
        for new_key in (
            "xla-serving-docs",
            "vllm-jax-docs",
            "tpu-inference-readme",
            "torchtpu-docs",
            "jaxtyping-faq",
            "tpu-codesign-guide",
            "tpu-recipes-readme",
            "gpu-recipes-readme",
            "transformer-engine-readme",
            "warp-jax-docs",
            "metrax-readme",
            "litert-jax-overview",
        ):
            self.assertIn(new_key, sources)

        seen_source_urls: set[str] = set()
        for key, entry in sources.items():
            self.assertEqual(entry.get("key"), key)
            self.assertTrue(entry.get("category", "").strip(), f"Empty category: {key}")
            self.assertTrue(
                entry.get("description", "").strip(), f"Empty description: {key}"
            )
            url = entry.get("url", "")
            self.assertTrue(url.startswith("https://"), f"Non-HTTPS URL for {key}: {url}")
            self.assertNotIn(url, seen_source_urls, f"Duplicate source URL: {url}")
            seen_source_urls.add(url)
            self.assertIn(key, res_text.stdout)

            dry = run_cli(FETCH_SCRIPT, "--source", key, "--dry-run")
            self.assertEqual(dry.returncode, 0, f"{key}: {dry.stderr}")
            self.assertIn(url, dry.stdout)

        for key, entry in changelogs.items():
            self.assertEqual(entry.get("key"), key)
            self.assertTrue(entry.get("repo", "").strip(), f"Empty repo: {key}")
            self.assertTrue(
                entry.get("description", "").strip(), f"Empty description: {key}"
            )
            url = entry.get("url", "")
            self.assertTrue(url.startswith("https://"), f"Non-HTTPS URL for {key}: {url}")
            for fb in entry.get("fallback_urls", []):
                self.assertTrue(
                    fb.startswith("https://"), f"Non-HTTPS fallback URL for {key}: {fb}"
                )
            self.assertIn(key, res_text.stdout)

            dry = run_cli(FETCH_SCRIPT, "--changelog", key, "--dry-run")
            self.assertEqual(dry.returncode, 0, f"{key}: {dry.stderr}")
            self.assertIn(url, dry.stdout)

        pypi_dry = run_cli(FETCH_SCRIPT, "--pypi", "jax", "--dry-run")
        self.assertEqual(pypi_dry.returncode, 0, pypi_dry.stderr)
        self.assertIn("https://pypi.org/pypi/jax/json", pypi_dry.stdout)

        frozen_dry = run_cli(FETCH_SCRIPT, "--pypi", "jax-ai-stack", "--dry-run")
        self.assertEqual(frozen_dry.returncode, 0, frozen_dry.stderr)
        self.assertIn("WARNING:", frozen_dry.stdout)

    def test_doc_freshness_cross_reference_contract(self) -> None:
        mod = load_fetch_jax_docs_module()
        doc_text = DOC_FRESHNESS_MD.read_text(encoding="utf-8")
        for key in mod.DOCS_SOURCES:
            self.assertIn(
                key,
                doc_text,
                f"DOCS_SOURCES key '{key}' missing from {DOC_FRESHNESS_MD.name}",
            )
        for key in mod.CHANGELOG_SOURCES:
            self.assertIn(
                key,
                doc_text,
                f"CHANGELOG_SOURCES key '{key}' missing from {DOC_FRESHNESS_MD.name}",
            )

    def test_html_stripping_and_markdown_passthrough(self) -> None:
        mod = load_fetch_jax_docs_module()
        sample_html = (
            "<!doctype html><html><head>"
            "<style>.hidden { display: none; }</style>"
            "<script>window.__secret = 'drop_me';</script>"
            "</head><body>"
            "<h1>JAX 2026 Guide</h1>"
            "<p>Use <code>jax.jit</code> and Shardy.</p>"
            "<noscript>enable javascript</noscript>"
            "</body></html>"
        )
        cleaned = mod._maybe_clean_html("text/html; charset=utf-8", sample_html)
        self.assertIn("JAX 2026 Guide", cleaned)
        self.assertIn("Use jax.jit and Shardy.", cleaned)
        self.assertNotIn("drop_me", cleaned)
        self.assertNotIn("display: none", cleaned)
        self.assertNotIn("enable javascript", cleaned)
        self.assertNotIn("<h1>", cleaned)

        markdown = "# Title\n\nPlain markdown body.\n"
        self.assertEqual(mod._maybe_clean_html("text/markdown", markdown), markdown)

    def test_truncate_text_behavior(self) -> None:
        mod = load_fetch_jax_docs_module()
        short_text = "Short JAX reference note."
        self.assertEqual(mod._truncate_text(short_text, 100), short_text)

        long_text = "A" * 120
        self.assertEqual(mod._truncate_text(long_text, 0), long_text)

        truncated = mod._truncate_text(long_text, 50)
        self.assertTrue(truncated.startswith("A" * 50))
        self.assertIn("[Truncated at 50 chars; total 120 chars]", truncated)

    def test_handle_pypi_mocked_http_and_deprecation_warning(self) -> None:
        mod = load_fetch_jax_docs_module()

        frozen_payload = json.dumps(
            {
                "info": {
                    "name": "jax-ai-stack",
                    "version": "2025.10.28",
                    "summary": "Frozen JAX AI metapackage",
                    "requires_python": ">=3.11",
                    "home_page": "https://github.com/jax-ml/jax-ai-stack",
                },
                "releases": {
                    "2025.10.28": [
                        {"upload_time_iso_8601": "2025-10-28T12:34:56Z"}
                    ]
                },
            }
        ).encode("utf-8")

        with mock.patch(
            "urllib.request.urlopen",
            return_value=_make_mock_http_response(frozen_payload),
        ) as mock_urlopen:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = mod.handle_pypi("jax-ai-stack", dry_run=False, timeout=5.0)
            self.assertEqual(rc, 0)
            self.assertEqual(mock_urlopen.call_count, 1)
            req = mock_urlopen.call_args[0][0]
            self.assertEqual(req.full_url, "https://pypi.org/pypi/jax-ai-stack/json")
            out = buf.getvalue()
            self.assertIn("Latest version: 2025.10.28", out)
            self.assertIn("Uploaded: 2025-10-28T12:34:56Z", out)
            self.assertIn("WARNING:", out)
            self.assertIn("frozen", out.lower())

        modern_payload = json.dumps(
            {
                "info": {
                    "name": "jax",
                    "version": "0.12.2",
                    "summary": "Differentiate, compile, and transform Numpy code.",
                    "requires_python": ">=3.12",
                    "home_page": "https://github.com/jax-ml/jax",
                },
                "releases": {
                    "0.12.2": [{"upload_time_iso_8601": "2026-12-21T08:00:00Z"}]
                },
            }
        ).encode("utf-8")

        with mock.patch(
            "urllib.request.urlopen",
            return_value=_make_mock_http_response(modern_payload),
        ) as mock_urlopen:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = mod.handle_pypi("jax", dry_run=False, timeout=5.0)
            self.assertEqual(rc, 0)
            self.assertEqual(mock_urlopen.call_count, 1)
            out = buf.getvalue()
            self.assertIn("Latest version: 0.12.2", out)
            self.assertIn("Uploaded: 2026-12-21T08:00:00Z", out)
            self.assertNotIn("WARNING:", out)

    def test_atom_feed_formatting_and_new_pypi_warnings(self) -> None:
        mod = load_fetch_jax_docs_module()
        atom_xml = (
            b'<?xml version="1.0" encoding="UTF-8"?>'
            b'<feed xmlns="http://www.w3.org/2005/Atom">'
            b"  <title>Release notes from qwix</title>"
            b"  <entry>"
            b"    <title>v0.1.10</title>"
            b"    <updated>2026-12-15T10:00:00Z</updated>"
            b'    <link rel="alternate" href="https://github.com/google/qwix/releases/tag/v0.1.10"/>'
            b'    <content type="html">&lt;p&gt;Added QtProvider enhancements.&lt;/p&gt;'
            b"&lt;script&gt;evil_atom()&lt;/script&gt;</content>"
            b"  </entry>"
            b"</feed>"
        )
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_make_mock_http_response(
                atom_xml, content_type="application/atom+xml"
            ),
        ) as mock_urlopen:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = mod.handle_changelog(
                    "qwix", dry_run=False, max_chars=2000, timeout=5.0
                )
            self.assertEqual(rc, 0)
            self.assertEqual(mock_urlopen.call_count, 1)
            out = buf.getvalue()
            self.assertIn("v0.1.10", out)
            self.assertIn("https://github.com/google/qwix/releases/tag/v0.1.10", out)
            self.assertIn("Added QtProvider enhancements.", out)
            self.assertNotIn("evil_atom()", out)

        for pkg, expected_hint in (
            ("pytype", "pyrefly"),
            ("torch-xla", "torch_tpu"),
            ("tpu-raiden-jax", "tpu-sync-jax"),
            ("tpu-raiden-torch", "tpu-sync-torch"),
            ("ai-edge-torch", "litert-torch"),
            ("ai-edge-quantizer", "litert-quantizer"),
            ("ai-edge-jax", "NOT published on PyPI"),
            ("aqtp", "Qwix"),
            ("xpk", "Cluster Toolkit"),
            ("torchprime", "TorchTPU"),
            ("penzai", "treescope"),
            ("simply", "google-deepmind/simply"),
            ("bayeux", "bayeux-ml"),
        ):
            dry = run_cli(FETCH_SCRIPT, "--pypi", pkg, "--dry-run")
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertIn("WARNING:", dry.stdout)
            self.assertIn(expected_hint, dry.stdout)

    def test_handle_source_and_changelog_mocked_http(self) -> None:
        mod = load_fetch_jax_docs_module()
        html_bytes = (
            b"<html><script>bad()</script><body><h2>Shardy</h2>"
            b"<p>" + b"x" * 80 + b"</p></body></html>"
        )
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_make_mock_http_response(html_bytes, content_type="text/html"),
        ) as mock_urlopen:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = mod.handle_source(
                    "shardy-docs", dry_run=False, max_chars=40, timeout=5.0
                )
            self.assertEqual(rc, 0)
            self.assertEqual(mock_urlopen.call_count, 1)
            out = buf.getvalue()
            self.assertIn("Shardy", out)
            self.assertNotIn("bad()", out)
            self.assertIn("[Truncated at 40 chars;", out)

        fallback_resp = _make_mock_http_response(
            b"# Changelog\n- Added Shardy updates\n", content_type="text/plain"
        )
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=[urllib.error.URLError("primary unavailable"), fallback_resp],
        ) as mock_urlopen:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = mod.handle_changelog(
                    "jax", dry_run=False, max_chars=500, timeout=5.0
                )
            self.assertEqual(rc, 0)
            self.assertEqual(mock_urlopen.call_count, 2)
            self.assertIn("Added Shardy updates", buf.getvalue())

    def test_unknown_keys_exit_nonzero(self) -> None:
        res_src = run_cli(FETCH_SCRIPT, "--source", "does-not-exist", "--dry-run")
        self.assertNotEqual(res_src.returncode, 0)
        self.assertIn("unknown source key", res_src.stderr)

        res_chg = run_cli(FETCH_SCRIPT, "--changelog", "does-not-exist", "--dry-run")
        self.assertNotEqual(res_chg.returncode, 0)
        self.assertIn("unknown changelog key", res_chg.stderr)


if __name__ == "__main__":
    unittest.main()
