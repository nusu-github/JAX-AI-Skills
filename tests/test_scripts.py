#!/usr/bin/env python3
"""Unit tests for JAX-AI-Skills validation, audit, and doc-fetcher scripts.

Uses Python 3.10+ standard library unittest only and runs completely offline.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
VALIDATE_SCRIPT = REPO_ROOT / "scripts" / "validate_plugin.py"
AUDIT_SCRIPT = REPO_ROOT / "skills" / "jax-advisor" / "scripts" / "audit_jax_project.py"
FETCH_SCRIPT = REPO_ROOT / "skills" / "jax-advisor" / "scripts" / "fetch_jax_docs.py"
TEST_FILE = Path(__file__).resolve()

CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")


def run_cli(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run a CLI script as a subprocess and capture stdout/stderr."""
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
    )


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


class TestValidatePlugin(unittest.TestCase):
    def test_help_flag(self) -> None:
        res = run_cli(VALIDATE_SCRIPT, "--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--strict", res.stdout)
        self.assertIn("--json", res.stdout)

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
                "dependencies = [\n"
                '  "jax>=0.12.1",\n'
                '  "flax>=0.12.12",\n'
                '  "optax>=0.2.9",\n'
                '  "orbax-checkpoint>=0.11.40",\n'
                '  "grain>=0.2.18",\n'
                '  "qwix>=0.1.9",\n'
                "]\n",
                encoding="utf-8",
            )
            (repo / "train.py").write_text(
                "import jax\n"
                "import jax.numpy as jnp\n"
                "from jax import export\n"
                "from jax.sharding import Mesh, NamedSharding, PartitionSpec as P\n"
                "from flax import nnx\n"
                "import optax\n"
                "import orbax.checkpoint.v1 as ocp\n"
                "import grain.python as grain\n\n"
                "class MLP(nnx.Module):\n"
                "    def __init__(self, rngs: nnx.Rngs):\n"
                "        self.linear = nnx.Linear(8, 8, rngs=rngs)\n\n"
                "def run_modern() -> None:\n"
                "    key = jax.random.key(42)\n"
                "    ref = jax.new_ref(jnp.zeros((4,)))\n"
                "    jax.debug.callback(lambda v: None, ref[...])\n"
                "    _ = (jax.jit, jax.shard_map, jax.pallas, jax.ffi, export, key)\n"
                "    _ = (Mesh, NamedSharding, P, optax, ocp, grain)\n",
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
                "jax.new_ref",
                "jax.random.key",
                "jax.debug.callback",
                "NamedSharding",
                "qwix",
            ):
                self.assertIn(signal, data["modern_signals"])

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


class TestFetchJaxDocs(unittest.TestCase):
    def test_help_flag(self) -> None:
        res = run_cli(FETCH_SCRIPT, "--help")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--list", res.stdout)
        self.assertIn("--source", res.stdout)
        self.assertIn("--changelog", res.stdout)
        self.assertIn("--pypi", res.stdout)
        self.assertIn("--dry-run", res.stdout)

    def test_list_and_list_json(self) -> None:
        res_text = run_cli(FETCH_SCRIPT, "--list")
        self.assertEqual(res_text.returncode, 0, res_text.stderr)
        self.assertIn("nvidia-jax-toolbox", res_text.stdout)
        self.assertIn("cloud-tpu-jax-ai-stack", res_text.stdout)
        self.assertIn("stablehlo-docs", res_text.stdout)
        self.assertIn("tpu-sync-readme", res_text.stdout)
        self.assertIn("ml-drift-readme", res_text.stdout)
        self.assertIn("llm-d-readme", res_text.stdout)

        res_json = run_cli(FETCH_SCRIPT, "--list", "--json")
        self.assertEqual(res_json.returncode, 0, res_json.stderr)
        catalog = json.loads(res_json.stdout)
        self.assertEqual(
            set(catalog["sources"].keys()),
            {
                "nvidia-jax-toolbox",
                "cloud-tpu-jax-ai-stack",
                "cloud-tpu-overview",
                "shardy-docs",
                "stablehlo-docs",
                "stablehlo-readme",
                "xla-serving-readme",
                "litert-readme",
                "ml-drift-readme",
                "maxtext-agents",
                "jax-tpu-embedding-agents",
                "tokamax-readme",
                "tpu-sync-readme",
                "llm-d-readme",
                "vllm-jax-readme",
                "sglang-jax-readme",
                "bonsai-readme",
            },
        )
        self.assertEqual(
            set(catalog["changelogs"].keys()),
            {"jax", "flax", "optax", "orbax", "grain", "qwix", "tunix", "equinox"},
        )

    def test_dry_run_modes(self) -> None:
        res_src = run_cli(
            FETCH_SCRIPT, "--source", "nvidia-jax-toolbox", "--dry-run"
        )
        self.assertEqual(res_src.returncode, 0, res_src.stderr)
        self.assertIn("https://docs.nvidia.com/jax-toolbox/dev/llms.txt", res_src.stdout)

        res_tpu_sync = run_cli(
            FETCH_SCRIPT, "--source", "tpu-sync-readme", "--dry-run"
        )
        self.assertEqual(res_tpu_sync.returncode, 0, res_tpu_sync.stderr)
        self.assertIn(
            "https://raw.githubusercontent.com/google/tpu-sync/main/README.md",
            res_tpu_sync.stdout,
        )

        res_ml_drift = run_cli(
            FETCH_SCRIPT, "--source", "ml-drift-readme", "--dry-run"
        )
        self.assertEqual(res_ml_drift.returncode, 0, res_ml_drift.stderr)
        self.assertIn(
            "https://raw.githubusercontent.com/google-ai-edge/ml-drift/main/README.md",
            res_ml_drift.stdout,
        )

        res_llmd = run_cli(
            FETCH_SCRIPT, "--source", "llm-d-readme", "--dry-run"
        )
        self.assertEqual(res_llmd.returncode, 0, res_llmd.stderr)
        self.assertIn(
            "https://raw.githubusercontent.com/llm-d/llm-d/main/README.md",
            res_llmd.stdout,
        )

        res_chg = run_cli(FETCH_SCRIPT, "--changelog", "jax", "--dry-run")
        self.assertEqual(res_chg.returncode, 0, res_chg.stderr)
        self.assertIn("https://raw.githubusercontent.com/jax-ml/jax/", res_chg.stdout)

        res_pypi = run_cli(FETCH_SCRIPT, "--pypi", "jax", "--dry-run")
        self.assertEqual(res_pypi.returncode, 0, res_pypi.stderr)
        self.assertIn("https://pypi.org/pypi/jax/json", res_pypi.stdout)

    def test_unknown_keys_exit_nonzero(self) -> None:
        res_src = run_cli(FETCH_SCRIPT, "--source", "does-not-exist", "--dry-run")
        self.assertNotEqual(res_src.returncode, 0)
        self.assertIn("unknown source key", res_src.stderr)

        res_chg = run_cli(FETCH_SCRIPT, "--changelog", "does-not-exist", "--dry-run")
        self.assertNotEqual(res_chg.returncode, 0)
        self.assertIn("unknown changelog key", res_chg.stderr)


if __name__ == "__main__":
    unittest.main()
