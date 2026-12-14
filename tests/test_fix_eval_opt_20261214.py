"""Regression tests for 2026-12-14 evaluation optimizations (AGY Gemini 4 tiering,
third-party 429 parsing, Codex JSON failure detail, direct elapsed stderr,
layered zombie compaction, route footer formatting, status quota display).
"""

try:
    import _isolation  # noqa: F401
except ImportError:
    from tests import _isolation  # noqa: F401

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from makewand import call_budget, cli, cli_failure_log, discovery, layered_budget, ledger_compaction
from makewand.outcome_ledger import OutcomeLedger
from makewand.providers.agy import execute_agy_task, parse_agy_quota
from makewand.providers.base import CapturedStderr
from makewand.providers.codex import execute_codex_task
from makewand.review_policy import ReviewPolicy
from makewand.route_select import Policy, select
from makewand.routing_catalog import build_full_catalog

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestAgyGemini4Tiering(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="mw-eval-opt-tier-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_gemini4_tier_classification_and_discovery_scoring(self):
        discovered = {
            "agy": {
                "gemini-4-hydrogen-low": ["low"],
                "gemini-4-hydrogen-medium": ["medium"],
                "gemini-4-hydrogen-high": ["high"],
                "gemini-4-hydrogen-xhigh": ["xhigh"],
                "gemini-4-carbon-low": ["low"],
                "gemini-4-carbon-medium": ["medium"],
                "gemini-4-carbon-high": ["high"],
                "gemini-4-neon-low": ["low"],
                "gemini-4-neon-medium": ["medium"],
                "gemini-4-neon-high": ["high"],
                "gemini-4-neon-xhigh": ["xhigh"],
                "gemini-pro-orchestrator": ["none"],
                "gemini-pro-orchestrator-neon": ["none"],
            }
        }
        cat = build_full_catalog(discovered)
        tiers = {
            item.model: tier
            for tier in (1, 2, 3)
            for item in cat[tier]
            if item.provider == "agy"
        }
        self.assertEqual(tiers["gemini-4-hydrogen-low"], 1)
        self.assertEqual(tiers["gemini-4-hydrogen-medium"], 1)
        self.assertEqual(tiers["gemini-4-hydrogen-high"], 2)
        self.assertEqual(tiers["gemini-4-hydrogen-xhigh"], 2)
        self.assertEqual(tiers["gemini-4-carbon-low"], 1)
        self.assertEqual(tiers["gemini-4-carbon-medium"], 2)
        self.assertEqual(tiers["gemini-4-carbon-high"], 2)
        self.assertEqual(tiers["gemini-4-neon-low"], 1)
        self.assertEqual(tiers["gemini-4-neon-medium"], 2)
        self.assertEqual(tiers["gemini-4-neon-high"], 3)
        self.assertEqual(tiers["gemini-4-neon-xhigh"], 3)
        # Keep existing tier_class=3 contract for bare orchestrator IDs in catalog.
        self.assertEqual(tiers["gemini-pro-orchestrator"], 3)

        base_models = [("gemini-4-hydrogen", ""), ("gemini-4-carbon", ""), ("gemini-4-neon", "")]
        self.assertEqual(discovery.rank_models_for_tier(base_models, "fast")[0][1], "gemini-4-hydrogen")
        self.assertEqual(discovery.rank_models_for_tier(base_models, "standard")[0][1], "gemini-4-carbon")
        self.assertEqual(discovery.rank_models_for_tier(base_models, "deep")[0][1], "gemini-4-neon")
        self.assertEqual(discovery.AGY_MODELS_TIMEOUT_SECONDS, 10.0)

    def test_review_select_excludes_hydrogen_carbon_and_orchestrator_on_tier3(self):
        discovered = {
            "agy": {
                "gemini-4-hydrogen-high": ["high"],
                "gemini-4-hydrogen-xhigh": ["xhigh"],
                "gemini-4-carbon-high": ["high"],
                "gemini-4-neon-high": ["high"],
                "gemini-4-neon-xhigh": ["xhigh"],
                "gemini-pro-orchestrator": ["none"],
                "gemini-pro-orchestrator-neon": ["none"],
            }
        }
        ledger = OutcomeLedger(self.root / "routing")
        with patch("makewand.config.has_subscription_configured", return_value=True), \
             patch("makewand.config.is_provider_enabled", return_value=True):
            high_risk = select(
                "review", "hard", "high",
                not_tool="claude",
                review_policy=ReviewPolicy.from_options("claude", (), False),
                full=True, discovered=discovered,
                policy=Policy(), quota_reader=lambda: {},
                ledger=ledger, status_reader=lambda: {},
            )
            rereview = select(
                "review", "normal", "low",
                not_tool="claude", rereview=True,
                full=True, discovered=discovered,
                policy=Policy(), quota_reader=lambda: {},
                ledger=ledger, status_reader=lambda: {},
            )
        high_models = {c.model for c in high_risk.candidates if c.provider == "agy"}
        self.assertEqual(high_models, {"gemini-4-neon-high", "gemini-4-neon-xhigh"})
        rereview_models = {c.model for c in rereview.candidates if c.provider == "agy"}
        self.assertEqual(rereview_models, {"gemini-4-neon-high", "gemini-4-neon-xhigh"})
        self.assertFalse(any("orchestrator" in (m or "") for m in rereview_models))


class TestAgyThirdPartyQuotaAndCodexJsonErrors(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="mw-eval-opt-cli-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()

    def test_agy_third_party_429_parses_reset_and_scopes_to_model(self):
        stderr = (
            "error: Third-party quota reached. Please switch to Gemini models or upgrade "
            "your subscription to increase your limits. Resets in 148h44m40s.\n"
            'AGY_ERROR: {"short_error":"RESOURCE_EXHAUSTED (code 429): Third-party quota reached. '
            'Please switch to Gemini models or upgrade your subscription to increase your limits. '
            'Resets in 148h44m40s.","status":"RESOURCE_EXHAUSTED","error_code":429}\n'
        )
        limited, reason, resets = parse_agy_quota("", stderr)
        self.assertTrue(limited)
        self.assertEqual(reason, "Google AI 配额暂时耗尽")
        self.assertEqual(resets, "in 148h44m40s")

        cfg_dir = self.root / "cfg"
        cfg_dir.mkdir()
        cache_dir = self.root / "cache"
        cache_dir.mkdir()

        @contextlib.contextmanager
        def fake_launch(name, cmd, cwd, **kwargs):
            yield SimpleNamespace(cmd=cmd, pass_fds=(), env={})

        with patch.dict(os.environ, {
            "MAKEWAND_CONFIG_DIR": str(cfg_dir),
            "MAKEWAND_EXECUTION_EVIDENCE_DIR": str(cache_dir / "execution-evidence"),
            "MAKEWAND_API_POLICY": "subscription_only",
        }, clear=False), \
             patch("makewand.config.has_subscription_configured", return_value=True), \
             patch("makewand.health.load_status_cache", return_value={}), \
             patch("makewand.model_quota.before_cli_launch", return_value=None), \
             patch("makewand.model_quota.review_launch_refusal", return_value=None), \
             patch("makewand.sandbox.provider_sandbox_launch", side_effect=fake_launch), \
             patch("makewand.execution_runtime.mark_provider_invocation"), \
             patch("makewand.providers.agy.run_subprocess", return_value=(3, "", CapturedStderr(stderr, apart=True), None)), \
             contextlib.redirect_stderr(io.StringIO()):
            ok, _out, err = execute_agy_task("review", cwd=str(self.work), model="claude-opus-5-5-high", readonly=True)
            log_file = cli_failure_log.log_path()

        self.assertFalse(ok)
        self.assertIn("配额受限", str(err))
        # A parsed reset duration must NOT pollute unclassified-cli-failures.jsonl.
        self.assertFalse(log_file.exists() and log_file.read_text(encoding="utf-8").strip())

        from makewand import health, model_quota
        with patch.dict(os.environ, {"MAKEWAND_CONFIG_DIR": str(cfg_dir)}, clear=False):
            cache = health.load_status_cache()
        self.assertIn("agy", cache)
        limits = cache["agy"].get("quota_limits") or []
        self.assertEqual(len(limits), 1)
        self.assertEqual(limits[0]["resets_at"], "in 148h44m40s")
        self.assertEqual(limits[0]["quota_scope"]["model"], "claude-opus-5-5")
        # Gemini native models remain unblocked by the third-party model refusal.
        self.assertEqual(model_quota.projected_status("agy", cache["agy"], model="gemini-4-neon-high")["status"], "unknown")

    def test_codex_nonzero_json_error_details_are_preserved(self):
        cfg_dir = self.root / "cfg"
        cfg_dir.mkdir()
        cache_dir = self.root / "cache"
        cache_dir.mkdir()
        json_out = (
            '{"type":"thread.started","thread_id":"t1"}\n'
            '{"type":"error","message":"upstream gateway timeout 504"}\n'
            '{"type":"turn.failed","error":{"message":"model backend closed stream"}}\n'
        )
        boilerplate_err = CapturedStderr("Reading additional input from stdin...\n", apart=True)

        @contextlib.contextmanager
        def fake_launch(name, cmd, cwd, **kwargs):
            yield SimpleNamespace(cmd=cmd, pass_fds=(), env={})

        with patch.dict(os.environ, {
            "MAKEWAND_CONFIG_DIR": str(cfg_dir),
            "MAKEWAND_EXECUTION_EVIDENCE_DIR": str(cache_dir / "execution-evidence"),
            "MAKEWAND_API_POLICY": "subscription_only",
        }, clear=False), \
             patch("makewand.config.has_subscription_configured", return_value=True), \
             patch("makewand.health.load_status_cache", return_value={}), \
             patch("makewand.model_quota.before_cli_launch", return_value=None), \
             patch("makewand.model_quota.review_launch_refusal", return_value=None), \
             patch("makewand.sandbox.provider_sandbox_launch", side_effect=fake_launch), \
             patch("makewand.execution_runtime.mark_provider_invocation"), \
             patch("makewand.providers.codex.run_subprocess", return_value=(1, json_out, boilerplate_err, None)), \
             contextlib.redirect_stderr(io.StringIO()):
            res = execute_codex_task("review", cwd=str(self.work), model="gpt-6.3-astra", effort="high", readonly=True)
            log_file = cli_failure_log.log_path()

        self.assertFalse(res.success)
        self.assertIn("upstream gateway timeout 504", str(res.error))
        self.assertIn("model backend closed stream", str(res.error))
        log_entries = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertTrue(any("model backend closed stream" in " ".join(e.get("stderr_tail", [])) for e in log_entries))


class TestCliElapsedStatusRouteAndCompaction(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="mw-eval-opt-misc-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()

    def test_execute_direct_task_prints_elapsed_only_when_launched(self):
        stderr_launched = io.StringIO()
        with patch("makewand.execution_runtime.execute", side_effect=lambda req, cb: cb(60.0)), \
             patch("makewand.execution_runtime.provider_invocation_used", return_value=True), \
             patch("makewand.usage.record_engine_usage"), \
             contextlib.redirect_stderr(stderr_launched):
            cli._execute_direct_task("codex", lambda *_a, **_k: (True, "ok", None), "hi", cwd=str(self.work), model="gpt-6.3-astra")
        self.assertIn("派发结束 (codex, model=gpt-6.3-astra, elapsed=", stderr_launched.getvalue())
        self.assertIn("ok=True)", stderr_launched.getvalue())

        stderr_refused = io.StringIO()
        with patch("makewand.execution_runtime.execute", side_effect=lambda req, cb: (False, None, "refused")), \
             patch("makewand.execution_runtime.provider_invocation_used", return_value=False), \
             patch("makewand.usage.record_engine_usage"), \
             contextlib.redirect_stderr(stderr_refused):
            cli._execute_direct_task("codex", lambda *_a, **_k: (False, None, "refused"), "hi", cwd=str(self.work), model="gpt-6.3-astra")
        self.assertEqual(stderr_refused.getvalue(), "")

    def test_layered_ledger_compacts_30d_unleased_started_zombies_only(self):
        now = time.time()
        layered = {
            "schema": 1,
            "maximum": 1000,
            "leases": {},
            "attempts": [
                {"id": "zombie-35d", "status": "started", "started_at": now - 35 * 86400, "scopes": [["tasks", "old-req"]]},
                {"id": "recent-5d", "status": "started", "started_at": now - 5 * 86400, "scopes": [["tasks", "recent-req"]]},
            ],
        }
        layered_budget.initialize(layered)
        layered["scopes"]["tasks"]["old-req"] = {"used": 1, "maximum": 3, "last_used": now - 35 * 86400}
        layered["scopes"]["tasks"]["recent-req"] = {"used": 1, "maximum": 3, "last_used": now - 5 * 86400}

        with patch("makewand.shared_capacity.referenced_attempts", return_value=set()):
            ledger_compaction.compact(layered)

        remaining_ids = {a["id"] for a in layered["attempts"]}
        self.assertEqual(remaining_ids, {"recent-5d"})
        self.assertNotIn("old-req", layered["scopes"]["tasks"])
        self.assertIn("recent-req", layered["scopes"]["tasks"])

        # Lifetime ledgers without scopes still leave unleased started rows untouched.
        lifetime = {
            "schema": 1,
            "maximum": 100,
            "archived_used": 0,
            "leases": {},
            "attempts": [{"id": "lifetime-old", "status": "started", "started_at": now - 40 * 86400}],
        }
        with patch("makewand.shared_capacity.referenced_attempts", return_value=set()):
            ledger_compaction.compact(lifetime)
        self.assertEqual([a["id"] for a in lifetime["attempts"]], ["lifetime-old"])

    def test_route_outcome_footer_substitutes_request_and_caller_without_duplication(self):
        routing_dir = self.root / "routing"
        cfg_dir = self.root / "cfg"
        cfg_dir.mkdir()
        quota_file = self.root / "quota.json"
        quota_file.write_text("{}", encoding="utf-8")
        env = dict(os.environ)
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + existing_py if existing_py else "")
        env["MAKEWAND_ROUTING_DIR"] = str(routing_dir)
        env["MAKEWAND_CONFIG_DIR"] = str(cfg_dir)
        env["MAKEWAND_ROUTE_QUOTA_FILE"] = str(quota_file)
        r = subprocess.run(
            [
                sys.executable, "-m", "makewand.cli",
                "route", "review", "normal", "--simple",
                "--request-id", "req-abc", "--caller", "claude",
            ],
            cwd=str(self.work), env=env, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        footer = r.stdout.splitlines()[-1]
        self.assertEqual(footer.count("--request-id"), 1, footer)
        self.assertEqual(footer.count("--caller"), 1, footer)
        self.assertEqual(footer.count("--call-budget-file"), 1, footer)
        self.assertIn("--request-id req-abc --caller claude --call-budget-file", footer)
        self.assertIn("call-budget.json（review", footer)

    def test_status_sliding_window_respects_high_official_quota(self):
        now_iso = datetime.now().astimezone().isoformat()
        cache = {
            "claude": {
                "status": "unknown",
                "reason": "运行状态正常",
                "updated_at": now_iso,
            }
        }
        out = io.StringIO()
        args = argparse.Namespace(json=False, probe=False, repo_trust="trusted", cwd=str(self.work))
        official_93 = {
            "percentage": 93.0,
            "source": "official",
            "desc": "官方报告每周窗口剩余额度: 93% (已用 7%)",
            "resets_at": None,
            "is_unlimited": False,
        }
        with patch("makewand.cli._status_cache", return_value=cache), \
             patch("makewand.health._get_official_subscription_quota", return_value=official_93), \
             patch("makewand.config.get_active_providers", return_value=["claude"]), \
             patch("makewand.config.is_provider_enabled", return_value=True), \
             patch("makewand.engine_selection.select_optimal_engine_pair", return_value=(["claude"], ["claude"], {"single_tool_mode": True})), \
             patch("makewand.usage.get_engine_usage_stats", return_value={"claude": {"total": 143}}), \
             patch("makewand.usage.get_burn_rate_penalty", return_value=(-1.49, "Claude 过去 7 天调用已达 143.0")), \
             patch("makewand.usage.get_predictive_pacing_status", return_value={"status": "nominal"}), \
             contextlib.redirect_stdout(out):
            cli.cmd_status(args)
        text = out.getvalue()
        self.assertIn("官方周额度充裕 (剩余 93%，本地 7d=143 仅参考)", text)
        self.assertNotIn("触发滚动窗口削峰保护", text)

        out_low = io.StringIO()
        official_48 = dict(official_93, percentage=48.0, desc="官方报告每周窗口剩余额度: 48% (已用 52%)")
        with patch("makewand.cli._status_cache", return_value=cache), \
             patch("makewand.health._get_official_subscription_quota", return_value=official_48), \
             patch("makewand.config.get_active_providers", return_value=["claude"]), \
             patch("makewand.config.is_provider_enabled", return_value=True), \
             patch("makewand.engine_selection.select_optimal_engine_pair", return_value=(["claude"], ["claude"], {"single_tool_mode": True})), \
             patch("makewand.usage.get_engine_usage_stats", return_value={"claude": {"total": 143}}), \
             patch("makewand.usage.get_burn_rate_penalty", return_value=(-1.49, "Claude 过去 7 天调用已达 143.0")), \
             patch("makewand.usage.get_predictive_pacing_status", return_value={"status": "nominal"}), \
             contextlib.redirect_stdout(out_low):
            cli.cmd_status(args)
        self.assertIn("Claude 过去 7 天调用已达 143.0", out_low.getvalue())


if __name__ == "__main__":
    unittest.main()
