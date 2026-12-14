"""Regression tests for --rereview family exclusion & generation/effort filtering, Claude whole-account quota recording/message, and outcome _measured_call handling of dead reaped rows & parallel models."""

import _isolation  # noqa: F401

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from makewand import health, model_quota
from makewand.outcome_ledger import OutcomeLedger
from makewand.providers.claude import execute_claude_task
from makewand.route_cli import _measured_call
from makewand.route_select import Policy, select

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRereviewExcludeAndCurrency(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="mw-rerev-opt-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.routing_dir = self.root / "routing"
        self.cfg_dir = self.root / "cfg"
        self.cfg_dir.mkdir()
        self.quota_file = self.root / "quota.json"
        self.quota_file.write_text("{}", encoding="utf-8")
        self.fake_home = self.root / "home"
        codex_dir = self.fake_home / ".codex"
        codex_dir.mkdir(parents=True)
        (codex_dir / "models_cache.json").write_text(json.dumps({"models": [
            {"slug": "gpt-6-astra", "supported_reasoning_levels": [{"effort": "medium"}, {"effort": "high"}]},
            {"slug": "gpt-6.1-terra", "supported_reasoning_levels": [{"effort": "xhigh"}]},
            {"slug": "gpt-6.2-sol", "supported_reasoning_levels": [{"effort": "medium"}, {"effort": "high"}, {"effort": "xhigh"}]},
            {"slug": "gpt-6.2-astra", "supported_reasoning_levels": [{"effort": "high"}, {"effort": "xhigh"}]},
        ]}), encoding="utf-8")
        gemini_dir = self.fake_home / ".gemini"
        gemini_dir.mkdir(parents=True)
        (gemini_dir / "antigravity-cli").mkdir()

    def _run_cli(self, *args, extra_env=None):
        env = dict(os.environ)
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + existing_py if existing_py else "")
        env["HOME"] = str(self.fake_home)
        env["MAKEWAND_ROUTING_DIR"] = str(self.routing_dir)
        env["MAKEWAND_CONFIG_DIR"] = str(self.cfg_dir)
        env["MAKEWAND_ROUTE_QUOTA_FILE"] = str(self.quota_file)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [sys.executable, "-m", "makewand.cli", *args],
            cwd=str(self.work),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_rereview_allows_exclude_review_family_including_proxy_models(self):
        discovered = {
            "codex": {"gpt-6.2-sol": ["high", "xhigh"]},
            "claude": {"claude-opus-5-5": ["high"]},
            "agy": {"claude-opus-5-5-high": ["high"], "gemini-4-neon-high": ["high"]},
        }
        res = select(
            "review", "hard", "low",
            not_tool="codex",
            exclude_families=frozenset({"claude"}),
            rereview=True, full=True, discovered=discovered,
            policy=Policy(), quota_reader=lambda: {},
            ledger=OutcomeLedger(self.routing_dir),
            status_reader=lambda: {},
        )
        pairs = {(c.provider, c.model) for c in res.candidates}
        self.assertIn(("agy", "gemini-4-neon-high"), pairs)
        self.assertNotIn(("agy", "claude-opus-5-5-high"), pairs)
        self.assertFalse(any(p == "claude" for p, _ in pairs))

        # CLI end-to-end check
        r = self._run_cli(
            "route", "review", "hard", "--rereview",
            "--self", "codex", "--not", "codex",
            "--exclude-review-family", "claude", "--json",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        payload = json.loads(r.stdout)
        self.assertTrue(payload["candidates"])
        self.assertFalse(any(c["provider"] == "claude" for c in payload["candidates"]))
        self.assertFalse(any("claude" in str(c.get("model", "")).lower() for c in payload["candidates"]))

    def test_rereview_tier3_filters_out_medium_and_older_generations_unless_legacy_or_tier2(self):
        r = self._run_cli("route", "review", "hard", "--rereview", "--self", "agy", "--not", "agy", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        payload = json.loads(r.stdout)
        codex_cands = [c for c in payload["candidates"] if c["provider"] == "codex"]
        self.assertTrue(codex_cands)
        models = {c["model"] for c in codex_cands}
        efforts = {c["effort"] for c in codex_cands}
        self.assertNotIn("gpt-6-astra", models)
        self.assertNotIn("gpt-6.1-terra", models)
        self.assertNotIn("medium", efforts)
        self.assertTrue(models & {"gpt-6.2-sol", "gpt-6.2-astra"})
        self.assertTrue(any(c["provider"] == "grok" for c in payload["candidates"]))

        # --legacy keeps older models
        r_leg = self._run_cli("route", "review", "hard", "--rereview", "--legacy", "--self", "agy", "--not", "agy", "--json")
        self.assertEqual(r_leg.returncode, 0, r_leg.stderr)
        leg_models = {c["model"] for c in json.loads(r_leg.stdout)["candidates"] if c["provider"] == "codex"}
        self.assertIn("gpt-6.1-terra", leg_models)

        # --tier 2 remains allowed and works normally
        r_t2 = self._run_cli("route", "review", "normal", "--rereview", "--tier", "2", "--json")
        self.assertEqual(r_t2.returncode, 0, r_t2.stderr)


class TestClaudeWholeAccountQuota(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="mw-claude-quota-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.status_file = self.root / "status.json"

    def _run_claude(self, stderr_text, model="claude-fable-5-2"):
        @contextmanager
        def prepare_sandbox(*args, **kwargs):
            yield SimpleNamespace(sandboxed=True, home=None, cmd=["claude"], pass_fds=(), env={})

        with patch.object(health, "STATUS_CACHE_FILE", self.status_file), \
                patch("makewand.config.has_subscription_configured", return_value=True), \
                patch("makewand.sandbox.is_bwrap_available", return_value=True), \
                patch("makewand.sandbox.provider_sandbox_launch", side_effect=prepare_sandbox), \
                patch("makewand.execution_runtime.mark_provider_invocation"), \
                patch("makewand.model_quota.before_cli_launch", return_value=None), \
                patch("makewand.providers.claude.run_subprocess", return_value=(1, "", stderr_text, None)), \
                contextlib.redirect_stderr(io.StringIO()):
            return execute_claude_task("fixture", cwd=str(self.work), model=model, effort="high", readonly=True)

    def test_claude_quota_refusal_records_whole_account_and_overload_stays_model_scoped(self):
        # 1. Quota usage limit refusal -> model=None (applies to whole account)
        ok, _out, err = self._run_claude("Claude AI usage limit reached|1999999999\n", model="claude-fable-5-2")
        self.assertFalse(ok)
        self.assertIn("限流", err)
        with patch.object(health, "STATUS_CACHE_FILE", self.status_file):
            cache = health.load_status_cache()
        rows = cache["claude"]["quota_limits"]
        self.assertIsNone(rows[-1]["quota_scope"]["model"])

        # Subsequent lookup for another Claude model sees the whole-account refusal
        proj = model_quota.projected_status("claude", cache["claude"], model="claude-opus-5-5")
        self.assertEqual(proj["status"], "limited")

        # 2. Overload refusal stays model-scoped
        self.status_file.unlink()
        self._run_claude('API Error: 529 {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}\n', model="claude-fable-5-2")
        with patch.object(health, "STATUS_CACHE_FILE", self.status_file):
            cache2 = health.load_status_cache()
        self.assertEqual(cache2["claude"]["quota_limits"][-1]["quota_scope"]["model"], "claude-fable-5-2")

    def test_whole_account_quota_window_reason_states_switching_model_also_unavailable(self):
        now = datetime.now(timezone.utc).isoformat()
        ident = {"account_ref": "acct:test", "pool_ref": "pool:test", "identity_known": True}
        quota = {
            "account_ref": "acct:test",
            "pool_ref": "pool:test",
            "windows": [{
                "pool_ref": "pool:test",
                "window_minutes": 10080,
                "used_percent": 100,
                "observed_at": now,
                "model": None,
            }],
        }
        with patch("makewand.model_quota.selected_scope", return_value=ident):
            msg = model_quota.official_quota_reason("claude", model="claude-opus-5-5", quota=quota)
        self.assertIsNotNone(msg)
        self.assertIn("整个 claude 账号", msg)
        self.assertIn("换同家其他型号也不可用", msg)


class TestMeasuredCallDeadReapedAndParallelModels(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="mw-measured-")
        self.addCleanup(self._tmp.cleanup)
        self.budget_file = Path(self._tmp.name) / "call-budget.json"

    def _write_budget(self, attempts, used):
        data = {
            "attempts": attempts,
            "scopes": {"tasks": {"req-1": {"maximum": 5, "used": used}}},
        }
        self.budget_file.write_text(json.dumps(data), encoding="utf-8")

    def test_skips_dead_reaped_started_row_with_and_without_recorded_row(self):
        attempts = [
            {
                "id": "dead-1", "task_id": "req-1", "engine": "codex",
                "status": "started", "lease_reaped": True, "started_at": 1000.0,
                "requested_model": "gpt-6.2-sol",
            },
            {
                "id": "done-1", "task_id": "req-1", "engine": "codex",
                "status": "completed", "started_at": 2000.0, "seconds": 142.34,
                "requested_model": "gpt-6.2-sol",
            },
        ]
        self._write_budget(attempts, used=2)
        # Case A: dead attempt was NOT recorded in outcomes
        self.assertEqual(_measured_call("codex", "gpt-6.2-sol", "req-1", [], budget_file=self.budget_file), (142.3, 1))
        # Case B: dead attempt WAS recorded in outcomes earlier
        rows = [{"ts": 1500.0, "request_id": "req-1", "provider": "codex", "passed": False}]
        self.assertEqual(_measured_call("codex", "gpt-6.2-sol", "req-1", rows, budget_file=self.budget_file), (142.3, 1))

    def test_still_refuses_when_live_started_row_exists(self):
        attempts = [
            {
                "id": "live-1", "task_id": "req-1", "engine": "codex",
                "status": "started", "started_at": 1000.0,
                "requested_model": "gpt-6.2-sol",
            },
            {
                "id": "done-1", "task_id": "req-1", "engine": "codex",
                "status": "completed", "started_at": 2000.0, "seconds": 50.0,
                "requested_model": "gpt-6.2-sol",
            },
        ]
        self._write_budget(attempts, used=2)
        self.assertIsNone(_measured_call("codex", "gpt-6.2-sol", "req-1", [], budget_file=self.budget_file))

    def test_disambiguates_parallel_completed_calls_by_requested_model(self):
        attempts = [
            {
                "id": "done-a", "task_id": "req-1", "engine": "agy",
                "status": "completed", "started_at": 2000.0, "seconds": 88.8,
                "requested_model": "gemini-4-hydrogen-high",
            },
            {
                "id": "done-b", "task_id": "req-1", "engine": "agy",
                "status": "completed", "started_at": 2005.0, "seconds": 211.2,
                "requested_model": "claude-opus-5-5-high",
            },
        ]
        self._write_budget(attempts, used=2)
        self.assertEqual(_measured_call("agy", "gemini-4-hydrogen-high", "req-1", [], budget_file=self.budget_file), (88.8, 1))
        self.assertEqual(_measured_call("agy", "claude-opus-5-5-high", "req-1", [], budget_file=self.budget_file), (211.2, 1))
        # Without model specified, ambiguous between 2 completed calls -> None
        self.assertIsNone(_measured_call("agy", None, "req-1", [], budget_file=self.budget_file))


if __name__ == "__main__":
    unittest.main()
