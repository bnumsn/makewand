"""Regression tests for review flag UX, muse long holds, outcome review-fail guard, latency weighting, --workdir, mark clear, and caller auto-inference."""

import _isolation  # noqa: F401

import contextlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from makewand import health
from makewand.outcome_ledger import OutcomeLedger
from makewand.providers.muse import execute_muse_task
from makewand.route_select import Policy, select

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRoutingCliUxOpts(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="mw-opt-ux-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.routing_dir = self.root / "routing"
        self.cfg_dir = self.root / "cfg"
        self.cfg_dir.mkdir()
        self.quota_file = self.root / "quota.json"
        self.quota_file.write_text("{}", encoding="utf-8")

    def _run_cli(self, *args, extra_env=None):
        env = dict(os.environ)
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + existing_py if existing_py else "")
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

    def test_route_high_risk_defaults_not_from_self_and_rereview_accepts_review_author(self):
        fake_home = self.root / "home"
        codex_dir = fake_home / ".codex"
        codex_dir.mkdir(parents=True)
        (codex_dir / "models_cache.json").write_text(json.dumps({"models": [
            {"slug": "gpt-6.2-astra", "supported_reasoning_levels": [{"effort": "high"}]},
        ]}), encoding="utf-8")
        # route review hard --risk high --self agy without --not should default author to agy
        r1 = self._run_cli(
            "route", "review", "hard", "--risk", "high", "--self", "agy", "--json",
            extra_env={"HOME": str(fake_home)},
        )
        self.assertEqual(r1.returncode, 0, r1.stderr)
        payload = json.loads(r1.stdout)
        self.assertTrue(payload["candidates"])
        self.assertTrue(all(c["provider"] != "agy" for c in payload["candidates"]))
        self.assertIn("--review-author agy", payload["candidates"][0]["command"])

        # route review hard --rereview --review-author agy without --risk high should succeed
        r2 = self._run_cli(
            "route", "review", "hard", "--rereview", "--review-author", "agy", "--json",
            extra_env={"HOME": str(fake_home)},
        )
        self.assertEqual(r2.returncode, 0, r2.stderr)
        payload2 = json.loads(r2.stdout)
        self.assertTrue(payload2["candidates"])

    def test_readonly_dispatch_with_review_author_without_risk_high_warns_instead_of_usage_error(self):
        # Without --readonly it must still fail with usage error 2; with --readonly it should pass review-flag validation.
        no_ro = self._run_cli("codex", "review this", "--review-author", "agy")
        self.assertEqual(no_ro.returncode, 2)
        self.assertIn("审查约束需要提供方命令同时使用 --risk high 和 --readonly", no_ro.stderr)

        missing_prompt = self.root / "does-not-exist.txt"
        with_ro = self._run_cli("codex", "--readonly", "--review-author", "agy", "-f", str(missing_prompt))
        self.assertIn("非高风险/复审模式，--review-author 仅作提醒忽略高风险家族强校验", with_ro.stderr)
        self.assertNotIn("审查约束需要提供方命令同时使用 --risk high 和 --readonly", with_ro.stderr)

    def test_workdir_alias_and_mark_clear(self):
        sub = self.work / "sub"
        sub.mkdir()
        r = self._run_cli("mark", "codex", "6h", "--workdir", str(sub))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("已记录", r.stdout)

        # Clear via 0s
        c1 = self._run_cli("mark", "codex", "0s")
        self.assertEqual(c1.returncode, 0, c1.stderr)
        self.assertIn("已清除", c1.stdout)
        self.assertIsNone(OutcomeLedger(self.routing_dir).active_marks().get("codex"))

        # Clear via --clear
        self._run_cli("mark", "codex", "6h")
        c2 = self._run_cli("mark", "codex", "--clear")
        self.assertEqual(c2.returncode, 0, c2.stderr)
        self.assertIn("已清除", c2.stdout)
        self.assertIsNone(OutcomeLedger(self.routing_dir).active_marks().get("codex"))

        # --clear combined with a positive duration must fail
        bad = self._run_cli("mark", "codex", "--clear", "6h")
        self.assertNotEqual(bad.returncode, 0)

    def test_outcome_review_fail_with_candidate_fail_requires_failure_kind(self):
        bad = self._run_cli(
            "outcome", "codex", "3", "review", "fail",
            "--candidate-verdict", "fail", "--seconds", "10", "--calls", "1",
        )
        self.assertEqual(bad.returncode, 2)
        self.assertIn("review pass --candidate-verdict fail", bad.stderr)

        # Providing --failure-kind is allowed
        ok = self._run_cli(
            "outcome", "codex", "3", "review", "fail",
            "--candidate-verdict", "fail", "--failure-kind", "invalid_output",
            "--seconds", "10", "--calls", "1",
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)

    def test_caller_auto_inferred_from_env(self):
        for env_patch, expected in (
            ({"ANTIGRAVITY_AGENT": "1"}, "agy"),
            ({"CLAUDECODE": "1"}, "claude"),
            ({"CODEX_THREAD_ID": "t-1"}, "codex"),
        ):
            with self.subTest(expected=expected):
                r = self._run_cli(
                    "outcome", "codex", "3", "implement", "pass", "--request-id", f"env-caller-{expected}",
                    extra_env=env_patch,
                )
                self.assertEqual(r.returncode, 0, r.stderr)
                rows = [json.loads(l) for l in (self.routing_dir / "outcomes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertEqual(rows[-1]["caller"], expected)

    def test_muse_long_hold_seconds_persisted_and_honored(self):
        status_file = self.cfg_dir / "status.json"
        with patch.object(health, "STATUS_CACHE_FILE", status_file):
            # Billing 402 -> 72h hold
            @contextmanager
            def prepare_sandbox(*args, **kwargs):
                yield SimpleNamespace(sandboxed=True, home=None, cmd=["muse"], pass_fds=(), env={})

            billing_err = (
                "agent loop failed: model failed: API error 402 [request_id=00000000-0000-4000-8000-000000000001]: "
                "Billing verification failed. Billing Issue. To use this API key, your team needs to resolve a billing "
                "issue first. To resolve this issue, go here: https://dev.meta.ai/billing/?team_id=1 (billing_error)\n"
            )
            no_access_err = (
                "agent loop failed: model failed: model `muse-wonder-full-1.0` does not exist or you lack access "
                "[request_id=00000000-0000-4000-8000-000000000002]\n"
            )
            for stderr_text, expected_hold in ((billing_err, 72 * 3600), (no_access_err, 7 * 86400)):
                if status_file.exists():
                    status_file.unlink()
                with patch("makewand.config.has_subscription_configured", return_value=True), \
                        patch("makewand.providers.muse.detect_muse_guard", return_value=(False, None)), \
                        patch("makewand.sandbox.is_bwrap_available", return_value=True), \
                        patch("makewand.sandbox.provider_sandbox_launch", side_effect=prepare_sandbox), \
                        patch("makewand.execution_runtime.mark_provider_invocation"), \
                        patch("makewand.providers.muse.run_subprocess", return_value=(1, "", stderr_text, None)), \
                        contextlib.redirect_stderr(io.StringIO()):
                    execute_muse_task("fixture", cwd=str(self.work), model="muse-wonder-full-1.0", effort="high", readonly=True)
                cache = health.load_status_cache()
                stored_hold = cache["muse"]["quota_limits"][-1].get("hold_seconds")
                self.assertEqual(stored_hold, expected_hold)
                self.assertEqual(health.unknown_reset_hold(stored_hold), expected_hold)
                # Still active halfway through the hold, expired after the hold.
                mid = (datetime.now() - timedelta(seconds=expected_hold // 2)).isoformat()
                past = (datetime.now() - timedelta(seconds=expected_hold + 3600)).isoformat()
                self.assertFalse(health.is_reset_time_passed("待重置", mid, stored_hold))
                self.assertTrue(health.is_reset_time_passed("待重置", past, stored_hold))

    def test_ultra_slow_model_demoted_vs_fast_peer_with_equal_pass_rate(self):
        ledger = OutcomeLedger(self.routing_dir)
        now = 1_800_000_000.0
        for i in range(5):
            ledger.record("agy", 3, "review", True, seconds=1100.0, calls=1,
                          model="gemini-4-neon-xhigh", effort="xhigh", ts=now - i * 60)
            ledger.record("agy", 3, "review", True, seconds=200.0, calls=1,
                          model="gemini-4-neon-high", effort="high", ts=now - i * 60)
        discovered = {
            "agy": {
                "gemini-4-neon-xhigh": ["xhigh"],
                "gemini-4-neon-high": ["high"],
            }
        }
        fast_wins = 0
        for seed in range(30):
            res = select(
                "review", "hard", "low",
                policy=Policy(), quota_reader=lambda: {},
                ledger=ledger, rng=random.Random(seed), now=now,
                full=True, discovered=discovered,
            )
            models = [c.model for c in res.candidates if c.provider == "agy"]
            if models.index("gemini-4-neon-high") < models.index("gemini-4-neon-xhigh"):
                fast_wins += 1
        self.assertGreater(fast_wins, 20)
