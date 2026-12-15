"""route / mark / outcome 子命令：子进程跑 bin/makewand，只看公开行为。

每项测试用独立的临时 HOME、XDG_STATE_HOME、MW_HUB_POLICY 和
MAKEWAND_ROUTE_QUOTA_FILE，不碰真实账本、配置和 makewand-server，
也不调用任何模型。
"""
try:
    import _isolation  # noqa: F401
except ImportError:
    from tests import _isolation  # noqa: F401

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = REPO_ROOT / "bin" / "makewand"
WORKER_ENV = "MAKEWAND_PROVIDER_WORKER"
FOOTER = ("派活遇到 429 / 额度用完：makewand mark <工具> <剩余时长>（只限某个模型时加 --model <模型>）；"
          "验收后记录成绩：makewand outcome <工具> <档> <类型> pass|fail"
          " --model <模型> --effort <推理深度>"
          " --request-id <请求ID> --caller <发起工具>"
          "（review 另带 --candidate-verdict pass|fail|unverified 与实测 --seconds/--calls，批准须带 --candidate-hash <SHA256>）")
CANDIDATE_LINE = re.compile(
    r"^  (\d+)\. makewand (\S+) (.*) -C <目录> -f <子任务文件> --max-model-calls 1 --timeout \d+ --total-timeout \d+(?: --readonly)?   # (.+)$"
)


class RoutingCliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="mw-routing-cli-")
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.home = self.base / "home"
        self.state_home = self.base / "state"
        self.work = self.base / "work"
        for path in (self.home, self.state_home, self.work):
            path.mkdir(parents=True)
        self.policy_file = self.base / "policy"
        self.missing_policy = self.base / "policy-absent"
        self.quota_file = self.base / "quota.json"
        self.missing_quota = self.base / "quota-absent.json"
        self.stub_log = self.base / "stub.log"

    @property
    def routing_dir(self) -> Path:
        return self.state_home / "makewand" / "routing"

    def test_request_context_survives_route_commands(self):
        payload = self.route_json("review", "normal", "--simple", "--request-id", "user-42",
                                  "--caller", "codex", "--max-model-calls", "5", quota={})
        self.assertEqual(payload["budget"], 5)
        self.assertTrue(payload["candidates"])
        for candidate in payload["candidates"]:
            self.assertIn("--request-id user-42", candidate["command"])
            self.assertIn("--caller codex", candidate["command"])
            self.assertIn("--max-model-calls 5", candidate["command"])

    def test_untrusted_repo_survives_candidates_and_escalation(self):
        import shlex
        result = self.run_cli("route", "review", "normal", "--tier", "1", "--simple",
                              "--repo-trust", "untrusted", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        hint = next(line.split("：", 1)[1] for line in result.stdout.splitlines() if line.startswith("验收不过就升一档："))
        self.assertIn("--repo-trust untrusted", hint)
        for line in result.stdout.splitlines():
            if " -C <目录>" in line:
                self.assertIn("--repo-trust untrusted", line)
        follow = self.run_cli(*shlex.split(hint)[1:], "--json", quota={})
        self.assertEqual(follow.returncode, 0, follow.stderr)
        payload = json.loads(follow.stdout)
        self.assertEqual(payload["repo_trust"], "untrusted")
        self.assertTrue(payload["candidates"])
        for candidate in payload["candidates"]:
            self.assertEqual(candidate["repo_trust"], "untrusted")
            self.assertIn("--repo-trust untrusted", candidate["command"])
            self.assertIn("--readonly", candidate["command"])

    def test_no_capacity_wait_survives_candidates_and_escalation(self):
        args = ("review", "normal", "--tier", "1", "--simple", "--no-capacity-wait")
        result = self.run_cli("route", *args, quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--no-capacity-wait", next(
            line for line in result.stdout.splitlines() if line.startswith("验收不过就升一档：")))
        payload = self.route_json(*args, quota={})
        self.assertIs(payload["no_capacity_wait"], True)
        self.assertTrue(payload["candidates"])
        for candidate in payload["candidates"]:
            self.assertIn("--no-capacity-wait", candidate["command"].split())

    def test_review_rejection_is_a_valid_review_and_has_separate_metadata(self):
        result = self.run_cli("outcome", "codex", "3", "review", "pass", "--candidate-verdict", "fail",
                              "--seconds", "12.5", "--calls", "1", "--request-id", "review-42",
                              "--caller", "agy", "--candidate-hash", "a" * 64)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [json.loads(line) for line in (self.routing_dir / "outcomes.jsonl").read_text().splitlines()]
        row = rows[-1]
        self.assertTrue(row["passed"])
        self.assertTrue(row["review_validated"])
        self.assertFalse(row["candidate_approved"])
        self.assertEqual((row["seconds"], row["calls"], row["caller"], row["request_id"]), (12.5, 1, "agy", "review-42"))

    def test_review_without_candidate_verdict_is_recorded_with_a_warning(self):
        result = self.run_cli("outcome", "codex", "3", "review", "pass", "--request-id", "review-43")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("without --candidate-verdict", result.stderr)
        rows = [json.loads(line) for line in (self.routing_dir / "outcomes.jsonl").read_text().splitlines()]
        self.assertEqual(rows[-1]["request_id"], "review-43")
        self.assertNotIn("candidate_approved", rows[-1])
        implement = self.run_cli("outcome", "codex", "3", "implement", "pass", "--request-id", "impl-43")
        self.assertEqual(implement.returncode, 0, implement.stderr)
        self.assertNotIn("candidate-verdict", implement.stderr)

    def test_unlinked_outcome_is_recorded_with_a_warning(self):
        result = self.run_cli("outcome", "codex", "3", "implement", "pass")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("not linked to a dispatched call", result.stderr)
        rows = [json.loads(line) for line in (self.routing_dir / "outcomes.jsonl").read_text().splitlines()]
        self.assertNotIn("request_id", rows[-1])
        linked = self.run_cli("outcome", "codex", "3", "implement", "pass", "--request-id", "impl-44")
        self.assertEqual(linked.returncode, 0, linked.stderr)
        self.assertNotIn("not linked", linked.stderr)

    def test_recorded_request_failure_cools_route_without_affecting_other_requests(self):
        recorded = self.run_cli("outcome", "codex", "3", "review", "fail", "--failure-kind", "unknown",
                                "--request-id", "blocked-42", "--seconds", "1", "--calls", "1")
        self.assertEqual(recorded.returncode, 0, recorded.stderr)
        blocked = self.route_json("review", "hard", "--simple", "--request-id", "blocked-42", quota={})
        self.assertTrue(blocked["retry_approval_required"])
        self.assertNotIn("codex", [c["provider"] for c in blocked["candidates"]])
        self.assertTrue(any("retry-approved" in s["reason"] for s in blocked["skipped"] if s["provider"] == "codex"))
        other = self.route_json("review", "hard", "--simple", "--request-id", "other-42", quota={})
        self.assertIn("codex", [c["provider"] for c in other["candidates"]])
        approved = self.route_json("review", "hard", "--simple", "--request-id", "blocked-42", "--retry-approved", quota={})
        self.assertNotIn("retry_approval_required", approved)
        self.assertIn("codex", [c["provider"] for c in approved["candidates"]])

    def test_unrecorded_timeout_warns_from_selected_call_ledger(self):
        ledger = self.base / "custom.json"
        ledger.write_text(json.dumps({"attempts": [
            {"task_id": "retry-42", "status": "completed", "id": "attempt-1",
             "engine": "codex", "result_status": "TIMEOUT"},
            {"task_id": "retry-42", "status": "released", "id": "attempt-2",
             "engine": "muse", "result_status": "TIMEOUT"},
        ]}))
        args = ("route", "review", "normal", "--simple", "--request-id", "retry-42", "--call-budget-file", str(ledger))
        text = self.run_cli(*args, quota={})
        self.assertEqual(text.returncode, 0, text.stderr)
        self.assertIn("先核对用户授权", text.stdout)
        self.assertNotIn("验收不过就升一档", text.stdout)
        payload = self.route_json(*args[1:], quota={})
        self.assertTrue(payload["retry_approval_required"])
        self.assertIsNone(payload["escalate_tier"])
        self.assertEqual(payload["uncertain_attempts"], [
            {"attempt_id": "attempt-1", "provider": "codex", "status": "TIMEOUT"}
        ])

    def test_inherited_request_cannot_be_replaced(self):
        result = self.run_cli("route", "review", "hard", "--request-id", "escape", "--json",
                              extra_env={"MAKEWAND_TASK_ID": "parent"})
        self.assertEqual(result.returncode, 2)
        self.assertIn("cannot replace", result.stderr)

    def test_route_rejects_invalid_utf8_request_history(self):
        recorded = self.run_cli("outcome", "codex", "3", "review", "fail", "--failure-kind", "unknown",
                                "--request-id", "corrupt-42", "--seconds", "1", "--calls", "1")
        self.assertEqual(recorded.returncode, 0, recorded.stderr)
        history = self.routing_dir / "outcomes.jsonl"
        history.write_bytes(history.read_bytes().replace(b'"codex"', b'"cod\xffx"'))
        result = self.run_cli("route", "review", "hard", "--simple", "--request-id", "corrupt-42", "--json", quota={})
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertEqual(result.stdout, "")
        self.assertIn("utf-8", result.stderr)

    def test_empty_request_id_cannot_silently_start_a_new_budget(self):
        result = self.run_cli("route", "review", "normal", "--request-id", "", "--json")
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid request_id", result.stderr)

    def test_option_shaped_identifier_is_preserved_as_a_value(self):
        payload = self.route_json("review", "normal", "--simple", "--request-id=-user-42", quota={})
        self.assertTrue(payload["candidates"])
        self.assertTrue(all("--request-id=-user-42" in c["command"] for c in payload["candidates"]))

    def test_escalation_hint_keeps_the_shared_request_budget(self):
        import shlex
        result = self.run_cli("route", "review", "normal", "--tier", "1", "--simple",
                              "--request-id", "escalate-42", "--caller", "codex", "--max-model-calls", "5", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        hint = next(line.split("：", 1)[1] for line in result.stdout.splitlines() if line.startswith("验收不过就升一档："))
        follow = self.run_cli(*shlex.split(hint)[1:], "--json", quota={})
        self.assertEqual(follow.returncode, 0, follow.stderr)
        payload = json.loads(follow.stdout)
        self.assertEqual(payload["budget"], 5)
        for candidate in payload["candidates"]:
            self.assertIn("--request-id escalate-42", candidate["command"])
            self.assertIn("--caller codex", candidate["command"])

    def test_custom_ledger_path_survives_candidates_and_escalation(self):
        import shlex
        ledger = str(self.base / "a space" / "calls.json")
        result = self.run_cli("route", "review", "normal", "--tier", "1", "--simple",
                              "--request-id", "custom-42", "--max-model-calls", "5", "--call-budget-file", ledger, quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        hint = next(line.split("：", 1)[1] for line in result.stdout.splitlines() if line.startswith("验收不过就升一档："))
        follow = self.run_cli(*shlex.split(hint)[1:], "--json", quota={})
        self.assertEqual(follow.returncode, 0, follow.stderr)
        for candidate in json.loads(follow.stdout)["candidates"]:
            args = shlex.split(candidate["command"])
            self.assertEqual(args[args.index("--call-budget-file") + 1], ledger)

    def _ledger_with(self, *attempts, used=None):
        """Completed calls (task, engine, requested model, measured seconds); wall time runs 7 s longer."""
        import time as _time
        from makewand.shared_capacity import project
        proj = project(self.work)[0]
        now = _time.time()
        rows, counts = [], {}
        for index, (task, engine, model, seconds, *status) in enumerate(attempts):
            status = status[0] if status else "completed"
            row = {"id": f"{index:032x}", "engine": engine, "tier": "standard", "requested_model": model,
                   "readonly": True, "started_at": now - 107 - (seconds or 0), "finished_at": now - 100,
                   "status": status, "task_id": task, "result_status": "PASSED", "success": True,
                   "scopes": [["tasks", task], ["projects", f"{proj}:2026-11-06"], ["machine", "2026-11-06"]]}
            if seconds is not None:
                row["seconds"] = seconds
            rows.append(row)
            counts[task] = counts.get(task, 0) + (status != "released")
        counts.update(used or {})
        tasks = {task: {"maximum": 3, "used": count, "last_used": now} for task, count in counts.items()}
        cfg = self.base / "config"
        cfg.mkdir(parents=True, exist_ok=True)
        (cfg / "call-budget.json").write_text(json.dumps({
            "schema": 2, "maximum": 1000, "attempts": rows,
            "scopes": {"tasks": tasks, "projects": {}, "machine": {}, "day": "2026-11-06", "clock": now}}), encoding="utf-8")

    def test_outcome_takes_measured_seconds_and_calls_from_the_call_ledger(self):
        self._ledger_with(("measure-42", "codex", "gpt-6-sol", 66.4), ("measure-42", "claude", None, 5.0))
        result = self.run_cli("outcome", "codex", "2", "review", "pass", "--candidate-verdict", "pass",
                              "--candidate-hash", "a" * 64, "--model", "gpt-6-sol", "--request-id", "measure-42")
        self.assertEqual(result.returncode, 0, result.stderr)
        # The measured seconds, not the 7 s longer wall-clock difference.
        self.assertIn("从调用账本补上实测 --seconds 66.4 --calls 1", result.stderr)
        rows = [json.loads(line) for line in (self.routing_dir / "outcomes.jsonl").read_text().splitlines()]
        self.assertEqual((rows[-1]["seconds"], rows[-1]["calls"], rows[-1]["candidate_approved"]), (66.4, 1, True))
        # That call now has its outcome: a second verdict for it is not given the same timing.
        again = self.run_cli("outcome", "codex", "2", "review", "pass", "--candidate-verdict", "fail",
                             "--model", "gpt-6-sol", "--request-id", "measure-42")
        self.assertEqual(again.returncode, 2)
        self.assertIn("--candidate-verdict requires measured --seconds and actual --calls", again.stderr)
        # Given values win over the ledger.
        given = self.run_cli("outcome", "claude", "3", "review", "pass", "--candidate-verdict", "fail",
                             "--seconds", "9", "--calls", "2", "--request-id", "measure-42")
        self.assertEqual(given.returncode, 0, given.stderr)
        self.assertNotIn("从调用账本补上", given.stderr)
        rows = [json.loads(line) for line in (self.routing_dir / "outcomes.jsonl").read_text().splitlines()]
        self.assertEqual((rows[-1]["seconds"], rows[-1]["calls"]), (9.0, 2))

    def test_outcome_does_not_guess_which_call_it_measures(self):
        self._ledger_with(("two-42", "codex", "gpt-6-sol", 10.0), ("two-42", "codex", "gpt-6-sol", 20.0),
                          ("other-42", "codex", "gpt-6-astra", 30.0), ("nomodel-42", "codex", None, 30.0),
                          ("compacted-42", "codex", "gpt-6-sol", 30.0), ("unmeasured-42", "codex", "gpt-6-sol", None),
                          # A compacted Codex call plus a refunded reservation of another tool: two calls counted, two listed.
                          ("released-42", "claude", None, 0.0, "released"), ("released-42", "codex", "gpt-6-sol", 30.0),
                          ("partial-42", "codex", "gpt-6-sol", 30.0),
                          used={"compacted-42": 3, "released-42": 2})
        # Two calls of one provider: even after one of them gets a typed-in outcome, the other is not guessed.
        typed = self.run_cli("outcome", "codex", "3", "review", "pass", "--candidate-verdict", "fail",
                             "--seconds", "20", "--calls", "1", "--model", "gpt-6-sol", "--request-id", "two-42")
        self.assertEqual(typed.returncode, 0, typed.stderr)
        for request in ("two-42", "other-42", "nomodel-42", "compacted-42", "unmeasured-42", "released-42"):
            with self.subTest(request=request):
                result = self.run_cli("outcome", "codex", "3", "review", "pass", "--candidate-verdict", "fail",
                                      "--model", "gpt-6-sol", "--request-id", request)
                self.assertEqual(result.returncode, 2)
                self.assertIn("cannot show which single call", result.stderr)
        # A typed-in call count of 2 is not this single call: its seconds are not borrowed.
        partial = self.run_cli("outcome", "codex", "3", "review", "pass", "--candidate-verdict", "fail",
                               "--calls", "2", "--model", "gpt-6-sol", "--request-id", "partial-42")
        self.assertEqual(partial.returncode, 2)
        self.assertIn("cannot show which single call", partial.stderr)
        rows = [json.loads(line) for line in (self.routing_dir / "outcomes.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 1)

    def _rounds_ledger(self, request, *calls):
        """Codex calls of one request as (started seconds ago, measured seconds[, model[, status]])."""
        import time as _time
        from makewand.shared_capacity import project
        proj = project(self.work)[0]
        now = _time.time()
        rows = []
        for index, (ago, seconds, *rest) in enumerate(calls):
            rows.append({"id": f"{index:032x}", "engine": "codex", "tier": "standard",
                         "requested_model": rest[0] if rest else "gpt-6-sol", "readonly": True,
                         "started_at": now - ago, "finished_at": now - ago + seconds, "seconds": seconds,
                         "status": rest[1] if len(rest) > 1 else "completed", "task_id": request,
                         "result_status": "PASSED", "success": True,
                         "scopes": [["tasks", request], ["projects", f"{proj}:2026-11-06"], ["machine", "2026-11-06"]]})
        cfg = self.base / "config"
        cfg.mkdir(parents=True, exist_ok=True)
        (cfg / "call-budget.json").write_text(json.dumps({
            "schema": 2, "maximum": 1000, "attempts": rows,
            "scopes": {"tasks": {request: {"maximum": 3, "used": len(rows), "last_used": now}},
                       "projects": {}, "machine": {}, "day": "2026-11-06", "clock": now}}), encoding="utf-8")
        return now

    def _earlier_outcome(self, request, ago, now):
        self.routing_dir.mkdir(parents=True, exist_ok=True)
        row = {"ts": now - ago, "provider": "codex", "tier": 2, "task_type": "review", "passed": True,
               "seconds": 50.0, "calls": 1, "model": "gpt-6-sol", "effort": None, "review_validated": True,
               "candidate_approved": False, "request_id": request, "candidate_hash": "b" * 64}
        with open(self.routing_dir / "outcomes.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def test_outcome_measures_the_next_round_of_the_same_provider(self):
        # Round 1 ran and got its outcome; round 2 is the only call started after that outcome.
        now = self._rounds_ledger("rounds-42", (1000, 50.0), (300, 77.7))
        self._earlier_outcome("rounds-42", 500, now)
        result = self.run_cli("outcome", "codex", "2", "review", "pass", "--candidate-verdict", "pass",
                              "--candidate-hash", "c" * 64, "--model", "gpt-6-sol", "--request-id", "rounds-42")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("从调用账本补上实测 --seconds 77.7 --calls 1", result.stderr)
        rows = [json.loads(line) for line in (self.routing_dir / "outcomes.jsonl").read_text().splitlines()]
        self.assertEqual((rows[-1]["seconds"], rows[-1]["calls"], rows[-1]["candidate_approved"]), (77.7, 1, True))

    def test_outcome_does_not_guess_a_later_round_it_cannot_prove(self):
        cases = {
            "both-before": ((1000, 50.0), (900, 60.0)),         # the outcome came after both calls
            "two-after": ((1000, 50.0), (400, 60.0), (300, 70.0)),  # two calls since the outcome
            "uncovered": ((1000, 50.0), (900, 60.0), (300, 70.0)),  # an earlier call has no outcome
            "running": ((1000, 50.0), (300, 70.0, "gpt-6-sol", "started")),
            "other-model": ((1000, 50.0), (300, 70.0, "gpt-6-astra")),
        }
        for request, calls in cases.items():
            with self.subTest(request=request):
                now = self._rounds_ledger(request, *calls)
                self._earlier_outcome(request, 500, now)
                result = self.run_cli("outcome", "codex", "2", "review", "pass", "--candidate-verdict", "fail",
                                      "--model", "gpt-6-sol", "--request-id", request)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("cannot show which single call", result.stderr)

    def test_outcome_candidate_hash_is_normalized_and_commit_ids_are_explained(self):
        given = ("--seconds", "5", "--calls", "1", "--request-id", "hash-42")
        upper = self.run_cli("outcome", "codex", "2", "review", "pass", "--candidate-verdict", "fail",
                             "--candidate-hash", "sha256:" + "AB" * 32, *given)
        self.assertEqual(upper.returncode, 0, upper.stderr)
        rows = [json.loads(line) for line in (self.routing_dir / "outcomes.jsonl").read_text().splitlines()]
        self.assertEqual(rows[-1]["candidate_hash"], "ab" * 32)
        commit = self.run_cli("outcome", "codex", "2", "review", "pass", "--candidate-verdict", "fail",
                              "--candidate-hash", "c1966fda0a69c56ff498323632e908d360cfbe99", *given)
        self.assertEqual(commit.returncode, 2)
        self.assertIn("像是 git 提交号", commit.stderr)
        self.assertIn("sha256sum", commit.stderr)

    def test_review_flags_are_ignored_where_nothing_is_dispatched(self):
        result = self.run_cli("outcome", "codex", "2", "review", "pass", "--candidate-verdict", "fail",
                              "--seconds", "5", "--calls", "1", "--request-id", "flags-42",
                              "--risk", "high", "--review-author", "agy", "--exclude-review-family", "claude")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("outcome 不派发模型，用不到 --review-author、--exclude-review-family，已忽略", result.stderr)
        # A dispatch still needs both protections for review constraints.
        dispatch = self.run_cli("codex", "review this", "--review-author", "agy")
        self.assertEqual(dispatch.returncode, 2)
        self.assertIn("审查约束需要提供方命令同时使用 --risk high 和 --readonly", dispatch.stderr)

    def test_outcome_accepts_tier_names_and_explains_bad_ones(self):
        for name, tier in (("standard", 2), ("strong", 3), ("hard", 3), ("normal", 2), ("强档", 3), ("mechanical", 1)):
            with self.subTest(name=name):
                named = self.run_cli("outcome", "codex", name, "implement", "pass", "--request-id", "tier-42")
                self.assertEqual(named.returncode, 0, named.stderr)
                rows = [json.loads(line) for line in (self.routing_dir / "outcomes.jsonl").read_text().splitlines()]
                self.assertEqual(rows[-1]["tier"], tier)
        # The usual mistake: the tool name where the tier goes.
        wrong = self.run_cli("outcome", "codex", "codex", "implement", "pass", "--request-id", "tier-42")
        self.assertEqual(wrong.returncode, 2)
        self.assertIn("档位写 1、2、3", wrong.stderr)
        self.assertIn("参数顺序是 outcome <工具> <档位> <任务类型> <pass|fail>", wrong.stderr)

    def test_budget_without_an_action_shows_how_and_show_is_request(self):
        bare = self.run_cli("budget")
        self.assertEqual(bare.returncode, 2)
        self.assertIn("makewand budget request --request-id <ID>", bare.stderr)
        request = self.run_cli("budget", "request", "--request-id", "absent-42")
        for alias in (("budget", "show", "--request-id", "absent-42"), ("budget", "status", "--request-id", "absent-42"),
                      ("budget", "--request-id", "absent-42")):
            with self.subTest(alias=alias):
                result = self.run_cli(*alias)
                self.assertEqual((result.returncode, result.stdout, result.stderr),
                                 (request.returncode, request.stdout, request.stderr))

    def test_unverified_review_cannot_be_recorded_as_valid(self):
        result = self.run_cli("outcome", "codex", "3", "review", "pass", "--candidate-verdict", "unverified",
                              "--seconds", "1", "--calls", "1")
        self.assertEqual(result.returncode, 2)
        self.assertIn("cannot validate", result.stderr)

    def test_outcome_hint_includes_request_id_and_outcome_auto_links_recent_budget_attempt(self):
        import time as _time
        from makewand.shared_capacity import project
        proj_hash = project(self.work)[0]
        same_proj_scopes = lambda tid: [["tasks", tid], ["projects", f"{proj_hash}:2026-10-27"], ["machine", "2026-10-27"]]
        route_res = self.run_cli("route", "review", "normal", "--simple",
                                 "--request-id", "auto-link-42", "--caller", "claude", quota={})
        self.assertEqual(route_res.returncode, 0, route_res.stderr)
        footer_line = route_res.stdout.splitlines()[-1]
        self.assertIn("--request-id auto-link-42", footer_line)
        self.assertIn("--caller claude", footer_line)

        cfg_dir = self.base / "config"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        now = _time.time()
        budget_file = cfg_dir / "call-budget.json"
        budget_file.write_text(json.dumps({
            "schema": 2,
            "maximum": 1000,
            "scopes": {"tasks": {"auto-link-42": {"maximum": 3, "used": 1, "last_used": now}}, "projects": {}, "machine": {}, "day": "2026-10-27", "clock": now},
            "attempts": [
                {
                    "id": "a1b2c3d4e5f60718293a4b5c6d7e8f90",
                    "engine": "muse",
                    "tier": "standard",
                    "requested_model": "muse-wonder-full-1.0",
                    "readonly": True,
                    "started_at": now - 30.0,
                    "finished_at": now - 5.0,
                    "status": "completed",
                    "task_id": "auto-link-42",
                    "scopes": same_proj_scopes("auto-link-42"),
                    "result_status": "PASSED",
                    "success": True,
                    "seconds": 25.0,
                },
                {
                    "id": "b1b2c3d4e5f60718293a4b5c6d7e8f91",
                    "engine": "muse",
                    "tier": "standard",
                    "requested_model": None,
                    "readonly": True,
                    "started_at": now - 10.0,
                    "finished_at": now - 1.0,
                    "status": "completed",
                    "task_id": "unrelated-no-model",
                    "scopes": same_proj_scopes("unrelated-no-model"),
                    "result_status": "PASSED",
                    "success": True,
                    "seconds": 9.0,
                },
            ],
        }), encoding="utf-8")

        # Subshell call without --request-id or MAKEWAND_TASK_ID auto-links to auto-link-42
        out1 = self.run_cli("outcome", "muse", "3", "review", "pass",
                            "--model", "muse-wonder-full-1.0", "--effort", "xhigh")
        self.assertEqual(out1.returncode, 0, out1.stderr)
        rows = [json.loads(line) for line in (self.routing_dir / "outcomes.jsonl").read_text().splitlines()]
        self.assertEqual(rows[-1].get("request_id"), "auto-link-42")

        # Second outcome without a second recent budget attempt does not duplicate request_id,
        # even if the same project has an expired (>1h) unrecorded attempt or another project has an attempt
        budget_file.write_text(json.dumps({
            "schema": 2,
            "maximum": 1000,
            "scopes": {"tasks": {}, "projects": {}, "machine": {}, "day": "2026-10-27", "clock": now},
            "attempts": [
                {
                    "id": "01b2c3d4e5f60718293a4b5c6d7e8f00",
                    "engine": "muse",
                    "tier": "standard",
                    "requested_model": "muse-wonder-full-1.0",
                    "readonly": True,
                    "started_at": now - 7230.0,
                    "finished_at": now - 7200.0,
                    "status": "completed",
                    "task_id": "auto-link-42",
                    "scopes": same_proj_scopes("auto-link-42"),
                },
                {
                    "id": "a1b2c3d4e5f60718293a4b5c6d7e8f90",
                    "engine": "muse",
                    "tier": "standard",
                    "requested_model": "muse-wonder-full-1.0",
                    "readonly": True,
                    "started_at": now - 30.0,
                    "finished_at": now - 5.0,
                    "status": "completed",
                    "task_id": "auto-link-42",
                    "scopes": same_proj_scopes("auto-link-42"),
                },
            ],
        }), encoding="utf-8")
        out2 = self.run_cli("outcome", "muse", "3", "review", "pass",
                            "--model", "muse-wonder-full-1.0", "--effort", "xhigh")
        self.assertEqual(out2.returncode, 0, out2.stderr)
        rows = [json.loads(line) for line in (self.routing_dir / "outcomes.jsonl").read_text().splitlines()]
        self.assertIsNone(rows[-1].get("request_id"))

        # Ambiguous multiple unmatched requests for the same provider+model in the same project return None
        budget_file.write_text(json.dumps({
            "schema": 2,
            "maximum": 1000,
            "scopes": {"tasks": {}, "projects": {}, "machine": {}, "day": "2026-10-27", "clock": now},
            "attempts": [
                {
                    "id": "c1",
                    "engine": "codex",
                    "tier": "standard",
                    "requested_model": "gpt-6-sol",
                    "readonly": True,
                    "started_at": now - 20.0,
                    "finished_at": now - 5.0,
                    "status": "completed",
                    "task_id": "req-first",
                    "scopes": same_proj_scopes("req-first"),
                },
                {
                    "id": "c2",
                    "engine": "codex",
                    "tier": "standard",
                    "requested_model": "gpt-6-sol",
                    "readonly": True,
                    "started_at": now - 10.0,
                    "finished_at": now - 1.0,
                    "status": "completed",
                    "task_id": "req-second",
                    "scopes": same_proj_scopes("req-second"),
                },
            ],
        }), encoding="utf-8")
        out3 = self.run_cli("outcome", "codex", "2", "review", "pass",
                            "--model", "gpt-6-sol", "--effort", "medium")
        self.assertEqual(out3.returncode, 0, out3.stderr)
        rows = [json.loads(line) for line in (self.routing_dir / "outcomes.jsonl").read_text().splitlines()]
        self.assertIsNone(rows[-1].get("request_id"))

    def run_cli(self, *args, quota=None, policy=None, worker=False, extra_env=None):
        env = dict(os.environ)
        env.update({
            "HOME": str(self.home),
            "XDG_STATE_HOME": str(self.state_home),
            "XDG_CACHE_HOME": str(self.base / "xdg-cache"),
            "XDG_DATA_HOME": str(self.base / "xdg-data"),
            "XDG_CONFIG_HOME": str(self.base / "xdg-config"),
            "MAKEWAND_CONFIG_DIR": str(self.base / "config"),
            "MAKEWAND_NO_DAEMON": "1",
            "MW_HUB_POLICY": str(self.policy_file if policy is not None else self.missing_policy),
            "MAKEWAND_TEST_STUB_LOG": str(self.stub_log),
        })
        # 路由只认这次测试写进 HOME 的缓存，不读调用者或隔离根里的目录。
        for key in ("CODEX_HOME", "CLAUDE_CONFIG_DIR", "MUSE_DATA_DIR"):
            env.pop(key, None)
        if policy is not None:
            self.policy_file.write_text(policy, encoding="utf-8")
        if quota is None:
            env["MAKEWAND_ROUTE_QUOTA_FILE"] = str(self.missing_quota)
        else:
            self.quota_file.write_text(json.dumps(quota), encoding="utf-8")
            env["MAKEWAND_ROUTE_QUOTA_FILE"] = str(self.quota_file)
        env.pop(WORKER_ENV, None)
        if worker:
            env[WORKER_ENV] = "1"
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [sys.executable, "-I", str(LAUNCHER), *args],
            env=env, cwd=self.work, capture_output=True, text=True,
            timeout=60, stdin=subprocess.DEVNULL,
        )

    def route_json(self, *args, **kwargs):
        result = self.run_cli("route", *args, "--json", **kwargs)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    # ---------- route 文本输出 ----------

    def test_route_text_format(self):
        result = self.run_cli("route", "implement", "mechanical", "--simple", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(
            lines[0],
            "子任务：implement / mechanical → 第 1 档（1 便宜快，3 强且推理深）；每个请求默认最多 3 次调用",
        )
        candidates = [line for line in lines if CANDIDATE_LINE.match(line)]
        self.assertEqual(len(candidates), 4)
        providers = [CANDIDATE_LINE.match(line).group(2) for line in candidates]
        self.assertEqual(set(providers), {"agy", "codex", "grok", "claude"})
        agy_line = next(line for line in candidates if " agy " in line)
        self.assertIn("--tier fast --effort medium", agy_line)
        self.assertNotIn("--model", agy_line)
        self.assertNotIn("跳过：", result.stdout)
        self.assertIn("验收不过就升一档：makewand route implement mechanical --tier 2 --simple", lines)
        self.assertEqual(lines[-1], FOOTER)
        self.assertNotIn("还有", result.stdout)
        # route 只读：不写成绩和标记文件。
        self.assertFalse((self.routing_dir / "outcomes.jsonl").exists())
        self.assertFalse((self.routing_dir / "marks.json").exists())

    def test_route_execution_limits_text_and_json(self):
        for task_type in ("review", "test", "research", "doc", "implement"):
            if task_type == "implement":
                limits = (1200, 3600, 10800)
            elif task_type == "review":
                limits = (5400, 5400, 5400)
            else:
                limits = (900, 1800, 5400)
            for difficulty, timeout in zip(("mechanical", "normal", "hard"), limits):
                with self.subTest(task_type=task_type, difficulty=difficulty):
                    text = self.run_cli("route", task_type, difficulty, "--simple", quota={})
                    self.assertEqual(text.returncode, 0, text.stderr)
                    commands = [line for line in text.stdout.splitlines()
                                if CANDIDATE_LINE.match(line)]
                    self.assertTrue(commands)
                    payload = self.route_json(task_type, difficulty, "--simple", quota={})
                    self.assertTrue(payload["candidates"])
                    self.assertEqual(payload["timeout"], timeout)
                    codex_cap = 1800 if task_type == "review" else timeout
                    for item in payload["candidates"]:
                        wanted = min(timeout, codex_cap) if item["provider"] == "codex" else timeout
                        self.assertEqual(item["timeout"], wanted)
                        self.assertEqual(item["total_timeout"], wanted)
                        self.assertEqual(item["readonly"], task_type == "review")
                    commands += [item["command"] for item in payload["candidates"]]
                    for command in commands:
                        wanted = min(timeout, codex_cap) if " codex " in command else timeout
                        self.assertIn(f"--timeout {wanted} --total-timeout {wanted}", command)
                        self.assertEqual("--readonly" in command, task_type == "review")

    def test_route_timeout_tracks_tier_risk_and_explicit_total(self):
        for options in (("--tier", "3"), ("--risk", "high")):
            payload = self.route_json("implement", "mechanical", *options, quota={})
            self.assertEqual(payload["timeout"], 10800)
        overridden = self.route_json("review", "hard", "--total-timeout", "600", quota={})
        self.assertEqual(overridden["timeout"], 600)
        self.assertTrue(all(item["total_timeout"] == 600 for item in overridden["candidates"]))
        result = self.run_cli("route", "implement", "mechanical", "--total-timeout", "600", quota={})
        self.assertIn("--tier 2 --total-timeout 600", result.stdout)
        fractional = self.route_json("review", "hard", "--total-timeout", "0.5", quota={})
        self.assertEqual(fractional["timeout"], 0.5)
        self.assertTrue(fractional["candidates"])
        from makewand import cli
        import shlex
        from unittest.mock import patch
        class Parsed(Exception):
            pass
        resolve = cli._resolve_direct_timeout
        def capture(args):
            resolve(args)
            self.assertEqual(args.timeout, 0.5)
            raise Parsed()
        for item in fractional["candidates"]:
            self.assertIn("--timeout 1 --total-timeout 0.5", item["command"])
            with patch.object(sys, "argv", shlex.split(item["command"])), \
                    patch.object(cli, "_resolve_direct_timeout", capture):
                with self.assertRaises(Parsed):
                    cli._main()

    def test_route_starting_tiers_and_risk(self):
        pressed = self.run_cli("route", "test", "normal", quota={})
        self.assertIn("→ 第 1 档", pressed.stdout.splitlines()[0])
        middle = self.run_cli("route", "implement", "normal", quota={})
        self.assertIn("→ 第 2 档", middle.stdout.splitlines()[0])
        strong = self.run_cli("route", "review", "hard", quota={})
        self.assertIn("→ 第 3 档", strong.stdout.splitlines()[0])
        self.assertNotIn("验收不过就升一档", strong.stdout)
        risky = self.run_cli("route", "doc", "mechanical", "--risk", "high", quota={})
        self.assertEqual(risky.returncode, 0, risky.stderr)
        self.assertIn("→ 第 3 档", risky.stdout.splitlines()[0])

    def test_route_tier_override(self):
        result = self.run_cli("route", "implement", "hard", "--tier", "1", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertIn("→ 第 1 档", lines[0])
        self.assertIn("验收不过就升一档：makewand route implement hard --tier 2", lines)

    def test_route_budget_from_policy(self):
        result = self.run_cli("route", "implement", "mechanical", quota={},
                              policy="REQUEST_BUDGET=5\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("每个请求默认最多 5 次调用", result.stdout.splitlines()[0])
        payload = self.route_json("implement", "mechanical", quota={},
                                  policy='REQUEST_BUDGET="7"\n')
        self.assertEqual(payload["budget"], 7)

    def test_route_self_goes_last(self):
        result = self.run_cli("route", "implement", "mechanical", "--self", "agy", "--simple", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        candidates = [line for line in result.stdout.splitlines() if CANDIDATE_LINE.match(line)]
        self.assertIn(" agy ", candidates[-1])
        self.assertTrue(candidates[-1].endswith("（和你同一家，尽量不用）"))
        for line in candidates[:-1]:
            self.assertNotIn("和你同一家", line)
        payload = self.route_json("implement", "mechanical", "--self", "claude", "--simple", quota={})
        self.assertEqual(payload["candidates"][-1]["provider"], "claude")
        self.assertTrue(payload["candidates"][-1]["is_self"])
        self.assertTrue(all(not item["is_self"] for item in payload["candidates"][:-1]))

    def test_route_not_skips_same_family(self):
        result = self.run_cli("route", "implement", "mechanical", "--not", "codex", "--simple", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        providers = [CANDIDATE_LINE.match(line).group(2)
                     for line in result.stdout.splitlines() if CANDIDATE_LINE.match(line)]
        self.assertNotIn("codex", providers)
        self.assertIn("跳过：codex（与 codex 同属 openai 家族）", result.stdout)
        payload = self.route_json("implement", "mechanical", "--not", "claude", "--simple", quota={})
        self.assertEqual(payload["skipped"],
                         [{"provider": "claude", "reason": "与 claude 同属 anthropic 家族"}])

    def test_route_not_and_self_cover_agy_proxied_models(self):
        # The owner's review rule: an agy-proxied Claude model must not review Claude's work.
        result = self.run_cli("route", "review", "hard", "--not", "claude", "--self", "claude", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("跳过：grok（不派审查：11-04 修好后仍有约一半审查没给出结论）；"
                      "claude（与 claude 同属 anthropic 家族）；"
                      "agy（claude-opus-5-5-high 属于 claude 模型家族，与 claude 同家族）", result.stdout)
        self.assertNotIn("claude-opus", "\n".join(line for line in result.stdout.splitlines()
                                                  if CANDIDATE_LINE.match(line)))
        payload = self.route_json("review", "hard", "--not", "claude", quota={})
        self.assertEqual([item["candidate_id"] for item in payload["candidates"]
                          if item["model"].startswith("claude-")], [])
        self.assertIn({"provider": "agy", "reason": "claude-opus-5-5-high 属于 claude 模型家族，与 claude 同家族"},
                      payload["skipped"])
        demoted = self.route_json("review", "hard", "--self", "claude", quota={})
        flags = [item["is_self"] for item in demoted["candidates"]]
        self.assertEqual(flags, sorted(flags))
        self.assertTrue(next(item for item in demoted["candidates"]
                             if item["candidate_id"] == "agy/claude-opus-5-5-high/high")["is_self"])

    # ---------- route 的 --json ----------

    def test_route_json_structure(self):
        payload = self.route_json("implement", "mechanical", "--simple", quota={})
        self.assertEqual(payload["tier"], 1)
        self.assertEqual(payload["escalate_tier"], 2)
        self.assertEqual(payload["budget"], 3)
        self.assertEqual(payload["skipped"], [])
        self.assertEqual(len(payload["candidates"]), 4)
        for item in payload["candidates"]:
            self.assertIsInstance(item["args"], list)
            self.assertIsInstance(item["is_self"], bool)
            self.assertIsNone(item["model"])
            self.assertIsNone(item["effort"])
            self.assertIsNone(item["candidate_id"])
            self.assertEqual(
                item["command"],
                f"makewand {item['provider']} {' '.join(item['args'])}"
                " -C <目录> -f <子任务文件> --max-model-calls 1 --timeout 1200 --total-timeout 1200",
            )
        strong = self.route_json("review", "hard", "--simple", quota={})
        self.assertEqual(strong["tier"], 3)
        self.assertIsNone(strong["escalate_tier"])

    # ---------- 暂停、额度、mark 的跳过 ----------

    def test_route_paused_and_expired_pause(self):
        future = "2099-01-01T00:00"
        result = self.run_cli("route", "implement", "mechanical", quota={},
                              policy=f'PAUSED="codex:{future}"\n')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"跳过：codex（暂停到 {future}）", result.stdout)
        expired = self.run_cli("route", "implement", "mechanical", quota={},
                               policy='PAUSED="codex:2000-01-01T00:00"\n')
        self.assertNotIn("跳过：", expired.stdout)

    def test_route_quota_over_threshold(self):
        over = self.run_cli("route", "implement", "mechanical", "--simple",
                            quota={"codex": [100, "10-20 15:04"], "claude": [10, ""]})
        self.assertEqual(over.returncode, 0, over.stderr)
        self.assertIn("跳过：codex（周额度已用 100%，达到阈值 100%（10-20 15:04））", over.stdout)
        under = self.run_cli("route", "implement", "mechanical", "--simple",
                             quota={"codex": [99.9, ""], "claude": [99, ""]})
        self.assertNotIn("跳过：", under.stdout)
        payload = self.route_json("implement", "mechanical", "--simple",
                                  quota={"claude": [100, "10-18 20:00"]})
        self.assertEqual([item["provider"] for item in payload["skipped"]], ["claude"])

    def test_route_missing_quota_file_means_no_data(self):
        result = self.run_cli("route", "implement", "mechanical")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("跳过：", result.stdout)

    def test_route_no_candidates(self):
        paused_all = 'PAUSED="agy:2099-01-01T00:00 codex:2099-01-01T00:00 grok:2099-01-01T00:00 claude:2099-01-01T00:00"\n'
        result = self.run_cli("route", "implement", "mechanical", "--simple", quota={}, policy=paused_all)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("没有可用候选", result.stdout)
        self.assertIn("验收不过就升一档：makewand route implement mechanical --tier 2 --simple",
                      result.stdout.splitlines())
        top = 'PAUSED="codex:2099-01-01T00:00 agy:2099-01-01T00:00 claude:2099-01-01T00:00 grok:2099-01-01T00:00"\n'
        strong = self.run_cli("route", "review", "hard", "--simple", quota={}, policy=top)
        self.assertIn("没有可用候选", strong.stdout)
        self.assertIn("后再试", strong.stdout)
        self.assertNotIn("验收不过就升一档", strong.stdout)


    def test_route_full_skipped_list_is_complete_and_deduped(self):
        future = "2099-01-01T00:00"
        payload = self.route_json(
            "implement", "mechanical", quota={},
            policy=f'PAUSED="codex:{future} agy:{future}"\n')
        # Full catalog: codex/agy each have many model x effort combos, but
        # the skipped list holds exactly one entry per provider, in order.
        self.assertEqual(payload["skipped"], [
            {"provider": "agy", "reason": f"暂停到 {future}"},
            {"provider": "codex", "reason": f"暂停到 {future}"},
        ])
        self.assertTrue(all(item["provider"] not in ("codex", "agy")
                            for item in payload["candidates"]))


    def test_route_works_when_routing_dir_is_unusable(self):
        # State location is a regular file: the routing directory can never
        # be created there. route is read-only, so it must still answer
        # from an empty ledger instead of tracebacking on PermissionError.
        blocker = self.base / "state-file"
        blocker.write_text("not a directory", encoding="utf-8")
        result = self.run_cli(
            "route", "implement", "mechanical", "--simple", quota={},
            extra_env={"MAKEWAND_ROUTING_DIR": str(blocker / "routing")})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("子任务：implement / mechanical", result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_writes_to_an_unusable_routing_dir_fail_cleanly(self):
        blocker = self.base / "state-file"
        blocker.write_text("not a directory", encoding="utf-8")
        env = {"MAKEWAND_ROUTING_DIR": str(blocker / "routing")}
        for args, wanted in ((("mark", "codex", "6h"), "写入额度标记失败"),
                             (("outcome", "agy", "1", "review", "pass"), "写入成绩失败")):
            with self.subTest(command=args[0]):
                result = self.run_cli(*args, quota={}, extra_env=env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(wanted, result.stderr)
                self.assertNotIn("Traceback", result.stderr)


    def test_escalate_hint_keeps_effective_constraints(self):
        result = self.run_cli(
            "route", "implement", "mechanical", "--tier", "1", "--risk", "high",
            "--self", "agy", "--not", "codex", "--legacy", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            "验收不过就升一档：makewand route implement mechanical --tier 2"
            " --risk high --self agy --not codex --legacy",
            result.stdout.splitlines())
        simple = self.run_cli(
            "route", "implement", "mechanical", "--simple", "--legacy", quota={})
        self.assertEqual(simple.returncode, 0, simple.stderr)
        # --legacy has no effect together with --simple, so only --simple is carried.
        self.assertIn(
            "验收不过就升一档：makewand route implement mechanical --tier 2 --simple",
            simple.stdout.splitlines())
        plain = self.run_cli("route", "implement", "mechanical", "--simple", quota={})
        self.assertIn(
            "验收不过就升一档：makewand route implement mechanical --tier 2 --simple",
            plain.stdout.splitlines())

    # ---------- mark ----------

    def test_mark_on_one_model_leaves_its_siblings_routable(self):
        before = self.route_json("review", "hard", quota={})["candidates"]
        models = sorted({item["model"] for item in before if item["provider"] == "agy"})
        self.assertGreater(len(models), 1)
        result = self.run_cli("mark", "agy", "6h", "--model", models[0], "--reason", "周额度", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"agy 的 {models[0]}", result.stdout)
        marks = json.loads((self.routing_dir / "marks.json").read_text(encoding="utf-8"))
        self.assertEqual(list(marks), [f"agy:{models[0]}"])
        payload = self.route_json("review", "hard", quota={})
        # A mark reminds: every model is still offered, the marked one after all the others.
        self.assertEqual({item["model"] for item in payload["candidates"] if item["provider"] == "agy"}, set(models))
        marked = [index for index, item in enumerate(payload["candidates"])
                  if item["provider"] == "agy" and item["model"] == models[0]]
        others = [index for index, item in enumerate(payload["candidates"]) if index not in marked]
        self.assertTrue(marked and others)
        self.assertGreater(min(marked), max(others))
        reasons = {item["provider"]: item["reason"] for item in payload["reminders"]}
        self.assertIn(f"部分模型（{models[0]}）：额度标记未过期：周额度", reasons["agy"])

    def test_a_codex_review_gets_a_shorter_time_limit(self):
        payload = self.route_json("review", "hard", quota={})
        self.assertEqual(payload["timeout"], 5400)
        by_tool = {item["provider"]: item["command"] for item in payload["candidates"]}
        self.assertIn("--timeout 1800 --total-timeout 1800", by_tool["codex"])
        self.assertIn("--timeout 5400 --total-timeout 5400", by_tool["agy"])

    def test_a_requested_time_limit_applies_to_codex_too(self):
        payload = self.route_json("review", "hard", "--total-timeout", "4000", quota={})
        by_tool = {item["provider"]: item["command"] for item in payload["candidates"]}
        self.assertIn("--timeout 4000 --total-timeout 4000", by_tool["codex"])
        implement = self.route_json("implement", "hard", quota={})
        self.assertNotIn("provider_timeouts", implement)

    def test_high_risk_review_uses_discovered_models_and_carries_constraints(self):
        self.write_discovery_cache()
        codex_cache = self.home / ".codex" / "models_cache.json"
        codex_cache.write_text(json.dumps({"models": [
            {"slug": model, "supported_reasoning_levels": [{"effort": "high"}]}
            for model in ("gpt-5.6-terra", "gpt-6.1-terra", "gpt-6.2-astra")
        ]}))
        options = ("review", "hard", "--risk", "high", "--not", "agy",
                   "--exclude-review-family", "claude")
        payload = self.route_json(*options, quota={})
        self.assertEqual({c["model"] for c in payload["candidates"]}, {"gpt-6.2-astra"})
        command = payload["candidates"][0]["command"]
        self.assertIn("--risk high --review-author agy", command)
        self.assertIn("--exclude-review-family claude", command)
        self.assertFalse(payload["same_family_fallback"])
        # The local catalog reminds; it does not refuse a model the caller names.
        unverified = self.run_cli("codex", "--readonly", "--risk", "high", "--review-author", "agy",
                                  "--model", "gpt-6.1-terra", "--effort", "high", "fixture")
        self.assertNotEqual(unverified.returncode, 2, unverified.stderr)
        self.assertIn("提醒（不拦截）：本机目录未把 gpt-6.1-terra 列为最新强档", unverified.stderr)
        self.assertNotIn("未通过高风险审查校验", unverified.stderr)
        verified = self.run_cli("codex", "--readonly", "--risk", "high", "--review-author", "agy",
                                "--model", "gpt-6.2-astra", "--effort", "high", "fixture")
        self.assertNotIn("提醒（不拦截）", verified.stderr)
        # A protected review still needs an explicit effort: the adapter's default would differ from the validated one.
        missing_effort = self.run_cli("codex", "--readonly", "--risk", "high", "--review-author", "agy",
                                      "--model", "gpt-6.2-astra", "fixture")
        self.assertEqual(missing_effort.returncode, 2, missing_effort.stderr)
        self.assertIn("需要明确的推理档", missing_effort.stderr)
        self.assertNotIn("提醒（不拦截）", missing_effort.stderr)
        # The family rule is not a local record and still refuses.
        same_family = self.run_cli("codex", "--readonly", "--risk", "high", "--review-author", "codex",
                                   "--model", "gpt-6.2-astra", "--effort", "high", "fixture")
        self.assertEqual(same_family.returncode, 2, same_family.stderr)
        self.assertIn("同模型家族", same_family.stderr)

        same = ("review", "hard", "--risk", "high", "--not", "codex", "--exclude-review-family", "agy",
                "--exclude-review-family", "claude", "--exclude-review-family", "muse")
        denied = self.route_json(*same, quota={})
        self.assertFalse(denied["candidates"])
        fallback = self.route_json(*same, "--allow-same-family-review", quota={})
        self.assertTrue(fallback["same_family_fallback"])
        self.assertTrue(fallback["candidates"])
        self.assertIn("--allow-same-family-review", fallback["candidates"][0]["command"])
        preferred = self.route_json(*options, "--allow-same-family-review", quota={})
        self.assertFalse(preferred["same_family_fallback"])
        self.assertNotIn("--allow-same-family-review", preferred["candidates"][0]["command"])

    def test_high_risk_review_cannot_use_slim_catalog_or_default_dispatch(self):
        for args in (("route", "review", "hard", "--risk", "high"),
                     ("route", "review", "hard", "--risk", "high", "--not", "codex", "--simple"),
                     ("review", "--risk", "high"),
                     ("codex", "--readonly", "--risk", "high", "fixture")):
            with self.subTest(args=args):
                self.assertEqual(self.run_cli(*args, quota={}).returncode, 2)
        self.assertFalse(self.stub_lines())

    def test_high_risk_review_ignores_agy_display_name_without_cli_id(self):
        settings = self.home / ".gemini" / "settings.json"
        settings.parent.mkdir()
        settings.write_text(json.dumps({"available_models": ["Gemini 4 Argon (High)"]}))
        options = ("review", "hard", "--risk", "high", "--not", "codex")
        self.assertFalse(self.route_json(*options, quota={})["candidates"])
        result = self.run_cli("agy", "--readonly", "--risk", "high", "--review-author", "codex",
                              "--model", "gemini-4-argon-high", "fixture")
        self.assertNotEqual(result.returncode, 2, result.stderr)
        self.assertIn("提醒（不拦截）：本机目录未把 gemini-4-argon-high 列为最新强档", result.stderr)
        self.assertNotIn("未通过高风险审查校验", result.stderr)

    def test_high_risk_review_compares_model_versions_across_proxies(self):
        from makewand.review_policy import review_models
        discovered = {
            "agy": {"claude-opus-5-4-high": ["high"]},
            "claude": {"claude-opus-5-5": ["high"], "claude-fable-5-2": ["high"], "opus": ["high"]},
        }
        self.assertEqual(review_models(discovered), {
            ("claude", "claude-opus-5-5", "high"),
            ("claude", "claude-fable-5-2", "high"),
        })

    def test_high_risk_review_preserves_model_tier_across_proxies(self):
        from makewand.review_policy import review_models

        discovered = {
            "agy": {"gpt-6.2-luna-high": ["high"], "gpt-6.2-astra-high": ["high"]},
            "muse": {"gpt-6.2-luna": ["high"], "claude-sonnet-5-5": ["high"],
                     "gemini-4-flash": ["high"], "gpt-5.6-astra": ["high"],
                     "gpt-6.2-astra": ["high"]},
        }
        self.assertEqual(review_models(discovered), {
            ("agy", "gpt-6.2-astra-high", "high"),
            ("muse", "gpt-6.2-astra", "high"),
        })

    def test_high_risk_review_compares_namespaced_and_bare_model_lineages(self):
        from makewand.review_policy import (ReviewPolicy, review_currency_reminder, review_models,
                                            validate_review_dispatch)

        discovered = {
            "muse": {"google/gemini-3.1-pro": ["high"], "opus-4-6": ["high"],
                     "anthropic/opus-5-4": ["high"], "anthropic/claude-opus-5-5": ["high"],
                     "openai/gpt-5.6-astra": ["high"], "claude-3-opus-20240229": ["high"],
                     "openai/gpt5.6-astra": ["high"], "google/gemini3.1-pro": ["high"],
                     "anthropic/claude-3-5-sonnet-20241022": ["high"],
                     "claude-5-4-opus-20261022": ["high"]},
            "claude": {"claude-opus-5-5": ["high"]},
        }
        self.assertEqual(review_models(discovered), {
            ("claude", "claude-opus-5-5", "high"),
            ("muse", "anthropic/claude-opus-5-5", "high"),
        })
        policy = ReviewPolicy.from_options("muse", (), False)
        for model in ("claude-3-opus-20240229", "openai/gpt5.6-astra", "google/gemini3.1-pro"):
            with self.subTest(model=model):
                listed = {"muse": {model: ["high"]}}
                # An old lineage is a reminder at dispatch, never a refusal.
                self.assertEqual(validate_review_dispatch(policy, "muse", model, "high", listed), "high")
                self.assertIn(f"未把 {model} 列为最新强档", review_currency_reminder("muse", model, "high", listed))
        self.assertIsNone(review_currency_reminder("muse", "anthropic/claude-opus-5-5", "high", discovered))
        self.assertIn("未把", review_currency_reminder("muse", "anthropic/claude-opus-5-5", "high", None))

    def test_high_risk_gemma_namespace_uses_same_family_in_route_and_dispatch(self):
        model = "google/gemma-3-27b-it"
        profile = self.home / ".local" / "share" / "muse"
        catalog = profile / "model-catalog"
        catalog.mkdir(parents=True)
        (catalog / "catalog.json").write_text(json.dumps({"rows": [
            {"model_id": model, "reasoning_effort_variants": ["high"]},
        ]}))
        env = {"MUSE_DATA_DIR": str(profile)}
        route = ("review", "hard", "--risk", "high", "--review-author", "gemma-3-27b-it")
        self.assertFalse(self.route_json(*route, quota={}, extra_env=env)["candidates"])
        approved = self.route_json(*route, "--allow-same-family-review", quota={}, extra_env=env)
        self.assertTrue(approved["same_family_fallback"])
        self.assertEqual([row["model"] for row in approved["candidates"]], [model])
        command = approved["candidates"][0]["command"]
        self.assertIn("--model google/gemma-3-27b-it", command)
        self.assertIn("--allow-same-family-review", command)
        excluded = self.route_json("review", "hard", "--risk", "high", "--review-author", "codex",
                                   "--exclude-review-family", "gemma", quota={}, extra_env=env)
        self.assertFalse(excluded["candidates"])

        direct = self.run_cli("muse", "--readonly", "--risk", "high", "--review-author", "gemma-3-27b-it",
                              "--model", model, "--effort", "high", "fixture", extra_env=env)
        self.assertEqual(direct.returncode, 2, direct.stderr)
        self.assertIn("与实现方同模型家族", direct.stderr)
        self.assertFalse(self.stub_lines())

    def test_incompatible_muse_profile_does_not_hide_approved_fallback(self):
        from unittest.mock import patch
        from makewand.outcome_ledger import OutcomeLedger
        from makewand.review_policy import ReviewPolicy
        from makewand.route_select import Policy, select

        profile = self.base / "custom-muse"
        catalog = profile / "model-catalog"
        catalog.mkdir(parents=True)
        (catalog / "catalog.json").write_text(json.dumps({"rows": [
            {"model_id": "muse-wonder-1.0", "reasoning_effort_variants": ["high"]},
        ]}))
        codex = {"gpt-6.2-astra": ["high"]}
        with patch.dict(os.environ, {"HOME": str(self.home), "MUSE_DATA_DIR": str(profile)}), \
                patch("makewand.discovery._codex_effort_map", return_value=codex), \
                patch("makewand.config.has_subscription_configured", return_value=True), \
                patch("makewand.engine_selection._engine_usable", return_value=(True, "")), \
                patch("makewand.sandbox.is_bwrap_available", return_value=True):
            result = select("review", "hard", risk="high", full=True, policy=Policy(),
                            ledger=OutcomeLedger(self.routing_dir), quota_reader=lambda: {},
                            status_reader=lambda: {}, review_policy=ReviewPolicy.from_options("codex", (), True))
        self.assertEqual({row.provider for row in result.candidates}, {"codex"})

    def test_missing_cross_family_cli_does_not_hide_approved_fallback(self):
        from unittest.mock import patch
        from makewand.outcome_ledger import OutcomeLedger
        from makewand.review_policy import ReviewPolicy
        from makewand.route_select import Policy, select

        discovered = {"codex": {"gpt-6.2-astra": ["high"]},
                      "agy": {"gemini-4-argon-high": ["high"]}}
        with patch("makewand.config.has_subscription_configured", side_effect=lambda provider: provider == "agy"):
            result = select("review", "hard", risk="high", full=True, discovered=discovered,
                            policy=Policy(), ledger=OutcomeLedger(self.routing_dir),
                            quota_reader=lambda: {}, status_reader=lambda: {},
                            review_policy=ReviewPolicy.from_options("agy", (), True))
        self.assertEqual({row.provider for row in result.candidates}, {"agy"})
        self.assertIn("未找到可用", dict(result.skipped)["codex"])

    def test_high_risk_review_does_not_restore_hidden_muse_model_from_fallback(self):
        active = self.base / "muse-active"
        older = self.home / ".local" / "share" / "muse"
        model = {"model_id": "muse-wonder-1.0", "reasoning_effort_variants": ["high"]}
        for directory, entry in ((active, dict(model, visibility="hidden")), (older, model)):
            (directory / "model-catalog").mkdir(parents=True)
            (directory / "model-catalog" / "catalog.json").write_text(json.dumps({"rows": [entry]}))
        result = self.run_cli("route", "review", "hard", "--risk", "high", "--review-author",
                              "claude-opus-5-5-high", "--json", quota={}, extra_env={"MUSE_DATA_DIR": str(active)})
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["review_author_family"], "claude")
        self.assertFalse(any(row["provider"] == "muse" for row in payload["candidates"]))
        (active / "model-catalog" / "catalog.json").unlink()
        result = self.run_cli("route", "review", "hard", "--risk", "high", "--review-author",
                              "claude-opus-5-5-high", "--json", quota={}, extra_env={"MUSE_DATA_DIR": str(active)})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(row["provider"] == "muse" for row in json.loads(result.stdout)["candidates"]))

    def test_high_risk_muse_requires_latest_snapshot_in_selected_profile(self):
        active = self.base / "active-muse"
        selected = active / "model-catalog"
        selected.mkdir(parents=True)
        default = self.home / ".local" / "share" / "muse" / "model-catalog"
        default.mkdir(parents=True)
        model = {"model_id": "muse-wonder-1.0", "reasoning_effort_variants": ["high"]}
        visible = json.dumps({"rows": [model]})
        (default / "catalog.json").write_text(visible)
        route = ("route", "review", "hard", "--risk", "high", "--not", "codex", "--json")
        missing = self.base / "empty-xdg"
        missing.mkdir()
        for overrides in ({"MUSE_DATA_DIR": ""}, {"MUSE_DATA_DIR": "relative"}, {"MUSE_DATA_DIR": "~/muse"},
                          {"XDG_DATA_HOME": str(missing)}, {"MUSE_DATA_DIR": str(active)}):
            with self.subTest(overrides=overrides):
                result = self.run_cli(*route, quota={}, extra_env=overrides)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(any(row["provider"] == "muse" for row in json.loads(result.stdout)["candidates"]))

        (default / "catalog.json").unlink()
        selected = default
        old = selected / "older.json"
        old.write_text(visible)
        os.utime(old, (1_000_000, 1_000_000))
        latest = selected / "latest.json"
        env = {"MUSE_DATA_DIR": str(default.parent)}
        for content in ("", "{broken", json.dumps({"rows": [dict(model, visibility="hidden")]}), visible):
            with self.subTest(content=content):
                latest.write_text(content)
                result = self.run_cli(*route, quota={}, extra_env=env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(any(row["provider"] == "muse" for row in json.loads(result.stdout)["candidates"]),
                                 content == visible)
        (selected / "directory.json").mkdir()
        os.utime(latest, (1_100_000, 1_100_000))
        result = self.run_cli(*route, quota={}, extra_env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(any(row["provider"] == "muse" for row in json.loads(result.stdout)["candidates"]))
        from makewand.sandbox import CREDENTIAL_MAX_BYTES
        latest.write_text(visible + " " * CREDENTIAL_MAX_BYTES)
        result = self.run_cli(*route, quota={}, extra_env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(row["provider"] == "muse" for row in json.loads(result.stdout)["candidates"]))
        latest.write_text("")
        direct = self.run_cli("muse", "--readonly", "--risk", "high", "--review-author", "codex",
                              "--model", "muse-wonder-1.0", "--effort", "high", "fixture", extra_env=env)
        self.assertIn("提醒（不拦截）：本机目录未把 muse-wonder-1.0 列为最新强档", direct.stderr)
        self.assertNotIn("未通过高风险审查校验", direct.stderr)

    def test_mark_rejects_a_blank_or_ambiguous_model(self):
        for model in ("", " ", "a:b"):
            result = self.run_cli("mark", "muse", "6h", "--model", model, quota={})
            self.assertNotEqual(result.returncode, 0, model)
        self.assertFalse((self.routing_dir / "marks.json").exists())

    def test_mark_writes_and_route_lists_it_last_with_a_reminder(self):
        before = self.route_json("implement", "mechanical", quota={})
        self.assertEqual(before["reminders"], [])
        result = self.run_cli("mark", "codex", "6h", "--reason", "额度用完", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout.strip(),
                         r"^已记录：codex 约 \d{2}-\d{2} \d{2}:\d{2} 前排在后面（只提醒，不拦截）$")
        marks = json.loads((self.routing_dir / "marks.json").read_text(encoding="utf-8"))
        self.assertIn("codex", marks)
        routed = self.run_cli("route", "implement", "mechanical", quota={})
        self.assertIn("提醒（不拦截，已排到后面，以供应商当场的答复为准）：codex（额度标记未过期：额度用完）", routed.stdout)
        self.assertNotIn("跳过：codex", routed.stdout)

        after = self.route_json("implement", "mechanical", quota={})
        tools = [item["provider"] for item in after["candidates"]]
        self.assertEqual(sorted(tools), sorted(item["provider"] for item in before["candidates"]))
        marked = [index for index, tool in enumerate(tools) if tool == "codex"]
        self.assertTrue(marked)
        self.assertGreater(min(marked), max(index for index, tool in enumerate(tools) if tool != "codex"))
        self.assertEqual(after["reminders"], [{"provider": "codex", "reason": "额度标记未过期：额度用完"}])
        self.assertNotIn("codex", {item["provider"] for item in after["skipped"]})

    def test_mark_duration_formats(self):
        for provider, duration in (("agy", "93h17m"), ("grok", "2d"),
                                   ("muse", "45m"), ("claude", "30s"),
                                   ("codex", "1d2h3m4s")):
            with self.subTest(duration=duration):
                result = self.run_cli("mark", provider, duration, quota={})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"已记录：{provider} 约 ", result.stdout)

    def test_mark_invalid(self):
        for args in (("mark", "bogus", "6h"), ("mark", "codex", "6x"),
                     ("mark", "codex", "10"), ("mark", "codex", "0m"),
                     ("mark", "codex", ""), ("mark", "codex", "1h2d")):
            with self.subTest(args=args):
                result = self.run_cli(*args, quota={})
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertTrue(result.stderr.strip())
        bad_provider = self.run_cli("mark", "bogus", "6h", quota={})
        self.assertIn("legal values", bad_provider.stderr)
        bad_duration = self.run_cli("mark", "codex", "6x", quota={})
        self.assertIn("d/h/m/s", bad_duration.stderr)


    def test_mark_huge_duration_fails_cleanly_without_traceback(self):
        for duration in ("999999999999999999999d", "366d", "10000d"):
            with self.subTest(duration=duration):
                result = self.run_cli("mark", "codex", duration, quota={})
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("365", result.stderr)
                self.assertNotIn("Traceback", result.stderr)
        ok = self.run_cli("mark", "codex", "365d", quota={})
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("已记录：codex 约 ", ok.stdout)

    # ---------- outcome ----------

    def test_outcome_records_and_stats_read_it(self):
        from makewand.outcome_ledger import OutcomeLedger

        result = self.run_cli("outcome", "codex", "1", "implement", "pass",
                              "--seconds", "12", "--calls", "1", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.strip().splitlines()), 1)
        self.assertIn("codex", result.stdout)
        self.assertIn("pass", result.stdout)
        ledger = OutcomeLedger(self.routing_dir)
        stats = ledger.stats("codex", 1, "implement")
        self.assertEqual(stats.count, 1)
        self.assertGreater(stats.alpha, 1.9)
        self.assertAlmostEqual(stats.avg_seconds, 12.0, delta=0.5)
        self.assertAlmostEqual(stats.avg_calls, 1.0, delta=0.1)
        failed = self.run_cli("outcome", "codex", "1", "implement", "fail", quota={})
        self.assertEqual(failed.returncode, 0, failed.stderr)
        stats = OutcomeLedger(self.routing_dir).stats("codex", 1, "implement")
        self.assertEqual(stats.count, 2)
        self.assertGreater(stats.beta, 1.9)
        rows = [json.loads(line) for line in
                (self.routing_dir / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["passed"] for row in rows], [True, False])
        routed = self.run_cli("route", "implement", "mechanical", quota={})
        self.assertEqual(routed.returncode, 0, routed.stderr)

    def test_outcome_invalid(self):
        for args in (("outcome", "codex", "9", "implement", "pass"),
                     ("outcome", "codex", "1", "bogus", "pass"),
                     ("outcome", "bogus", "1", "implement", "pass"),
                     ("outcome", "codex", "1", "implement", "maybe"),
                     ("outcome", "codex", "1", "implement", "pass", "--seconds", "-1"),
                     ("outcome", "codex", "1", "implement", "pass", "--calls", "-2")):
            with self.subTest(args=args):
                result = self.run_cli(*args, quota={})
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertTrue(result.stderr.strip())

    # ---------- route 非法参数 ----------

    def test_route_invalid_args(self):
        cases = (
            (("route", "bogus", "normal"), "review"),
            (("route", "implement", "bogus"), "mechanical"),
            (("route", "implement", "normal", "--tier", "4"), "legal values"),
            (("route", "implement", "normal", "--not", "bogus"), "legal values"),
            (("route", "implement", "normal", "--self", "bogus"), "legal values"),
            (("route", "implement", "normal", "--risk", "medium"), ""),
            (("route", "implement", "normal", "--tier", "abc"), ""),
            (("route",), ""),
        )
        for args, hint in cases:
            with self.subTest(args=args):
                result = self.run_cli(*args, quota={})
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertTrue(result.stderr.strip())
                if hint:
                    self.assertIn(hint, result.stderr)


    # ---------- 缩写解析（新命令拒绝，旧命令保持 master 行为） ----------

    def test_new_commands_reject_abbreviated_options(self):
        for args in (("route", "implement", "mechanical", "--jso"),
                     ("mark", "codex", "6h", "--reas", "x"),
                     ("outcome", "codex", "1", "implement", "pass", "--mod", "m")):
            with self.subTest(args=args):
                result = self.run_cli(*args, quota={})
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertTrue(result.stderr.strip())

    def test_old_commands_keep_abbreviated_options(self):
        # status is an old command: --jso still resolves to --json.
        result = self.run_cli("status", "--jso", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["engine"], "python")
        # Global options in front of a subcommand keep abbreviated form too.
        routed = self.run_cli("--repo-tr", "trusted", "route", "implement",
                              "mechanical", "--simple", quota={})
        self.assertEqual(routed.returncode, 0, routed.stderr)
        self.assertIn("子任务：implement / mechanical", routed.stdout)

    def test_high_risk_dispatch_translates_the_effort_instead_of_refusing_it(self):
        common = ("--readonly", "--risk", "high", "--review-author", "codex", "fixture")
        translated = self.run_cli("claude", "--model", "claude-fable-5-2", "--effort", "ultra", *common)
        self.assertNotEqual(translated.returncode, 2, translated.stderr)
        self.assertIn("提醒（不拦截）：claude 的 claude-fable-5-2 不提供推理档 ultra，本次按 max 执行", translated.stderr)
        self.assertNotIn("型号或推理档已变化", translated.stderr)
        same = self.run_cli("claude", "--model", "claude-fable-5-2", "--effort", "max", *common)
        self.assertNotIn("不提供推理档", same.stderr)
        no_model = self.run_cli("claude", "--effort", "high", *common)
        self.assertEqual(no_model.returncode, 2, no_model.stderr)
        self.assertIn("需要用 --model 指定精确型号", no_model.stderr)

    def test_rereview_lists_grok_and_carries_the_option(self):
        # First reviews leave Grok out (owner, 2026-11-06); re-review rounds may use any model (2026-11-27).
        first = self.route_json("review", "normal", quota={})
        self.assertNotIn("grok", {item["provider"] for item in first["candidates"]})
        self.assertIn({"provider": "grok", "reason": "不派审查：11-04 修好后仍有约一半审查没给出结论"}, first["skipped"])
        again = self.route_json("review", "normal", "--rereview", quota={})
        grok = [item for item in again["candidates"] if item["provider"] == "grok"]
        self.assertTrue(grok)
        self.assertIn("--readonly", grok[0]["command"])
        self.assertNotIn("grok", {item["provider"] for item in again["skipped"]})
        text = self.run_cli("route", "review", "normal", "--rereview", "--tier", "2", quota={})
        self.assertEqual(text.returncode, 0, text.stderr)
        hint = next(line for line in text.stdout.splitlines() if line.startswith("验收不过就升一档："))
        self.assertIn("--rereview", hint.split())
        # The high-risk rule keeps excluding Grok whatever the round.
        strict = self.route_json("review", "hard", "--risk", "high", "--not", "codex", "--rereview", quota={})
        self.assertNotIn("grok", {item["provider"] for item in strict["candidates"]})
        wrong = self.run_cli("route", "implement", "normal", "--rereview", quota={})
        self.assertEqual(wrong.returncode, 2, wrong.stderr)
        self.assertIn("--rereview 只用于 route review", wrong.stderr)

    def test_rereview_simple_exclusions_survive_escalation(self):
        import shlex
        args = ("review", "normal", "--rereview", "--simple", "--tier", "2",
                "--review-author", "gemini-4-neon-high",
                "--exclude-review-family", "claude", "--exclude-review-family", "codex")
        text = self.run_cli("route", *args, quota={})
        self.assertEqual(text.returncode, 0, text.stderr)
        hint = next(line.split("：", 1)[1] for line in text.stdout.splitlines() if line.startswith("验收不过就升一档："))
        follow = shlex.split(hint)
        self.assertEqual(follow[:2], ["makewand", "route"])
        for options, tier, expected in ((args, 2, {"grok", "muse"}), (follow[2:], 3, {"grok"})):
            result = self.route_json(*options, quota={})
            self.assertEqual(result["tier"], tier)
            self.assertEqual({row["provider"] for row in result["candidates"]}, expected)

    def test_rereview_simple_excludes_native_family_without_model_field(self):
        result = self.route_json("review", "hard", "--rereview", "--simple",
                                 "--not", "codex", "--exclude-review-family", "claude", quota={})
        self.assertEqual({row["provider"] for row in result["candidates"]}, {"agy", "grok"})

    def test_rereview_resolves_model_author_and_rejects_conflicting_tool(self):
        args = ("review", "hard", "--rereview", "--review-author", "claude-opus-5-5-high")
        result = self.route_json(*args, quota={})
        self.assertTrue(any(row["provider"] == "agy" for row in result["candidates"]))
        for row in result["candidates"]:
            self.assertNotEqual(row["provider"], "claude")
            self.assertNotIn("claude", row["model"])
        conflict = self.run_cli("route", *args, "--not", "agy", quota={})
        self.assertEqual(conflict.returncode, 2, conflict.stderr)
        self.assertIn("家族须一致", conflict.stderr)
        tool = self.route_json("review", "hard", "--rereview", "--review-author", "agy", quota={})
        self.assertTrue(tool["candidates"])
        self.assertNotIn("agy", {row["provider"] for row in tool["candidates"]})

    def write_discovery_cache(self):
        """把只有这次测试才有的模型写进 discovery 会读的本地缓存。"""
        codex = self.home / ".codex" / "models_cache.json"
        codex.parent.mkdir(parents=True)
        codex.write_text(json.dumps({"models": [
            {"slug": "gpt-6-luna-fixture", "visibility": "list",
             "supported_reasoning_levels": [{"effort": "low"}, {"effort": "high"}]},
            {"slug": "gpt-5.6", "visibility": "list",
             "supported_reasoning_levels": [{"effort": "low"}]},
        ]}), encoding="utf-8")
        agy = self.home / ".cache" / "makewand" / "agy_models_cache.json"
        agy.parent.mkdir(parents=True)
        agy.write_text(json.dumps({"updated_at": 0, "models": [
            {"id": "gemini-4-flash-low", "description": "Flash low"},
            {"id": "gemini-4-flash-high", "description": "Flash high"},
            {"id": "gemini-3.8-flash-medium", "description": "legacy flash"},
        ]}), encoding="utf-8")

    def stub_lines(self):
        if not self.stub_log.exists():
            return []
        return [line for line in self.stub_log.read_text(encoding="utf-8").splitlines() if line.strip()]

    def assert_full_candidate_line(self, line):
        match = CANDIDATE_LINE.match(line)
        self.assertIsNotNone(match, line)
        provider, args, label = match.group(2), match.group(3), match.group(4)
        self.assertIn(provider, label)
        self.assertIn("--model ", args)
        model = args.split("--model ", 1)[1].split()[0]
        self.assertIn(model, label)
        if provider == "agy":
            self.assertNotIn("--effort", args)
            self.assertIn("-", model)
            effort = model.rsplit("-", 1)[-1]
        else:
            self.assertIn("--effort ", args)
            effort = args.split("--effort ", 1)[1].split()[0]
        self.assertIn(effort, label)
        return provider, model, effort

    # ---------- 完整目录 ----------

    def test_route_default_uses_discovery_cache_not_the_network(self):
        self.write_discovery_cache()
        payload = self.route_json("implement", "mechanical", quota={})
        self.assertEqual(payload["tier"], 1)
        ids = {item["candidate_id"] for item in payload["candidates"]}
        self.assertIn("codex/gpt-6-luna-fixture/low", ids)
        self.assertIn("codex/gpt-6-luna-fixture/high", ids)
        self.assertNotIn("codex/gpt-6-luna/low", ids)
        self.assertNotIn("codex/gpt-5.6/low", ids)
        self.assertIn("agy/gemini-4-flash-low/low", ids)
        self.assertNotIn("agy/gemini-4-argon-low/low", ids)
        self.assertNotIn("agy/gemini-3.8-flash-medium/medium", ids)
        self.assertNotIn("agy/gemini-4-flash-high/high", ids)
        agy = next(item for item in payload["candidates"]
                   if item["candidate_id"] == "agy/gemini-4-flash-low/low")
        self.assertEqual(agy["provider"], "agy")
        self.assertEqual(agy["model"], "gemini-4-flash-low")
        self.assertEqual(agy["effort"], "low")
        self.assertEqual(agy["args"], ["--model", "gemini-4-flash-low"])
        codex = next(item for item in payload["candidates"]
                     if item["candidate_id"] == "codex/gpt-6-luna-fixture/low")
        self.assertEqual(codex["model"], "gpt-6-luna-fixture")
        self.assertEqual(codex["effort"], "low")
        self.assertEqual(codex["args"], ["--model", "gpt-6-luna-fixture", "--effort", "low"])
        for item in payload["candidates"]:
            self.assertEqual(item["candidate_id"], f"{item['provider']}/{item['model']}/{item['effort']}")
            self.assertIn("--model", item["command"])
        self.assertFalse(any(line.split()[0] == "agy" for line in self.stub_lines()), self.stub_lines())

    def test_route_simple_uses_one_discovered_model_per_tool(self):
        self.write_discovery_cache()
        result = self.run_cli("route", "implement", "mechanical", "--simple", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        candidates = [line for line in result.stdout.splitlines() if CANDIDATE_LINE.match(line)]
        self.assertEqual(len(candidates), 4)
        self.assertIn("--model gemini-4-flash-low", result.stdout)
        self.assertIn("--model gpt-6-luna-fixture", result.stdout)
        self.assertNotIn("gemini-3.8-flash-medium", result.stdout)
        self.assertNotIn("还有", result.stdout)
        self.assertEqual(result.stdout.splitlines()[-1], FOOTER)
        both = self.run_cli("route", "implement", "mechanical", "--simple", "--legacy", quota={})
        self.assertEqual(both.returncode, 0, both.stderr)

        def commands(stdout):
            found = set()
            for line in stdout.splitlines():
                match = CANDIDATE_LINE.match(line)
                if match:
                    found.add(match.group(2) + " " + match.group(3))
            return found

        self.assertEqual(commands(result.stdout), commands(both.stdout))

    def test_route_simple_tracks_catalog_changes_without_refreshing_or_inventing_ids(self):
        self.write_discovery_cache()
        path = self.home / ".cache" / "makewand" / "agy_models_cache.json"
        for model in ("gemini-5-nova-high", "gemini-6-nova-xhigh", None):
            ids = ["claude-opus-7-0-high", "gemini-9-pro-orchestrator-high", "gemini-6-flash-low"]
            if model:
                ids.append(model)
            path.write_text(json.dumps({"verbatim_ids": True, "models": ids}), encoding="utf-8")
            result = self.route_json("review", "hard", "--simple", quota={})
            agy = [item for item in result["candidates"] if item["provider"] == "agy"]
            self.assertEqual([item["model"] for item in agy], [model] if model else [])
            if agy:
                self.assertIn("--model " + model, agy[0]["command"])
                self.assertNotIn("--effort", agy[0]["args"])
        self.assertFalse(any(line.startswith("agy ") for line in self.stub_lines()))

    def test_route_legacy_includes_old_models_from_the_cache(self):
        self.write_discovery_cache()
        payload = self.route_json("implement", "mechanical", "--legacy", quota={})
        ids = {item["candidate_id"] for item in payload["candidates"]}
        self.assertIn("codex/gpt-5.6/low", ids)
        self.assertIn("agy/gemini-3.8-flash-medium/medium", ids)
        old = next(item for item in payload["candidates"]
                   if item["candidate_id"] == "agy/gemini-3.8-flash-medium/medium")
        self.assertEqual(old["args"], ["--model", "gemini-3.8-flash-medium"])
        self.assertNotIn("--effort", old["args"])
        self.assertEqual(old["effort"], "medium")

    def test_route_text_lists_five_and_points_at_json_for_the_rest(self):
        result = self.run_cli("route", "implement", "mechanical", quota={})
        self.assertEqual(result.returncode, 0, result.stderr)
        shown = [line for line in result.stdout.splitlines() if CANDIDATE_LINE.match(line)]
        self.assertEqual(len(shown), 5)
        for line in shown:
            self.assert_full_candidate_line(line)
        payload = self.route_json("implement", "mechanical", quota={})
        hidden = len(payload["candidates"]) - 5
        self.assertGreater(hidden, 0)
        self.assertIn(f"还有 {hidden} 个，用 --json 看全部", result.stdout)
        self.assertEqual(result.stdout.count("还有"), 1)
        self.assertGreater(len(payload["candidates"]), 5)
        self.assertEqual(result.stdout.splitlines()[-1], FOOTER)
        self.assertFalse(any(line.split()[0] == "agy" for line in self.stub_lines()), self.stub_lines())

    def test_outcome_model_and_effort_are_visible_to_candidate_stats(self):
        from makewand.outcome_ledger import OutcomeLedger

        passed = self.run_cli(
            "outcome", "codex", "2", "implement", "pass",
            "--model", "gpt-6.1-sol", "--effort", "medium",
            "--seconds", "4", "--calls", "1", quota={},
        )
        self.assertEqual(passed.returncode, 0, passed.stderr)
        self.assertIn("model=gpt-6.1-sol", passed.stdout)
        self.assertIn("effort=medium", passed.stdout)
        failed = self.run_cli(
            "outcome", "codex", "2", "implement", "fail",
            "--model", "gpt-6-astra", "--effort", "high", quota={},
        )
        self.assertEqual(failed.returncode, 0, failed.stderr)
        ledger = OutcomeLedger(self.routing_dir)
        sol = ledger.stats("codex", 2, "implement", model="gpt-6.1-sol", effort="medium")
        self.assertEqual(sol.count, 1)
        self.assertGreater(sol.alpha, 1.9)
        self.assertAlmostEqual(sol.avg_seconds, 4.0, delta=0.5)
        astra = ledger.stats("codex", 2, "implement", model="gpt-6-astra", effort="high")
        self.assertEqual(astra.count, 1)
        self.assertGreater(astra.beta, 1.9)
        self.assertEqual(ledger.stats("codex", 2, "implement").count, 2)
        self.assertEqual(ledger.stats("codex", 2, "implement", model="gpt-6.1-sol").count, 1)
        rows = [json.loads(line) for line in
                (self.routing_dir / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0]["model"], "gpt-6.1-sol")
        self.assertEqual(rows[0]["effort"], "medium")
        self.assertEqual(rows[1]["model"], "gpt-6-astra")
        self.assertEqual(rows[1]["effort"], "high")

    def test_models_refresh_calls_explicit_refresh_with_fake_runner(self):
        import io
        import time
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from unittest.mock import patch

        import makewand.cli as cli
        import makewand.discovery as discovery

        cache = self.home / ".cache" / "makewand" / "agy_models_cache.json"
        cache.parent.mkdir(parents=True)
        cache.write_text(json.dumps({
            "updated_at": time.time(),
            "models": [{"id": "gemini-3-old", "description": "old"}],
        }), encoding="utf-8")
        self.assertGreater(cache.stat().st_size, 30)
        marker = cache.with_name(cache.name + ".attempt")
        state = discovery._agy_cache_state(cache)
        marker.write_text(state, encoding="utf-8")
        discovery._AGY_FAILED_REFRESHES[str(cache)] = (time.monotonic(), state)
        self.addCleanup(discovery._AGY_FAILED_REFRESHES.pop, str(cache), None)

        calls = []

        def runner(argv, **kwargs):
            calls.append((list(argv), kwargs.get("timeout")))
            return SimpleNamespace(
                returncode=0,
                stdout="gemini-4-argon-high\tGemini 4 Argon (High)\n",
            )

        real = discovery.refresh_agy_models_cache

        def spy(*args, **kwargs):
            self.assertIsNone(kwargs.get("runner"))
            self.assertEqual(kwargs.get("timeout"), discovery.AGY_MODELS_REFRESH_TIMEOUT_SECONDS)
            forwarded = dict(kwargs)
            forwarded["runner"] = runner
            return real(*args, **forwarded)

        env = {
            "HOME": str(self.home),
            "MAKEWAND_CONFIG_DIR": str(self.base / "config"),
            "XDG_DATA_HOME": str(self.base / "xdg-data"),
            "XDG_CACHE_HOME": str(self.base / "xdg-cache"),
            "MAKEWAND_TEST_STUB_LOG": str(self.stub_log),
        }
        with patch.dict(os.environ, env, clear=False), \
             patch("makewand.discovery.refresh_agy_models_cache", side_effect=spy) as refresh, \
             redirect_stdout(io.StringIO()) as captured:
            cli.cmd_models(SimpleNamespace(refresh=True))

        refresh.assert_called_once()
        self.assertEqual(calls, [(["agy", "models"], discovery.AGY_MODELS_REFRESH_TIMEOUT_SECONDS)])
        self.assertEqual(discovery.AGY_MODELS_REFRESH_TIMEOUT_SECONDS, 60.0)
        stored = json.loads(cache.read_text(encoding="utf-8"))
        self.assertEqual([item["id"] for item in stored["models"]], ["gemini-4-argon-high"])
        self.assertFalse(marker.exists())
        self.assertNotIn(str(cache), discovery._AGY_FAILED_REFRESHES)
        self.assertIn("gemini-4-argon-high", captured.getvalue())
        self.assertNotIn("gemini-3-old", captured.getvalue())
        self.assertFalse(any(line.split()[0] == "agy" for line in self.stub_lines()), self.stub_lines())

    # ---------- worker 拒绝与帮助 ----------


    def test_help_lists_new_commands(self):
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in ("route", "mark", "outcome"):
            self.assertIn(name, result.stdout)
        route_help = self.run_cli("route", "--help")
        self.assertEqual(route_help.returncode, 0, route_help.stderr)
        self.assertIn("--simple", route_help.stdout)
        self.assertIn("--legacy", route_help.stdout)
        outcome_help = self.run_cli("outcome", "--help")
        self.assertEqual(outcome_help.returncode, 0, outcome_help.stderr)
        self.assertIn("--model", outcome_help.stdout)
        self.assertIn("--effort", outcome_help.stdout)
        models_help = self.run_cli("models", "--help")
        self.assertEqual(models_help.returncode, 0, models_help.stderr)
        self.assertIn("--refresh", models_help.stdout)


class RoutingCommandDocsTests(unittest.TestCase):
    def test_commands_are_documented_where_the_cli_is_listed(self):
        # #81 added route, mark and outcome; mark and outcome were documented nowhere.
        for path in (REPO_ROOT / "README.md", REPO_ROOT / "skills" / "makewand-orchestrator" / "SKILL.md"):
            text = path.read_text(encoding="utf-8")
            for command in ("makewand route", "makewand mark", "makewand outcome"):
                with self.subTest(doc=path.name, command=command):
                    self.assertIn(command, text)


if __name__ == "__main__":
    unittest.main()
