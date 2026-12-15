"""route / mark / outcome 子命令的实现。

- ``route`` 默认在完整目录里选（``select(full=True)``）。候选来自 discovery
  已经落盘的缓存，额度读取可以刷新快照。可信模式也可按策略兑现 Codex 赠送的额度重置。
  ``--simple`` 退回精简三档表；``--legacy`` 把旧版本模型纳入完整目录的排序。
  文本最多列这一档的前 5 个候选。
- ``mark`` 把一家工具标记为额度受限，到期前路由把它排在后面并提醒（不拦截）；
- ``outcome`` 追加一条验收成绩，供之后的 Thompson 采样使用。
  ``--model`` / ``--effort`` 可选，写进账本后按候选统计。

额度默认走 route_select 的官方读取。环境变量 MAKEWAND_ROUTE_QUOTA_FILE
指向一个 JSON 文件时改用文件内容，格式如
``{"claude": [91, "10-18 20:00"], "codex": [93, ""]}``，不再调用
makewand-server；文件缺失或损坏时当作没有额度数据。
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import sys
import tempfile
import time
from datetime import datetime
from functools import partial
from pathlib import Path

from makewand.outcome_ledger import OutcomeLedger
from makewand.route_select import _family_reason, _mark_reason, _pause_reason, default_quota_reader, load_policy, select
from makewand.routing_catalog import PROVIDER_FAMILIES, TASK_TYPES

__all__ = [
    "cmd_mark",
    "cmd_outcome",
    "cmd_route",
    "parse_duration",
]

EXIT_USAGE_ERROR = 2
_QUOTA_FILE_ENV = "MAKEWAND_ROUTE_QUOTA_FILE"
_TEXT_CANDIDATE_LIMIT = 5
_OUTCOME_HINT = (
    "验收后记录成绩：makewand outcome <工具> <档> <类型> pass|fail"
    " --model <模型> --effort <推理深度>"
    " --request-id <请求ID> --caller <发起工具>"
    "（review 另带 --candidate-verdict pass|fail|unverified 与实测 --seconds/--calls，批准须带 --candidate-hash <SHA256>）"
)
# Codex reviews finished within 692 seconds over two weeks; a hung one holds its only slot.
_CODEX_REVIEW_TIMEOUT = 1800
_DURATION_PART = re.compile(r"(\d+)([dhms])")
_UNIT_SECONDS = {"d": 86400, "h": 3600, "m": 60, "s": 1}
_UNIT_ORDER = {"d": 0, "h": 1, "m": 2, "s": 3}
_DURATION_HINT = "时长格式不对：只用 d/h/m/s 组合，例如 6h、93h17m、2d、45m"
_MAX_DURATION_SECONDS = 365 * 86400
_MAX_DURATION_HINT = "时长太长：最长支持 365 天（例如 365d、8760h）"
_RETRY_HINT = "本请求有 UNKNOWN/超时记录；同一子任务换工具也属于重试，先核对用户授权。"


def _fail(message: str):
    print(message, file=sys.stderr)
    raise SystemExit(EXIT_USAGE_ERROR)


def parse_duration(text) -> int:
    """把 6h、93h17m、2d、45m 这类时长解析成秒。

    只接受 d/h/m/s 组合，每种单位最多一次且顺序固定，总时长必须为正。
    非法输入抛 ValueError，信息里带合法例子。
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"invalid duration {text!r}; {_DURATION_HINT}")
    value = text.strip()
    total = 0
    seen = set()
    last_order = -1
    position = 0
    while position < len(value):
        match = _DURATION_PART.match(value, position)
        if match is None:
            raise ValueError(f"invalid duration {text!r}; {_DURATION_HINT}")
        unit = match.group(2)
        if unit in seen or _UNIT_ORDER[unit] < last_order:
            raise ValueError(f"invalid duration {text!r}; {_DURATION_HINT}")
        seen.add(unit)
        last_order = _UNIT_ORDER[unit]
        total += int(match.group(1)) * _UNIT_SECONDS[unit]
        position = match.end()
    if total <= 0:
        raise ValueError(f"invalid duration {text!r}; duration must be positive; {_DURATION_HINT}")
    if total > _MAX_DURATION_SECONDS:
        raise ValueError(f"invalid duration {text!r}; {_MAX_DURATION_HINT}; {_DURATION_HINT}")
    return total


def _validate_provider(raw) -> str:
    if isinstance(raw, str) and raw.strip().lower() in PROVIDER_FAMILIES:
        return raw.strip().lower()
    legal = ", ".join(PROVIDER_FAMILIES)
    raise ValueError(f"invalid provider {raw!r}; legal values: {legal}")


def _quota_reader_from_env():
    """MAKEWAND_ROUTE_QUOTA_FILE 已设置时返回文件读取器，否则 None。

    返回 None 时 select 使用默认的 makewand-server 读取。一旦设置了
    环境变量就只认文件：读不到或格式不对时返回空 dict，不回退到外部命令。
    """
    path = os.environ.get(_QUOTA_FILE_ENV, "").strip()
    if not path:
        return None
    quota_path = Path(path).expanduser()

    def reader():
        try:
            data = json.loads(quota_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        quota = {}
        for name, entry in data.items():
            if not isinstance(name, str) or not name.strip():
                continue
            percent, resets = _quota_entry(entry)
            if percent is None:
                continue
            quota[name.strip().lower()] = (percent, resets)
        return quota

    return reader


def _quota_entry(entry):
    resets = ""
    if isinstance(entry, (list, tuple)):
        if not entry:
            return None, ""
        percent = entry[0]
        if len(entry) > 1 and entry[1] is not None:
            resets = str(entry[1])
    else:
        percent = entry
    if isinstance(percent, bool) or not isinstance(percent, (int, float)):
        return None, ""
    number = float(percent)
    if not math.isfinite(number):
        return None, ""
    return number, resets


def _execution_options(task_type, difficulty, tier=1, total_timeout=None) -> dict:
    timeouts = (1200, 3600, 10800) if task_type == "implement" else (900, 1800, 5400)
    timeout = timeouts[max(("mechanical", "normal", "hard").index(difficulty), tier - 1)]
    if total_timeout is not None:
        timeout = total_timeout
    if float(timeout).is_integer():
        timeout = int(timeout)
    options = {"timeout": timeout, "total_timeout": timeout, "readonly": task_type == "review"}
    if task_type == "review" and total_timeout is None and timeout > _CODEX_REVIEW_TIMEOUT:
        options["provider_timeouts"] = {"codex": _CODEX_REVIEW_TIMEOUT}
    return options


def weekly_forecasts(policy) -> dict:
    """Provider -> warning for the pools that run out before their reset. Display only."""
    from makewand.pacing import weekly_forecast
    forecasts = {}
    for provider, gate in (("codex", policy.codex_max_weekly), ("claude", policy.claude_max_weekly)):
        try:
            note = weekly_forecast(provider, gate)
        except Exception:
            note = None
        if note:
            forecasts[provider] = note
    return forecasts


def _request_arguments(execution_options, *, include_maximum=False):
    parts = []
    request_id = execution_options.get("request_id")
    if request_id:
        parts += ["--request-id=" + request_id] if request_id.startswith("-") else ["--request-id", request_id]
        if include_maximum:
            parts += ["--max-model-calls", str(execution_options["request_budget"])]
    if execution_options.get("caller"):
        parts += ["--caller", execution_options["caller"]]
    if execution_options.get("budget_file"):
        parts += ["--call-budget-file", shlex.quote(execution_options["budget_file"])]
    return parts


def _is_same_review_family(candidate, options):
    from makewand.review_policy import review_model_family
    return review_model_family(candidate.provider, candidate.model) == options.get("review_author_family")


def _command_for(candidate, execution_options) -> str:
    model_args = [shlex.quote(value) for value in candidate.args] if execution_options.get("review_author") else candidate.args
    parts = ["makewand", candidate.provider, *model_args,
             "-C", "<目录>", "-f", "<子任务文件>", "--max-model-calls",
             str(execution_options.get("request_budget", 1))]
    parts += _request_arguments(execution_options)
    timeout = execution_options.get("provider_timeouts", {}).get(candidate.provider)
    parts += ["--timeout", str(math.ceil(timeout or execution_options["timeout"])),
              "--total-timeout", str(timeout or execution_options["total_timeout"])]
    if execution_options["readonly"]:
        parts.append("--readonly")
    if execution_options.get("review_author"):
        parts.extend(("--risk", "high", "--review-author", shlex.quote(execution_options["review_author"])))
        for family in execution_options["exclude_review_family"]:
            parts.extend(("--exclude-review-family", family))
        if execution_options.get("allow_same_family_review") and _is_same_review_family(candidate, execution_options):
            parts.append("--allow-same-family-review")
    if execution_options.get("no_capacity_wait"):
        parts.append("--no-capacity-wait")
    if execution_options.get("repo_trust") == "untrusted":
        parts.extend(("--repo-trust", "untrusted"))
    return " ".join(parts)


def _candidate_payload(item, execution_options) -> dict:
    payload = {
        "provider": item.provider,
        "model": item.model,
        "effort": item.effort,
        "candidate_id": item.candidate_id,
        "args": list(item.args),
        "label": item.label,
        "is_self": bool(item.is_self),
        "command": _command_for(item, execution_options),
        **execution_options,
    }
    timeout = payload.pop("provider_timeouts", {}).get(item.provider)
    if timeout:
        payload.update(timeout=timeout, total_timeout=timeout)
    return payload


def _restore_codex_reset(policy, result, not_tool) -> bool:
    """A used-up Codex gets no dispatch once route skips it, so the check also runs here.

    Only for a route that would otherwise have offered Codex; True means select again.
    """
    from makewand.codex_reset_credit import restore_quota
    from makewand.model_quota import quota_reason
    # A mark is a reminder now; the official gate is still a skip. Either may hide a redeemable reset.
    reason = dict(result.skipped).get("codex") or dict(getattr(result, "reminders", ())).get("codex")
    now = time.time()
    if (not reason or os.environ.get(_QUOTA_FILE_ENV, "").strip()
            or _family_reason("codex", not_tool) or _pause_reason(policy, "codex", now)):
        return False
    try:
        ledger = OutcomeLedger()
        mark = ledger.active_marks().get("codex")
        gate = quota_reason("codex", policy=policy)
        mark_text = _mark_reason(mark, now)
        if not ((mark_text and mark_text in reason) or (gate and gate in reason)) or not restore_quota("route"):
            return False
        # The reset restored the whole weekly pool, so marks on single models go too.
        for name, held in ledger.active_marks().items():
            if name == "codex" or name.startswith("codex:"):
                ledger.mark(name, time.time(), "额度已由赠送重置恢复", only_if=held)
        return True
    except (ValueError, OSError):
        return False


def cmd_route(args) -> None:
    task_type = args.task_type
    difficulty = args.difficulty
    risk_raw = getattr(args, "risk", None) or "low"
    risk = risk_raw if risk_raw in ("low", "high") else "low"
    self_tool = getattr(args, "self_tool", None)
    not_tool = getattr(args, "not_tool", None)
    repo_trust = getattr(args, "repo_trust", "trusted")
    request_id = getattr(args, "request_id", None)
    retry_approved = bool(getattr(args, "retry_approved", False))
    if self_tool is not None:
        try:
            self_tool = _validate_provider(self_tool)
        except ValueError as error:
            _fail(f"错误：--self {error}")
    simple = bool(getattr(args, "simple", False))
    rereview = bool(getattr(args, "rereview", False))
    if rereview and task_type != "review":
        _fail("错误：--rereview 只用于 route review（复审轮）")
    review_policy = None
    exclude_families = frozenset()
    author = getattr(args, "review_author", None)
    excludes = getattr(args, "exclude_review_family", [])
    allow_same = bool(getattr(args, "allow_same_family_review", False))
    if task_type == "review" and risk == "high":
        from makewand.review_policy import ReviewPolicy, review_family
        try:
            if author and not_tool and review_family(author) != review_family(not_tool):
                raise ValueError("代理实现方请用 --review-author 替换 --not，两者同时提供时家族须一致")
            author = author or not_tool or self_tool
            review_policy = ReviewPolicy.from_options(author, excludes, allow_same)
            if simple or getattr(args, "legacy", False) or getattr(args, "route_tier", None) not in (None, 3):
                raise ValueError("高风险审查需要完整目录和第 3 档")
        except ValueError as error:
            _fail(f"错误：{error}。可用 --not 或 --review-author 指定实现方")
    elif task_type == "review" and rereview and not allow_same and (author or excludes):
        from makewand.review_policy import review_family
        try:
            exclude_families = frozenset(review_family(name) for name in excludes)
            if author:
                author_family = review_family(author)
                if not_tool and review_family(not_tool) != author_family:
                    raise ValueError("代理实现方请用 --review-author 替换 --not，两者同时提供时家族须一致")
                exclude_families |= {author_family}
                if author.lower() in PROVIDER_FAMILIES:
                    # An explicit tool name has always excluded that entire tool.
                    not_tool = not_tool or author
        except ValueError as error:
            _fail(f"错误：{error}")
    elif author or excludes or allow_same:
        _fail("错误：审查约束需要 route review --risk high")
    from makewand.health import load_status_cache
    try:
        policy = load_policy()
    except ValueError as error:
        _fail(f"错误：{error}")
    quota_reader = _quota_reader_from_env()
    if quota_reader is None and repo_trust == "untrusted":
        quota_reader = partial(default_quota_reader, repo_trust=repo_trust)
    options = dict(
        risk=risk,
        self_tool=self_tool,
        not_tool=not_tool if review_policy is None else None,
        review_policy=review_policy,
        tier_override=getattr(args, "route_tier", None),
        policy=policy,
        quota_reader=quota_reader,
        full=not simple,
        include_legacy=bool(getattr(args, "legacy", False)) and not simple,
        request_id=request_id,
        retry_approved=retry_approved,
        status_reader=load_status_cache,
        rereview=rereview,
        exclude_families=exclude_families,
    )
    try:
        try:
            result = select(task_type, difficulty, ledger=OutcomeLedger(), **options)
            if (review_policy is None and repo_trust == "trusted" and "gpt" not in exclude_families
                    and _restore_codex_reset(policy, result, not_tool)):
                result = select(task_type, difficulty, ledger=OutcomeLedger(), **options)
        except PermissionError:
            if getattr(args, "request_id", None):
                raise ValueError("cannot verify request routing history; restore readable state before dispatch")
            # Read-only state directory: fall back to an empty ledger and still
            # produce a normal route answer instead of a traceback.
            with tempfile.TemporaryDirectory(prefix="makewand-route-empty-") as empty:
                result = select(task_type, difficulty, ledger=OutcomeLedger(Path(empty) / "routing"), **options)
    except (ValueError, OSError) as error:
        _fail(f"错误：{error}")
    budget = int(getattr(policy, "request_budget", 3) or 3)
    execution_options = _execution_options(task_type, difficulty, result.tier, getattr(args, "total_timeout", None))
    execution_options["repo_trust"] = repo_trust
    if review_policy is not None:
        execution_options.update(review_author=author, review_author_family=review_policy.author_family,
                                 exclude_review_family=sorted(review_policy.excluded_families),
                                 allow_same_family_review=allow_same)
    no_capacity_wait = bool(getattr(args, "no_capacity_wait", False))
    if no_capacity_wait:
        execution_options["no_capacity_wait"] = True
    if getattr(args, "request_id", None):
        budget = int(os.environ.get("MAKEWAND_MAX_MODEL_CALLS") or budget)
        execution_options.update(request_id=args.request_id, request_budget=budget)
        if getattr(args, "call_budget_file", None):
            execution_options["budget_file"] = args.call_budget_file
    if getattr(args, "caller", None):
        execution_options["caller"] = args.caller

    uncertain = []
    if request_id and not retry_approved:
        from makewand.budget_watch import uncertain_attempts
        uncertain = uncertain_attempts(request_id, execution_options.get("budget_file"))
    retry_required = bool(uncertain or result.retry_approval_required)
    if getattr(args, "json", False):
        payload = {
            "tier": result.tier,
            "candidates": [_candidate_payload(item, execution_options) for item in result.candidates],
            **execution_options,
            "skipped": [
                {"provider": provider, "reason": reason}
                for provider, reason in result.skipped
            ],
            # Still offered, listed after the others: local records remind, they do not gate.
            "reminders": [
                {"provider": provider, "reason": reason}
                for provider, reason in result.reminders
            ],
            "escalate_tier": None if retry_required else result.escalate_tier,
            "budget": budget,
        }
        if retry_required:
            payload.update(retry_approval_required=True, retry_warning=_RETRY_HINT, uncertain_attempts=uncertain)
        if review_policy is not None:
            payload["same_family_fallback"] = any(_is_same_review_family(row, execution_options) for row in result.candidates)
            if not result.candidates:
                payload["review_policy_warning"] = "无符合约束的候选，核对本机目录、额度和排除项。只有用户明确允许时才启用同家族回退。"
        forecasts = weekly_forecasts(policy)
        if forecasts:
            payload["quota_warnings"] = list(forecasts.values())
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    shown = result.candidates
    hidden = 0
    if len(shown) > _TEXT_CANDIDATE_LIMIT:
        hidden = len(shown) - _TEXT_CANDIDATE_LIMIT
        shown = shown[:_TEXT_CANDIDATE_LIMIT]
    lines = [
        f"子任务：{task_type} / {difficulty} → 第 {result.tier} 档"
        f"（1 便宜快，3 强且推理深）；每个请求默认最多 {budget} 次调用"
    ]
    if retry_required:
        lines.append(f"  注意：{_RETRY_HINT}")
    for index, item in enumerate(shown, 1):
        line = f"  {index}. {_command_for(item, execution_options)}   # {item.label}"
        if item.is_self:
            line += "（和你同一家，尽量不用）"
        lines.append(line)
    if hidden:
        lines.append(f"  还有 {hidden} 个，用 --json 看全部")
    if result.skipped:
        skipped = "；".join(f"{provider}（{reason}）" for provider, reason in result.skipped)
        lines.append(f"  跳过：{skipped}")
    if result.reminders:
        reminders = "；".join(f"{provider}（{reason}）" for provider, reason in result.reminders)
        lines.append(f"  提醒（不拦截，已排到后面，以供应商当场的答复为准）：{reminders}")
    lines.extend(f"  注意：{note}" for note in weekly_forecasts(policy).values())
    if review_policy is not None and any(_is_same_review_family(row, execution_options) for row in shown):
        lines.append("  本次候选使用了明确批准的同家族回退。")
    if not result.candidates and not retry_required:
        if review_policy is not None:
            lines.append("  无符合约束的候选。核对目录、额度和排除项，再确认是否允许同家族回退。")
        elif result.escalate_tier is not None:
            lines.append("  没有可用候选：可以升一档，或等额度恢复、暂停结束后再试。")
        else:
            lines.append("  没有可用候选：已是最高档，等额度恢复、暂停结束后再试。")
    if result.escalate_tier is not None and not retry_required:
        # Carry the constraints that shaped this answer, so following the
        # hint re-runs the same selection one tier up instead of silently
        # dropping --risk/--self/--not/--simple/--legacy.
        escalate_cmd = f"makewand route {task_type} {difficulty} --tier {result.escalate_tier}"
        if getattr(args, "total_timeout", None) is not None:
            escalate_cmd += f" --total-timeout {args.total_timeout:g}"
        if risk == "high":
            escalate_cmd += " --risk high"
        if repo_trust == "untrusted":
            escalate_cmd += " --repo-trust untrusted"
        if no_capacity_wait:
            escalate_cmd += " --no-capacity-wait"
        if self_tool:
            escalate_cmd += f" --self {self_tool}"
        if not_tool and str(not_tool).strip():
            escalate_cmd += f" --not {str(not_tool).strip()}"
        if rereview:
            escalate_cmd += " --rereview"
            if author:
                escalate_cmd += f" --review-author {shlex.quote(author)}"
            for name in excludes:
                escalate_cmd += f" --exclude-review-family {shlex.quote(name)}"
        if simple:
            escalate_cmd += " --simple"
        elif bool(getattr(args, "legacy", False)):
            escalate_cmd += " --legacy"
        request_arguments = _request_arguments(execution_options, include_maximum=True)
        if request_arguments:
            escalate_cmd += " " + " ".join(request_arguments)
        lines.append(f"验收不过就升一档：{escalate_cmd}")
    outcome_hint = _OUTCOME_HINT
    rid = execution_options.get("request_id")
    if rid:
        rid_arg = ("--request-id=" + rid) if rid.startswith("-") else f"--request-id {rid}"
        outcome_hint = outcome_hint.replace("--request-id <请求ID>", rid_arg, 1)
    caller = execution_options.get("caller")
    if caller:
        outcome_hint = outcome_hint.replace("--caller <发起工具>", f"--caller {caller}", 1)
    budget_file = execution_options.get("budget_file")
    if budget_file:
        outcome_hint = outcome_hint.replace(
            "（review ",
            f" --call-budget-file {shlex.quote(budget_file)} （review ",
            1,
        )
    lines.append(
        "派活遇到 429 / 额度用完：makewand mark <工具> <剩余时长>（只限某个模型时加 --model <模型>）；"
        + outcome_hint
    )
    print("\n".join(lines))


def _infer_recent_request_id(
    ledger: OutcomeLedger,
    provider: str,
    model: str | None,
    budget_file: str | None = None,
    max_age_seconds: float = 3600.0,
    existing_rows: list[dict] | None = None,
) -> str | None:
    """When `makewand outcome` is called in a fresh shell without `--request-id`
    or `MAKEWAND_TASK_ID`, match the most recent completed call in `call-budget.json`
    for the same provider (and model, if specified) that still lacks an outcome row.
    """
    try:
        from makewand.execution_contract import identifier
        from makewand.layered_budget import default_path, project_ref

        path_str = budget_file or os.environ.get("MAKEWAND_CALL_BUDGET_FILE") or default_path()
        if not path_str:
            return None
        current_project = project_ref()
        data = json.loads(Path(path_str).expanduser().read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    attempts = data.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        return None

    def _matches_project(entry: dict) -> bool:
        scopes = entry.get("scopes")
        if not isinstance(scopes, list):
            return False
        for item in scopes:
            if isinstance(item, list) and len(item) == 2 and item[0] == "projects" and isinstance(item[1], str):
                proj_hash = item[1].rpartition(":")[0] or item[1]
                return proj_hash == current_project
        return False

    now = time.time()
    recorded_counts: dict[tuple[str, str], int] = {}
    recorded_model_counts: dict[tuple[str, str, str | None], int] = {}
    recorded_ts: dict[tuple[str, str], list[float]] = {}
    recorded_model_ts: dict[tuple[str, str, str | None], list[float]] = {}
    rows_to_scan = existing_rows if existing_rows is not None else ledger._read_rows(strict=False)
    for row in rows_to_scan:
        if not isinstance(row, dict):
            continue
        req_id = row.get("request_id")
        prov = row.get("provider")
        if isinstance(req_id, str) and req_id and isinstance(prov, str) and prov:
            recorded_counts[(req_id, prov)] = recorded_counts.get((req_id, prov), 0) + 1
            rm = row.get("model")
            norm_rm = rm.strip() if isinstance(rm, str) and rm.strip() else None
            recorded_model_counts[(req_id, prov, norm_rm)] = (
                recorded_model_counts.get((req_id, prov, norm_rm), 0) + 1
            )
            r_ts = row.get("ts")
            if not isinstance(r_ts, bool) and isinstance(r_ts, (int, float)) and math.isfinite(r_ts):
                recorded_ts.setdefault((req_id, prov), []).append(float(r_ts))
                recorded_model_ts.setdefault((req_id, prov, norm_rm), []).append(float(r_ts))

    attempt_counts: dict[tuple[str, str], int] = {}
    attempt_model_counts: dict[tuple[str, str, str | None], int] = {}
    recent_attempt_ts: dict[tuple[str, str], list[float]] = {}
    recent_attempt_model_ts: dict[tuple[str, str, str | None], list[float]] = {}
    cross_project_tasks: set[str] = set()
    for entry in attempts:
        if not isinstance(entry, dict):
            continue
        tid = entry.get("task_id")
        if isinstance(tid, str) and tid.strip():
            tid = tid.strip()
            if not _matches_project(entry):
                cross_project_tasks.add(tid)
                continue
        else:
            continue
        if entry.get("status") != "completed":
            continue
        eng = entry.get("engine")
        if isinstance(eng, str) and eng:
            attempt_counts[(tid, eng)] = attempt_counts.get((tid, eng), 0) + 1
            em = entry.get("requested_model")
            norm_em = em.strip() if isinstance(em, str) and em.strip() else None
            attempt_model_counts[(tid, eng, norm_em)] = (
                attempt_model_counts.get((tid, eng, norm_em), 0) + 1
            )
            a_ts = entry.get("finished_at") if entry.get("finished_at") is not None else entry.get("started_at")
            if (
                not isinstance(a_ts, bool)
                and isinstance(a_ts, (int, float))
                and math.isfinite(a_ts)
                and -300.0 <= now - float(a_ts) <= max_age_seconds
            ):
                recent_attempt_ts.setdefault((tid, eng), []).append(float(a_ts))
                recent_attempt_model_ts.setdefault((tid, eng, norm_em), []).append(float(a_ts))

    norm_model = model.strip() if isinstance(model, str) and model.strip() else None
    candidate_tasks: list[str] = []
    for entry in reversed(attempts):
        if not isinstance(entry, dict) or entry.get("status") != "completed":
            continue
        if entry.get("engine") != provider:
            continue
        if not _matches_project(entry):
            continue
        task_id = entry.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            continue
        task_id = task_id.strip()
        if task_id in cross_project_tasks:
            continue
        try:
            identifier(task_id, "request_id")
        except ValueError:
            continue
        ts = entry.get("finished_at") if entry.get("finished_at") is not None else entry.get("started_at")
        if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts):
            continue
        ts_val = float(ts)
        if not (-300.0 <= now - ts_val <= max_age_seconds):
            continue
        req_model = entry.get("requested_model")
        norm_req_model = req_model.strip() if isinstance(req_model, str) and req_model.strip() else None
        if norm_req_model != norm_model:
            continue
        prov_recent_attempts = recent_attempt_ts.get((task_id, provider), [])
        model_recent_attempts = recent_attempt_model_ts.get((task_id, provider, norm_model), [])
        prov_recent_outcomes = [
            t for t in recorded_ts.get((task_id, provider), []) if -300.0 <= now - t <= max_age_seconds
        ]
        model_recent_outcomes = [
            t
            for t in recorded_model_ts.get((task_id, provider, norm_model), [])
            if -300.0 <= now - t <= max_age_seconds
        ]
        floor_ts = math.floor(ts_val)
        if (
            attempt_counts.get((task_id, provider), 0) > recorded_counts.get((task_id, provider), 0)
            and attempt_model_counts.get((task_id, provider, norm_model), 0)
            > recorded_model_counts.get((task_id, provider, norm_model), 0)
            and len(prov_recent_attempts) > len(prov_recent_outcomes)
            and len(model_recent_attempts) > len(model_recent_outcomes)
            and sum(1 for t in prov_recent_attempts if t >= ts_val)
            > sum(1 for t in prov_recent_outcomes if t >= floor_ts)
            and sum(1 for t in model_recent_attempts if t >= ts_val)
            > sum(1 for t in model_recent_outcomes if t >= floor_ts)
        ):
            if task_id not in candidate_tasks:
                candidate_tasks.append(task_id)
    return candidate_tasks[0] if len(candidate_tasks) == 1 else None


def _candidate_hash(value):
    """The full candidate diff's SHA256, lowercased; a git commit id is the usual mistake (12 runs)."""
    text = str(value).strip()
    if text[:7].lower() == "sha256:":
        text = text[7:]
    if re.fullmatch(r"[0-9a-fA-F]{64}", text):
        return text.lower()
    if re.fullmatch(r"[0-9a-fA-F]{40}", text):
        raise ValueError("--candidate-hash 要的是完整候选差异的 SHA256（64 位十六进制），收到的 40 位像是 git 提交号；"
                         "可用 git diff <基线>...<候选> | sha256sum 计算")
    return text  # anything else is reported by the ledger


def _measured_call(provider, model, request_id, rows, budget_file=None):
    """Measured seconds and calls of the only call an outcome can be about, from call-budget.json.

    Filled only when that is provable: the ledger still lists every call of this
    request (its task counter equals the unreleased calls listed, so none was compacted away),
    every call of this provider in it completed, and either it made exactly one call and no
    outcome of it is recorded for the request yet, or (a later round) exactly one of its calls
    started after its newest outcome there while each earlier call has one. An outcome is
    recorded after the call it is about, so that call is the only candidate. A named model
    must be the one the call asked for. The seconds are the ones measured around the run,
    not wall-clock differences. Anything else returns None and the caller must pass
    measured values.
    """
    try:
        from makewand.layered_budget import default_path

        path = Path(budget_file or os.environ.get("MAKEWAND_CALL_BUDGET_FILE") or default_path()).expanduser()
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("attempts"), list):
        return None
    # A released (refunded) reservation never ran and no longer counts in the task counter.
    calls = [entry for entry in data["attempts"] if isinstance(entry, dict) and entry.get("task_id") == request_id
             and entry.get("status") != "released"]
    scopes = data.get("scopes")
    tasks = scopes.get("tasks") if isinstance(scopes, dict) else None
    counter = tasks.get(request_id) if isinstance(tasks, dict) else None
    used = counter.get("used") if isinstance(counter, dict) else None
    if isinstance(used, bool) or not isinstance(used, int) or used != len(calls):
        return None
    def _is_reaped_dead(entry):
        return entry.get("status") == "started" and entry.get("lease_reaped") is True

    mine = [entry for entry in calls if entry.get("engine") == provider]
    if not mine or any(entry.get("status") != "completed" and not _is_reaped_dead(entry) for entry in mine):
        return None
    completed = [entry for entry in mine if entry.get("status") == "completed"]
    if not completed:
        return None
    recorded = [row for row in rows or ()
                if isinstance(row, dict) and row.get("request_id") == request_id and row.get("provider") == provider]

    def moment(value):
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None

    wanted = model.strip() if isinstance(model, str) and model.strip() else None
    if not recorded:
        candidates = completed
        if len(candidates) > 1 and wanted is not None:
            candidates = [e for e in candidates
                          if isinstance(e.get("requested_model"), str) and e["requested_model"].strip() == wanted]
        if len(candidates) != 1:
            return None
        call = candidates[0]
    else:
        newest = [moment(row.get("ts")) for row in recorded]
        started = [moment(entry.get("started_at")) for entry in completed]
        if None in newest or None in started:
            return None
        later = [entry for entry, start in zip(completed, started) if start > max(newest)]
        if len(later) > 1 and wanted is not None:
            later = [e for e in later
                     if isinstance(e.get("requested_model"), str) and e["requested_model"].strip() == wanted]
        dead_count = sum(1 for entry in mine if _is_reaped_dead(entry))
        if len(later) != 1 or not (len(completed) - 1 <= len(recorded) <= len(completed) - 1 + dead_count):
            return None
        call = later[0]
    asked = call.get("requested_model")
    if wanted is not None and not (isinstance(asked, str) and asked.strip() == wanted):
        return None
    seconds = call.get("seconds")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        return None
    return round(float(seconds), 1), 1


def cmd_mark(args) -> None:
    try:
        provider = _validate_provider(args.provider)
        raw_duration = getattr(args, "duration", None)
        clear_flag = bool(getattr(args, "clear", False))
        norm_duration = raw_duration.strip().lower() if isinstance(raw_duration, str) else None
        if clear_flag and norm_duration not in (None, "", "0s", "clear"):
            raise ValueError("--clear 不能与受限时长同时使用")
        clear_requested = clear_flag or norm_duration in ("0s", "clear")
        reason = getattr(args, "reason", None) or ""
        model = getattr(args, "mark_model", None)
        if model is not None and (not model.strip() or ":" in model):
            raise ValueError(f"invalid model {model!r}")
        key = f"{provider}:{model.strip()}" if model else provider
        subject = f"{provider} 的 {model.strip()}" if model else provider
        if clear_requested:
            OutcomeLedger().mark(key, 0.0, reason or "cleared")
            print(f"已清除：{subject} 的额度标记")
            return
        if not raw_duration:
            raise ValueError("请指定受限时长（如 6h），或使用 --clear / 0s 清除标记")
        seconds = parse_duration(raw_duration)
        until = time.time() + seconds
        OutcomeLedger().mark(key, until, reason)
        when = datetime.fromtimestamp(until).strftime("%m-%d %H:%M")
    except ValueError as error:
        _fail(f"错误：{error}")
    except OverflowError:
        _fail(f"错误：{_MAX_DURATION_HINT}")
    except OSError as error:
        _fail(f"错误：写入额度标记失败：{error}")
    print(f"已记录：{subject} 约 {when} 前排在后面（只提醒，不拦截）")


def cmd_outcome(args) -> None:
    try:
        provider = _validate_provider(args.provider)
        tier = args.outcome_tier
        if tier not in (1, 2, 3):
            raise ValueError(f"invalid tier {tier!r}; legal values: 1, 2, 3")
        task_type = args.task_type
        if task_type not in TASK_TYPES:
            legal = ", ".join(TASK_TYPES)
            raise ValueError(f"invalid task type {task_type!r}; legal values: {legal}")
        seconds = getattr(args, "seconds", None)
        if seconds is not None and (not math.isfinite(seconds) or seconds < 0):
            raise ValueError("invalid --seconds: must be a non-negative number")
        calls = getattr(args, "calls", None)
        if calls is not None and calls < 0:
            raise ValueError("invalid --calls: must be a non-negative integer")
        model = getattr(args, "model", None)
        effort = getattr(args, "effort", None)
        passed = args.result == "pass"
        details = {}
        verdict = getattr(args, "candidate_verdict", None)
        failure_kind = getattr(args, "failure_kind", None)
        if task_type == "review" and not passed and verdict == "fail" and not failure_kind:
            raise ValueError(
                "审查有效并打回候选请用 `review pass --candidate-verdict fail`；"
                "只有在审查工具本身故障（如超时、输出无效、配额/启动失败）时才记 `review fail` 并附 `--failure-kind <类型>`"
            )
        if verdict is None and task_type == "review":
            # Recorded anyway: a missing verdict must not cost the row or invite made-up timings.
            print("makewand: warning: review outcome without --candidate-verdict; the code verdict "
                  "(pass|fail|unverified) is what shows whether cross-model review is worth it. "
                  "It needs measured --seconds and actual --calls (taken from the call ledger when this "
                  "provider made one call in this request since its last outcome, and every earlier call "
                  "has one); if you have none, record as is.",
                  file=sys.stderr)
        if verdict is not None:
            details.update(review_validated=passed, candidate_approved={"pass": True, "fail": False, "unverified": None}[verdict])
        for name in ("caller", "request_id", "candidate_hash", "failure_kind"):
            value = getattr(args, name, None)
            if value is not None:
                details[name] = _candidate_hash(value) if name == "candidate_hash" else value
        ledger = OutcomeLedger()
        budget_file = getattr(args, "call_budget_file", None)
        recorded = ledger.record(
            provider, tier, task_type, passed,
            seconds=seconds, calls=calls, model=model, effort=effort,
            infer_request_id=(
                lambda rows: _infer_recent_request_id(
                    ledger,
                    provider,
                    model,
                    budget_file=budget_file,
                    existing_rows=rows,
                )
            ),
            measure=lambda request_id, rows: _measured_call(provider, model, request_id, rows, budget_file),
            require_measured=verdict is not None,
            **details,
        )
    except ValueError as error:
        _fail(f"错误：{error}")
    except OSError as error:
        _fail(f"错误：写入成绩失败：{error}")
    if (seconds is None or calls is None) and recorded.get("seconds") is not None and recorded.get("calls") is not None:
        print(f"makewand: 从调用账本补上实测 --seconds {recorded['seconds']:g} --calls {recorded['calls']}"
              f"（请求 {recorded.get('request_id')}）", file=sys.stderr)
    if not recorded.get("request_id"):
        # Recorded anyway: an unlinked row still counts, it just cannot be matched to its call.
        print("makewand: warning: outcome not linked to a dispatched call: no --request-id or "
              "MAKEWAND_TASK_ID, and no single recent unrecorded call of this provider/model "
              "to link automatically. Pass the request id the dispatch used.", file=sys.stderr)
    detail = ""
    if model or effort:
        detail = f"（model={model or '-'} effort={effort or '-'}）"
    print(f"已记录：{provider} 第 {tier} 档 {task_type} {args.result}{detail}")
