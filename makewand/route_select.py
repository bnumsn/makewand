"""选择器：在起始档的候选里去掉不可用的，再用 Thompson 采样排序。

``select`` 不写账本、不调用模型。policy、quota_reader、ledger、rng、now
都可以注入。额度读不到的一家不排除，留给派活时的失败处理。

不可用的原因按这个顺序取第一条：

- 这类任务不派给这一家（``TASK_TYPE_SKIPS``：审查不派 grok；``rereview=True`` 的复审轮不适用）；
- policy 的 PAUSED 里还没到期的；
- 账本里还没过期的额度标记；
- 当前账号/模型的有效拒绝记录、官方周额度策略及各额度窗口保护阈值；
- ``not_tool`` 的同家族候选：provider 同家族，或所带模型属于该工具的模型家族
  （按 discovery.model_family；agy 代理的 claude-* 属于 claude，gpt-oss 属于 codex）。

可用候选按目录顺序各采样一次 Beta(alpha, beta)，采样值大的排前面。
``is_self`` 的整体排在所有非 self 之后，模型家族同 ``self_tool`` 的也算 self。
采样值相同则保持目录顺序。

``full=True`` 时候选来自完整目录（``candidates(tier, full=True)``），
Thompson 采样用候选级统计（provider/model/effort/task_type）。
默认不含 legacy；``include_legacy=True`` 才把旧模型放进排序。
``discovered`` 可注入；不注入就读 discovery 的本地缓存，读不到用内置默认。
``full=False``（默认）仍走精简三档表和 provider/tier/task_type 统计。
"""

from __future__ import annotations

import math
import os
import random
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

from makewand.discovery import model_family
from makewand.outcome_ledger import OutcomeLedger
from makewand.routing_catalog import PROVIDER_MODEL_FAMILIES, candidates, escalate, family, starting_tier

__all__ = [
    "DEFAULT_CLAUDE_MAX_WEEKLY",
    "DEFAULT_CODEX_MAX_WEEKLY",
    "DEFAULT_REQUEST_BUDGET",
    "HALF_LIFE_DAYS",
    "quota_argv",
    "QUOTA_TIMEOUT_SECONDS",
    "Pause",
    "Policy",
    "RouteCandidate",
    "RouteResult",
    "default_policy_path",
    "default_quota_reader",
    "load_policy",
    "parse_quota_text",
    "select",
]

DEFAULT_CODEX_MAX_WEEKLY = 100
DEFAULT_CLAUDE_MAX_WEEKLY = 100
DEFAULT_REQUEST_BUDGET = 3
HALF_LIFE_DAYS = 14
# Sample weight runs from 1.0 for the cheapest catalog position down to 1 - spread for the last.
COST_WEIGHT_SPREAD = 0.2
# Task types route never offers to a provider (owner, 2026-11-06): after the 11-04 fixes
# Grok still gave no verdict on half of its reviews. Calling `makewand grok` directly still works.
TASK_TYPE_SKIPS = {"review": {"grok": "不派审查：11-04 修好后仍有约一半审查没给出结论"}}

# 官方额度命令是已安装 Go 组件的 `quota` 子命令（与 cli._find_go_binary 同样查找）。
# 找不到组件、超时或输出不可用时当作没有数据。
QUOTA_TIMEOUT_SECONDS = 60

_QUOTA_PROVIDERS = ("codex", "claude")
_POLICY_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_PAUSE_ENTRY = re.compile(r"([A-Za-z][A-Za-z0-9_-]*):(\d{4}-\d{2}-\d{2}T\d{2}:\d{2})\Z")
_QUOTA_HEADER = re.compile(r"(?:[\u2500\u2014\-]){2,}\s*([A-Za-z][A-Za-z0-9_-]*)\b")
_QUOTA_WEEKLY = re.compile(
    r"weekly\s+([0-9]+(?:\.[0-9]+)?)%\s*used(?:\s*\(\s*resets\s+([^)]*?)\s*\))?",
    re.IGNORECASE,
)
_HEADER_MARK = "\u2500\u2014-"


@dataclass(frozen=True)
class Pause:
    """一条 PAUSED。``until`` 是本地时间对应的 epoch 秒，``text`` 是原文时间。"""

    name: str
    until: float
    text: str


@dataclass(frozen=True)
class Policy:
    """分派策略。缺文件或缺字段时用默认阈值，暂停列表为空。"""

    codex_max_weekly: float = DEFAULT_CODEX_MAX_WEEKLY
    claude_max_weekly: float = DEFAULT_CLAUDE_MAX_WEEKLY
    paused: tuple = ()
    request_budget: int = DEFAULT_REQUEST_BUDGET

    def __post_init__(self) -> None:
        object.__setattr__(self, "codex_max_weekly", float(self.codex_max_weekly))
        object.__setattr__(self, "claude_max_weekly", float(self.claude_max_weekly))
        object.__setattr__(self, "paused", tuple(self.paused))
        object.__setattr__(self, "request_budget", _coerce_budget(self.request_budget))

    def pause_for(self, provider: str) -> Optional[Pause]:
        key = provider.strip().lower()
        for item in self.paused:
            if item.name == key:
                return item
        return None


@dataclass(frozen=True)
class RouteCandidate:
    """一个排好序的可用候选。``args`` 是传给 makewand 的参数。

    model、effort、candidate_id 只在完整目录（``select(..., full=True)``）里有值。
    精简三档表的候选这三个字段是 None，原有字段的含义不变。
    """

    provider: str
    args: tuple
    label: str
    is_self: bool
    sampled_score: float
    model: Optional[str] = None
    effort: Optional[str] = None
    candidate_id: Optional[str] = None


@dataclass(frozen=True)
class RouteResult:
    """一次选择的结果。``escalate_tier`` 是下一档，已经是 3 档时为 None。"""

    tier: int
    candidates: list
    skipped: list
    escalate_tier: Optional[int]
    retry_approval_required: bool = False
    # (provider, text) of candidates that stay available but are listed after
    # the others: a quota mark or a stored refusal. Local records remind; they
    # do not gate.
    reminders: list = field(default_factory=list)


def default_policy_path() -> Path:
    """策略文件路径。MW_HUB_POLICY 优先，否则是 ~/.config/mw-hub/policy。"""
    override = os.environ.get("MW_HUB_POLICY", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "mw-hub" / "policy"


def load_policy(path: Union[str, Path, None] = None) -> Policy:
    """读取 bash 风格的 KEY=VALUE 策略。

    支持空行、``#`` 注释、可选的 ``export`` 前缀，以及单引号或双引号。
    显式 ``path`` 优先于 MW_HUB_POLICY。文件不存在、不可读或无法解码时用默认值。

    PAUSED 是空格分隔的 ``name:YYYY-MM-DDTHH:MM``（本地时间）。解析失败的
    条目忽略，其余保留；同名时以后出现的为准。
    """
    file_path = Path(path).expanduser() if path is not None else default_policy_path()
    try:
        text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return Policy()
    values = _parse_policy_text(text)
    return Policy(
        codex_max_weekly=_parse_limit(values.get("CODEX_MAX_WEEKLY"), DEFAULT_CODEX_MAX_WEEKLY),
        claude_max_weekly=_parse_limit(values.get("CLAUDE_MAX_WEEKLY"), DEFAULT_CLAUDE_MAX_WEEKLY),
        paused=_parse_pauses(values.get("PAUSED", "")),
        request_budget=_parse_budget(values.get("REQUEST_BUDGET")),
    )


def parse_quota_text(text: Optional[str]) -> dict:
    """解析 ``makewand-server quota`` 的人类可读输出。

    返回 ``{provider: (used_percent, resets_text)}``。段落标题形如
    ``── claude``，周额度行形如 ``weekly  84% used  (resets 10-20 15:04)``。
    没有 resets 时第二项是空字符串。认不出的文本返回空 dict，不抛异常。
    同一段里只取第一条 weekly 用量，避免被 “per-model weekly cap” 盖掉。
    """
    if not isinstance(text, str) or not text.strip():
        return {}
    found = {}
    provider = None
    for line in text.splitlines():
        header = _header_provider(line)
        if header is not None:
            provider = header
            continue
        if provider is None or provider in found:
            continue
        match = _QUOTA_WEEKLY.search(line)
        if match is None:
            continue
        try:
            percent = float(match.group(1))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(percent):
            continue
        resets = match.group(2)
        resets_text = f"resets {resets.strip()}" if resets and resets.strip() else ""
        found[provider] = (percent, resets_text)
    return found


def _header_provider(line: str) -> Optional[str]:
    stripped = line.strip()
    if not stripped or stripped[0] not in _HEADER_MARK:
        return None
    match = _QUOTA_HEADER.match(stripped)
    if match is None:
        return None
    return match.group(1).strip().lower()


def quota_argv():
    """官方额度命令的 argv；找不到 Go 组件时返回 None。"""
    from makewand.cli import _find_go_binary
    binary = _find_go_binary()
    return (binary, "quota", "--json") if binary else None


def default_quota_reader(*, repo_trust="trusted") -> dict:
    """运行官方 quota 命令并解析。失败时返回空 dict，不抛异常。"""
    argv = quota_argv()
    if argv is None:
        return {}
    if repo_trust == "untrusted":
        argv = (*argv, "--repo-trust", "untrusted")
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=QUOTA_TIMEOUT_SECONDS,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    stdout = completed.stdout if isinstance(getattr(completed, "stdout", None), str) else ""
    try:
        import json
        structured = json.loads(stdout)
        if isinstance(structured, dict):
            # The native command refreshes the account-keyed snapshot. Reuse
            # the existing identity/freshness validation, including every
            # independent model/window, rather than parsing display lines.
            from makewand.health import _get_official_subscription_quota
            return {provider: _get_official_subscription_quota(provider) or False
                    for provider in _QUOTA_PROVIDERS}
    except (ValueError, TypeError):
        pass
    try:
        return parse_quota_text(stdout)
    except Exception:
        return {}


def select(
    task_type: str,
    difficulty: str,
    risk: str = "low",
    self_tool: Optional[str] = None,
    not_tool: Optional[str] = None,
    tier_override: Optional[Union[int, str]] = None,
    policy: Optional[Policy] = None,
    quota_reader=None,
    ledger: Optional[OutcomeLedger] = None,
    rng: Optional[random.Random] = None,
    now: Optional[Union[float, datetime]] = None,
    *,
    full: bool = False,
    include_legacy: bool = False,
    discovered: Optional[Mapping] = None,
    request_id: Optional[str] = None,
    retry_approved: bool = False,
    status_reader=None,
    review_policy=None,
    rereview: bool = False,
    exclude_families=None,
) -> RouteResult:
    """选择这一档要派的候选。

    采样用 ``rng.betavariate(alpha, beta)``，只对还可用的候选、按目录顺序
    各调用一次。``rng`` 用 ``random.Random(seed)`` 时排序可以复现。

    ``full=True`` 在完整目录里选，并用候选级账本统计做 Thompson 采样。

    ``rereview=True`` 是复审轮（只核对上一轮问题的第 2、3 轮审查）：
    ``TASK_TYPE_SKIPS`` 不生效，本机任何一家都可以列入（站主 2026-11-27 定）。
    """
    if policy is None:
        policy = load_policy()
    elif not isinstance(policy, Policy):
        raise TypeError("policy must be a Policy or None")
    if ledger is None:
        ledger = OutcomeLedger()
    if rng is None:
        rng = random.Random()
    if quota_reader is None:
        quota_reader = default_quota_reader
    moment = _resolve_now(now)
    _validate_self_tool(self_tool)
    _validate_not_tool(not_tool)
    tier = _resolve_tier(task_type, difficulty, risk, tier_override)
    if discovered is None:
        discovered = _load_discovered_efforts(strict_catalogs=True) if review_policy is not None else _load_discovered_efforts()
    if full:
        rows = candidates(tier, full=True, include_legacy=include_legacy, discovered=discovered)
        if task_type == "review" and rereview and review_policy is None and not include_legacy and tier >= 3:
            from makewand.review_policy import HIGH_EFFORTS, review_model_identity
            high_rows = [
                r for r in rows
                if (not r.effort or r.effort in HIGH_EFFORTS)
                and not (r.provider == "agy" and "orchestrator" in (r.model or "").lower())
            ]
            newest_ver = {}
            identities = []
            for r in high_rows:
                ident = review_model_identity(r.provider, r.model)
                identities.append((r, ident))
                if ident and ident.version and ident.version != (0, 0, 0):
                    g = (r.provider, ident.family, ident.series)
                    newest_ver[g] = max(newest_ver.get(g, ident.version), ident.version)
            filtered = [
                r for r, ident in identities
                if not ident or not ident.version or ident.version == (0, 0, 0)
                or ident.version == newest_ver[(r.provider, ident.family, ident.series)]
            ]
            if filtered:
                rows = filtered
    else:
        rows = candidates(tier, discovered=discovered)

    excluded_fams = frozenset(exclude_families) if exclude_families else frozenset()

    verified_models = None
    if review_policy is not None:
        from makewand.review_policy import review_model_family, review_models
        verified_models = review_models(discovered or {})

    marks = {}
    for name, mark in ledger.active_marks(moment).items():
        if isinstance(name, str) and name.strip():
            marks[name.strip().lower()] = mark

    blocks = ledger.request_blocks(request_id, now=moment) if request_id and not retry_approved else {}
    request_blocks = {provider: reason for provider, (_, reason) in blocks.items()}

    task_skips = {} if rereview else TASK_TYPE_SKIPS.get(task_type, {})
    blocked_early = []
    for row in rows:
        if (row.provider in task_skips or _pause_reason(policy, row.provider, moment)
                or row.provider in request_blocks):
            blocked_early.append(row.provider)
    quota = _read_quota(rows, blocked_early, quota_reader)
    # Explicit readers keep deterministic/offline callers free of wall-clock
    # and status-file reads. The CLI supplies its status reader explicitly.
    if status_reader is None and quota_reader is default_quota_reader:
        from makewand.health import load_status_cache
        status_reader = load_status_cache
    cached_status = status_reader() if status_reader is not None else {}
    if not isinstance(cached_status, Mapping):
        cached_status = {}
    unavailable = {}
    if review_policy is not None:
        from makewand.config import has_subscription_configured
        from makewand.engine_selection import _engine_usable
        for provider in {row.provider for row in rows}:
            # Scope quota refusals to the actual model below.
            info = cached_status.get(provider) or {}
            health = {} if isinstance(info, dict) and info.get("status") == "limited" else cached_status
            usable, reason = _engine_usable(provider, health)
            if not usable:
                unavailable[provider] = reason
            elif not has_subscription_configured(provider):
                unavailable[provider] = "本机未找到可用的提供方 CLI"

    skipped = []
    seen_skipped = set()
    # provider → 因模型家族跳过的模型（只跳过这些组合，这家其余模型照常参选）。
    family_models = {}
    quota_models = {}
    open_models = {}
    available = []
    # provider → {reminder text: models it applies to}; a reminder never removes a candidate.
    reminded = {}
    clean_models = {}
    free_api_relayed = set()
    for index, row in enumerate(rows):
        provider_reason = (
            task_skips.get(row.provider)
            or _pause_reason(policy, row.provider, moment)
            or request_blocks.get(row.provider)
            or unavailable.get(row.provider)
        )
        # The quota gate comes first: a redeemable Codex reset is keyed on its reason.
        quota_reason = None if provider_reason else _quota_reason(
            row.provider, quota, policy, model=_row_model(row), info=cached_status.get(row.provider, {}))
        free_api_note = None
        if quota_reason and row.provider == "codex" and task_type == "review":
            from makewand import codex_free_api
            can_relay, hint = codex_free_api.can_relay_hint(
                readonly=True,
                is_high_risk_review=(review_policy is not None),
                now=moment,
            )
            if can_relay:
                free_api_note = (
                    f"{quota_reason}；将自动使用 OpenAI Responses API 免费额度只读直连"
                    f"（无本地工具，仅适合随 prompt 附上下文/diff，{hint}）"
                )
                quota_reason = None
                free_api_relayed.add(index)
        reason = provider_reason or quota_reason or _family_reason(row.provider, not_tool)
        note = None
        if not reason:
            note = (free_api_note
                    or _mark_reason(marks.get(row.provider), moment)
                    or _stored_refusal(row.provider, _row_model(row), cached_status.get(row.provider, {}))
                    or _model_mark_reason(marks, row.provider, _row_model(row), moment))
        if not reason and task_type == "review" and row.provider == "agy" and "orchestrator" in (row.model or "").lower():
            reason = "编排复合模型不直接用于单轮独立审查"
            note = None
        if not reason and review_policy is None and excluded_fams:
            from makewand.review_policy import review_model_family
            lineage = review_model_family(row.provider, _row_model(row)) or PROVIDER_MODEL_FAMILIES[row.provider]
            if lineage in excluded_fams:
                reason = "模型家族已排除"
                note = None
        if not reason and review_policy is not None:
            # The high-risk list stays the verified strong tier. A direct dispatch of
            # another model is not refused, only reminded (review_policy.review_currency_reminder).
            reason = review_policy.check_family(row.provider, row.model)
            if not reason and (row.provider, row.model, row.effort) not in verified_models:
                reason = "型号未列入当前目录的最新强档，或缺少高推理档证据"
            if reason:
                note = None
        if quota_reason:
            quota_models.setdefault(row.provider, set()).add(_row_model(row))
        elif not provider_reason:
            open_models.setdefault(row.provider, set()).add(_row_model(row))
        model = None if reason else _same_model_family(row, not_tool)
        if reason or model:
            # 完整目录里同一 provider 有多个模型×推理深度组合：跳过原因
            # 按 provider 只记第一条，顺序保持目录里第一次出现的顺序。
            if row.provider not in seen_skipped:
                seen_skipped.add(row.provider)
                skipped.append((row.provider, reason))
            if model and model not in family_models.setdefault(row.provider, []):
                family_models[row.provider].append(model)
            continue
        available.append((index, row, note))
    if review_policy is not None:
        cross_family = [item for item in available
                        if review_model_family(item[1].provider, item[1].model) != review_policy.author_family]
        available = cross_family or available
    # Only candidates that are offered are reminded about.
    for _index, row, note in available:
        if note:
            reminded.setdefault(row.provider, {}).setdefault(note, set()).add(_row_model(row))
        else:
            clean_models.setdefault(row.provider, set()).add(_row_model(row))
    reminders = []
    for provider, notes in reminded.items():
        for text, models in notes.items():
            # A reminder on every offered model of the provider needs no model list.
            named = sorted(model for model in models if model)
            partial_note = bool(clean_models.get(provider)) or len(notes) > 1
            reminders.append((provider, "部分模型（" + ", ".join(named) + "）：" + text
                              if partial_note and named else text))
    # A reason recorded for one combination must not read as if the whole provider were
    # skipped while its other combinations are offered: those get "部分型号：" in front.
    # (A model-family skip already names its models.)
    some_only = {provider for provider, reason in skipped if reason} & {row.provider for _index, row, _note in available}
    # 按 provider 计的原因同一家所有组合都一样；按模型家族跳过的列出具体模型。
    skipped = [
        (provider, reason or _model_family_reason(family_models[provider], not_tool))
        for provider, reason in skipped
    ]
    # A provider whose other models are only filtered out here (family, tier) is still not out of quota.
    partial = set(open_models) & set(quota_models)
    skipped = [(provider, "部分模型受限（" + ", ".join(sorted(quota_models[provider])) + "）：" + reason
                if provider in partial and reason
                else "部分型号：" + reason if provider in some_only else reason)
               for provider, reason in skipped]

    # 一次读出账本快照批量算统计，避免每个候选都全量读 outcomes.jsonl。
    batch_requests = [
        (row.provider, tier, task_type,
         row.model if full else None, row.effort if full else None)
        for _index, row, _note in available
    ]
    stats_many = getattr(ledger, "stats_many", None)
    if callable(stats_many):
        batch_stats = stats_many(batch_requests, now=moment, half_life_days=HALF_LIFE_DAYS)
    else:
        batch_stats = [
            ledger.stats(
                provider, req_tier, req_task,
                now=moment, half_life_days=HALF_LIFE_DAYS,
                model=req_model, effort=req_effort,
            )
            for provider, req_tier, req_task, req_model, req_effort in batch_requests
        ]

    scored = []
    for (index, row, note), stats in zip(available, batch_stats):
        alpha = _positive_param(stats.alpha)
        beta = _positive_param(stats.beta)
        score = float(rng.betavariate(alpha, beta))
        is_self = _is_self(row, self_tool)
        # Cheapest adequate first (owner, 2026-10-16): within a tier the catalog lists cheaper
        # candidates first, so the sample is weighted down linearly with catalog position.
        # Without outcomes cheaper candidates are tried more often; a costlier one that keeps
        # passing still overtakes them.
        weight = 1.0 - COST_WEIGHT_SPREAD * (index / (len(rows) - 1)) if len(rows) > 1 else 1.0
        # Gently demote ultra-slow candidates (e.g. >10 min average) once >=3 samples exist,
        # so slow models do not outrank much faster strong peers with comparable pass rates.
        avg_sec = getattr(stats, "avg_seconds", None)
        sample_count = getattr(stats, "count", 0)
        if avg_sec is not None and sample_count >= 3:
            if avg_sec > 600.0:
                weight *= 0.75
            elif avg_sec > 420.0:
                weight *= 0.88
        # Candidates via tool-less free-API relay rank strictly behind healthy subscriptions
        # (including self); candidates with a reminder come after clean ones.
        scored.append((1 if index in free_api_relayed else 0, 1 if is_self else 0, 1 if note else 0, -(score * weight), index, row, score, is_self))
    scored.sort()

    chosen = [
        RouteCandidate(
            provider=row.provider,
            args=tuple(row.args),
            label=row.label,
            is_self=is_self,
            sampled_score=score,
            model=getattr(row, "model", None),
            effort=getattr(row, "effort", None),
            candidate_id=getattr(row, "candidate_id", None),
        )
        for _relayed, _self_flag, _noted, _neg_score, _index, row, score, is_self in scored
    ]
    return RouteResult(
        tier=tier,
        candidates=chosen,
        skipped=skipped,
        escalate_tier=escalate(tier),
        retry_approval_required=any(kind in ("unknown", "timeout") for kind, _ in blocks.values()),
        reminders=reminders,
    )


def _load_discovered_efforts(*, strict_catalogs=False):
    """本地缓存里的模型 → 推理深度。读不到或为空时返回 None，目录用内置默认。

    只读已经落盘的缓存，不跑 ``agy models``，也不走网络。
    """
    try:
        from makewand.discovery import discover_model_efforts

        found = discover_model_efforts(strict_catalogs=strict_catalogs) if strict_catalogs else discover_model_efforts()
    except Exception:
        return None
    if not isinstance(found, Mapping) or not found:
        return None
    return found


def _resolve_now(now: Optional[Union[float, datetime]]) -> float:
    if now is None:
        return time.time()
    moment = _as_epoch(now)
    if moment is None:
        raise TypeError("now must be an epoch timestamp or datetime")
    return moment


def _resolve_tier(task_type: str, difficulty: str, risk: str, tier_override) -> int:
    # 覆盖档位也先校验类型、难度和风险，非法值照样说明合法值。
    base = starting_tier(task_type, difficulty, risk)
    if tier_override is None:
        return base
    if isinstance(tier_override, str):
        text = tier_override.strip()
        if text not in {"1", "2", "3"}:
            raise ValueError(f"invalid tier {tier_override!r}; legal values: 1, 2, 3")
        tier_override = int(text)
    candidates(tier_override)
    return tier_override


def _read_quota(rows: Sequence, blocked_early: Sequence[str], quota_reader) -> dict:
    """还有 codex/claude 可能被阈值排除时才读额度。

    返回值不是映射、或某家没有读数时，这家不排除。命令失败由
    ``default_quota_reader`` 收成空映射。
    """
    blocked = set(blocked_early)
    if not any(row.provider in _QUOTA_PROVIDERS and row.provider not in blocked for row in rows):
        return {}
    raw = quota_reader()
    if not isinstance(raw, Mapping):
        return {}
    quota = {}
    for name, entry in raw.items():
        if isinstance(name, str) and name.strip():
            quota[name.strip().lower()] = entry
    return quota


def _pause_reason(policy: Policy, provider: str, now: float) -> Optional[str]:
    pause = policy.pause_for(provider)
    # 到点即到期：until == now 不再跳过，和额度标记同一规则。
    if pause is None or pause.until <= now:
        return None
    return f"暂停到 {pause.text}"


def _mark_reason(mark, now: float) -> Optional[str]:
    if mark is None:
        return None
    until = _as_epoch(mark.until)
    if until is None or until <= now:
        return None
    reason = mark.reason
    text = reason.strip() if isinstance(reason, str) else ""
    if text:
        return f"额度标记未过期：{text}"
    return "额度标记未过期"


def _model_mark_reason(marks: Mapping, provider: str, model, now: float) -> Optional[str]:
    """A mark stored as "provider:model" holds back that model and leaves its siblings alone."""
    from makewand.model_quota import canonical_model, model_matches
    prefix = provider + ":"
    for name, mark in marks.items():
        if name.startswith(prefix) and model_matches(
                canonical_model(provider, name[len(prefix):]), canonical_model(provider, model)):
            reason = _mark_reason(mark, now)
            if reason:
                return reason
    return None


def _quota_reason(provider: str, quota: Mapping, policy: Policy, model=None, info=None) -> Optional[str]:
    """The official usage gate; a stored refusal is a reminder (_stored_refusal)."""
    from makewand.model_quota import official_quota_reason
    return official_quota_reason(provider, model, quota=quota.get(provider, False), policy=policy)


def _stored_refusal(provider: str, model, info) -> Optional[str]:
    """A refusal the provider gave earlier and that has not expired: a reminder (model_quota.stored_refusal_reason)."""
    from makewand.model_quota import stored_refusal_reason
    return stored_refusal_reason(provider, model, info=info)


def _validate_not_tool(not_tool: Optional[str]) -> None:
    if not_tool is None:
        return
    if not isinstance(not_tool, str):
        raise TypeError("not_tool must be a string or None")
    if not_tool.strip():
        family(not_tool)


def _validate_self_tool(self_tool: Optional[str]) -> None:
    if self_tool is None:
        return
    if not isinstance(self_tool, str):
        raise TypeError("self_tool must be a string or None")


def _family_reason(provider: str, not_tool: Optional[str]) -> Optional[str]:
    if not_tool is None:
        return None
    name = not_tool.strip()
    if not name:
        return None
    blocked = family(name)
    if family(provider) != blocked:
        return None
    return f"与 {name.strip().lower()} 同属 {blocked} 家族"


def _row_model(row) -> Optional[str]:
    """候选实际调用的模型：完整目录的 model，精简表取 ``--model`` 参数。"""
    model = getattr(row, "model", None)
    if isinstance(model, str) and model:
        return model
    args = tuple(getattr(row, "args", ()) or ())
    for index, arg in enumerate(args):
        if arg == "--model" and index + 1 < len(args):
            return args[index + 1]
        if isinstance(arg, str) and arg.startswith("--model="):
            return arg[len("--model="):]
    return None


def _same_model_family(row, tool: Optional[str]) -> Optional[str]:
    """候选所带模型属于 ``tool`` 自家模型的家族时返回该模型，否则 None。

    provider 只说明经哪个 CLI 调用：agy 上的 claude-opus-* 仍是 claude 家族，
    gpt-oss 仍是 codex（gpt）家族，与 orchestrator 判断审查独立性的口径一致。
    """
    if not tool or not isinstance(tool, str):
        return None
    lineage = PROVIDER_MODEL_FAMILIES.get(tool.strip().lower())
    model = _row_model(row)
    if lineage is None or not model or model_family(model) != lineage:
        return None
    return model


def _model_family_reason(models: Sequence[str], not_tool: str) -> str:
    name = not_tool.strip().lower()
    return f"{'、'.join(models)} 属于 {PROVIDER_MODEL_FAMILIES[name]} 模型家族，与 {name} 同家族"


def _is_self(row, self_tool: Optional[str]) -> bool:
    if not self_tool or not isinstance(self_tool, str):
        return False
    name = self_tool.strip().lower()
    if not name:
        return False
    return row.provider.strip().lower() == name or _same_model_family(row, name) is not None


def _positive_param(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(number) or number <= 0:
        return 1.0
    return number


def _as_epoch(value) -> Optional[float]:
    if isinstance(value, datetime):
        moment = value.timestamp()
    elif isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    else:
        moment = float(value)
    if not math.isfinite(moment):
        return None
    return moment


def _coerce_quota_entry(entry) -> tuple:
    resets = ""
    if isinstance(entry, (tuple, list)):
        if not entry:
            return None, ""
        percent = entry[0]
        if len(entry) > 1 and entry[1] is not None:
            resets = str(entry[1]).strip()
    elif isinstance(entry, bool) or not isinstance(entry, (int, float, str)):
        return None, ""
    else:
        percent = entry
    if isinstance(percent, bool):
        return None, ""
    try:
        number = float(percent)
    except (TypeError, ValueError):
        return None, ""
    if not math.isfinite(number):
        return None, ""
    return number, resets


def _format_percent(value: float) -> str:
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:g}"


def _parse_policy_text(text: str) -> dict:
    values = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, _, raw_value = line.partition("=")
        key = key.strip()
        if _POLICY_KEY.fullmatch(key) is None:
            continue
        values[key] = _parse_policy_value(raw_value.strip())
    return values


def _parse_policy_value(text: str) -> str:
    if not text or text[0] == "#":
        return ""
    if text[0] in "\"'":
        return _unquote(text, text[0]).strip()
    comment = re.search(r"[ \t]#", text)
    if comment:
        text = text[:comment.start()]
    return text.strip()


def _unquote(text: str, quote: str) -> str:
    chars = []
    index = 1
    length = len(text)
    while index < length:
        char = text[index]
        if quote == "'":
            if char == "'":
                return "".join(chars)
            chars.append(char)
            index += 1
            continue
        if char == "\\" and index + 1 < length and text[index + 1] in "\\\"$`":
            chars.append(text[index + 1])
            index += 2
            continue
        if char == quote:
            return "".join(chars)
        chars.append(char)
        index += 1
    return "".join(chars)


def _coerce_budget(value) -> int:
    """每个请求默认最多调用次数。非法或非正数时用默认值。"""
    if isinstance(value, bool):
        return DEFAULT_REQUEST_BUDGET
    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return DEFAULT_REQUEST_BUDGET
    if not math.isfinite(number) or number <= 0:
        return DEFAULT_REQUEST_BUDGET
    return int(number)


def _parse_budget(value: Optional[str]) -> int:
    if value is None or value.strip() == "":
        return DEFAULT_REQUEST_BUDGET
    return _coerce_budget(value)


def _parse_limit(value: Optional[str], default: float) -> float:
    if value is None or value.strip() == "":
        return float(default)
    try:
        number = float(value.strip())
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number) or number < 0:
        return float(default)
    return number


def _parse_pauses(value: str) -> tuple:
    found = {}
    order = []
    for token in value.split():
        match = _PAUSE_ENTRY.fullmatch(token)
        if match is None:
            continue
        name = match.group(1).lower()
        text = match.group(2)
        try:
            until = datetime.strptime(text, "%Y-%m-%dT%H:%M").timestamp()
        except ValueError:
            continue
        if not math.isfinite(until):
            continue
        if name not in found:
            order.append(name)
        found[name] = Pause(name, until, text)
    return tuple(found[name] for name in order)
