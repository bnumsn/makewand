"""
Codex CLI provider adapter (OpenAI subscription / gpt-6-astra).
"""

import json
import math
import os
import re
import sys
import time
from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Tuple
from makewand.config import c, COLOR_CYAN
from makewand.providers.base import CapturedStderr, ProviderAPIRelay, run_subprocess, model_process_failure, is_process_timeout, stderr_captured_apart, killed_for_memory

_CODEX_WEEKLY_HINT_RE = re.compile(r"weekly\s*limit", re.IGNORECASE)


def parse_codex_quota(output: str, stderr: Optional[str] = None, *,
                      prompt: Optional[str] = None, allow_reserve: bool = True) -> Tuple[bool, str, Optional[str]]:
    """Limit refusals and warnings codex prints itself (health.CLI_MESSAGE_CATALOG["codex"]).

    `stderr` is passed when the streams were captured apart; codex exec then
    writes its own lines (and the relayed transcript) to stderr and the
    model's answer to stdout. Otherwise `output` is the merged text. Only
    codex's own lines of the transcript count, never the prompt it echoes
    (`prompt`, as sent), the agent's messages or the command output it relays.
    Use `allow_reserve=False` for execution outcomes and real refusal records.
    """
    from makewand.health import find_cli_messages, extract_reset_phrase, cli_own_lines, cli_own_output
    found = find_cli_messages("codex", ("quota", "rate"), output, stderr, prompt=prompt)

    # 2. Hard quota / usage limit reached
    line = found.get("quota")
    if line is not None:
        reset_time = extract_reset_phrase(line) or (datetime.now() + timedelta(hours=3)).isoformat()
        return True, f"使用额度耗尽 (重置时间: {reset_time})", reset_time

    # 3. 429 / rate-limit refusals printed by the CLI itself
    line = found.get("rate")
    if line is not None:
        reset_time = extract_reset_phrase(line) or (datetime.now() + timedelta(hours=3)).isoformat()
        return True, f"请求频率受限 (429 · 重置时间: {reset_time})", reset_time

    # Positive or approximate warnings matter only with an enabled reserve.
    # Only codex's own lines count: its marked lines and recognized warnings
    # wherever the transcript prints it ("weekly limit: 7% left" inside a
    # sentence of the answer is task content).
    own = cli_own_output("codex", output, stderr)
    lower = ("\n".join(cli_own_lines("codex", own, prompt=prompt, warnings=True)).lower()
             if _CODEX_WEEKLY_HINT_RE.search(own) else "")
    exact = re.findall(r"weekly\s*limit:\s*(\d+(?:\.\d+)?)%\s*left", lower)
    remaining = min(map(float, exact), default=None)
    if remaining == 0:
        return True, "每周使用额度耗尽 (剩余 0%)", (datetime.now() + timedelta(hours=3)).isoformat()
    if not allow_reserve:
        return False, "", None
    upper = re.search(r"less\s*than\s*\d+(?:\.\d+)?%\s*of\s*(?:your\s+)?weekly\s*limit\s*left", lower)
    if remaining is None and not upper:
        return False, "", None
    from makewand.health import _quota_reserve_setting, _get_official_subscription_quota
    reserve, _ = _quota_reserve_setting()
    if reserve == 0:
        return False, "", None
    if remaining is None:
        # An upper bound alone gives no exact remaining percentage.
        quota = _get_official_subscription_quota("codex")
        remaining = quota.get("percentage") if quota and quota.get("source") == "official" else None
        if not isinstance(remaining, (int, float)) or isinstance(remaining, bool):
            remaining = None
    if remaining is None or 0 <= remaining < reserve:
        detail = f"剩余 {remaining:g}% < {reserve:g}%" if remaining else "剩余额度耗尽或无法确认"
        return True, f"配额保护阈值拦截 ({detail})", (datetime.now() + timedelta(hours=3)).isoformat()

    return False, "", None

def execute_codex_task(
    prompt: str,
    cwd: Optional[str] = None,
    timeout: int = 300,
    tier: str = "standard",
    model: Optional[str] = None,
    effort: Optional[str] = None,
    stream: bool = False,
    readonly: bool = False,
    repo_root: Optional[str] = None,
    repo_trust: str = "trusted",
    allow_network: bool = True
) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Dispatches task to Codex CLI.
    If readonly=True, enforces read-only sandbox mode, preventing any file modifications.
    If repo_root is provided, wraps execution in bubblewrap with transparent repo_root bind-mount.
    """
    from makewand.health import load_status_cache, record_engine_limit
    from makewand.sandbox import (
        is_bwrap_available,
        SandboxConfigError, ProviderStartupError,
        verify_writable_sandbox_or_authorized,
        provider_sandbox_launch, SandboxUnavailableError,
    )
    from makewand.git_helper import find_git_root
    from makewand.codex_reset_credit import restore_quota
    # Untrusted repo enforcement
    if repo_trust == "untrusted":
        allow_network = False
        if not is_bwrap_available():
            return False, None, "不可信仓库 (--repo-trust=untrusted) 强制要求 Bubblewrap 物理沙箱隔离，未检测到 bwrap，拒绝执行"
        if not readonly:
            return False, None, "不可信仓库 (--repo-trust=untrusted) 仅允许只读审计与分析，禁止执行写入或修改任务"

    cache = load_status_cache()
    from makewand.config import has_subscription_configured
    from makewand.usage import note_dispatch_route

    relay = ProviderAPIRelay(
        "codex", color=COLOR_CYAN, prompt=prompt, model=model, tier=tier, stream=stream,
        timeout=timeout, role="reviewer" if readonly else "coder",
        repo_trust=repo_trust, readonly=readonly,
    )

    # If subscription is limited or missing, fallback to API
    if not has_subscription_configured("codex"):
        if relay.available:
            return relay("[Makewand -> Codex] (纯 API 模式) 派发任务至 OpenAI API...", cwd=cwd)
        return False, None, relay.unavailable("未找到 Codex CLI 订阅", "未配置 OPENAI_API_KEY")

    # A live login failure is relayed like a quota limit (engine selection counts
    # needs_auth as usable only with an allowed API relay); otherwise the CLI runs.
    if cache.get("codex", {}).get("status") == "needs_auth" and relay.available:
        return relay("[Makewand -> Codex] 订阅登录失效，自动降级为 OpenAI API 模式接力执行...", cwd=cwd)

    # A stored "limited" status is a reminder (model_quota.before_cli_launch prints
    # it): only the provider's own answer or a current official reading stops or
    # relays a launch.

    # Normalize cwd and repo_root to ensure sandbox is never bypassed
    if not cwd:
        cwd = os.getcwd()
    cwd = os.path.realpath(cwd)

    if not repo_root:
        repo_root = find_git_root(cwd) or cwd
    repo_root = os.path.realpath(repo_root)

    # Fail-closed enforcement: if writable, sandbox is mandatory unless explicitly authorized
    host_auth_source = None
    if not readonly:
        ok, host_auth_source, err = verify_writable_sandbox_or_authorized("codex", repo_trust=repo_trust)
        if not ok:
            return False, None, err

    cmd = ["codex", "exec", "--skip-git-repo-check"]
    if not stream:
        cmd.append("--json")
    if readonly:
        cmd.extend(["--sandbox", "read-only", "--ephemeral"])
    else:
        cmd.append("--dangerously-bypass-approvals-and-sandbox")

    if cwd:
        cmd.extend(["-C", str(cwd)])
    from makewand.discovery import get_provider_model_tier, normalize_provider_effort
    resolved = get_provider_model_tier("codex", tier)
    target_model = model or resolved["model"]
    cmd.extend(["-c", f"model=\"{target_model}\""])
    target_effort = normalize_provider_effort("codex", effort or resolved.get("effort"), model=target_model)
    if target_effort and target_effort != "none":
        cmd.extend(["-c", f"model_reasoning_effort=\"{target_effort}\""])

    input_text = None
    if len(prompt.encode("utf-8")) > 32 * 1024:
        cmd.append("-")
        input_text = prompt
    else:
        cmd.append(prompt)

    from makewand import codex_free_api
    from makewand.config import get_api_policy
    from makewand.execution_contract import ExecutionRequest, ExecutionResult
    from makewand.execution_evidence import api_transport
    from makewand.execution_runtime import (
        current_context,
        execute,
        execution_context,
        finish_provider_attempt,
        mark_provider_invocation,
        task_id,
    )
    from makewand.model_quota import before_cli_launch, refuse_before_launch, review_launch_refusal
    from makewand.providers.base import ProcessExecutionError
    from makewand.workflow import provider_outcome

    def _extract_agent_messages(raw_out: str) -> str:
        messages = []
        for line in (raw_out or "").splitlines():
            try:
                event = json.loads(line)
                item = event.get("item") or {}
                if event.get("type") == "item.completed" and item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                    messages.append(item["text"])
            except (ValueError, AttributeError, TypeError):
                continue
        return "\n".join(messages) if messages else raw_out

    def _extract_error_text(value, depth: int = 0) -> Optional[str]:
        """Extract bounded non-empty error string from string or nested dict."""
        if depth > 4:
            return None
        if isinstance(value, str):
            text = value.strip()
            return text or None
        if isinstance(value, dict):
            for key in ("message", "error", "detail"):
                if key in value:
                    extracted = _extract_error_text(value.get(key), depth + 1)
                    if extracted:
                        return extracted
        return None

    def _codex_json_error_summary(raw_out: str) -> str:
        """Extract structured error messages from explicit error events in codex --json stdout."""
        errors = []
        for line in (raw_out or "").split("\n"):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                event = json.loads(stripped)
            except (ValueError, TypeError):
                continue
            if not isinstance(event, dict):
                continue
            etype = event.get("type")
            item = event.get("item")
            if isinstance(etype, str) and etype.startswith("item."):
                if not isinstance(item, dict) or item.get("type") != "error":
                    continue
                msg = _extract_error_text(event.get("error")) or _extract_error_text(item)
            else:
                msg = _extract_error_text(event.get("error"))
                if not msg and etype in ("error", "turn.failed", "response.failed"):
                    msg = _extract_error_text(event)
            if msg and msg not in errors:
                errors.append(msg[:300])
        return "\n".join(errors[-5:])

    def _stderr_needs_codex_json_detail(err_text: Optional[str]) -> bool:
        lines = [ln.strip() for ln in (err_text or "").splitlines() if ln.strip()]
        return not lines or all(ln == "Reading additional input from stdin..." for ln in lines)

    class _CodexFreeAPIRelay:
        def __init__(self):
            self._is_high_risk_review = current_context().get("review_dispatch") is not None

        @property
        def available(self) -> bool:
            armed, _ = codex_free_api.is_relay_armed(
                readonly=readonly,
                is_high_risk_review=self._is_high_risk_review,
            )
            return bool(armed)

        def _invoke_once(self, effective_timeout: float, notice: str):
            cfg, cfg_err = codex_free_api.load_config()
            if cfg is None:
                return refuse_before_launch(f"{notice}；{cfg_err or '未开启 codex_free_api 自动接力'}")
            api_model = cfg.model or target_model
            refusal = review_launch_refusal("codex", api_model, target_effort)
            if refusal is not None:
                return refusal
            effort_err = codex_free_api.validate_effort_for_responses(
                api_model, target_effort, is_high_risk_review=self._is_high_risk_review
            )
            if effort_err is not None:
                return refuse_before_launch(effort_err)
            reservation, deny_reason = codex_free_api.reserve(
                api_model,
                max(1, int(math.ceil(effective_timeout))),
                prompt=prompt,
                effort=target_effort,
                readonly=readonly,
                is_high_risk_review=self._is_high_risk_review,
                cfg=cfg,
            )
            if reservation is None:
                return refuse_before_launch(f"{notice}；{deny_reason}")

            launched = False
            api_res: Optional[Dict[str, Any]] = None
            settled: Dict[str, Any] = {}
            try:
                print(c(notice, COLOR_CYAN), file=sys.stderr)
                api_transport()
                mark_provider_invocation()
                note_dispatch_route("api")
                launched = True
                api_res = codex_free_api.call_responses_api(
                    reservation,
                    prompt,
                    effort=target_effort,
                    timeout=max(1, int(math.ceil(effective_timeout))),
                )
            finally:
                settled = codex_free_api.settle(
                    reservation,
                    launched=launched,
                    call_succeeded=bool(api_res and api_res.get("ok")),
                    usage=api_res.get("usage") if api_res else None,
                    quota_exhausted=bool(api_res and api_res.get("quota_exhausted")),
                    exhausted_code=api_res.get("exhausted_code") if api_res else None,
                )
                if launched and settled.get("spent_usd") is not None:
                    print(
                        c(
                            f"[Makewand -> Codex Free-API] 本次估算 ${settled['charged_usd']:.4f}，"
                            f"本月累计 ${settled['spent_usd']:.2f} / ${settled['cap_usd']:.2f}",
                            COLOR_CYAN,
                        ),
                        file=sys.stderr,
                    )

            if not settled.get("ok", False) or settled.get("error"):
                err_detail = settled.get("error") or "未知结算错误"
                return ExecutionResult(
                    False,
                    "",
                    ProcessExecutionError(
                        f"Codex 免费 API 账本结算失败（fail closed，拒绝放行结果）: {err_detail}",
                        "UNKNOWN",
                    ),
                    outcome_known=False,
                )
            if api_res and api_res.get("ok"):
                text = api_res["text"]
                if stream:
                    sys.stdout.write(text if text.endswith("\n") else text + "\n")
                    sys.stdout.flush()
                return True, text, None
            if api_res and api_res.get("quota_exhausted"):
                code_label = api_res.get("exhausted_code") or "quota_exceeded"
                if settled.get("exhausted"):
                    return (
                        False,
                        None,
                        f"Codex 免费 API 额度已耗尽（本月停用自动接力，次月 UTC 1 日重置）: {code_label}",
                    )
                return (
                    False,
                    None,
                    f"Codex 免费 API 请求触发跨月前序额度限制（新月未锁定）: {code_label}",
                )
            err_msg = (api_res or {}).get("error") or "OpenAI Responses API 调用失败"
            return provider_outcome((False, None, err_msg), "codex")

        def __call__(self, notice: str, *, cwd: Optional[str] = None, pre_launch: bool = True):
            context = current_context()
            deadline = context.get("_deadline_monotonic")
            if pre_launch:
                eff = float(timeout)
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return ExecutionResult(
                            False,
                            "",
                            ProcessExecutionError("execution deadline expired before free-API relay", "TIMEOUT"),
                            error_kind="deadline",
                            outcome_known=True,
                        )
                    eff = min(eff, rem)
                return self._invoke_once(eff, notice)

            # Subscription CLI already consumed the initial call_budget slot; close it and
            # request an independent admission so --max-model-calls is never bypassed.
            finish_provider_attempt()
            cfg, _ = codex_free_api.load_config()
            api_model = (cfg.model if cfg else None) or target_model
            req_timeout_ms = max(1, int(timeout * 1000))
            if deadline is not None:
                rem_ms = int((deadline - time.monotonic()) * 1000)
                if rem_ms <= 0:
                    return ExecutionResult(
                        False,
                        "",
                        ProcessExecutionError("execution deadline expired before free-API relay", "TIMEOUT"),
                        error_kind="deadline",
                        outcome_known=True,
                    )
                req_timeout_ms = min(req_timeout_ms, rem_ms)
            parent = context.get("_request")
            req = ExecutionRequest(
                task_id=task_id(),
                stage=context.get("stage") or "api",
                engine="codex",
                tier=tier,
                model=api_model,
                readonly=True,
                account_ref="codex:api:free_credit",
                repo_trust=repo_trust,
                api_policy=parent.api_policy if parent is not None else get_api_policy(),
                timeout_ms=req_timeout_ms,
                prompt=prompt,
                cwd=cwd or os.getcwd(),
            )
            with execution_context(lease_id=None):
                res = execute(req, lambda rem: self._invoke_once(float(timeout) if rem is None else float(rem), notice))
            if res.success:
                return True, res.output, None
            err_val = ProcessExecutionError(res.error, res.status) if res.error is not None else res.error
            return ExecutionResult(False, res.output or "", err_val, **res._metadata)

    free_api_relay = _CodexFreeAPIRelay()
    quota_refusal = before_cli_launch(
        'codex', target_model, relay=free_api_relay if free_api_relay.available else relay, cwd=cwd, effort=target_effort
    )
    if quota_refusal is not None:
        return quota_refusal

    try:
        with provider_sandbox_launch(
            "codex", cmd, cwd,
            readonly=readonly,
            repo_root=repo_root,
            repo_trust=repo_trust,
            allow_network=allow_network,
            host_auth_source=host_auth_source,
        ) as launch:
            print(c(f"[Makewand -> Codex] 派发任务 (Tier: {tier}, {target_model})...", COLOR_CYAN), file=sys.stderr)
            refusal = review_launch_refusal("codex", target_model, target_effort)
            if refusal is not None:
                return refusal
            note_dispatch_route("cli")
            mark_provider_invocation()
            code, out, err, ex = run_subprocess(
                launch.cmd,
                timeout=timeout,
                cwd=cwd,
                input_text=input_text,
                stream=stream,
                print_prefix=c("[Codex Live]", COLOR_CYAN),
                pass_fds=launch.pass_fds,
                extra_env=launch.env,
                separate_stderr=True,
                evidence_protocol=not stream,
            )
    except SandboxUnavailableError as exc:
        return False, None, str(exc)
    except SandboxConfigError as exc:
        if isinstance(exc, ProviderStartupError):
            return exc.as_result("codex", readonly)
        return False, None, f"Codex 沙箱构建失败，拒绝执行 (fail closed): {exc}"
    # codex's own lines (its transcript) are stderr, or the merged stream when
    # the runner merged stderr into stdout.
    apart = stderr_captured_apart(err, stream)
    combined = f"{out}\n{err}" if apart else out

    if code == 0:
        if not stream:
            out = _extract_agent_messages(out)
        return True, out, None

    if is_process_timeout(ex) or code < 0 or killed_for_memory(code, ex):
        return model_process_failure("codex", code, combined, err, ex, readonly)

    is_limited, reason, resets = parse_codex_quota(out, err if apart else None, prompt=prompt, allow_reserve=False)
    if is_limited:
        if restore_quota("provider_refusal"):
            return False, None, f"Codex CLI 触发额度限制 ({reason})，额度已由赠送重置恢复；本次未完成，可重新派发"
        record_engine_limit("codex", reason, resets, model=target_model)
        if free_api_relay.available:
            return free_api_relay(
                f"[Makewand -> Codex] 订阅触发限流 ({reason})，切换为 OpenAI Responses API 免费额度只读直连接力执行...",
                cwd=cwd,
                pre_launch=False,
            )
        if relay.available:
            return relay(f"[Makewand -> Codex] 订阅触发限流 ({reason})，无缝切换为 OpenAI API Key 模式接力执行...", cwd=cwd)
        return False, None, relay.unavailable(f"Codex CLI 执行中触发额度限制: {reason}", "可配置 OPENAI_API_KEY 实现自动接力")

    failure_err = err
    if not stream and apart and _stderr_needs_codex_json_detail(err):
        detail = _codex_json_error_summary(out)
        if detail:
            base_err = (err or "").strip()
            merged_err = f"{base_err}\n{detail}" if base_err else detail
            failure_err = CapturedStderr(merged_err, apart=True)
    return model_process_failure("codex", code, combined, failure_err, ex, readonly)
