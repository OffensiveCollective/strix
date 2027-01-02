"""SDK run hooks used by Strix orchestration."""

from __future__ import annotations

import logging
import math
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from agents.lifecycle import RunHooks

from strix.core.agents import BudgetPolicy, coordinator_from_context
from strix.report.state import get_global_report_state, record_tool_call
from strix.tools.proxy_pool.contract import scan_stop_reason, stop_scan


if TYPE_CHECKING:
    from agents import RunContextWrapper
    from agents.agent import Agent
    from agents.items import ModelResponse, TResponseInputItem
    from agents.tool import Tool


logger = logging.getLogger(__name__)


def _proxy_pool_enabled() -> bool:
    """Whether the operator proxy pool is switched on for this installation."""
    try:
        from strix.config import load_settings  # noqa: PLC0415

        return bool(load_settings().runtime.proxy_pool)
    except Exception:  # noqa: BLE001 - a settings problem must not break the scan
        logger.debug("could not read the proxy pool setting", exc_info=True)
        return False


LLM_TURN_KEY = "llm_turn"
# Set by the block watcher when the pool rotated; read by the next LLM start.
PROXY_POOL_NOTICE_KEY = "proxy_pool_notice"
# ``run_strix_scan(subagent_turn_limits=...)``, and the limit it gives one sub-agent.
SUBAGENT_TURN_LIMITS_KEY = "subagent_turn_limits"
TURN_LIMIT_KEY = "turn_limit"
# Neutral endpoint used to tell a burned egress from a target answering an error.
_EGRESS_PROBE_URL = "https://api.ipify.org"
# The effort model a sub-agent runs on.
LLM_MODEL_KEY = "llm_model"
# A sub-agent's finish tool when it is not agent_finish, set on the context it is spawned with.
FINISH_TOOL_KEY = "finish_tool"
_TURN_LIMIT_WARN_BEFORE = 10
_TURN_LIMIT_REPEAT = 5

# ``BudgetPolicy`` decides what happens when the accumulated LLM cost reaches
# ``max_budget_usd``.
#
# ``stop``: the agents are warned as the limit approaches, sub-agents are cut at
# a reserve so the root can write its report, and the scan ends at the limit.
#
# ``pause``: the agents are never told a limit exists. Every agent parks right
# before its next LLM call once the limit is reached (or an operator pauses the
# scan), keeping its session, context and sandbox alive, and continues with that
# same call when the operator raises the limit or resumes.
__all__ = [
    "FINISH_TOOL_KEY",
    "LLM_MODEL_KEY",
    "LLM_TURN_KEY",
    "SUBAGENT_TURN_LIMITS_KEY",
    "TURN_LIMIT_KEY",
    "BudgetExceededError",
    "BudgetPausedError",
    "BudgetPolicy",
    "ReportUsageHooks",
    "SubagentBudgetReservedError",
    "recomputed_budget_flags",
]

_STAGE_LABELS: tuple[str, ...] = ("NOTICE", "URGENT", "CRITICAL")
_TURN_WARN_BANDS: tuple[float, ...] = (0.70, 0.85, 0.95)
_ROOT_BUDGET_WARN_BANDS: tuple[float, ...] = (0.70, 0.85, 0.95)
_SUBAGENT_BUDGET_WARN_BANDS: tuple[float, ...] = (0.75, 0.80, 0.85)
_SUBAGENT_BUDGET_RESERVE = 0.90


class BudgetExceededError(RuntimeError):
    """Raised when the accumulated LLM cost reaches the configured budget."""


class SubagentBudgetReservedError(RuntimeError):
    """Raised to stop a single sub-agent once the reserve threshold is crossed."""


class BudgetPausedError(RuntimeError):
    """Raised to park one agent until the scan budget is raised or the pause lifted.

    ``resume_epoch`` is the coordinator's ``resume_epoch`` at the moment the agent
    decided to park; the agent waits for a resume newer than that.
    """

    def __init__(
        self, message: str, *, resume_epoch: int = 0, operator_pause: bool = False
    ) -> None:
        super().__init__(message)
        self.resume_epoch = resume_epoch
        self.operator_pause = operator_pause


def _validate_budget(max_budget_usd: float | None) -> None:
    if max_budget_usd is not None and (not math.isfinite(max_budget_usd) or max_budget_usd <= 0):
        raise ValueError("max_budget_usd must be a finite number greater than 0")


def recomputed_budget_flags(
    cost: float,
    max_budget_usd: float | None,
    *,
    interactive: bool,
    budget_policy: BudgetPolicy = "stop",
) -> tuple[bool, bool]:
    """Return the (budget_stopped, reserve_stopped) flags a resumed scan should carry."""
    if max_budget_usd is None:
        return False, False
    if interactive or budget_policy == "pause":
        return False, False
    budget_stopped = cost >= max_budget_usd
    reserve_stopped = cost >= max_budget_usd * _SUBAGENT_BUDGET_RESERVE
    return budget_stopped, reserve_stopped


def _crossed_stage(fraction: float, bands: tuple[float, ...]) -> int | None:
    crossed: int | None = None
    for index, band in enumerate(bands):
        if fraction >= band:
            crossed = index
    return crossed


_ROOT_DIRECTIVES: tuple[str, ...] = (
    (
        "As the root agent, begin planning your wind-down of the whole scan: avoid "
        "starting large new lines of investigation, and keep your required objectives on "
        "track so you can call {finish_tool} comfortably before the limit."
    ),
    (
        "As the root agent, prioritize wrapping up the whole scan now: stop opening new "
        "lines of investigation, close out only what is essential, and move toward calling "
        "{finish_tool} to compile and deliver the final report."
    ),
    (
        "As the root agent, STOP all other work on the whole scan and finish immediately: "
        "secure your findings and call {finish_tool} now — anything left unfinished when the "
        "limit is hit is discarded."
    ),
)
_SUBAGENT_DIRECTIVES: tuple[str, ...] = (
    (
        "As a sub-agent, begin planning your wind-down: avoid starting large new subtasks, "
        "and if you are close to a confirmed, validated vulnerability, drive it to a result "
        "you can report."
    ),
    (
        "As a sub-agent, prioritize wrapping up your task now: report any confirmed, "
        "validated vulnerability, finish work that is nearly done rather than starting "
        "anything new, and prepare to call {finish_tool}."
    ),
    (
        "As a sub-agent, STOP all other work and finish immediately: report any confirmed "
        "vulnerability right now and call {finish_tool} to hand your results back to your "
        "parent before you are cut off."
    ),
)


def subagent_finish_tool(context: dict[str, Any]) -> str:
    return str(context.get(FINISH_TOOL_KEY) or "agent_finish")


def finish_tool_name(context: dict[str, Any]) -> str:
    """The tool that ends this agent's run."""
    if context.get("parent_id") is not None:
        return subagent_finish_tool(context)
    coordinator = coordinator_from_context(context)
    return coordinator.root_finish_tool if coordinator is not None else "finish_scan"


def _wrapup_directive(context: RunContextWrapper[dict[str, Any]], stage: int) -> str:
    is_root = context.context.get("parent_id") is None
    directives = _ROOT_DIRECTIVES if is_root else _SUBAGENT_DIRECTIVES
    return directives[stage].format(finish_tool=finish_tool_name(context.context))


def _urgency(stage: int) -> str:
    return _STAGE_LABELS[stage]


class ReportUsageHooks(RunHooks[dict[str, Any]]):
    """Persist SDK-native usage and warn/stop as turn and cost budgets are consumed."""

    def __init__(
        self,
        *,
        model: str,
        max_budget_usd: float | None = None,
        max_turns: int | None = None,
        interactive: bool = False,
        budget_policy: BudgetPolicy = "stop",
        record_tool_timings: bool = False,
        auto_rotate_on_block: bool = True,
    ) -> None:
        _validate_budget(max_budget_usd)
        if max_turns is not None and max_turns <= 0:
            raise ValueError("max_turns must be a positive integer")
        if budget_policy not in ("stop", "pause"):
            raise ValueError(f"unknown budget_policy: {budget_policy!r}")
        self._model = model
        self._max_budget_usd = max_budget_usd
        self._budget_increment = max_budget_usd
        self._max_turns = max_turns
        self._interactive = interactive
        self._budget_policy: BudgetPolicy = budget_policy
        self._record_tool_timings = record_tool_timings
        self._tool_starts: dict[str, tuple[datetime, float]] = {}
        # The operator proxy pool is opt-in: without the setting the watcher
        # never runs, so a scan that does not use the pool behaves exactly as
        # before.
        self._auto_rotate_on_block = auto_rotate_on_block and _proxy_pool_enabled()
        self._proxy_watch: Any = None

    @property
    def max_budget_usd(self) -> float | None:
        return self._max_budget_usd

    @property
    def budget_policy(self) -> BudgetPolicy:
        return self._budget_policy

    def set_max_budget_usd(self, max_budget_usd: float | None) -> None:
        """Replace the scan's cost limit; ``None`` removes it."""
        _validate_budget(max_budget_usd)
        self._max_budget_usd = max_budget_usd

    def extend_budget(self) -> None:
        if self._max_budget_usd is None or self._budget_increment is None:
            return
        self._max_budget_usd += self._budget_increment

    async def on_llm_start(
        self,
        context: RunContextWrapper[dict[str, Any]],
        agent: Agent[dict[str, Any]],  # noqa: ARG002
        system_prompt: str | None,  # noqa: ARG002
        input_items: list[TResponseInputItem],
    ) -> None:
        stop_reason = scan_stop_reason(context.context)
        if stop_reason:
            # The pool ran out under an operator policy of stopping the scan.
            from strix.tools.proxy_pool.tool import PoolExhaustedStopError  # noqa: PLC0415

            raise PoolExhaustedStopError(str(stop_reason), stop=True)
        self._pause_if_operator_paused(context)
        if self._budget_policy == "pause":
            self._pause_if_limited(context)
        context.context[LLM_TURN_KEY] = int(context.context.get(LLM_TURN_KEY, 0)) + 1
        try:
            self._maybe_warn_turns(context, input_items)
            self._maybe_warn_soft_turn_limit(context, input_items)
            self._maybe_warn_budget(context, input_items)
            self._maybe_notify_proxy_rotation(context, input_items)
        except Exception:
            logger.exception("budget/turn warning injection failed")

    def _maybe_notify_proxy_rotation(
        self,
        context: RunContextWrapper[dict[str, Any]],
        input_items: list[TResponseInputItem],
    ) -> None:
        """Tell the agent that the egress proxy changed underneath it."""
        notice = context.context.pop(PROXY_POOL_NOTICE_KEY, None)
        if not isinstance(notice, dict):
            return
        signal = notice.get("signal", "blocked")
        if notice.get("exhausted"):
            routing = notice.get("routing")
            if routing == "direct":
                egress = (
                    "The scan is now leaving directly (no pool proxy), as the operator configured."
                )
            else:
                egress = (
                    "The egress routing could NOT be confirmed: treat the connection as "
                    "unverified and do not assume the pool egress is gone."
                )
            content = (
                f"[NOTICE] The egress proxy was blocked ({signal}) and no unused proxy "
                f"remains in the operator pool. {egress} Report what was completed "
                "before the block and what remains unreachable; do not retry the "
                "blocked requests expecting a different result."
            )
        else:
            content = (
                f"[NOTICE] The egress proxy was blocked ({signal}). The operator pool rotated "
                f"from {notice.get('previous')} to {notice.get('active')}, whose exit IP is "
                f"{notice.get('exit_ip')}. Requests that were refused were refused by the "
                "previous egress, not necessarily by the target: re-run the interrupted step "
                "once. Do not treat the earlier 403/429/503 as a finding."
            )
        input_items.append({"role": "user", "content": content})

    def _pause_if_operator_paused(self, context: RunContextWrapper[dict[str, Any]]) -> None:
        coordinator = coordinator_from_context(context.context)
        if coordinator is not None and coordinator.operator_paused:
            raise BudgetPausedError(
                "scan paused; waiting for the operator to resume",
                resume_epoch=coordinator.resume_epoch,
                operator_pause=True,
            )

    def _pause_if_limited(self, context: RunContextWrapper[dict[str, Any]]) -> None:
        """Park the agent before a paid call when the scan is at its limit or paused.

        Only calls that have already returned are counted, so calls in flight on
        other agents still land and are paid for: ``spent`` may end up above the
        limit, which is expected and never an error under this policy.
        """
        coordinator = coordinator_from_context(context.context)
        epoch = coordinator.resume_epoch if coordinator is not None else 0
        if coordinator is not None and coordinator.budget_paused:
            raise BudgetPausedError(
                "scan paused; waiting for the operator to resume", resume_epoch=epoch
            )
        if self._max_budget_usd is None:
            return
        report_state = get_global_report_state()
        if report_state is None:
            return
        cost = report_state.get_total_llm_cost()
        if cost >= self._max_budget_usd:
            raise BudgetPausedError(
                f"Scan budget of ${self._max_budget_usd:.2f} reached (spent ${cost:.4f}); "
                "pausing until the operator raises the limit",
                resume_epoch=epoch,
            )

    def _maybe_warn_turns(
        self,
        context: RunContextWrapper[dict[str, Any]],
        input_items: list[TResponseInputItem],
    ) -> None:
        if not self._max_turns:
            return
        usage = getattr(context, "usage", None)
        requests = getattr(usage, "requests", None)
        if not isinstance(requests, int):
            return
        turns_used = requests + 1
        stage = _crossed_stage(turns_used / self._max_turns, _TURN_WARN_BANDS)
        if stage is None:
            return
        remaining = max(self._max_turns - turns_used, 0)
        pct = round(100 * turns_used / self._max_turns)
        content = (
            f"[{_urgency(stage)}] Turn budget: {turns_used}/{self._max_turns} used ({pct}%). "
            f"About {remaining} turn(s) remain before this agent is force-stopped and any "
            f"in-progress work is discarded. {_wrapup_directive(context, stage)}"
        )
        input_items.append({"role": "user", "content": content})

    def _maybe_warn_soft_turn_limit(
        self,
        context: RunContextWrapper[dict[str, Any]],
        input_items: list[TResponseInputItem],
    ) -> None:
        """A soft limit, never a stop: warn 10 turns before it, then every few turns past it."""
        limit = context.context.get(TURN_LIMIT_KEY)
        requests = getattr(getattr(context, "usage", None), "requests", None)
        if not isinstance(limit, int) or not isinstance(requests, int):
            return
        turns_used = requests + 1
        finish_tool = subagent_finish_tool(context.context)
        if turns_used == limit - _TURN_LIMIT_WARN_BEFORE:
            content = (
                f"[NOTICE] You have used {turns_used} of your {limit}-turn limit. Start "
                "wrapping up: take only the steps you still need to answer your task, then "
                f"call {finish_tool}. You may go past the limit only while you are still "
                "making real progress."
            )
        elif turns_used >= limit and (turns_used - limit) % _TURN_LIMIT_REPEAT == 0:
            content = (
                f"[NOTICE] You have used {turns_used} turns, past your {limit}-turn limit. "
                f"Call {finish_tool} now with what you have, listing anything unresolved in "
                "open_items, unless your next steps are clearly making progress on your task."
            )
        else:
            return
        logger.info(
            "Turn-limit notice for agent %s: turn %d, limit %d",
            context.context.get("agent_id"),
            turns_used,
            limit,
        )
        input_items.append({"role": "user", "content": content})

    def _maybe_warn_budget(
        self,
        context: RunContextWrapper[dict[str, Any]],
        input_items: list[TResponseInputItem],
    ) -> None:
        if self._max_budget_usd is None or self._budget_policy == "pause":
            return
        report_state = get_global_report_state()
        if report_state is None:
            return
        cost = report_state.get_total_llm_cost()
        is_root = context.context.get("parent_id") is None
        if self._interactive:
            bands = _ROOT_BUDGET_WARN_BANDS
        else:
            bands = _ROOT_BUDGET_WARN_BANDS if is_root else _SUBAGENT_BUDGET_WARN_BANDS
        stage = _crossed_stage(cost / self._max_budget_usd, bands)
        if stage is None:
            return
        pct = round(100 * cost / self._max_budget_usd)
        reserve_pct = round(_SUBAGENT_BUDGET_RESERVE * 100)
        if self._interactive:
            content = (
                f"[{_urgency(stage)}] Scan cost budget: ${cost:.2f}/${self._max_budget_usd:.2f} "
                f"spent ({pct}%). This budget is shared across every agent in the scan; when it "
                "is reached all agents are paused until the user chooses to continue. "
                f"{_wrapup_directive(context, stage)}"
            )
        elif is_root:
            content = (
                f"[{_urgency(stage)}] Scan cost budget: ${cost:.2f}/${self._max_budget_usd:.2f} "
                f"spent ({pct}%). This budget is shared across every agent in the scan; when it "
                "is reached the whole scan is stopped immediately, and sub-agents are stopped at "
                f"{reserve_pct}% to reserve the remainder for your final report. "
                f"{_wrapup_directive(context, stage)}"
            )
        else:
            content = (
                f"[{_urgency(stage)}] Scan cost budget: ${cost:.2f}/${self._max_budget_usd:.2f} "
                f"spent ({pct}%). This budget is shared across every agent in the scan; "
                f"sub-agents are stopped at {reserve_pct}% to leave the remainder for the root "
                f"agent's final report. {_wrapup_directive(context, stage)}"
            )
        input_items.append({"role": "user", "content": content})

    async def on_tool_start(
        self,
        context: RunContextWrapper[dict[str, Any]],
        agent: Agent[dict[str, Any]],  # noqa: ARG002
        tool: Tool,  # noqa: ARG002
    ) -> None:
        stop_reason = scan_stop_reason(context.context)
        if stop_reason:
            # A stopped scan must not run further tools either: an in-flight
            # agent could otherwise keep probing without an authorized egress.
            from strix.tools.proxy_pool.tool import PoolExhaustedStopError  # noqa: PLC0415

            raise PoolExhaustedStopError(str(stop_reason), stop=True)
        call_id = getattr(context, "tool_call_id", None)
        if self._record_tool_timings and isinstance(call_id, str):
            self._tool_starts[call_id] = (datetime.now(UTC), time.monotonic())

    async def on_tool_end(
        self,
        context: RunContextWrapper[dict[str, Any]],
        agent: Agent[dict[str, Any]],  # noqa: ARG002
        tool: Tool,
        result: object,
    ) -> None:
        call_id = getattr(context, "tool_call_id", None)
        start = self._tool_starts.pop(call_id, None) if isinstance(call_id, str) else None
        if start is not None:
            started_at, started = start
            ctx = context.context if isinstance(context.context, dict) else {}
            agent_id = ctx.get("agent_id")
            record_tool_call(
                started_at=started_at,
                agent_id=agent_id if isinstance(agent_id, str) else None,
                tool=tool.name,
                duration_ms=round((time.monotonic() - started) * 1000),
            )
        # The watcher runs after the timing is recorded so it cannot skew the
        # metrics, and only when this scan actually opted into the pool.
        if self._auto_rotate_on_block:
            await self._maybe_rotate_on_block(context, result)

    async def _maybe_rotate_on_block(
        self, context: RunContextWrapper[dict[str, Any]], result: object
    ) -> None:
        """Rotate the operator pool when a tool output shows the egress is blocked.

        A watcher problem never breaks the tool result the agent is waiting for.
        The one exception is the operator's stop-on-exhaustion policy: that error
        is raised on purpose so the scan does not keep going without an
        authorized egress.
        """
        try:
            await self._rotate_on_block(context, result)
        except Exception as error:
            from strix.tools.proxy_pool.tool import PoolExhaustedStopError  # noqa: PLC0415

            if isinstance(error, PoolExhaustedStopError):
                raise
            logger.debug("operator pool block watcher failed", exc_info=True)

    async def _rotate_on_block(  # noqa: PLR0911 - each early return is a distinct outcome
        self, context: RunContextWrapper[dict[str, Any]], result: object
    ) -> None:
        text = result if isinstance(result, str) else str(result) if result is not None else ""
        if not text:
            return
        ctx = context.context if isinstance(context.context, dict) else {}
        session = ctx.get("sandbox_session")
        if session is None:
            return
        if self._proxy_watch is None:
            from strix.tools.proxy_pool.watch import ProxyWatch  # noqa: PLC0415

            self._proxy_watch = ProxyWatch()
        signal = self._proxy_watch.observe(text[:200_000])
        if signal is None:
            return
        from strix.tools.proxy_pool.tool import pool_is_active  # noqa: PLC0415

        # Nothing to rotate when the scan never opted into the pool. This is
        # an in-process check: no sandbox call on every tool result.
        if not pool_is_active(session):
            self._proxy_watch.reset()
            return
        from strix.tools.proxy_pool.watch import (  # noqa: PLC0415
            BlockKind,
            kind_of,
        )

        # A target that answers 403/429/503 to a path is a finding, not a
        # burned egress. Only a dead proxy, or a block that also breaks a
        # neutral request, justifies rotating away from the current IP.
        if kind_of(signal) is not BlockKind.PROXY_FAILURE and await self._egress_alive(session):
            self._proxy_watch.reset()
            return
        from strix.tools.proxy_pool.tool import (  # noqa: PLC0415
            PoolExhaustedError,
            PoolExhaustedStopError,
            ProxyPoolError,
            resolve_caido_client,
            rotate_selection,
        )

        try:
            client = await resolve_caido_client(ctx)
        except ProxyPoolError:
            self._proxy_watch.reset()
            return
        agent_id = ctx.get("agent_id") if isinstance(ctx.get("agent_id"), str) else None
        try:
            payload = await rotate_selection(session, f"block:{signal.value}", client, agent_id)
        except PoolExhaustedStopError as error:
            self._proxy_watch.reset()
            stop_scan(ctx, str(error))
            raise
        except PoolExhaustedError as error:
            # rotate_selection already wrote the exhausted event, including the
            # confirmed routing state; only the agent-facing notice is left.
            self._proxy_watch.reset()
            ctx[PROXY_POOL_NOTICE_KEY] = {
                "exhausted": True,
                "signal": signal.value,
                "routing": error.routing,
            }
            return
        except ProxyPoolError:
            # A panel or Caido problem is not exhaustion; leave the pool as
            # it is and let the next block signal try again.
            self._proxy_watch.reset()
            return
        self._proxy_watch.reset()
        ctx[PROXY_POOL_NOTICE_KEY] = {"exhausted": False, "signal": signal.value, **payload}
        try:
            from strix.report.state import record_proxy_event  # noqa: PLC0415

            record_proxy_event(
                event="rotate",
                agent_id=agent_id,
                proxy_id=payload.get("active"),
                exit_ip=payload.get("exit_ip"),
                reason=f"block:{signal.value}",
                routing=payload.get("routing"),
            )
        except Exception:  # noqa: BLE001 - reporting must not break the rotation
            logger.debug("could not record the proxy rotation", exc_info=True)
        logger.info(
            "Rotated operator pool proxy after %s: %s -> %s",
            signal.value,
            payload.get("previous"),
            payload.get("active"),
        )

    async def _egress_alive(self, session: Any) -> bool:
        """Return True when a neutral request still succeeds through the proxy."""
        probe = await session.exec(
            "bash",
            "-lc",
            f"curl -sS -m 10 -o /dev/null -w '%{{http_code}}' {_EGRESS_PROBE_URL}",
            shell=False,
            timeout=20,
        )
        if not probe.ok():
            return False
        observed = str(probe.stdout.decode("utf-8", "replace")).strip()
        return observed == "200"

    async def on_llm_end(
        self,
        context: RunContextWrapper[dict[str, Any]],
        agent: Agent[dict[str, Any]],
        response: ModelResponse,
    ) -> None:
        report_state = get_global_report_state()
        if report_state is None:
            return

        ctx = context.context if isinstance(context.context, dict) else {}
        agent_name = getattr(agent, "name", None)
        if not isinstance(agent_name, str):
            agent_name = None
        agent_id = ctx.get("agent_id")
        if not isinstance(agent_id, str) or not agent_id:
            agent_id = agent_name or "unknown"

        try:
            report_state.record_sdk_usage(
                agent_id=agent_id,
                agent_name=agent_name,
                model=ctx.get(LLM_MODEL_KEY) or self._model,
                usage=response.usage,
            )
        except Exception:
            logger.exception("failed to record SDK usage for agent %s", agent_id)

        if self._budget_policy == "pause":
            # The finished call is paid for and its tool calls still run for free;
            # the agent parks before its next call, in ``on_llm_start``.
            return

        if self._max_budget_usd is not None:
            cost = report_state.get_total_llm_cost()
            if cost >= self._max_budget_usd:
                if self._interactive:
                    raise BudgetPausedError(
                        f"Scan budget of ${self._max_budget_usd:.2f} reached "
                        f"(spent ${cost:.4f}); pausing until the user continues"
                    )
                raise BudgetExceededError(
                    f"Token budget of ${self._max_budget_usd:.2f} exceeded (spent ${cost:.4f})"
                )
            is_root = ctx.get("parent_id") is None
            if not self._interactive and not is_root:
                reserve_limit = self._max_budget_usd * _SUBAGENT_BUDGET_RESERVE
                if cost >= reserve_limit:
                    raise SubagentBudgetReservedError(
                        f"Sub-agent budget reserve reached: spent ${cost:.4f} of "
                        f"${self._max_budget_usd:.2f} "
                        f"(>= {round(_SUBAGENT_BUDGET_RESERVE * 100)}% reserve); stopping this "
                        "sub-agent so the root agent can finish the scan."
                    )
