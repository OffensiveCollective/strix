"""Agent tools that select and rotate an operator pool proxy for the scan.

The panel is the only source of truth. Routing is applied by giving Caido the
pool proxy as its upstream proxy, so captured traffic keeps its sitemap entry
while the egress leaves through the pool.

Nothing here writes a proxy credential anywhere the agent can read it: the URL
never leaves this process, and the Caido call runs from the host. When Caido
cannot take the upstream the tools fail closed instead of degrading to a direct
egress the operator did not choose.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
from pathlib import Path
from typing import Any

from agents import RunContextWrapper, function_tool

from strix.tools.proxy_pool import caido_upstream, contract
from strix.tools.proxy_pool.panel_client import (
    PanelClient,
    PanelError,
    PanelStatus,
    ProxyEndpoint,
    parse_status,
)


logger = logging.getLogger(__name__)

DEFAULT_PANEL_URL = "http://host.docker.internal:8099/api/status"
PANEL_URL_ENV = "STRIX_PROXY_POOL_PANEL_URL"

_STATE_DIR = "/workspace/.strix-proxy-pool"
_STATE_PATH = f"{_STATE_DIR}/state.json"
_EXEC_TIMEOUT = 25
_PANEL_TIMEOUT = "12"


class ProxyPoolError(RuntimeError):
    """The pool selection could not be read or applied."""


class PoolExhaustedError(ProxyPoolError):
    """Every advertised proxy has been burned."""

    def __init__(self, message: str, *, routing: str | None = None, stop: bool = False) -> None:
        super().__init__(message)
        self.routing = routing
        self.stop = stop


class PoolExhaustedStopError(PoolExhaustedError):
    """The pool is exhausted and the operator's policy is to stop the scan."""


# Sessions that currently have a pool proxy applied. The block watcher checks
# this in-process set instead of asking the sandbox on every tool result.
_ACTIVE_SESSIONS: set[int] = set()


def mark_pool_active(session: Any) -> None:
    _ACTIVE_SESSIONS.add(id(session))


def pool_is_active(session: Any) -> bool:
    return id(session) in _ACTIVE_SESSIONS


def clear_pool_active(session: Any) -> None:
    _ACTIVE_SESSIONS.discard(id(session))


def _session(ctx: RunContextWrapper) -> Any:
    inner = ctx.context if isinstance(ctx.context, dict) else {}
    session = inner.get("sandbox_session")
    if session is None:
        msg = "No sandbox session is available for this agent"
        raise ProxyPoolError(msg)
    return session


def _agent_id(ctx: RunContextWrapper) -> str | None:
    inner = ctx.context if isinstance(ctx.context, dict) else {}
    agent_id = inner.get("agent_id")
    return agent_id if isinstance(agent_id, str) and agent_id else None


async def resolve_caido_client(inner: dict[str, Any]) -> Any:
    """Return the scan's connected Caido client, resolving a pending bootstrap."""
    client = inner.get("caido_client")
    if client is None:
        msg = "Caido is not available for this scan, so the pool proxy cannot be applied"
        raise ProxyPoolError(msg)
    getter = getattr(client, "get", None)
    if callable(getter) and not hasattr(client, "graphql"):
        try:
            client = await getter()
        except Exception:  # noqa: BLE001 - report a typed failure, not internals
            msg = "Caido did not start for this scan, so the pool proxy cannot be applied"
            raise ProxyPoolError(msg) from None
    if not hasattr(client, "graphql"):
        msg = "Caido is not available for this scan, so the pool proxy cannot be applied"
        raise ProxyPoolError(msg)
    return client


async def _caido_client(ctx: RunContextWrapper) -> Any:
    return await resolve_caido_client(ctx.context if isinstance(ctx.context, dict) else {})


def _context_dict(ctx: RunContextWrapper) -> dict[str, Any]:
    inner = ctx.context
    return inner if isinstance(inner, dict) else {}


def _refuse_when_stopped(ctx: RunContextWrapper) -> None:
    """Refuse a pool call once the scan was stopped for losing its egress."""
    reason = contract.scan_stop_reason(_context_dict(ctx))
    if reason:
        raise PoolExhaustedStopError(reason, stop=True)


def mark_scan_stopped(ctx: RunContextWrapper, error: PoolExhaustedStopError) -> None:
    """Record the stop on the shared coordinator so every agent sees it."""
    contract.stop_scan(_context_dict(ctx), str(error))


def _record(
    event: str,
    agent_id: str | None,
    proxy_id: str | None,
    exit_ip: str | None,
    reason: str | None,
    routing: str | None = None,
) -> None:
    """Best-effort record in run.json; never break a tool call over reporting."""
    try:
        from strix.report.state import record_proxy_event  # noqa: PLC0415

        record_proxy_event(
            event=event,
            agent_id=agent_id,
            proxy_id=proxy_id,
            exit_ip=exit_ip,
            reason=reason,
            routing=routing,
        )
    except Exception:  # noqa: BLE001
        logger.debug("could not record the proxy event", exc_info=True)


def _on_exhaust_policy() -> str:
    """Return ``stop`` or ``direct`` for the pool-exhaustion policy.

    ``stop`` is the default: losing the authorized egress is a change of
    conditions, so continuing needs the operator to say so. Two settings stop
    the scan; anything unreadable falls back to the safe choice.
    """
    try:
        from strix.config import load_settings  # noqa: PLC0415

        return load_settings().runtime.proxy_pool_on_exhaust
    except Exception:  # noqa: BLE001
        logger.debug("could not read the exhaustion policy", exc_info=True)
        return "stop"


async def _run(session: Any, *argv: str, timeout: int = _EXEC_TIMEOUT) -> Any:
    try:
        return await session.exec(*argv, shell=False, timeout=timeout)
    except Exception as error:
        msg = "The sandbox did not accept the command; it may still be starting"
        raise ProxyPoolError(msg) from error


async def _panel_url(session: Any) -> str:
    result = await _run(session, "sh", "-c", f'printf %s "${{{PANEL_URL_ENV}:-}}"', timeout=10)
    if result.ok():
        override = result.stdout.decode("utf-8", "replace").strip()
        if override:
            return str(override)
    return DEFAULT_PANEL_URL


async def _fetch(session: Any) -> PanelStatus:
    """Read the panel, preferring the host so credentials do not cross the sandbox.

    When the panel is reachable from the host process nothing with a credential
    ever enters the sandbox. Where it is not — the panel bound to the Windows
    loopback while Strix runs in WSL is the common case — the inventory has to
    be read from inside, and the masked-only views and the never-persisted raw
    body are what keep that path contained.
    """
    try:
        return await asyncio.to_thread(PanelClient(timeout=5).fetch)
    except PanelError:
        logger.debug("panel not reachable from the host; reading it from the sandbox")

    url = await _panel_url(session)
    # The panel is local to this machine: never route it through the sandbox's
    # HTTP proxy (Caido, then the operator pool), which would mangle or block
    # the only source of truth for the inventory.
    result = await _run(
        session,
        "curl",
        "-sS",
        "--noproxy",
        "*",
        "-H",
        "Accept: application/json",
        "-m",
        _PANEL_TIMEOUT,
        url,
        timeout=20,
    )
    if not result.ok():
        msg = "The operator panel did not answer from inside the sandbox"
        raise ProxyPoolError(msg)
    try:
        payload = json.loads(result.stdout.decode("utf-8", "replace"))
    except ValueError as error:
        msg = "The operator panel answered with invalid JSON; check the tunnel to it"
        raise ProxyPoolError(msg) from error
    try:
        return parse_status(payload)
    except PanelError as error:
        msg = "The operator panel answered with an unusable status document"
        raise ProxyPoolError(msg) from error


_MAX_BURNED = 128
_MAX_HISTORY = 100
_STATE_KINDS = frozenset({"socks", "http"})


def _state_proxy_id(value: object) -> str | None:
    if isinstance(value, str) and contract.PROXY_ID.match(value):
        return value
    return None


def _sanitize_burned(raw: object) -> list[str]:
    burned: list[str] = []
    if not isinstance(raw, list):
        return burned
    for item in raw:
        proxy_id = _state_proxy_id(item)
        if proxy_id is not None and proxy_id not in burned:
            burned.append(proxy_id)
        if len(burned) >= _MAX_BURNED:
            break
    return burned


def _sanitize_history(raw: object) -> list[dict[str, str]]:
    history: list[dict[str, str]] = []
    if not isinstance(raw, list):
        return history
    for entry in raw[-_MAX_HISTORY:]:
        if not isinstance(entry, dict):
            continue
        proxy_id = _state_proxy_id(entry.get("id"))
        event = contract.safe_history_event(entry.get("event"))
        if proxy_id is None or event is None:
            continue
        history.append({"id": proxy_id, "event": event})
    return history


def _sanitize_state(raw: object) -> dict[str, Any]:
    """Keep only the state fields the pool understands, with the right shapes.

    The state file lives in the sandbox, so anything reading it must treat it as
    untrusted: an unexpected key or value is dropped rather than carried into a
    later decision or a report. History events and routing states come from
    closed sets, so no free text from the sandbox reaches a report.
    """
    if not isinstance(raw, dict):
        return {"active_id": None, "burned": [], "history": []}
    state: dict[str, Any] = {
        "active_id": _state_proxy_id(raw.get("active_id")),
        "burned": _sanitize_burned(raw.get("burned")),
        "history": _sanitize_history(raw.get("history")),
    }
    mode = contract.safe_routing(raw.get("mode"))
    if mode is not None:
        state["mode"] = mode
    kind = raw.get("caido_kind")
    if isinstance(kind, str) and kind in _STATE_KINDS:
        state["caido_kind"] = kind
    upstream = raw.get("caido_upstream_id")
    if isinstance(upstream, str) and contract.UPSTREAM_ID.match(upstream):
        state["caido_upstream_id"] = upstream
    return state


async def _read_state(session: Any) -> dict[str, Any]:
    result = await _run(session, "cat", _STATE_PATH, timeout=10)
    if not result.ok():
        return {"active_id": None, "burned": [], "history": []}
    try:
        return _sanitize_state(json.loads(result.stdout.decode("utf-8", "replace")))
    except ValueError:
        return {"active_id": None, "burned": [], "history": []}


async def _write_state(session: Any, state: dict[str, Any]) -> None:
    await _run(session, "mkdir", "-p", _STATE_DIR, timeout=10)
    body = json.dumps(_sanitize_state(state), indent=2, sort_keys=True).encode("utf-8")
    await session.write(Path(_STATE_PATH), io.BytesIO(body))


async def _persist_quietly(session: Any, state: dict[str, Any]) -> bool:
    """Persist the pool state, reporting whether it worked instead of raising.

    Used where the state file is auxiliary to a decision that must not depend on
    it — exhaustion, above all: losing the authorized egress has to stop the
    scan even when the sandbox filesystem refuses the write.
    """
    try:
        await _write_state(session, state)
    except (OSError, ProxyPoolError) as error:
        logger.warning("could not persist the pool state: %s", type(error).__name__)
        return False
    return True


async def _apply(
    session: Any, client: Any, proxy: ProxyEndpoint, state: dict[str, Any]
) -> dict[str, Any]:
    """Route the scan through ``proxy`` by giving Caido that upstream proxy.

    Fails closed: a scan that asked for a pool proxy is never silently moved to
    a direct egress.
    """
    try:
        info = await caido_upstream.apply(client, proxy, state.get("caido_upstream_id"))
    except caido_upstream.CaidoUpstreamError:
        state["caido_error"] = "caido_unavailable"
        msg = (
            "Caido refused the operator pool upstream, so the proxy cannot be "
            "applied. Fix the Caido sidecar before retrying; the scan has not "
            "been moved to a direct egress."
        )
        raise ProxyPoolError(msg) from None
    state.pop("caido_error", None)
    state["mode"] = "caido"
    state["caido_upstream_id"] = info["upstream_id"]
    state["caido_kind"] = info["kind"]
    mark_pool_active(session)
    return info


def _find(status: PanelStatus, proxy_id: str) -> ProxyEndpoint:
    for proxy in status.proxies:
        if proxy.proxy_id == proxy_id:
            return proxy
    msg = f"No proxy with id {proxy_id!r} is advertised by the panel"
    raise ProxyPoolError(msg)


def next_candidate(status: PanelStatus, burned: list[str]) -> ProxyEndpoint | None:
    """Return the fastest live proxy that is not burned, or ``None``."""
    candidates = [proxy for proxy in status.alive if proxy.proxy_id not in burned]
    if not candidates:
        return None
    candidates.sort(key=lambda proxy: (proxy.latency_ms is None, proxy.latency_ms or 0))
    return candidates[0]


def observed_exit_ip(raw: bytes | str) -> str | None:
    """Return the probe's address only when the probe actually printed one.

    The probe runs through the selected proxy, so its output is whatever the
    remote side sent. Anything that is not a plain IP address is discarded
    instead of being reported as the observed exit.
    """
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    return contract.safe_ip(text.strip())


def _summarize(status: PanelStatus, state: dict[str, Any]) -> dict[str, Any]:
    active = state.get("active_id")
    return {
        "panel_state": status.state,
        "panel_exit_ip": status.exit_ip,
        "active": active,
        "routing": state.get("mode"),
        "proxies": [
            {
                "id": proxy.proxy_id,
                "url": proxy.masked_url,
                "alive": proxy.alive,
                "latency_ms": proxy.latency_ms,
                "exit_ip": proxy.exit_ip,
                "active": proxy.proxy_id == active,
                "burned": proxy.proxy_id in (state.get("burned") or []),
            }
            for proxy in status.proxies
        ],
    }


async def rotate_selection(
    session: Any, reason: str = "blocked", client: Any = None, agent_id: str | None = None
) -> dict[str, Any]:
    """Burn the active proxy and apply the next live one.

    Shared by the ``proxy_pool_rotate`` tool and the automatic block watcher.
    Raises :class:`PoolExhaustedError` once every advertised proxy is burned, or
    :class:`PoolExhaustedStopError` when the operator's policy is to stop.
    """
    if contract.safe_rotate_reason(reason) is None:
        msg = "Unknown rotation reason; use blocked, dead or block:<signal>"
        raise ProxyPoolError(msg)
    status = await _fetch(session)
    state = await _read_state(session)
    active = state.get("active_id")
    burned = list(state.get("burned") or [])
    if active and active not in burned:
        burned.append(active)
    state["burned"] = burned
    chosen = next_candidate(status, burned)
    if chosen is None:
        clear_pool_active(session)
        if _on_exhaust_policy() == "stop":
            # Stop first, tear down later: the egress configuration is left
            # exactly as it is so no request can slip out through a route the
            # operator did not authorize while the scan is being shut down.
            # Persisting the burned list is auxiliary: the decision to stop must
            # survive a storage failure, so a failed write is logged and the stop
            # is raised anyway.
            await _persist_quietly(session, state)
            routing = contract.safe_routing(state.get("mode")) or "unverified"
            _record(
                "exhausted",
                agent_id,
                state.get("active_id"),
                None,
                None,
                routing=routing,
            )
            msg = (
                "Every advertised proxy has been used; the pool is exhausted. Stopping "
                "the scan: no authorized pool egress remains. The last pool route was "
                "left in place and has not been removed. Set "
                "STRIX_PROXY_POOL_ON_EXHAUST=direct to continue on direct egress "
                "instead."
            )
            raise PoolExhaustedStopError(msg, routing=routing, stop=True)

        removed = await caido_upstream.clear(
            client, state.get("caido_upstream_id"), state.get("caido_kind")
        )
        state["active_id"] = None
        state["caido_upstream_id"] = None
        state["caido_kind"] = None
        # Only claim direct egress when Caido confirmed the upstream is gone.
        state["mode"] = "direct" if removed else "unverified"
        await _persist_quietly(session, state)
        routing = state["mode"]
        _record("exhausted", agent_id, None, None, None, routing=routing)
        msg = (
            "Every advertised proxy has been used; the pool is exhausted and no "
            f"further rotation is possible. Continuing on {routing} egress as the "
            "operator configured."
        )
        raise PoolExhaustedError(msg, routing=routing)
    await _apply(session, client, chosen, state)
    state["active_id"] = chosen.proxy_id
    history = state.get("history") or []
    history_event = f"rotated:{reason}"
    history.append({"id": chosen.proxy_id, "event": history_event})
    state["history"] = history[-100:]
    await _write_state(session, state)
    return {
        "previous": active,
        "active": chosen.proxy_id,
        "url": chosen.masked_url,
        "exit_ip": chosen.exit_ip,
        "routing": state.get("mode"),
        "burned": burned,
        "remaining": [proxy.proxy_id for proxy in status.alive if proxy.proxy_id not in burned],
    }


async def read_active_proxy(session: Any) -> str | None:
    """Return the active pool proxy id for this scan, or ``None``."""
    try:
        state = await _read_state(session)
    except ProxyPoolError:
        return None
    active = state.get("active_id")
    return active if isinstance(active, str) and active else None


@function_tool
async def proxy_pool_list(ctx: RunContextWrapper) -> str:
    """List the operator proxy pool and which proxy this scan is using."""
    _refuse_when_stopped(ctx)
    session = _session(ctx)
    status = await _fetch(session)
    state = await _read_state(session)
    return json.dumps(_summarize(status, state), indent=2)


@function_tool
async def proxy_pool_use(ctx: RunContextWrapper, proxy_id: str) -> str:
    """Route this scan's traffic through one operator pool proxy.

    The choice is shared with every sub-agent of this scan.

    Args:
        proxy_id: Proxy identifier as ``host:port``, exactly as returned by
            proxy_pool_list.
    """
    _refuse_when_stopped(ctx)
    session = _session(ctx)
    status = await _fetch(session)
    proxy = _find(status, proxy_id)
    if not proxy.alive:
        msg = f"Proxy {proxy_id} is not alive according to the panel"
        raise ProxyPoolError(msg)
    client = await _caido_client(ctx)
    state = await _read_state(session)
    routing = await _apply(session, client, proxy, state)
    state["active_id"] = proxy.proxy_id
    burned = [item for item in (state.get("burned") or []) if item != proxy.proxy_id]
    state["burned"] = burned
    history = state.get("history") or []
    history.append({"id": proxy.proxy_id, "event": "selected"})
    state["history"] = history[-100:]
    await _write_state(session, state)
    _record(
        "select",
        _agent_id(ctx),
        proxy.proxy_id,
        proxy.exit_ip,
        None,
        routing=routing.get("mode"),
    )
    return json.dumps(
        {
            "active": proxy.proxy_id,
            "url": proxy.masked_url,
            "exit_ip": proxy.exit_ip,
            "routing": routing.get("mode"),
            "note": (
                "Every request now leaves through this proxy via Caido, so it stays in the sitemap."
            ),
        },
        indent=2,
    )


@function_tool
async def proxy_pool_rotate(ctx: RunContextWrapper, reason: str = "blocked") -> str:
    """Move to the next live proxy that is not marked burned.

    Args:
        reason: Why the proxy is being replaced, recorded in the run report.
            Use ``blocked`` for a burned egress or ``dead`` when it stops
            answering.
    """
    _refuse_when_stopped(ctx)
    session = _session(ctx)
    client = await _caido_client(ctx)
    if reason not in ("blocked", "dead"):
        msg = "Unknown rotation reason; use blocked or dead"
        raise ProxyPoolError(msg)
    try:
        payload = await rotate_selection(session, reason, client, _agent_id(ctx))
    except PoolExhaustedStopError as error:
        # Record the decision on the shared coordinator so every agent of the
        # scan stops, not just this one.
        mark_scan_stopped(ctx, error)
        raise
    _record(
        "rotate",
        _agent_id(ctx),
        payload.get("active"),
        payload.get("exit_ip"),
        reason,
        routing=payload.get("routing"),
    )
    return json.dumps(payload, indent=2)


@function_tool
async def proxy_pool_status(ctx: RunContextWrapper) -> str:
    """Report the active pool proxy and the exit IP this sandbox actually uses."""
    _refuse_when_stopped(ctx)
    session = _session(ctx)
    state = await _read_state(session)
    probe = await _run(
        session,
        "bash",
        "-lc",
        "curl -sS -m 15 https://api.ipify.org || true",
        timeout=25,
    )
    # The probe output is untrusted: only a real address is reported as the
    # observed exit IP, never whatever the response happened to contain.
    observed = observed_exit_ip(probe.stdout) if probe.ok() else None
    return json.dumps(
        {
            "active": state.get("active_id"),
            "routing": state.get("mode"),
            "burned": state.get("burned", []),
            "observed_exit_ip": observed,
            "history": state.get("history", [])[-5:],
        },
        indent=2,
    )


__all__ = [
    "proxy_pool_list",
    "proxy_pool_rotate",
    "proxy_pool_status",
    "proxy_pool_use",
    "read_active_proxy",
    "rotate_selection",
]
