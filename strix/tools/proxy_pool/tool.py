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
import re
from pathlib import Path
from typing import Any

from agents import RunContextWrapper, function_tool

from strix.tools.proxy_pool import caido_upstream
from strix.tools.proxy_pool.panel_client import (
    PanelError,
    PanelClient,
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


def _record(event: str, agent_id: str | None, proxy_id: str | None, exit_ip, reason) -> None:
    """Best-effort record in run.json; never break a tool call over reporting."""
    try:
        from strix.report.state import record_proxy_event  # noqa: PLC0415

        record_proxy_event(
            event=event, agent_id=agent_id, proxy_id=proxy_id, exit_ip=exit_ip, reason=reason
        )
    except Exception:  # noqa: BLE001
        logger.debug("could not record the proxy event", exc_info=True)


async def _run(session: Any, *argv: str, timeout: int = _EXEC_TIMEOUT) -> Any:
    try:
        return await session.exec(*argv, shell=False, timeout=timeout)
    except Exception as error:  # noqa: BLE001 - surface a typed, retryable failure
        msg = "The sandbox did not accept the command; it may still be starting"
        raise ProxyPoolError(msg) from error


async def _panel_url(session: Any) -> str:
    result = await _run(session, "sh", "-c", f'printf %s "${{{PANEL_URL_ENV}:-}}"', timeout=10)
    if result.ok():
        override = result.stdout.decode("utf-8", "replace").strip()
        if override:
            return override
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
_STATE_MODES = frozenset({"caido", "direct", "unverified"})
_STATE_KINDS = frozenset({"socks", "http"})
_PROXY_ID_SHAPE = re.compile(r"^[A-Za-z0-9.-]{1,64}:\d{1,5}$")
_UPSTREAM_ID_SHAPE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _sanitize_state(raw: object) -> dict[str, Any]:
    """Keep only the state fields the pool understands, with the right shapes.

    The state file lives in the sandbox, so anything reading it must treat it as
    untrusted: an unexpected key or value is dropped rather than carried into a
    later decision or a report.
    """
    if not isinstance(raw, dict):
        return {"active_id": None, "burned": [], "history": []}
    active = raw.get("active_id")
    burned: list[str] = []
    raw_burned = raw.get("burned")
    if isinstance(raw_burned, list):
        for item in raw_burned:
            if isinstance(item, str) and _PROXY_ID_SHAPE.match(item) and item not in burned:
                burned.append(item)
            if len(burned) >= _MAX_BURNED:
                break
    history: list[dict[str, Any]] = []
    raw_history = raw.get("history")
    if isinstance(raw_history, list):
        for entry in raw_history[-_MAX_HISTORY:]:
            if not isinstance(entry, dict):
                continue
            proxy_id = entry.get("id")
            event = entry.get("event")
            if not isinstance(proxy_id, str) or not _PROXY_ID_SHAPE.match(proxy_id):
                continue
            if not isinstance(event, str) or not event[:32]:
                continue
            history.append({"id": proxy_id, "event": event[:32]})
    state: dict[str, Any] = {
        "active_id": active if isinstance(active, str) and _PROXY_ID_SHAPE.match(active) else None,
        "burned": burned,
        "history": history,
    }
    mode = raw.get("mode")
    if isinstance(mode, str) and mode in _STATE_MODES:
        state["mode"] = mode
    kind = raw.get("caido_kind")
    if isinstance(kind, str) and kind in _STATE_KINDS:
        state["caido_kind"] = kind
    upstream = raw.get("caido_upstream_id")
    if isinstance(upstream, str) and _UPSTREAM_ID_SHAPE.match(upstream):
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


async def _apply(session: Any, client: Any, proxy: ProxyEndpoint, state: dict[str, Any]) -> dict[str, Any]:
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
    Raises :class:`ProxyPoolError` once every advertised proxy is burned.
    """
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
        removed = await caido_upstream.clear(
            client, state.get("caido_upstream_id"), state.get("caido_kind")
        )
        state["active_id"] = None
        state["caido_upstream_id"] = None
        state["caido_kind"] = None
        # Only claim direct egress when Caido confirmed the upstream is gone.
        state["mode"] = "direct" if removed else "unverified"
        await _write_state(session, state)
        _record("exhausted", agent_id, None, None, None)
        msg = (
            "Every advertised proxy has been used; the pool is exhausted and no "
            "further rotation is possible"
        )
        raise PoolExhaustedError(msg)
    await _apply(session, client, chosen, state)
    state["active_id"] = chosen.proxy_id
    history = state.get("history") or []
    history.append({"id": chosen.proxy_id, "event": f"rotated:{reason}", "from": active})
    state["history"] = history[-100:]
    await _write_state(session, state)
    return {
        "previous": active,
        "active": chosen.proxy_id,
        "url": chosen.masked_url,
        "exit_ip": chosen.exit_ip,
        "routing": state.get("mode"),
        "burned": burned,
        "remaining": [
            proxy.proxy_id for proxy in status.alive if proxy.proxy_id not in burned
        ],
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
    _record("select", _agent_id(ctx), proxy.proxy_id, proxy.exit_ip, None)
    return json.dumps(
        {
            "active": proxy.proxy_id,
            "url": proxy.masked_url,
            "exit_ip": proxy.exit_ip,
            "routing": routing.get("mode"),
            "note": (
                "Every request now leaves through this proxy via Caido, so it stays "
                "in the sitemap."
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
    session = _session(ctx)
    client = await _caido_client(ctx)
    payload = await rotate_selection(session, reason, client, _agent_id(ctx))
    _record("rotate", _agent_id(ctx), payload.get("active"), payload.get("exit_ip"), reason)
    return json.dumps(payload, indent=2)


@function_tool
async def proxy_pool_status(ctx: RunContextWrapper) -> str:
    """Report the active pool proxy and the exit IP this sandbox actually uses."""
    session = _session(ctx)
    state = await _read_state(session)
    probe = await _run(
        session,
        "bash",
        "-lc",
        "curl -sS -m 15 https://api.ipify.org || true",
        timeout=25,
    )
    observed = probe.stdout.decode("utf-8", "replace").strip() if probe.ok() else ""
    return json.dumps(
        {
            "active": state.get("active_id"),
            "routing": state.get("mode"),
            "burned": state.get("burned", []),
            "observed_exit_ip": observed or None,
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
