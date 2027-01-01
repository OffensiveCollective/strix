"""Agent tools that select an operator pool proxy inside the live sandbox.

The panel stays the only source of truth. This module reads it from inside the
sandbox, keeps the selection in a sandbox-side state file so the root agent and
every sub-agent share it, and applies the selection by writing one profile
script that later shell children source.

Proxy credentials live only in that profile script. Nothing in a tool result
contains a credential: results carry ``host:port`` identifiers and masked URLs.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agents import RunContextWrapper, function_tool

from strix.tools.proxy_pool import caido_upstream
from strix.tools.proxy_pool.panel_client import (
    PanelError,
    PanelStatus,
    ProxyEndpoint,
    mask_proxy_url,
    parse_status,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable


logger = logging.getLogger(__name__)

DEFAULT_PANEL_URL = "http://host.docker.internal:8099/api/status"
PANEL_URL_ENV = "STRIX_PROXY_POOL_PANEL_URL"

_STATE_DIR = "/workspace/.strix-proxy-pool"
_STATE_PATH = f"{_STATE_DIR}/state.json"
_STAGING_PATH = f"{_STATE_DIR}/routing.sh"
_PROFILE_PATH = "/etc/profile.d/zz-strix-proxy-pool.sh"

_EXEC_TIMEOUT = 25
_PANEL_TIMEOUT = "12"


class ProxyPoolError(RuntimeError):
    """The pool selection could not be read or applied."""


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


def _record_proxy_event(**fields: Any) -> None:
    """Best-effort record in run.json; never break a tool call over reporting."""
    try:
        from strix.report.state import record_proxy_event  # noqa: PLC0415

        record_proxy_event(**fields)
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
        msg = (
            "The operator panel answered with invalid JSON "
            f"({len(result.stdout)} bytes); check the tunnel to the panel host"
        )
        raise ProxyPoolError(msg) from error
    try:
        return parse_status(payload)
    except PanelError as error:
        msg = "The operator panel answered with an unusable status document"
        raise ProxyPoolError(msg) from error


async def _read_state(session: Any) -> dict[str, Any]:
    result = await _run(session, "cat", _STATE_PATH, timeout=10)
    if not result.ok():
        return {"active_id": None, "burned": [], "history": []}
    try:
        state = json.loads(result.stdout.decode("utf-8", "replace"))
    except ValueError:
        return {"active_id": None, "burned": [], "history": []}
    if not isinstance(state, dict):
        return {"active_id": None, "burned": [], "history": []}
    state.setdefault("active_id", None)
    state.setdefault("burned", [])
    state.setdefault("history", [])
    return state


async def _write_state(session: Any, state: dict[str, Any]) -> None:
    body = json.dumps(state, indent=2, sort_keys=True).encode("utf-8")
    await session.write(Path(_STATE_PATH), io.BytesIO(body))


def _profile_body(proxy: ProxyEndpoint) -> str:
    """Profile script that routes later shell children through ``proxy``."""
    url = proxy.connect_url()
    lines = [
        "# Managed by strix proxy pool. Do not edit by hand.",
        f"export http_proxy='{url}'",
        f"export https_proxy='{url}'",
        f"export HTTP_PROXY='{url}'",
        f"export HTTPS_PROXY='{url}'",
        f"export ALL_PROXY='{url}'",
        "export NO_PROXY='localhost,127.0.0.1'",
        "export no_proxy='localhost,127.0.0.1'",
    ]
    return "\n".join(lines) + "\n"


async def _apply_profile(session: Any, proxy: ProxyEndpoint) -> None:
    """Stage the profile script in the workspace, then install it with sudo."""
    await _run(session, "mkdir", "-p", _STATE_DIR, timeout=10)
    body = _profile_body(proxy).encode("utf-8")
    await session.write(Path(_STAGING_PATH), io.BytesIO(body))
    # The login shell must be able to read the profile for it to be sourced.
    # The sandbox has a single unprivileged user, and the script carries the
    # proxy credentials, so it stays root-owned and outside the workspace.
    install = await _run(
        session, "sudo", "install", "-m", "644", _STAGING_PATH, _PROFILE_PATH, timeout=15
    )
    if not install.ok():
        msg = "Could not install the proxy profile script in the sandbox"
        raise ProxyPoolError(msg)
    await _run(session, "rm", "-f", _STAGING_PATH, timeout=10)


async def _clear(session: Any) -> None:
    await _run(session, "sudo", "rm", "-f", _PROFILE_PATH, timeout=10)


async def _apply(session: Any, proxy: ProxyEndpoint, state: dict[str, Any]) -> dict[str, Any]:
    """Route the scan through ``proxy``, preferring Caido's upstream proxy.

    Routing at Caido keeps every request in the sitemap. Only when Caido cannot
    take the upstream do we fall back to pointing the shell profile straight at
    the operator proxy, which costs the capture but keeps the scan moving.
    """
    try:
        info = await caido_upstream.apply(
            session, proxy, state.get("caido_upstream_id")
        )
    except Exception as error:  # noqa: BLE001 - Caido is optional; fall back deliberately
        logger.warning("Caido refused the pool upstream: %s", error, exc_info=True)
        await caido_upstream.clear(
            session, state.get("caido_upstream_id"), state.get("caido_kind")
        )
        state["caido_upstream_id"] = None
        state["caido_kind"] = None
        state["caido_error"] = str(error)[:300]
        await _apply_profile(session, proxy)
        state["mode"] = "profile"
        return {"mode": "profile", "caido_error": state["caido_error"]}
    # With the upstream in place, a stale profile would bypass Caido entirely.
    await _clear(session)
    state["mode"] = "caido"
    state["caido_upstream_id"] = info["upstream_id"]
    state["caido_kind"] = info["kind"]
    return info


def _find(status: PanelStatus, proxy_id: str) -> ProxyEndpoint:
    for proxy in status.proxies:
        if proxy.proxy_id == proxy_id:
            return proxy
    msg = f"No proxy with id {proxy_id!r} is advertised by the panel"
    raise ProxyPoolError(msg)


def next_candidate(
    status: PanelStatus, burned: list[str]
) -> ProxyEndpoint | None:
    """Return the fastest live proxy that is not burned, or ``None``."""
    candidates = [
        proxy for proxy in status.alive if proxy.proxy_id not in burned
    ]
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
        "proxies": [
            {
                "id": proxy.proxy_id,
                "url": proxy.masked_url,
                "alive": proxy.alive,
                "latency_ms": proxy.latency_ms,
                "exit_ip": proxy.exit_ip,
                "active": proxy.proxy_id == active,
                "burned": proxy.proxy_id in state.get("burned", []),
            }
            for proxy in status.proxies
        ],
    }


@function_tool
async def proxy_pool_list(ctx: RunContextWrapper) -> str:
    """List the operator proxy pool and which proxy this scan is using."""
    session = _session(ctx)
    status = await _fetch(session)
    state = await _read_state(session)
    return json.dumps(_summarize(status, state), indent=2)


@function_tool
async def proxy_pool_use(ctx: RunContextWrapper, proxy_id: str) -> str:
    """Route this scan's shell traffic through one operator pool proxy.

    ``proxy_id`` is the host:port identifier shown by proxy_pool_list.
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
    state = await _read_state(session)
    routing = await _apply(session, proxy, state)
    state["active_id"] = proxy.proxy_id
    burned = state.get("burned") or []
    state["burned"] = [item for item in burned if item != proxy.proxy_id]
    history = state.get("history") or []
    history.append({"id": proxy.proxy_id, "event": "selected"})
    state["history"] = history[-100:]
    await _write_state(session, state)
    _record_proxy_event(
        event="select",
        agent_id=_agent_id(ctx),
        proxy_id=proxy.proxy_id,
        exit_ip=proxy.exit_ip,
        reason=None,
    )
    return json.dumps(
        {
            "active": proxy.proxy_id,
            "url": proxy.masked_url,
            "exit_ip": proxy.exit_ip,
            "routing": routing.get("mode"),
            "caido_error": routing.get("caido_error"),
            "note": (
                "Every request now leaves through this proxy via Caido, so it stays "
                "in the sitemap."
                if routing.get("mode") == "caido"
                else "Caido refused the upstream: shell children now leave directly "
                "through this proxy and are not captured."
            ),
        },
        indent=2,
    )


async def rotate_selection(session: Any, reason: str = "blocked") -> dict[str, Any]:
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
        await _clear(session)
        await caido_upstream.clear(
            session, state.get("caido_upstream_id"), state.get("caido_kind")
        )
        state["active_id"] = None
        state["caido_upstream_id"] = None
        state["caido_kind"] = None
        await _write_state(session, state)
        msg = "Every advertised proxy has been used; the pool is exhausted"
        raise ProxyPoolError(msg)
    routing = await _apply(session, chosen, state)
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
        "routing": routing.get("mode"),
        "caido_error": routing.get("caido_error"),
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
async def proxy_pool_rotate(ctx: RunContextWrapper, reason: str = "blocked") -> str:
    """Move to the next live proxy that is not marked burned.

    Marks the current proxy burned when ``reason`` is ``blocked`` or ``dead``.
    Fails closed once every advertised proxy has been burned.

    Args:
        reason: Why the proxy is being replaced, recorded in the run report.
            Use ``blocked`` for a burned egress or ``dead`` when it stops
            answering.
    """
    session = _session(ctx)
    payload = await rotate_selection(session, reason)
    _record_proxy_event(
        event="rotate",
        agent_id=_agent_id(ctx),
        proxy_id=payload.get("active"),
        exit_ip=payload.get("exit_ip"),
        reason=reason,
    )
    return json.dumps(
        payload,
        indent=2,
    )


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
