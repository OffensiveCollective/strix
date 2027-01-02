"""Validation vocabulary shared by the panel reader, the pool state and the report.

Everything the pool handles comes from outside Strix: the panel document, the
sandbox state file, tool arguments and block signals. This module is the single
place that decides what a valid value is, so the reader and the report cannot
drift apart.

Every helper returns ``None`` for a rejected value. Nothing here raises on
malformed input: a rejected value is dropped, never copied onward.
"""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit


PROXY_SCHEMES = frozenset({"http", "https", "socks5", "socks5h"})
PANEL_STATES = frozenset({"on", "off"})

# Values of :class:`strix.tools.proxy_pool.watch.BlockSignal`; a test keeps the
# two in step.
BLOCK_SIGNALS: tuple[str, ...] = (
    "http_403",
    "http_429",
    "http_503",
    "cdn_interstitial",
    "access_denied",
    "captcha",
    "caido_upstream_failure",
    "proxy_refused",
    "proxy_timeout",
)

# A rotation is asked for either by the agent (blocked/dead) or by the watcher
# (block:<signal>). Nothing else is a reason this tooling understands.
ROTATE_REASONS = frozenset({"blocked", "dead"}) | frozenset(
    f"block:{signal}" for signal in BLOCK_SIGNALS
)

AUDIT_EVENTS = frozenset({"select", "rotate", "exhausted"})
ROUTING_STATES = frozenset({"caido", "direct", "unverified"})
HISTORY_EVENTS = frozenset({"selected"}) | frozenset(
    f"rotated:{reason}" for reason in ROTATE_REASONS
)

PROXY_ID = re.compile(r"^[A-Za-z0-9.-]{1,64}:\d{1,5}$")
AGENT_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
UPSTREAM_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# Set on the run coordinator when exhaustion must stop the scan. It lives on the
# coordinator, not on one agent's context, because every sub-agent starts from a
# copy of its parent context: a per-agent flag would only stop one agent while
# the rest of the scan kept working without an authorized egress.
PROXY_STOP_ATTR = "proxy_pool_stop_reason"


def safe_ip(value: object) -> str | None:
    """Return a plain IP address, or ``None``.

    Scope identifiers (``fe80::1%eth0``) and prefixes are rejected: the contract
    is an exit IP, not an address with something appended to it.
    """
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate or "%" in candidate or "/" in candidate:
        return None
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return None


def safe_panel_state(value: object) -> str | None:
    """Return the panel egress state when it is one the contract defines."""
    if isinstance(value, str) and value in PANEL_STATES:
        return value
    return None


def proxy_endpoint(value: object) -> tuple[str, str, int] | None:
    """Split a proxy URL into ``(scheme, host, port)``, or ``None``.

    Only the shape the panel advertises is accepted: an allowed scheme, no
    path, query or fragment, a host and an explicit port. Any credentials in the
    URL are ignored here; they are never part of the returned tuple.
    """
    if not isinstance(value, str) or not value:
        return None
    try:
        parts = urlsplit(value)
        scheme = parts.scheme
        host = parts.hostname
        port = parts.port
        path = parts.path
        query = parts.query
        fragment = parts.fragment
    except (ValueError, UnicodeError):
        return None
    if scheme not in PROXY_SCHEMES or not host:
        return None
    if not port or not 1 <= port <= 65535:
        return None
    if path not in ("", "/") or query or fragment:
        return None
    return scheme, host, port


def safe_masked_proxy_url(value: object) -> str | None:
    """Canonical, credential-free ``scheme://host:port`` form, or ``None``."""
    endpoint = proxy_endpoint(value)
    if endpoint is None:
        return None
    scheme, host, port = endpoint
    rendered = f"[{host}]" if ":" in host else host
    return f"{scheme}://{rendered}:{port}"


def safe_rotate_reason(value: object) -> str | None:
    """Return a rotation reason from the closed set, or ``None``."""
    if isinstance(value, str) and value in ROTATE_REASONS:
        return value
    return None


def safe_routing(value: object) -> str | None:
    """Return the routing state when it is one the contract defines."""
    if isinstance(value, str) and value in ROUTING_STATES:
        return value
    return None


def safe_history_event(value: object) -> str | None:
    """Return a history event from the closed set, or ``None``."""
    if isinstance(value, str) and value in HISTORY_EVENTS:
        return value
    return None


def stop_scan(context: object, reason: str) -> None:
    """Record that this scan must stop, on the object every agent shares.

    Sub-agents receive a copy of their parent's context dict, so the flag has to
    live on the coordinator, which is shared by reference across the whole scan.
    When there is no coordinator the flag falls back to the context dict: that
    only covers one agent, but it is still better than letting it continue.
    """
    if not isinstance(context, dict):
        return
    coordinator = context.get("coordinator")
    if coordinator is not None:
        try:
            setattr(coordinator, PROXY_STOP_ATTR, reason)
        except (AttributeError, TypeError):
            context[PROXY_STOP_ATTR] = reason
        else:
            return
    else:
        context[PROXY_STOP_ATTR] = reason


def scan_stop_reason(context: object) -> str | None:
    """Return the reason this scan was stopped for the pool, if any."""
    if not isinstance(context, dict):
        return None
    coordinator = context.get("coordinator")
    if coordinator is not None:
        reason = getattr(coordinator, PROXY_STOP_ATTR, None)
        if isinstance(reason, str) and reason:
            return reason
    reason = context.get(PROXY_STOP_ATTR)
    return reason if isinstance(reason, str) and reason else None
