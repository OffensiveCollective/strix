"""Read the operator's live proxy inventory from the local panel.

The panel exposes one JSON document at ``/api/status``. This module turns it
into immutable observations and keeps the embedded proxy credentials inside the
process: every ``ProxyEndpoint`` hides its ``url`` from ``repr`` and exposes a
masked form for anything that might be logged or reported.

Only the panel decides which proxies exist and whether they are alive. Nothing
here rotates, retries, or substitutes a proxy on its own.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from urllib.parse import urlsplit


if TYPE_CHECKING:
    from collections.abc import Mapping


DEFAULT_PANEL_HOST = "127.0.0.1"
DEFAULT_PANEL_PORT = 8099
DEFAULT_TIMEOUT_SECONDS = 15.0
MAX_BODY_BYTES = 2_000_000
STATUS_PATH = "/api/status"

_CREDENTIALS = re.compile(r"//[^/@]*@")
_ALLOWED_STATES = frozenset({"on", "off"})
_PROXY_SCHEMES = frozenset({"http", "https", "socks5", "socks5h"})


class PanelError(RuntimeError):
    """The operator panel could not be read."""


class PanelUnavailableError(PanelError):
    """The panel endpoint did not answer."""


class PanelResponseError(PanelError):
    """The panel answered with something that is not a usable status."""


def mask_proxy_url(url: str) -> str:
    """Return ``url`` without its credentials."""
    return _CREDENTIALS.sub("//", url)


def safe_state(value: object) -> str:
    """Return the panel egress state, or ``unknown``.

    The panel document is external input, so the field is matched against the
    two states the contract defines. A string that merely *looks* like a token
    is not enough: an unexpected value must not reach a report or a tool result.
    """
    if isinstance(value, str) and value in _ALLOWED_STATES:
        return value
    return "unknown"


def safe_ip(value: object) -> str | None:
    """Return ``value`` only when it is a plain IP address.

    Addresses carrying a scope identifier (``fe80::1%eth0``) are rejected: the
    contract is an exit IP, and a suffix means the value came from somewhere
    else.
    """
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate or "%" in candidate:
        return None
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return None


def safe_proxy_url(value: object) -> str | None:
    """Return a masked proxy URL, or ``None`` when the value is not one.

    The panel is expected to advertise ``scheme://user:pass@host:port``. Anything
    that does not parse with an allowed scheme, a host and a port is dropped
    rather than copied into a result.
    """
    if not isinstance(value, str) or not value:
        return None
    parts = urlsplit(value)
    if parts.scheme not in _PROXY_SCHEMES or not parts.hostname:
        return None
    try:
        port = parts.port
    except ValueError:
        return None
    if not port or not 1 <= port <= 65535:
        return None
    masked = mask_proxy_url(value)
    return None if _CREDENTIALS.search(masked) else masked


@dataclass(frozen=True, slots=True)
class ProxyEndpoint:
    """One proxy advertised by the panel.

    ``url`` contains credentials and is excluded from ``repr``. Use
    :attr:`masked_url` for logs, reports and tool output.
    """

    url: str = field(repr=False)
    alive: bool
    latency_ms: int | None = None
    exit_ip: str | None = None

    @property
    def masked_url(self) -> str:
        return mask_proxy_url(self.url)

    @property
    def proxy_id(self) -> str:
        """Stable identifier: ``host:port`` without credentials."""
        parts = urlsplit(self.url)
        return f"{parts.hostname}:{parts.port}"

    @property
    def scheme(self) -> str:
        return urlsplit(self.url).scheme

    def connect_url(self, *, dns_remote: bool = True) -> str:
        """URL for a client, promoting socks5 to socks5h to resolve DNS remotely."""
        if dns_remote and self.scheme == "socks5":
            return "socks5h" + self.url[len("socks5") :]
        return self.url


@dataclass(frozen=True, slots=True)
class PanelStatus:
    """One point-in-time read of the panel."""

    state: str
    current_masked: str | None
    exit_ip: str | None
    proxies: tuple[ProxyEndpoint, ...]
    fetched_at_unix: float

    @property
    def alive(self) -> tuple[ProxyEndpoint, ...]:
        return tuple(proxy for proxy in self.proxies if proxy.alive)

    @property
    def egress_enabled(self) -> bool:
        return self.state == "on"


def _coerce_ms(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _coerce_ip(value: object) -> str | None:
    return safe_ip(value)


def parse_status(payload: object, *, fetched_at_unix: float | None = None) -> PanelStatus:
    """Build a :class:`PanelStatus` from a decoded ``/api/status`` document."""
    if not isinstance(payload, dict):
        raise PanelResponseError("Panel status is not a JSON object")

    raw_proxies = payload.get("proxies")
    if not isinstance(raw_proxies, list):
        raise PanelResponseError("Panel status is missing a proxies list")

    raw_live = payload.get("live")
    live: Mapping[str, object] = raw_live if isinstance(raw_live, dict) else {}

    proxies: list[ProxyEndpoint] = []
    for entry in raw_proxies:
        if not isinstance(entry, dict):
            continue
        url = entry.get("url")
        if not isinstance(url, str) or "://" not in url:
            continue
        info = live.get(url)
        details = info if isinstance(info, dict) else {}
        proxies.append(
            ProxyEndpoint(
                url=url,
                alive=details.get("ok") is True,
                latency_ms=_coerce_ms(details.get("ms")),
                exit_ip=_coerce_ip(details.get("ip")),
            )
        )

    return PanelStatus(
        state=safe_state(payload.get("state")),
        current_masked=safe_proxy_url(payload.get("current")),
        exit_ip=_coerce_ip(payload.get("exit_ip")),
        proxies=tuple(proxies),
        fetched_at_unix=time.time() if fetched_at_unix is None else fetched_at_unix,
    )


class PanelClient:
    """Client for the operator panel's status endpoint."""

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.host = host or os.environ.get("STRIX_PROXY_PANEL_HOST") or DEFAULT_PANEL_HOST
        self.port = port or int(os.environ.get("STRIX_PROXY_PANEL_PORT") or DEFAULT_PANEL_PORT)
        self.timeout = timeout

    def fetch(self) -> PanelStatus:
        """Read the panel once. Raises :class:`PanelError` on any failure."""
        connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            connection.request(
                "GET", STATUS_PATH, headers={"Accept": "application/json"}
            )
            response = connection.getresponse()
            if response.status != 200:
                raise PanelResponseError(f"Panel answered HTTP {response.status}")
            body = response.read(MAX_BODY_BYTES + 1)
        except (OSError, http.client.HTTPException) as error:
            raise PanelUnavailableError(
                f"Panel {self.host}:{self.port} is unreachable"
            ) from error
        finally:
            connection.close()

        if len(body) > MAX_BODY_BYTES:
            raise PanelResponseError("Panel status exceeded the size limit")
        try:
            payload = json.loads(body)
        except ValueError as error:
            raise PanelResponseError("Panel status is not valid JSON") from error
        return parse_status(payload)
