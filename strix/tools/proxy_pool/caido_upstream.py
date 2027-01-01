"""Drive Caido's upstream proxy through its GraphQL API.

Caido can forward the traffic it captures to an upstream proxy. Pointing that
upstream at an operator pool proxy keeps every request captured *and* moving
through the pool's egress, which is what the scanner needs: rotating the IP must
not cost the sitemap.

Everything happens inside the sandbox, against the Caido sidecar on loopback.
Request bodies carry proxy credentials, so they are written to a scratch file
outside the workspace and removed immediately after the call.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit


if TYPE_CHECKING:
    from strix.tools.proxy_pool.panel_client import ProxyEndpoint


CAIDO_GRAPHQL_URL = "http://127.0.0.1:48080/graphql"
_SCRATCH = "/workspace/.strix-proxy-pool/.gql.json"
_LOGIN_QUERY = "mutation { loginAsGuest { token { accessToken } } }"

_CREATE = {
    "socks": (
        "mutation($i: CreateUpstreamProxySocksInput!) "
        "{ createUpstreamProxySocks(input: $i) { proxy { id } } }"
    ),
    "http": (
        "mutation($i: CreateUpstreamProxyHttpInput!) "
        "{ createUpstreamProxyHttp(input: $i) { proxy { id } } }"
    ),
}
_UPDATE = {
    "socks": (
        "mutation($id: ID, $i: UpdateUpstreamProxySocksInput) "
        "{ updateUpstreamProxySocks(id: $id, input: $i) { proxy { id } } }"
    ),
    "http": (
        "mutation($id: ID, $i: UpdateUpstreamProxyHttpInput) "
        "{ updateUpstreamProxyHttp(id: $id, input: $i) { proxy { id } } }"
    ),
}
_DELETE = {
    "socks": "mutation($id: ID) { deleteUpstreamProxySocks(id: $id) { deletedProxyId } }",
    "http": "mutation($id: ID) { deleteUpstreamProxyHttp(id: $id) { deletedProxyId } }",
}


class CaidoUpstreamError(RuntimeError):
    """Caido refused the upstream change."""


class _Session:
    """Thin wrapper so the caller keeps owning the sandbox session."""

    def __init__(self, session: Any) -> None:
        self._session = session

    async def exec(self, *argv: str, timeout: int = 25) -> Any:
        try:
            return await self._session.exec(*argv, shell=False, timeout=timeout)
        except Exception as error:  # noqa: BLE001 - normalise to this module's error
            raise CaidoUpstreamError(
                f"Caido step {argv[0]!r} failed in the sandbox: {type(error).__name__}: {error}"
            ) from error

    async def write(self, path: str, payload: bytes) -> None:
        try:
            await self._session.write(Path(path), io.BytesIO(payload))
        except Exception as error:  # noqa: BLE001
            raise CaidoUpstreamError("The sandbox refused to stage a Caido request") from error


def _wrap(session: Any) -> _Session:
    """Return a wrapper for ``session``, never a wrapper around a wrapper."""
    return session if isinstance(session, _Session) else _Session(session)


async def _graphql(
    session: _Session, query: str, variables: dict[str, Any] | None = None, token: str | None = None
) -> dict[str, Any]:
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    # The scratch directory lives under the workspace and may not exist yet on
    # the first call of a scan.
    await session.exec("mkdir", "-p", str(Path(_SCRATCH).parent), timeout=10)
    await session.write(_SCRATCH, body)
    argv = [
        "curl",
        "-sS",
        "--noproxy",
        "*",
        "-m",
        "20",
        "-X",
        "POST",
        "-H",
        "Content-Type: application/json",
        "-H",
        "Host: localhost",
    ]
    if token:
        argv += ["-H", f"Authorization: Bearer {token}"]
    argv += ["-d", f"@{_SCRATCH}", CAIDO_GRAPHQL_URL]
    try:
        result = await session.exec(*argv)
    finally:
        await session.exec("rm", "-f", _SCRATCH, timeout=10)
    if not result.ok():
        raise CaidoUpstreamError("Caido GraphQL did not answer")
    try:
        payload = json.loads(result.stdout.decode("utf-8", "replace"))
    except ValueError as error:
        raise CaidoUpstreamError("Caido GraphQL answered with a non-JSON body") from error
    if payload.get("errors"):
        first = payload["errors"][0].get("message", "unknown error")
        raise CaidoUpstreamError(f"Caido GraphQL error: {first}")
    return payload.get("data") or {}


async def login(session: Any) -> str:
    """Return a guest access token for the in-sandbox Caido."""
    data = await _graphql(_wrap(session), _LOGIN_QUERY)
    token = ((data.get("loginAsGuest") or {}).get("token") or {}).get("accessToken")
    if not token:
        raise CaidoUpstreamError("Caido did not return a guest token")
    return str(token)


def _kind(proxy: ProxyEndpoint) -> str:
    return "socks" if proxy.scheme.startswith("socks") else "http"


def _input_for(proxy: ProxyEndpoint) -> dict[str, Any]:
    parts = urlsplit(proxy.url)
    if not parts.hostname or not parts.port:
        raise CaidoUpstreamError("The selected proxy has no usable host and port")
    payload: dict[str, Any] = {
        "enabled": True,
        "connection": {"host": parts.hostname, "port": parts.port, "isTLS": False},
        "allowlist": [],
        "denylist": [],
    }
    if parts.username:
        payload["auth"] = {
            "basic": {"username": parts.username, "password": parts.password or ""}
        }
    if _kind(proxy) == "socks":
        # Resolve names at the proxy so DNS never leaks through the sandbox.
        payload["includeDns"] = True
    return payload


async def apply(session: Any, proxy: ProxyEndpoint, upstream_id: str | None) -> dict[str, Any]:
    """Create or update the pool upstream in Caido and return its identity."""
    wrapped = _wrap(session)
    token = await login(wrapped)
    kind = _kind(proxy)
    input_payload = _input_for(proxy)

    if upstream_id:
        data = await _graphql(
            wrapped,
            _UPDATE[kind],
            {"id": upstream_id, "i": input_payload},
            token,
        )
        proxy_payload = data.get("updateUpstreamProxySocks") or data.get(
            "updateUpstreamProxyHttp"
        )
        new_id = (proxy_payload or {}).get("proxy", {}).get("id")
        return {"mode": "caido", "kind": kind, "upstream_id": new_id or upstream_id}

    data = await _graphql(wrapped, _CREATE[kind], {"i": input_payload}, token)
    proxy_payload = data.get("createUpstreamProxySocks") or data.get(
        "createUpstreamProxyHttp"
    )
    new_id = (proxy_payload or {}).get("proxy", {}).get("id")
    if not new_id:
        raise CaidoUpstreamError("Caido created no upstream proxy")
    return {"mode": "caido", "kind": kind, "upstream_id": str(new_id)}


async def clear(session: Any, upstream_id: str | None, kind: str | None) -> None:
    """Remove the pool upstream so Caido stops forwarding through the pool."""
    if not upstream_id:
        return
    mutation = _DELETE.get(kind or "socks")
    if mutation is None:
        return
    try:
        wrapped = _wrap(session)
        token = await login(wrapped)
        await _graphql(wrapped, mutation, {"id": upstream_id}, token)
    except Exception:  # noqa: BLE001 - clearing is best effort, never fatal
        return
