"""Drive Caido's upstream proxy through its GraphQL API from the host process.

Caido can forward the traffic it captures to an upstream proxy. Pointing that
upstream at an operator pool proxy keeps every request captured *and* moving
through the pool's egress, which is what the scanner needs: rotating the IP must
not cost the sitemap.

The call runs through the Caido client Strix already holds on the host, so no
proxy credential, token or request body ever reaches the sandbox. Errors are
reported as a fixed local classification: Caido's own message is not propagated
because it can echo the request input.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from strix.tools.proxy import caido_api


if TYPE_CHECKING:
    from strix.tools.proxy_pool.panel_client import ProxyEndpoint


logger = logging.getLogger(__name__)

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
_DELETE_RESULT = {
    "socks": "deleteUpstreamProxySocks",
    "http": "deleteUpstreamProxyHttp",
}
_PAYLOAD = {
    "socks": ("createUpstreamProxySocks", "updateUpstreamProxySocks"),
    "http": ("createUpstreamProxyHttp", "updateUpstreamProxyHttp"),
}


class CaidoUpstreamError(RuntimeError):
    """Caido could not apply or remove the operator pool upstream."""


async def _execute(client: Any, query: str, variables: dict[str, Any]) -> dict[str, Any]:
    """Run one GraphQL operation against the scan's Caido client."""

    async def _call(target: Any) -> Any:
        return await target.graphql.query(query, variables=variables)

    try:
        payload = await caido_api.call_serialized(client, _call)
    except Exception as error:  # noqa: BLE001 - normalise, never echo the detail
        logger.debug("caido upstream call failed: %s", type(error).__name__)
        raise CaidoUpstreamError("Caido could not be reached for the upstream change") from None
    if not isinstance(payload, dict):
        raise CaidoUpstreamError("Caido returned an unusable upstream response")
    if payload.get("errors"):
        logger.debug("caido upstream mutation returned GraphQL errors")
        raise CaidoUpstreamError("Caido rejected the upstream proxy configuration")
    # The SDK returns the unwrapped ``data`` object, but accept a full GraphQL
    # envelope too so a transport change cannot silently make this a no-op.
    inner = payload.get("data")
    return inner if isinstance(inner, dict) else payload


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
        payload["auth"] = {"basic": {"username": parts.username, "password": parts.password or ""}}
    if _kind(proxy) == "socks":
        # Resolve names at the proxy so DNS never leaks through the sandbox.
        payload["includeDns"] = True
    return payload


async def apply(client: Any, proxy: ProxyEndpoint, upstream_id: str | None) -> dict[str, Any]:
    """Create or update the pool upstream in Caido and return its identity."""
    kind = _kind(proxy)
    input_payload = _input_for(proxy)

    if upstream_id:
        data = await _execute(client, _UPDATE[kind], {"id": upstream_id, "i": input_payload})
        created, updated = _PAYLOAD[kind]
        found = data.get(updated) or {}
        new_id = (found.get("proxy") or {}).get("id")
        return {"mode": "caido", "kind": kind, "upstream_id": str(new_id or upstream_id)}

    data = await _execute(client, _CREATE[kind], {"i": input_payload})
    created, _ = _PAYLOAD[kind]
    found = data.get(created) or {}
    new_id = (found.get("proxy") or {}).get("id")
    if not new_id:
        raise CaidoUpstreamError("Caido created no upstream proxy")
    return {"mode": "caido", "kind": kind, "upstream_id": str(new_id)}


async def clear(client: Any, upstream_id: str | None, kind: str | None) -> bool:
    """Remove the pool upstream, reporting only a positive confirmation.

    ``True`` means Caido named *this* upstream as deleted. An empty answer, a
    different id, a payload for the other upstream kind, an unexpected field
    type, or not having an id to ask about is *not* evidence that the egress left
    the pool: it reports ``False`` and the caller must stay on ``unverified``.
    """
    if not upstream_id:
        return False
    kind_key = kind or "socks"
    mutation = _DELETE.get(kind_key)
    result_key = _DELETE_RESULT.get(kind_key)
    if mutation is None or result_key is None:
        return False
    try:
        data = await _execute(client, mutation, {"id": upstream_id})
    except CaidoUpstreamError:
        logger.debug("could not remove the pool upstream from Caido")
        return False
    payload = data.get(result_key)
    if not isinstance(payload, dict):
        return False
    deleted = payload.get("deletedProxyId")
    # Only the exact id that was asked for counts as confirmation.
    return isinstance(deleted, str) and deleted == upstream_id
