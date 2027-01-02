"""Tests for the Caido upstream mutations the pool drives."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from strix.tools.proxy_pool import caido_upstream


def run(awaitable: Any) -> Any:
    return asyncio.run(awaitable)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"deleteUpstreamProxySocks": None},
        {"deleteUpstreamProxySocks": {}},
        {"deleteUpstreamProxySocks": {"deletedProxyId": None}},
        {"deleteUpstreamProxySocks": {"deletedProxyId": ""}},
        {"deleteUpstreamProxySocks": "unexpected"},
        {"deleteUpstreamProxySocks": {"deletedProxyId": 3}},
        {"deleteUpstreamProxySocks": {"deletedProxyId": "other-id"}},
        {"deleteUpstreamProxyHttp": {"deletedProxyId": "3"}},
    ],
)
def test_clear_never_confirms_without_a_deleted_id(
    monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]
) -> None:
    async def _execute(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return payload

    monkeypatch.setattr(caido_upstream, "_execute", _execute)

    assert run(caido_upstream.clear(object(), "3", "socks")) is False


def test_clear_confirms_only_when_caido_names_the_deleted_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _execute(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"deleteUpstreamProxySocks": {"deletedProxyId": "3"}}

    monkeypatch.setattr(caido_upstream, "_execute", _execute)

    assert run(caido_upstream.clear(object(), "3", "socks")) is True


def test_clear_without_an_upstream_id_is_not_a_confirmation() -> None:
    assert run(caido_upstream.clear(object(), None, "socks")) is False


def test_clear_rejects_a_different_identifier(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _execute(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"deleteUpstreamProxySocks": {"deletedProxyId": "9"}}

    monkeypatch.setattr(caido_upstream, "_execute", _execute)

    assert run(caido_upstream.clear(object(), "3", "socks")) is False


def test_clear_accepts_only_the_http_payload_for_an_http_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _execute(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"deleteUpstreamProxyHttp": {"deletedProxyId": "3"}}

    monkeypatch.setattr(caido_upstream, "_execute", _execute)

    assert run(caido_upstream.clear(object(), "3", "http")) is True


def test_clear_failure_is_not_a_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _execute(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise caido_upstream.CaidoUpstreamError("nope")

    monkeypatch.setattr(caido_upstream, "_execute", _execute)

    assert run(caido_upstream.clear(object(), "3", "http")) is False
