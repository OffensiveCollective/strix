"""Tests for the operator pool behaviour owned by the run hooks."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from strix.core import hooks as hooks_module
from strix.core.hooks import PROXY_POOL_NOTICE_KEY, ReportUsageHooks
from strix.tools.proxy_pool import contract
from strix.tools.proxy_pool.tool import PoolExhaustedStopError


class _Coordinator:
    """Stands in for the scan-wide coordinator every agent shares."""


def _hooks(monkeypatch: pytest.MonkeyPatch) -> ReportUsageHooks:
    monkeypatch.setattr(hooks_module, "_proxy_pool_enabled", lambda: True)
    return ReportUsageHooks(model="test", auto_rotate_on_block=True)


def _ctx(coordinator: object, **values: Any) -> SimpleNamespace:
    context: dict[str, Any] = {"coordinator": coordinator, **values}
    return SimpleNamespace(context=context)


def test_exhaustion_notice_claims_direct_only_when_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hooks = _hooks(monkeypatch)
    ctx = _ctx(
        _Coordinator(),
        **{
            PROXY_POOL_NOTICE_KEY: {
                "exhausted": True,
                "signal": "http_403",
                "routing": "direct",
            }
        },
    )
    items: list[dict[str, str]] = []

    hooks._maybe_notify_proxy_rotation(ctx, items)

    assert "leaving directly" in items[0]["content"]
    assert "could NOT be confirmed" not in items[0]["content"]


def test_exhaustion_notice_does_not_claim_direct_when_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hooks = _hooks(monkeypatch)
    ctx = _ctx(
        _Coordinator(),
        **{
            PROXY_POOL_NOTICE_KEY: {
                "exhausted": True,
                "signal": "http_403",
                "routing": "unverified",
            }
        },
    )
    items: list[dict[str, str]] = []

    hooks._maybe_notify_proxy_rotation(ctx, items)

    assert "could NOT be confirmed" in items[0]["content"]
    assert "leaving directly" not in items[0]["content"]


def test_stop_reaches_every_agent_through_the_coordinator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hooks = _hooks(monkeypatch)
    coordinator = _Coordinator()
    affected = _ctx(coordinator)
    contract.stop_scan(affected.context, "pool exhausted")

    # A sub-agent starts from a copy of the parent context: the flag must still
    # be visible because it lives on the shared coordinator.
    other = _ctx(coordinator)
    other.context = dict(affected.context)

    for ctx in (affected, other):
        with pytest.raises(PoolExhaustedStopError):
            asyncio.run(hooks.on_llm_start(ctx, None, None, []))


def test_stop_also_blocks_tool_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    hooks = _hooks(monkeypatch)
    coordinator = _Coordinator()
    contract.stop_scan(_ctx(coordinator).context, "pool exhausted")

    with pytest.raises(PoolExhaustedStopError):
        asyncio.run(hooks.on_tool_start(_ctx(coordinator), None, None))


def test_no_stop_flag_does_not_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    hooks = _hooks(monkeypatch)
    ctx = _ctx(_Coordinator())
    items: list[Any] = []

    asyncio.run(hooks.on_llm_start(ctx, None, None, items))

    assert items == []
