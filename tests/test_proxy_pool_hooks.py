"""Tests for the operator pool behaviour owned by the run hooks."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from strix.core import hooks as hooks_module
from strix.core.hooks import PROXY_POOL_NOTICE_KEY, ReportUsageHooks
from strix.tools.proxy_pool.contract import PROXY_STOP_KEY
from strix.tools.proxy_pool.tool import PoolExhaustedStopError


def _hooks(monkeypatch: pytest.MonkeyPatch) -> ReportUsageHooks:
    monkeypatch.setattr(hooks_module, "_proxy_pool_enabled", lambda: True)
    return ReportUsageHooks(model="test", auto_rotate_on_block=True)


def _ctx(**values: Any) -> SimpleNamespace:
    return SimpleNamespace(context=dict(values))


def test_exhaustion_notice_claims_direct_only_when_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hooks = _hooks(monkeypatch)
    ctx = _ctx(
        **{
            PROXY_POOL_NOTICE_KEY: {
                "exhausted": True,
                "signal": "http_403",
                "routing": "direct",
            }
        }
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
        **{
            PROXY_POOL_NOTICE_KEY: {
                "exhausted": True,
                "signal": "http_403",
                "routing": "unverified",
            }
        }
    )
    items: list[dict[str, str]] = []

    hooks._maybe_notify_proxy_rotation(ctx, items)

    assert "could NOT be confirmed" in items[0]["content"]
    assert "leaving directly" not in items[0]["content"]


def test_stop_policy_aborts_the_next_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    hooks = _hooks(monkeypatch)
    ctx = _ctx(**{PROXY_STOP_KEY: "pool exhausted"})

    with pytest.raises(PoolExhaustedStopError):
        asyncio.run(hooks.on_llm_start(ctx, None, None, []))


def test_no_stop_flag_does_not_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    hooks = _hooks(monkeypatch)
    ctx = _ctx()
    items: list[Any] = []

    asyncio.run(hooks.on_llm_start(ctx, None, None, items))

    assert items == []
