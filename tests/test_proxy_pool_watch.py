"""Tests for block-signal detection and rotation thresholds."""

from __future__ import annotations

import pytest

from strix.tools.proxy_pool.contract import BLOCK_SIGNALS
from strix.tools.proxy_pool.watch import (
    SIGNAL_BURST_THRESHOLD,
    BlockKind,
    BlockSignal,
    ProxyWatch,
    classify,
    kind_of,
)


def test_interstitial_page_rotates_immediately() -> None:
    hit = classify("<title>Just a moment...</title><div id='cf-error-details'>")

    assert hit is not None
    assert hit[0] is BlockSignal.CDN_INTERSTITIAL
    assert hit[1] is BlockKind.INTERSTITIAL


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("HTTP/1.1 403 Forbidden", BlockSignal.FORBIDDEN),
        ("Status code: 429", BlockSignal.RATE_LIMITED),
        ("503 Service Unavailable", BlockSignal.UNAVAILABLE),
        ("curl: (56) Proxy CONNECT aborted", BlockSignal.PROXY_REFUSED),
        ("curl: (28) Operation timed out", BlockSignal.PROXY_TIMEOUT),
    ],
)
def test_status_and_proxy_failures_are_ambient(body: str, expected: BlockSignal) -> None:
    hit = classify(body)

    assert hit is not None
    assert hit[0] is expected
    assert hit[1] is not BlockKind.INTERSTITIAL


def test_single_forbidden_does_not_rotate() -> None:
    watch = ProxyWatch()

    assert watch.observe("HTTP/1.1 403 Forbidden", now=0.0) is None
    assert watch.observe("HTTP/1.1 403 Forbidden", now=1.0) is None


def test_burst_of_forbidden_rotates() -> None:
    watch = ProxyWatch()

    for index in range(SIGNAL_BURST_THRESHOLD - 1):
        assert watch.observe("403 Forbidden", now=float(index)) is None

    signal = watch.observe("403 Forbidden", now=float(SIGNAL_BURST_THRESHOLD))
    assert signal is BlockSignal.FORBIDDEN


def test_old_signals_fall_out_of_the_window() -> None:
    watch = ProxyWatch(window_seconds=10.0)

    watch.observe("403 Forbidden", now=0.0)
    watch.observe("403 Forbidden", now=5.0)

    assert watch.observe("403 Forbidden", now=100.0) is None


def test_normal_output_never_rotates() -> None:
    watch = ProxyWatch()

    for _ in range(10):
        assert watch.observe("<html><body>hello world</body></html>", now=0.0) is None


def test_reset_forgets_observed_signals() -> None:
    watch = ProxyWatch()
    watch.observe("403 Forbidden", now=0.0)
    watch.observe("403 Forbidden", now=1.0)

    watch.reset()

    assert watch.observed == ()
    assert watch.observe("403 Forbidden", now=2.0) is None


def test_empty_output_is_ignored() -> None:
    assert classify("") is None
    assert ProxyWatch().observe("") is None


def test_status_codes_are_ambient_but_proxy_failures_are_decisive() -> None:
    assert kind_of(BlockSignal.FORBIDDEN) is BlockKind.STATUS
    assert kind_of(BlockSignal.RATE_LIMITED) is BlockKind.STATUS
    assert kind_of(BlockSignal.PROXY_REFUSED) is BlockKind.PROXY_FAILURE
    assert kind_of(BlockSignal.PROXY_TIMEOUT) is BlockKind.PROXY_FAILURE
    assert kind_of(BlockSignal.CDN_INTERSTITIAL) is BlockKind.INTERSTITIAL


def test_caido_upstream_failure_rotates_immediately() -> None:
    page = (
        "<html><head><title>Caido</title></head><body>"
        "<div class='c-title'>Proxy encountered an unhandled error</div>"
        "<pre>Caused by: Could not acquire a connection to the database</pre>"
        "</body></html>"
    )
    hit = classify(page)

    assert hit is not None
    assert hit[0] is BlockSignal.CAIDO_UPSTREAM_FAILURE
    assert hit[1] is BlockKind.PROXY_FAILURE
    assert ProxyWatch().observe(page) is BlockSignal.CAIDO_UPSTREAM_FAILURE


def test_contract_signals_match_the_enum() -> None:
    assert set(BLOCK_SIGNALS) == {signal.value for signal in BlockSignal}


def test_plain_502_from_a_target_is_not_a_caido_failure() -> None:
    assert classify("HTTP/1.1 502 Bad Gateway from upstream server") is None
