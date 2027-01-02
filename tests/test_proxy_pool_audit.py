"""Tests for the run-report side of the proxy pool."""

from __future__ import annotations

import pytest

from strix.report import state as report_state


class _FakeReport:
    def __init__(self) -> None:
        self.run_record: dict[str, object] = {}


@pytest.fixture
def report(monkeypatch: pytest.MonkeyPatch) -> _FakeReport:
    fake = _FakeReport()
    monkeypatch.setattr(report_state, "get_global_report_state", lambda: fake)
    return fake


def test_proxy_event_is_recorded(report: _FakeReport) -> None:
    report_state.record_proxy_event(
        event="rotate",
        agent_id="9f02562d",
        proxy_id="192.0.2.10:1080",
        exit_ip="198.51.100.10",
        reason="blocked",
        routing="caido",
    )

    entries = report.run_record["proxy_pool"]
    assert isinstance(entries, list) and len(entries) == 1
    entry = entries[0]
    assert entry["event"] == "rotate"
    assert entry["proxy_id"] == "192.0.2.10:1080"
    assert entry["exit_ip"] == "198.51.100.10"
    assert entry["routing"] == "caido"


def test_unvalidated_fields_are_dropped(report: _FakeReport) -> None:
    report_state.record_proxy_event(
        event="select",
        agent_id="agent with spaces",
        proxy_id="socks5://user:hunter2@192.0.2.10:1080",
        exit_ip="not-an-ip",
        reason="<script>",
        routing="made-up",
    )

    entry = report.run_record["proxy_pool"][0]  # type: ignore[index]
    assert entry["agent_id"] is None
    assert entry["proxy_id"] is None, "a proxy URL must never reach the report"
    assert entry["exit_ip"] is None
    assert entry["reason"] is None
    assert entry["routing"] is None
    assert "hunter2" not in str(entry)


def test_unknown_event_is_ignored(report: _FakeReport) -> None:
    report_state.record_proxy_event(
        event="something-else", agent_id="a", proxy_id="192.0.2.10:1080", exit_ip=None, reason=None
    )

    assert "proxy_pool" not in report.run_record


def test_no_report_state_is_a_no_op(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report_state, "get_global_report_state", lambda: None)

    report_state.record_proxy_event(
        event="select", agent_id="a", proxy_id="192.0.2.10:1080", exit_ip=None, reason=None
    )


@pytest.mark.parametrize(
    "reason",
    [
        "arbitrary text",
        "blocked ",
        "BLOCKED",
        "x" * 80,
        "block:not_a_signal",
        "block:",
    ],
)
def test_reason_outside_the_contract_is_dropped(report: _FakeReport, reason: str) -> None:
    report_state.record_proxy_event(
        event="rotate", agent_id="a", proxy_id="192.0.2.10:1080", exit_ip=None, reason=reason
    )

    assert report.run_record["proxy_pool"][0]["reason"] is None  # type: ignore[index]


@pytest.mark.parametrize(
    "reason", ["blocked", "dead", "block:http_403", "block:caido_upstream_failure"]
)
def test_contract_reasons_survive(report: _FakeReport, reason: str) -> None:
    report_state.record_proxy_event(
        event="rotate", agent_id="a", proxy_id="192.0.2.10:1080", exit_ip=None, reason=reason
    )

    assert report.run_record["proxy_pool"][0]["reason"] == reason  # type: ignore[index]


def test_exhausted_event_is_recorded(report: _FakeReport) -> None:
    report_state.record_proxy_event(
        event="exhausted",
        agent_id="a",
        proxy_id=None,
        exit_ip=None,
        reason=None,
        routing="unverified",
    )

    entry = report.run_record["proxy_pool"][0]  # type: ignore[index]
    assert entry["event"] == "exhausted"
    assert entry["routing"] == "unverified", "the event must carry the confirmed state"


@pytest.mark.parametrize("exit_ip", ["fe80::1%eth0", "2001:db8::1%25eth0", "10.0.0.1/24"])
def test_ip_with_zone_or_prefix_is_dropped_from_the_report(
    report: _FakeReport, exit_ip: str
) -> None:
    report_state.record_proxy_event(
        event="select",
        agent_id="a",
        proxy_id="192.0.2.10:1080",
        exit_ip=exit_ip,
        reason=None,
    )

    assert report.run_record["proxy_pool"][0]["exit_ip"] is None  # type: ignore[index]


def test_routing_outside_the_contract_is_dropped(report: _FakeReport) -> None:
    report_state.record_proxy_event(
        event="exhausted",
        agent_id="a",
        proxy_id=None,
        exit_ip=None,
        reason=None,
        routing="direct-ish",
    )

    assert report.run_record["proxy_pool"][0]["routing"] is None  # type: ignore[index]
