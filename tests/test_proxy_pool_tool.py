"""Tests for the pool selection tools against a fake sandbox session."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, ClassVar

import pytest

from strix.tools.proxy_pool import panel_client, tool
from strix.tools.proxy_pool.caido_upstream import CaidoUpstreamError
from strix.tools.proxy_pool.panel_client import parse_status


PANEL = {
    "state": "on",
    "current": "socks5://operator:hunter2@192.0.2.10:1080",
    "exit_ip": "198.51.100.10",
    "proxies": [
        {"url": "socks5://operator:hunter2@192.0.2.10:1080"},
        {"url": "http://operator:hunter2@192.0.2.11:3128"},
        {"url": "socks5://operator:hunter2@192.0.2.12:1080"},
    ],
    "live": {
        "socks5://operator:hunter2@192.0.2.10:1080": {
            "ok": True,
            "ms": 400,
            "ip": "198.51.100.10",
        },
        "http://operator:hunter2@192.0.2.11:3128": {
            "ok": True,
            "ms": 900,
            "ip": "198.51.100.11",
        },
        "socks5://operator:hunter2@192.0.2.12:1080": {
            "ok": False,
            "ms": 3000,
            "ip": "198.51.100.12",
        },
    },
}


@dataclass
class Result:
    stdout: bytes
    returncode: int = 0

    def ok(self) -> bool:
        return self.returncode == 0


@dataclass
class FakeSession:
    files: dict[str, bytes] = field(default_factory=dict)
    commands: list[tuple[str, ...]] = field(default_factory=list)
    panel: bytes = b""

    async def exec(self, *argv: str, **_kwargs: Any) -> Result:
        self.commands.append(argv)
        if argv[0] == "curl":
            return Result(self.panel or json.dumps(PANEL).encode())
        if argv[0] == "cat":
            data = self.files.get(argv[1])
            return Result(data) if data is not None else Result(b"", 1)
        if argv[0] == "bash":
            return Result(b"198.51.100.10")
        if argv[0] == "sh":
            return Result(b"")
        return Result(b"")

    async def write(self, path: Any, data: Any) -> None:
        self.files[str(path)] = data.read()


def run(awaitable: Any) -> Any:
    return asyncio.run(awaitable)


@pytest.fixture
def session() -> FakeSession:
    return FakeSession()


@pytest.fixture(autouse=True)
def _reset_pool_state(monkeypatch: pytest.MonkeyPatch) -> None:
    tool._ACTIVE_SESSIONS.clear()

    # Force the sandbox inventory path so these tests never touch a real panel.
    def _unreachable(*_args: Any, **_kwargs: Any) -> Any:
        raise panel_client.PanelUnavailableError("no panel in tests")

    monkeypatch.setattr(tool, "PanelClient", _unreachable)


def test_fetch_reads_the_panel_from_inside_the_sandbox(session: FakeSession) -> None:
    status = run(tool._fetch(session))

    assert status.state == "on"
    assert len(status.proxies) == 3
    assert [proxy.proxy_id for proxy in status.alive] == [
        "192.0.2.10:1080",
        "192.0.2.11:3128",
    ]
    assert session.commands[1][0] == "curl"


def test_state_roundtrip(session: FakeSession) -> None:
    assert run(tool._read_state(session)) == {"active_id": None, "burned": [], "history": []}

    run(tool._write_state(session, {"active_id": "a:1", "burned": ["b:2"], "history": []}))

    state = run(tool._read_state(session))
    assert state["active_id"] == "a:1"
    assert state["burned"] == ["b:2"]


def test_apply_fails_closed_when_caido_refuses(
    session: FakeSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    status = parse_status(PANEL)
    state: dict[str, Any] = {}

    async def _refuse(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise CaidoUpstreamError("nope")

    monkeypatch.setattr(tool.caido_upstream, "apply", _refuse)

    with pytest.raises(tool.ProxyPoolError):
        run(tool._apply(session, object(), status.proxies[0], state))
    assert state["caido_error"] == "caido_unavailable"
    assert not tool.pool_is_active(session)


def test_apply_marks_the_session_active(
    session: FakeSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    status = parse_status(PANEL)
    state: dict[str, Any] = {}

    async def _ok(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"mode": "caido", "kind": "socks", "upstream_id": "7"}

    monkeypatch.setattr(tool.caido_upstream, "apply", _ok)

    run(tool._apply(session, object(), status.proxies[0], state))

    assert tool.pool_is_active(session)
    assert state["mode"] == "caido"
    assert state["caido_upstream_id"] == "7"
    tool.clear_pool_active(session)
    assert not tool.pool_is_active(session)


def test_next_candidate_skips_burned_and_dead() -> None:
    status = parse_status(PANEL)

    first = tool.next_candidate(status, [])
    assert first is not None
    assert first.proxy_id == "192.0.2.10:1080"

    second = tool.next_candidate(status, ["192.0.2.10:1080"])
    assert second is not None
    assert second.proxy_id == "192.0.2.11:3128"

    assert tool.next_candidate(status, ["192.0.2.10:1080", "192.0.2.11:3128"]) is None


def test_summary_never_exposes_credentials() -> None:
    status = parse_status(PANEL)
    payload = json.dumps(tool._summarize(status, {"active_id": None, "burned": []}))

    assert "hunter2" not in payload
    assert "operator" not in payload
    assert "192.0.2.10:1080" in payload


def test_missing_sandbox_session_fails_closed() -> None:
    class Ctx:
        context: ClassVar[dict[str, Any]] = {}

    with pytest.raises(tool.ProxyPoolError):
        tool._session(Ctx())


def test_state_with_unexpected_content_is_sanitized() -> None:
    cleaned = tool._sanitize_state(
        {
            "active_id": "socks5://u:p@192.0.2.10:1080",
            "burned": ["192.0.2.11:3128", "not-an-id", 7],
            "history": [
                {"id": "192.0.2.11:3128", "event": "selected"},
                {"id": "192.0.2.11:3128", "event": "rotated:blocked"},
                {"id": "192.0.2.11:3128", "event": "<script>alert(1)</script>"},
                {"id": "192.0.2.11:3128", "event": "rotated:made-up"},
                {"bad": True},
            ],
            "mode": "profile",
            "caido_upstream_id": "../etc",
            "caido_kind": "http",
            "injected": "ignore",
        }
    )

    assert cleaned["active_id"] is None, "a URL is not a proxy id"
    assert cleaned["burned"] == ["192.0.2.11:3128"]
    assert cleaned["history"] == [
        {"id": "192.0.2.11:3128", "event": "selected"},
        {"id": "192.0.2.11:3128", "event": "rotated:blocked"},
    ], "only events from the closed set survive"
    assert "mode" not in cleaned, "profile is no longer a routing mode"
    assert "caido_upstream_id" not in cleaned
    assert cleaned["caido_kind"] == "http"
    assert "injected" not in cleaned


def test_exhaustion_raises_a_distinct_error_and_records_it(
    session: FakeSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    burned_state = {
        "active_id": "192.0.2.10:1080",
        "burned": ["192.0.2.11:3128", "192.0.2.12:1080"],
        "history": [],
    }
    session.files[tool._STATE_PATH] = json.dumps(burned_state).encode()

    recorded: list[dict[str, Any]] = []
    monkeypatch.setattr(
        tool, "_record", lambda *args, **kwargs: recorded.append({"args": args, **kwargs})
    )
    monkeypatch.setattr(tool, "_on_exhaust_policy", lambda: "direct")

    async def _clear(*_args: Any, **_kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(tool.caido_upstream, "clear", _clear)

    with pytest.raises(tool.PoolExhaustedError):
        run(tool.rotate_selection(session, "blocked", object(), "agent-1"))

    assert recorded and recorded[0]["args"][0] == "exhausted"
    assert recorded[0]["routing"] == "direct"
    state = run(tool._read_state(session))
    assert state["active_id"] is None
    assert state["mode"] == "direct", "only claim direct egress when Caido confirmed"
    assert not tool.pool_is_active(session)


def test_exhaustion_marks_routing_unverified_when_caido_cannot_clear(
    session: FakeSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    session.files[tool._STATE_PATH] = json.dumps(
        {
            "active_id": "192.0.2.10:1080",
            "burned": ["192.0.2.11:3128", "192.0.2.12:1080"],
            "history": [],
        }
    ).encode()
    monkeypatch.setattr(tool, "_record", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(tool, "_on_exhaust_policy", lambda: "direct")

    async def _clear(*_args: Any, **_kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(tool.caido_upstream, "clear", _clear)

    with pytest.raises(tool.PoolExhaustedError):
        run(tool.rotate_selection(session, "blocked", object(), "agent-1"))

    assert run(tool._read_state(session))["mode"] == "unverified"


def test_exhaustion_stops_the_scan_under_the_default_policy(
    session: FakeSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    session.files[tool._STATE_PATH] = json.dumps(
        {
            "active_id": "192.0.2.10:1080",
            "burned": ["192.0.2.11:3128", "192.0.2.12:1080"],
            "history": [],
        }
    ).encode()
    recorded: list[dict[str, Any]] = []
    monkeypatch.setattr(
        tool, "_record", lambda *args, **kwargs: recorded.append({"args": args, **kwargs})
    )
    monkeypatch.setattr(tool, "_on_exhaust_policy", lambda: "stop")
    cleared: list[Any] = []

    async def _clear(*args: Any, **_kwargs: Any) -> bool:
        cleared.append(args)
        return True

    monkeypatch.setattr(tool.caido_upstream, "clear", _clear)

    with pytest.raises(tool.PoolExhaustedStopError) as caught:
        run(tool.rotate_selection(session, "blocked", object(), "agent-1"))

    assert caught.value.stop is True
    assert recorded and recorded[0]["args"][0] == "exhausted"
    assert not cleared, "the egress must not be removed before the scan stops"
    assert recorded[0]["routing"] in ("caido", "unverified")


def test_unknown_rotation_reason_is_rejected(session: FakeSession) -> None:
    with pytest.raises(tool.ProxyPoolError):
        run(tool.rotate_selection(session, "made-up", object(), "agent-1"))


def test_stop_survives_a_failed_state_write(
    session: FakeSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    session.files[tool._STATE_PATH] = json.dumps(
        {
            "active_id": "192.0.2.10:1080",
            "burned": ["192.0.2.11:3128", "192.0.2.12:1080"],
            "history": [],
        }
    ).encode()
    monkeypatch.setattr(tool, "_on_exhaust_policy", lambda: "stop")
    monkeypatch.setattr(tool, "_record", lambda *_args, **_kwargs: None)

    async def _broken(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(tool, "_write_state", _broken)
    tool.mark_pool_active(session)

    with pytest.raises(tool.PoolExhaustedStopError):
        run(tool.rotate_selection(session, "blocked", object(), "agent-1"))


def test_direct_policy_survives_a_failed_state_write(
    session: FakeSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    session.files[tool._STATE_PATH] = json.dumps(
        {
            "active_id": "192.0.2.10:1080",
            "burned": ["192.0.2.11:3128", "192.0.2.12:1080"],
            "history": [],
        }
    ).encode()
    monkeypatch.setattr(tool, "_on_exhaust_policy", lambda: "direct")
    monkeypatch.setattr(tool, "_record", lambda *_args, **_kwargs: None)

    async def _broken(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    async def _no_confirmation(*_args: Any, **_kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(tool, "_write_state", _broken)
    monkeypatch.setattr(tool.caido_upstream, "clear", _no_confirmation)

    with pytest.raises(tool.PoolExhaustedError) as caught:
        run(tool.rotate_selection(session, "blocked", object(), "agent-1"))

    assert caught.value.routing == "unverified"


@pytest.mark.parametrize(
    "raw",
    [
        "<html>blocked</html>",
        "198.51.100.10 extra",
        "fe80::1%eth0",
        "",
        "999.1.1.1",
    ],
)
def test_observed_exit_ip_discards_anything_that_is_not_an_address(raw: str) -> None:
    assert tool.observed_exit_ip(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("198.51.100.10\n", "198.51.100.10"), ("2001:db8::1", "2001:db8::1")],
)
def test_observed_exit_ip_accepts_a_plain_address(raw: str, expected: str) -> None:
    assert tool.observed_exit_ip(raw) == expected
