"""Tests for the pool selection tools against a fake sandbox session."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from strix.tools.proxy_pool import tool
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

    async def exec(self, *argv: str, **kwargs: Any) -> Result:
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
def _reset_pool_state() -> None:
    tool._ACTIVE_SESSIONS.clear()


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
        from strix.tools.proxy_pool.caido_upstream import CaidoUpstreamError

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
        context: dict[str, Any] = {}

    with pytest.raises(tool.ProxyPoolError):
        tool._session(Ctx())
