"""Tests for the pool selection tools against a fake sandbox session."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from strix.tools.proxy_pool import tool
from strix.tools.proxy_pool.panel_client import parse_status


PANEL = {
    "state": "on",
    "current": "socks5://operator:hunter2@107.151.249.8:1338",
    "exit_ip": "92.189.179.105",
    "proxies": [
        {"url": "socks5://operator:hunter2@107.151.249.8:1338"},
        {"url": "http://operator:hunter2@209.50.176.239:3129"},
        {"url": "socks5://operator:hunter2@107.151.249.8:2938"},
    ],
    "live": {
        "socks5://operator:hunter2@107.151.249.8:1338": {
            "ok": True,
            "ms": 400,
            "ip": "92.189.179.105",
        },
        "http://operator:hunter2@209.50.176.239:3129": {
            "ok": True,
            "ms": 900,
            "ip": "209.50.176.239",
        },
        "socks5://operator:hunter2@107.151.249.8:2938": {
            "ok": False,
            "ms": 3000,
            "ip": "90.167.99.95",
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
        if argv[0] == "sudo" and argv[1] == "install":
            source, target = argv[-2], argv[-1]
            self.files[target] = self.files.get(source, b"")
            return Result(b"")
        if argv[0] == "rm" or (argv[0] == "sudo" and argv[1] == "rm"):
            self.files.pop(argv[-1], None)
            return Result(b"")
        if argv[0] == "bash":
            return Result(b"92.189.179.105")
        if argv[0] == "sh":
            return Result(b"")
        return Result(b"")

    async def write(self, path: Any, data: Any) -> None:
        self.files[str(path)] = data.read()


@pytest.fixture
def session() -> FakeSession:
    return FakeSession()


def test_fetch_reads_the_panel_from_inside_the_sandbox(session: FakeSession) -> None:
    status = _run(tool._fetch(session))

    assert status.state == "on"
    assert len(status.proxies) == 3
    assert [proxy.proxy_id for proxy in status.alive] == [
        "107.151.249.8:1338",
        "209.50.176.239:3129",
    ]
    assert session.commands[1][0] == "curl"


def test_state_roundtrip(session: FakeSession) -> None:
    assert _run(tool._read_state(session)) == {"active_id": None, "burned": [], "history": []}

    _run(tool._write_state(session, {"active_id": "a:1", "burned": ["b:2"], "history": []}))

    state = _run(tool._read_state(session))
    assert state["active_id"] == "a:1"
    assert state["burned"] == ["b:2"]


def test_apply_profile_installs_a_readable_profile_and_cleans_staging(
    session: FakeSession,
) -> None:
    status = parse_status(PANEL)
    proxy = status.proxies[0]

    _run(tool._apply_profile(session, proxy))

    assert tool._PROFILE_PATH in session.files
    body = session.files[tool._PROFILE_PATH].decode()
    assert "http_proxy=" in body
    assert "socks5h://" in body, "socks5 must be promoted so DNS resolves at the proxy"
    install = next(argv for argv in session.commands if argv[1] == "install")
    assert "644" in install, "the login shell must be able to read the profile"
    assert tool._STAGING_PATH not in session.files


def test_apply_falls_back_to_the_profile_when_caido_refuses(session: FakeSession) -> None:
    status = parse_status(PANEL)
    proxy = status.proxies[0]
    state: dict[str, Any] = {}

    routing = _run(tool._apply(session, proxy, state))

    assert routing["mode"] == "profile"
    assert "caido_error" in routing, "the fallback must explain why Caido was skipped"
    assert state["mode"] == "profile"
    assert tool._PROFILE_PATH in session.files


def test_next_candidate_skips_burned_and_dead() -> None:
    status = parse_status(PANEL)

    first = tool.next_candidate(status, [])
    assert first is not None
    assert first.proxy_id == "107.151.249.8:1338"

    second = tool.next_candidate(status, ["107.151.249.8:1338"])
    assert second is not None
    assert second.proxy_id == "209.50.176.239:3129"

    assert tool.next_candidate(status, ["107.151.249.8:1338", "209.50.176.239:3129"]) is None


def test_summary_never_exposes_credentials() -> None:
    status = parse_status(PANEL)
    payload = json.dumps(tool._summarize(status, {"active_id": None, "burned": []}))

    assert "hunter2" not in payload
    assert "operator" not in payload
    assert "107.151.249.8:1338" in payload


def test_missing_sandbox_session_fails_closed() -> None:
    class Ctx:
        context: dict[str, Any] = {}

    with pytest.raises(tool.ProxyPoolError):
        tool._session(Ctx())


def _run(awaitable: Any) -> Any:
    import asyncio

    return asyncio.run(awaitable)
