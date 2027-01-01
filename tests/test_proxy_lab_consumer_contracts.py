"""Tests for the isolated consumer contracts; no operational proxy traffic."""

from __future__ import annotations

import http.client
import json
import socket
import sqlite3
from contextlib import closing, contextmanager
from threading import Thread
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from uuid import UUID

import pytest

from strix.runtime.proxy_lab_audit import LabAuditPersistenceError
from strix.runtime.proxy_lab_audited_diagnostics import OperatorDiagnosticSession
from strix.runtime.proxy_lab_bridge import create_status_server
from strix.runtime.proxy_lab_check import ProbeResult
from strix.runtime.proxy_lab_config import LabConsumerConfig
from strix.runtime.proxy_lab_panel import PanelCheckResult, check_panel
from tests.support.proxy_lab import (
    PanelCase,
    RecordingShell,
    ShellResult,
    fake_panel,
    load_panel_fixture,
)


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


_ALIAS = UUID("00000000-0000-4000-8000-000000000001")


def _synthetic_endpoint(url: object) -> None:
    assert isinstance(url, str)
    parsed = urlsplit(url)
    assert parsed.scheme in {"http", "https", "socks5", "socks5h"}
    assert parsed.username and parsed.username.startswith("fixture-user-")
    assert parsed.password and parsed.password.startswith("fixture-pass-")
    assert parsed.hostname and parsed.hostname.startswith("192.0.2.")
    assert parsed.port is not None and 12001 <= parsed.port <= 12200
    assert not parsed.path and not parsed.query and not parsed.fragment


@pytest.mark.parametrize("state", ["on", "off"])
def test_sanitized_real_panel_fixture_schema(state: str) -> None:
    data = load_panel_fixture(state=state)
    assert set(data) == {"bridge", "current", "exit_ip", "live", "proxies", "state"}
    assert type(data["bridge"]) is bool
    assert data["bridge"] is False
    assert data["state"] == state
    assert data["exit_ip"] == "203.0.113.1"
    proxies, live = data["proxies"], data["live"]
    assert isinstance(proxies, list) and len(proxies) == 7
    assert isinstance(live, dict)
    for entry in proxies:
        assert isinstance(entry, dict) and set(entry) == {"url"}
        _synthetic_endpoint(entry["url"])
    assert isinstance(data["current"], str)
    if data["current"]:
        _synthetic_endpoint(data["current"])
    for url, status in live.items():
        _synthetic_endpoint(url)
        assert isinstance(status, dict)
        assert set(status) == {"ip", "ms", "ok", "web"}
        assert status["ip"] == "198.51.100.1"
        assert type(status["ms"]) is int
        assert status["ok"] is False
        assert status["web"] is False
    assert set(live) == {entry["url"] for entry in proxies}
    assert data["current"] in live
    data["state"] = "modified"
    assert load_panel_fixture(state=state)["state"] == state
    assert load_panel_fixture()["state"] == "on"


def test_fixture_variants_only_differ_in_state() -> None:
    on = load_panel_fixture(state="on")
    off = load_panel_fixture(state="off")
    assert on.pop("state") == "on"
    assert off.pop("state") == "off"
    assert on == off


def test_fixture_rejects_unknown_state() -> None:
    with pytest.raises(ValueError, match="fixture state"):
        load_panel_fixture(state="fixture-state")


_CASES = [
    (PanelCase.OK, PanelCheckResult.AVAILABLE),
    (PanelCase.TRUNCATED, PanelCheckResult.UNEXPECTED_RESPONSE),
    (PanelCase.EMPTY, PanelCheckResult.UNEXPECTED_RESPONSE),
    (PanelCase.HTTP_500, PanelCheckResult.UNEXPECTED_RESPONSE),
    (PanelCase.INVALID_JSON, PanelCheckResult.UNEXPECTED_RESPONSE),
    (PanelCase.DOWN, PanelCheckResult.UNAVAILABLE),
]


@pytest.mark.parametrize(("case", "expected"), _CASES)
def test_fake_panel_cases(case: PanelCase, expected: PanelCheckResult) -> None:
    with fake_panel(case) as panel:
        assert check_panel(panel.port) is expected
    assert panel.requests == ([] if case is PanelCase.DOWN else [("GET", "/api/status")])


def test_fake_panel_custom_body() -> None:
    with fake_panel(body=b"{}") as panel:
        assert check_panel(panel.port) is PanelCheckResult.AVAILABLE


def test_recording_shell_is_inert() -> None:
    result = ShellResult(exit_code=7, stdout="fixture-out", stderr="fixture-err")
    shell = RecordingShell(result)
    argv = ["fixture-command", "argument"]
    assert shell.run(argv) == result
    argv.append("later")
    assert shell.run("second fixture command") == result
    assert shell.calls == [("fixture-command", "argument"), "second fixture command"]


def test_config_defaults_and_values_do_not_enable() -> None:
    config = LabConsumerConfig.from_environment({})
    assert config == LabConsumerConfig()
    configured = LabConsumerConfig.from_environment(
        {
            "STRIX_PROXY_LAB_PANEL_HOST": "127.0.0.1",
            "STRIX_PROXY_LAB_PANEL_PORT": "18099",
            "STRIX_PROXY_LAB_BRIDGE_PORT": "18100",
            "STRIX_PROXY_LAB_AUDIT_DIR": "fixture",
        }
    )
    assert configured.enabled is False
    assert configured.panel_port == 18099
    assert configured.bridge_port == 18100
    assert configured.audit_directory is not None
    with pytest.raises(ValueError, match="disabled"):
        create_status_server(configured)


@pytest.mark.parametrize(
    "environment",
    [
        {"STRIX_PROXY_LAB_PANEL_ENABLED": "yes"},
        {"STRIX_PROXY_LAB_PANEL_ENABLED": "1"},
        {"STRIX_PROXY_LAB_PANEL_HOST": "0.0.0.0"},
        {"STRIX_PROXY_LAB_PANEL_PORT": "0"},
        {"STRIX_PROXY_LAB_PANEL_PORT": "65536"},
        {"STRIX_PROXY_LAB_PANEL_PORT": "abc"},
        {"STRIX_PROXY_LAB_PANEL_PORT": "18099", "STRIX_PROXY_LAB_BRIDGE_PORT": "18099"},
    ],
)
def test_config_rejects_invalid_settings(environment: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="local"):
        LabConsumerConfig.from_environment(environment)


def _unused_port() -> int:
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        return int(reserved.getsockname()[1])


@contextmanager
def _running_bridge(panel_port: int) -> Iterator[int]:
    config = LabConsumerConfig.from_environment(
        {
            "STRIX_PROXY_LAB_PANEL_ENABLED": "1",
            "STRIX_PROXY_LAB_PANEL_PORT": str(panel_port),
            "STRIX_PROXY_LAB_BRIDGE_PORT": str(_unused_port()),
        }
    )
    with create_status_server(config) as server:
        assert server.server_address[0] == "127.0.0.1"
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            worker.join(timeout=3)


def _request(port: int, method: str = "GET", path: str = "/api/status") -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request(method, path)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


@pytest.mark.parametrize(("case", "expected"), _CASES)
def test_read_only_bridge_normalizes_panel_result(
    case: PanelCase, expected: PanelCheckResult, capsys: pytest.CaptureFixture[str]
) -> None:
    with fake_panel(case) as panel, _running_bridge(panel.port) as bridge_port:
        code, body = _request(bridge_port)
    assert code == (200 if expected is PanelCheckResult.AVAILABLE else 503)
    assert json.loads(body) == {"status": expected.value}
    assert b"fixture-user" not in body
    assert b"fixture-pass" not in body
    assert panel.requests == ([] if case is PanelCase.DOWN else [("GET", "/api/status")])
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_bridge_rejects_writes_and_other_paths() -> None:
    with fake_panel() as panel, _running_bridge(panel.port) as bridge_port:
        for method in ("POST", "PUT", "DELETE", "PATCH", "CONNECT"):
            assert _request(bridge_port, method)[0] == 405
        assert _request(bridge_port, path="/api/status?other=1")[0] == 404
        assert _request(bridge_port, path="/other")[0] == 404
    assert panel.requests == []


def _events(directory: Path, session_id: str) -> list[tuple[object, ...]]:
    with closing(sqlite3.connect(directory / f"proxy-lab-{session_id}.sqlite3")) as connection:
        return connection.execute(
            "SELECT sequence, role, event, result FROM lab_audit_events ORDER BY sequence"
        ).fetchall()


def test_external_usage_reuses_session_and_journal(tmp_path: Path) -> None:
    session = OperatorDiagnosticSession(tmp_path)
    with fake_panel() as panel:
        diagnostic = session.panel(panel.port)
    report = session.record_usage(_ALIAS, ProbeResult.OK)
    assert report.session_id == diagnostic.session_id
    assert report.proxy_alias == _ALIAS and report.result is ProbeResult.OK
    assert _events(tmp_path, session.session_id) == [
        (1, "operator", "panel_availability_started", None),
        (2, "operator", "panel_availability_finished", "ok"),
        (3, "operator", f"external_use:{_ALIAS.hex}", "ok"),
    ]
    assert len(list(tmp_path.glob("*.sqlite3"))) == 1


def test_external_usage_rejects_raw_fields_and_latches_failure(tmp_path: Path) -> None:
    session = OperatorDiagnosticSession(tmp_path)
    with pytest.raises(TypeError, match="Invalid local"):
        session.record_usage("fixture-url", ProbeResult.OK)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Invalid local"):
        session.record_usage(_ALIAS, "fixture-error")  # type: ignore[arg-type]
    assert _events(tmp_path, session.session_id) == []
    database = next(tmp_path.glob("*.sqlite3"))
    saved = tmp_path / "saved.sqlite3"
    database.rename(saved)
    with pytest.raises(LabAuditPersistenceError):
        session.record_usage(_ALIAS, ProbeResult.OK)
    saved.rename(database)
    with pytest.raises(LabAuditPersistenceError):
        session.record_usage(_ALIAS, ProbeResult.OK)
    assert _events(tmp_path, session.session_id) == []
