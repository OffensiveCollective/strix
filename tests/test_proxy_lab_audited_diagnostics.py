"""Audited diagnostics use only isolated local fixtures and synthetic credentials."""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING

import pytest

from strix.runtime import proxy_lab_audited_diagnostics as subject
from strix.runtime.proxy_lab_audit import LabAuditJournal, LabAuditPersistenceError
from strix.runtime.proxy_lab_check import PROBE_PATH, ProbeResult
from strix.runtime.proxy_lab_panel import PanelCheckResult
from tests.test_proxy_lab_check import _PASSWORD, _USER
from tests.test_proxy_lab_protocol_diagnostics import (
    _certificate,
    _panel,
    _tls_fixture_proxy,
    _tls_target,
)
from tests.test_proxy_lab_session import _read_events


if TYPE_CHECKING:
    from pathlib import Path

    from strix.runtime.proxy_lab_session import LabAuditRecord


def _db(directory: Path, session_id: str) -> Path:
    return directory / f"proxy-lab-{session_id}.sqlite3"


def test_audited_panel_real_status_is_redacted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = json.dumps({"proxies": [{"username": _USER, "password": _PASSWORD}]}).encode()
    with _panel(body) as (port, hits):
        assert subject.main(["--audit-dir", str(tmp_path), "panel", "--port", str(port)]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    report = json.loads(captured.out)
    assert report["result"] == "ok"
    assert report["diagnostic"] == "panel_availability"
    assert set(report) == {"session_id", "diagnostic", "result"}
    db = _db(tmp_path, report["session_id"])
    rows = _read_events(db)
    assert len(rows) == 2
    assert [row[1:] for row in rows] == [
        (1, "operator", "panel_availability_started", "checking", None),
        (2, "operator", "panel_availability_finished", "ready", "ok"),
    ]
    assert _USER not in captured.out
    assert _PASSWORD not in captured.out
    assert _USER.encode() not in db.read_bytes()
    assert _PASSWORD.encode() not in db.read_bytes()
    assert hits == ["/api/status"]


@pytest.mark.parametrize(
    ("panel_result", "expected"),
    [
        (PanelCheckResult.INVALID_CONFIGURATION, ProbeResult.INVALID_CONFIGURATION),
        (PanelCheckResult.UNAVAILABLE, ProbeResult.CONNECTION_FAILED),
        (PanelCheckResult.UNEXPECTED_RESPONSE, ProbeResult.UNEXPECTED_RESPONSE),
    ],
)
def test_audited_panel_records_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    panel_result: PanelCheckResult,
    expected: ProbeResult,
) -> None:
    monkeypatch.setattr(subject, "check_panel", lambda _port: panel_result)
    report = subject.audited_panel(tmp_path, 12345)
    assert report.result is expected
    rows = _read_events(_db(tmp_path, report.session_id))
    assert rows[-1][4:] == ("failed", expected.value)


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is required")
@pytest.mark.parametrize("protocol", ["http-connect", "socks5h"])
def test_audited_tls_real_local_fixture(protocol: str, tmp_path: Path) -> None:
    certificate, key = _certificate(tmp_path / "trusted", "localhost")
    with (
        _tls_target(certificate, key) as (target_port, hits),
        _tls_fixture_proxy(protocol, target_port) as (proxy_port, attempts, destinations),
    ):
        report = subject.audited_tls(
            tmp_path, protocol, proxy_port, target_port, _USER, _PASSWORD, certificate
        )
    assert report.result is ProbeResult.OK
    assert attempts == [True]
    assert destinations == ["localhost"]
    assert hits == [(PROBE_PATH, "127.0.0.1")]
    database = _db(tmp_path, report.session_id)
    rows = _read_events(database)
    assert len(rows) == 2
    assert rows[0][3] == f"{report.diagnostic.value}_started"
    assert rows[1][3:] == (f"{report.diagnostic.value}_finished", "ready", "ok")
    assert _PASSWORD.encode() not in database.read_bytes()
    assert _USER.encode() not in database.read_bytes()


def test_audit_initialization_failure_never_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unexpected(_port: int) -> PanelCheckResult:
        pytest.fail("unavailable audit must prevent a check")

    monkeypatch.setattr(subject, "check_panel", unexpected)
    rc = subject.main(["--audit-dir", str(tmp_path / _PASSWORD), "panel", "--port", "12345"])
    assert rc == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"error": "audit_persistence_failed"}
    assert captured.err == ""


def test_audit_initial_commit_failure_never_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(_port: int) -> PanelCheckResult:
        pytest.fail("failed initial commit must prevent a check")

    def rejected(_journal: LabAuditJournal, _record: LabAuditRecord) -> None:
        raise LabAuditPersistenceError("Unable to commit local audit event")

    monkeypatch.setattr(subject, "check_panel", unexpected)
    monkeypatch.setattr(LabAuditJournal, "append", rejected)
    with pytest.raises(LabAuditPersistenceError):
        subject.audited_panel(tmp_path, 12345)


def test_failed_final_commit_never_reports_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    saved = tmp_path / "saved.sqlite3"

    def probe(_port: int) -> PanelCheckResult:
        database = next(tmp_path.glob("proxy-lab-*.sqlite3"))
        assert len(_read_events(database)) == 1
        database.rename(saved)
        return PanelCheckResult.AVAILABLE

    monkeypatch.setattr(subject, "check_panel", probe)
    rc = subject.main(["--audit-dir", str(tmp_path), "panel", "--port", "12345"])
    assert rc == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"error": "audit_persistence_failed"}
    assert captured.err == ""
    rows = _read_events(saved)
    assert len(rows) == 1
    assert rows[0][3] == "panel_availability_started"
    assert not list(tmp_path.glob("proxy-lab-*.sqlite3"))


def test_unexpected_error_is_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def probe(_port: int) -> PanelCheckResult:
        raise RuntimeError(_PASSWORD)

    monkeypatch.setattr(subject, "check_panel", probe)
    rc = subject.main(["--audit-dir", str(tmp_path), "panel", "--port", "12345"])
    assert rc == 1
    captured = capsys.readouterr()
    assert _PASSWORD not in captured.out
    assert captured.err == ""
    report = json.loads(captured.out)
    assert report["result"] == "connection_failed"
    assert _PASSWORD.encode() not in _db(tmp_path, report["session_id"]).read_bytes()


def test_independent_operator_checks_never_share_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subject, "check_panel", lambda _port: PanelCheckResult.AVAILABLE)
    first = subject.audited_panel(tmp_path, 12345)
    second = subject.audited_panel(tmp_path, 12345)
    assert first.session_id != second.session_id
    for report in (first, second):
        rows = _read_events(_db(tmp_path, report.session_id))
        assert [row[0] for row in rows] == [report.session_id, report.session_id]


def test_tls_cli_audits_without_credentials_in_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("STRIX_PROXY_LAB_USERNAME", _USER)
    monkeypatch.setenv("STRIX_PROXY_LAB_PASSWORD", _PASSWORD)
    calls: list[tuple[object, ...]] = []

    def probe(*args: object) -> ProbeResult:
        calls.append(args)
        return ProbeResult.TIMEOUT

    monkeypatch.setattr(subject, "check_tls_proxy", probe)
    ca = tmp_path / "synthetic.pem"
    ca.touch()
    rc = subject.main(
        [
            "--audit-dir",
            str(tmp_path),
            "tls",
            "--protocol",
            "socks5h",
            "--proxy-port",
            "12345",
            "--target-port",
            "12346",
            "--ca-file",
            str(ca),
        ]
    )
    assert rc == 1
    assert calls == [("socks5h", 12345, 12346, _USER, _PASSWORD, ca)]
    captured = capsys.readouterr()
    assert _USER not in captured.out
    assert _PASSWORD not in captured.out
    assert str(ca) not in captured.out
    assert captured.err == ""
    report = json.loads(captured.out)
    assert report["result"] == "timeout"
    rows = _read_events(_db(tmp_path, report["session_id"]))
    assert rows[-1][3:] == ("tls_socks5h_finished", "failed", "timeout")


def test_diagnostics_share_a_single_explicit_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subject, "check_panel", lambda _port: PanelCheckResult.AVAILABLE)
    monkeypatch.setattr(subject, "check_tls_proxy", lambda *_args: ProbeResult.OK)
    session = subject.OperatorDiagnosticSession(tmp_path)
    first = session.panel(12345)
    second = session.tls("socks5h", 12345, 12346, _USER, _PASSWORD, tmp_path / "ca.pem")
    assert first.session_id == second.session_id == session.session_id
    assert len(list(tmp_path.glob("*.sqlite3"))) == 1
    rows = _read_events(_db(tmp_path, session.session_id))
    assert [row[1] for row in rows] == [1, 2, 3, 4]
    assert [row[3] for row in rows] == [
        "panel_availability_started",
        "panel_availability_finished",
        "tls_socks5h_started",
        "tls_socks5h_finished",
    ]


def test_reused_diagnostic_session_latches_journal_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = subject.OperatorDiagnosticSession(tmp_path)
    database = _db(tmp_path, session.session_id)
    saved = tmp_path / "saved.sqlite3"
    database.rename(saved)

    def unexpected(_port: int) -> PanelCheckResult:
        pytest.fail("failed journal must prevent network checks")

    monkeypatch.setattr(subject, "check_panel", unexpected)
    with pytest.raises(LabAuditPersistenceError):
        session.panel(12345)
    saved.rename(database)
    with pytest.raises(LabAuditPersistenceError):
        session.panel(12345)
    assert _read_events(database) == []


def test_invalid_tls_protocol_creates_no_journal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid local diagnostic protocol"):
        subject.audited_tls(
            tmp_path, "invalid", 12345, 12346, _USER, _PASSWORD, tmp_path / "ca.pem"
        )
    assert list(tmp_path.iterdir()) == []


def test_audited_tls_null_ca_path_is_invalid_configuration(tmp_path: Path) -> None:
    report = subject.audited_tls(
        tmp_path, "socks5h", 12345, 12346, _USER, _PASSWORD, tmp_path / "bad\x00.pem"
    )
    assert report.result is ProbeResult.INVALID_CONFIGURATION
    rows = _read_events(_db(tmp_path, report.session_id))
    assert rows[-1][3:] == (
        "tls_socks5h_finished",
        "failed",
        ProbeResult.INVALID_CONFIGURATION.value,
    )
