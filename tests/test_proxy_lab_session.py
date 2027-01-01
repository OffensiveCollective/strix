"""Lab-only fixed proxy session tests (no production agent routing)."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import FrozenInstanceError, asdict
from typing import TYPE_CHECKING

import pytest

from strix.runtime import proxy_lab_session as subject
from strix.runtime.proxy_lab_audit import LabAuditJournal, LabAuditPersistenceError
from strix.runtime.proxy_lab_check import PROBE_PATH, ProbeResult
from strix.runtime.proxy_lab_session import (
    LabAuditRecord,
    LabHealth,
    LabProxyConfig,
    LabProxyNotReadyError,
    LabProxySession,
    LabRole,
)
from tests.test_proxy_lab_check import _PASSWORD as _FIXTURE_PASSWORD
from tests.test_proxy_lab_check import _USER as _FIXTURE_USER
from tests.test_proxy_lab_check import _http_proxy, _socks_proxy, _target


if TYPE_CHECKING:
    from pathlib import Path


_USER = "fixture-user"
_PASSWORD = "fixture-only-secret"  # noqa: S105 - synthetic fixture


def _session() -> LabProxySession:
    return LabProxySession(LabProxyConfig("http", 12345, 12346), _USER, _PASSWORD)


@pytest.mark.parametrize(
    ("protocol", "proxy_port", "health_port", "age"),
    [
        ("other", 10001, 10002, 30),
        ("http", 0, 10002, 30),
        ("socks5", 10001, 65536, 30),
        ("http", 10001, 10001, 30),
        ("socks5", 10001, 10002, 0),
        ("http", 10001, 10002, 301),
    ],
)
def test_invalid_config(protocol: str, proxy_port: int, health_port: int, age: int) -> None:
    with pytest.raises(ValueError, match="Invalid local laboratory"):
        LabProxyConfig(protocol, proxy_port, health_port, age)


def test_unchecked_views_do_not_use_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*_args: object) -> ProbeResult:
        pytest.fail("observation must not perform a check")

    monkeypatch.setattr(subject, "check_proxy", unexpected)
    session = _session()
    for role in (LabRole.PRIMARY, LabRole.CHILD):
        view = session.snapshot(role)
        assert view.health is LabHealth.UNCHECKED
        assert not view.ready
        with pytest.raises(LabProxyNotReadyError):
            session.require_ready(role)


def test_shared_fixed_config_and_redacted_views(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[object, ...]] = []

    def probe(*args: object) -> ProbeResult:
        calls.append(args)
        return ProbeResult.OK

    monkeypatch.setattr(subject, "check_proxy", probe)
    session = _session()
    assert session.refresh().ready
    primary = session.require_ready(LabRole.PRIMARY)
    child = session.require_ready(LabRole.CHILD)
    assert primary.config == child.config
    assert primary.session_id == child.session_id
    assert primary.checked_at_unix == child.checked_at_unix
    assert primary.result is child.result is ProbeResult.OK
    assert len(calls) == 1
    assert calls[0][:3] == ("http", 12345, 12346)
    assert not hasattr(child, "refresh")
    assert not hasattr(child, "password")
    assert _USER not in repr(child)
    assert _PASSWORD not in json.dumps(asdict(child))
    with pytest.raises(FrozenInstanceError):
        child.config.proxy_port = 10000  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        child.health = LabHealth.FAILED  # type: ignore[misc]


@pytest.mark.parametrize(
    "failure",
    [
        ProbeResult.TIMEOUT,
        ProbeResult.CONNECTION_FAILED,
        ProbeResult.UNEXPECTED_RESPONSE,
        ProbeResult.INVALID_CONFIGURATION,
        ProbeResult.CURL_UNAVAILABLE,
    ],
)
def test_failure_invalidates_both_participants(
    monkeypatch: pytest.MonkeyPatch, failure: ProbeResult
) -> None:
    results = iter([ProbeResult.OK, failure])
    calls: list[tuple[object, ...]] = []

    def probe(*args: object) -> ProbeResult:
        calls.append(args)
        return next(results)

    monkeypatch.setattr(subject, "check_proxy", probe)
    session = _session()
    assert session.refresh().ready
    assert session.refresh().health is LabHealth.FAILED
    for role in (LabRole.PRIMARY, LabRole.CHILD):
        assert session.snapshot(role).result is failure
        with pytest.raises(LabProxyNotReadyError):
            session.require_ready(role)
    assert len(calls) == 2
    assert calls[0] == calls[1]


def test_stale_status_requires_new_operator_check(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr(subject.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(subject, "check_proxy", lambda *_args: ProbeResult.OK)
    session = _session()
    assert session.refresh().ready
    now[0] = 130.0
    assert session.snapshot(LabRole.PRIMARY).health is LabHealth.STALE
    with pytest.raises(LabProxyNotReadyError):
        session.require_ready(LabRole.CHILD)
    assert session.refresh().ready


def test_exception_is_redacted_and_blocks_readiness(monkeypatch: pytest.MonkeyPatch) -> None:
    def probe(*_args: object) -> ProbeResult:
        raise RuntimeError(_PASSWORD)

    monkeypatch.setattr(subject, "check_proxy", probe)
    session = _session()
    assert session.refresh().result is ProbeResult.CONNECTION_FAILED
    assert session.snapshot(LabRole.CHILD).health is LabHealth.FAILED
    assert _PASSWORD not in json.dumps(asdict(session.audit()))


def test_checking_closes_readiness_until_result(monkeypatch: pytest.MonkeyPatch) -> None:
    entered = threading.Event()
    release = threading.Event()

    def probe(*_args: object) -> ProbeResult:
        entered.set()
        if not release.wait(3):
            return ProbeResult.TIMEOUT
        return ProbeResult.OK

    monkeypatch.setattr(subject, "check_proxy", probe)
    session = _session()
    thread = threading.Thread(target=session.refresh)
    thread.start()
    try:
        assert entered.wait(2)
        assert session.snapshot(LabRole.CHILD).health is LabHealth.CHECKING
        with pytest.raises(LabProxyNotReadyError):
            session.require_ready(LabRole.PRIMARY)
    finally:
        release.set()
        thread.join(timeout=3)
    assert not thread.is_alive()
    assert session.snapshot(LabRole.PRIMARY).ready


def test_close_invalidates_and_never_rechecks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subject, "check_proxy", lambda *_args: ProbeResult.OK)
    session = _session()
    assert session.refresh().ready
    session.close()
    session.close()

    def unexpected(*_args: object) -> ProbeResult:
        pytest.fail("closed session must not check")

    monkeypatch.setattr(subject, "check_proxy", unexpected)
    assert session.refresh().health is LabHealth.CLOSED
    with pytest.raises(LabProxyNotReadyError):
        session.require_ready(LabRole.CHILD)


def test_audit_is_bounded_and_reports_discarded_records(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(subject, "check_proxy", lambda *_args: ProbeResult.OK)
    session = _session()
    for _ in range(75):
        session.refresh()
        session.snapshot(LabRole.CHILD)
    audit = session.audit()
    assert len(audit.records) == 128
    assert audit.discarded == 22
    assert audit.records[0].sequence == 23
    assert audit.records[-1].sequence == 150
    assert _PASSWORD not in repr(audit)
    assert _USER not in repr(audit)


def test_cli_reports_redacted_state(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("STRIX_PROXY_LAB_USERNAME", _USER)
    monkeypatch.setenv("STRIX_PROXY_LAB_PASSWORD", _PASSWORD)
    monkeypatch.setattr(subject, "check_proxy", lambda *_args: ProbeResult.OK)
    assert (
        subject.main(["--protocol", "http", "--proxy-port", "12345", "--health-port", "12346"]) == 0
    )
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert len(result["observations"]) == 2
    assert all(view["health"] == "ready" for view in result["observations"])
    assert result["audit"]["records"][-1]["event"] == "closed"
    assert _USER not in captured.out
    assert _PASSWORD not in captured.out
    assert captured.err == ""


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is required for loopback fixtures")
@pytest.mark.parametrize("protocol", ["http", "socks5"])
def test_real_local_session(protocol: str) -> None:
    fixture = _http_proxy if protocol == "http" else _socks_proxy
    with _target() as (target_port, hits), fixture(target_port) as (proxy_port, attempts):
        session = LabProxySession(
            LabProxyConfig(protocol, proxy_port, target_port), _FIXTURE_USER, _FIXTURE_PASSWORD
        )
        assert session.refresh().ready
        assert session.require_ready(LabRole.PRIMARY).ready
        assert session.require_ready(LabRole.CHILD).ready
        assert attempts == [True]
        assert hits == [PROBE_PATH]
        session.close()


def _persistent_session(directory: Path) -> LabProxySession:
    return LabProxySession(
        LabProxyConfig("http", 12345, 12346), _USER, _PASSWORD, audit_directory=directory
    )


def _read_events(database: Path) -> list[tuple[object, ...]]:
    with closing(sqlite3.connect(database)) as connection:
        return connection.execute(
            "SELECT session_id, sequence, role, event, health, result "
            "FROM lab_audit_events ORDER BY sequence"
        ).fetchall()


def test_persistent_audit_survives_session_and_memory_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subject, "check_proxy", lambda *_args: ProbeResult.OK)
    session = _persistent_session(tmp_path)
    view = session.refresh()
    for _ in range(74):
        session.refresh()
        session.snapshot(LabRole.CHILD)
    session.close()
    session.snapshot(LabRole.PRIMARY)
    db = tmp_path / f"proxy-lab-{view.session_id}.sqlite3"
    assert session.audit().discarded == 23
    assert len(session.audit().records) == 128
    del session
    rows = _read_events(db)
    assert len(rows) == 151
    assert [row[1] for row in rows] == list(range(1, 152))
    assert {row[0] for row in rows} == {view.session_id}
    assert rows[0][2:] == ("operator", "check_started", "checking", None)
    assert rows[1][2:] == ("operator", "check_finished", "ready", ProbeResult.OK.value)
    assert rows[-1][2:] == ("operator", "closed", "closed", None)
    assert _USER.encode() not in db.read_bytes()
    assert _PASSWORD.encode() not in db.read_bytes()
    if os.name == "posix":
        assert stat.S_IMODE(db.stat().st_mode) == 0o600


def test_persistent_sessions_are_isolated(tmp_path: Path) -> None:
    first = _persistent_session(tmp_path)
    second = _persistent_session(tmp_path)
    first_id = first.snapshot(LabRole.PRIMARY).session_id
    second_id = second.snapshot(LabRole.CHILD).session_id
    first.close()
    second.close()
    assert first_id != second_id
    assert len(list(tmp_path.glob("*.sqlite3"))) == 2
    for session_id in (first_id, second_id):
        rows = _read_events(tmp_path / f"proxy-lab-{session_id}.sqlite3")
        assert [row[0] for row in rows] == [session_id]
        assert [row[1] for row in rows] == [1]


def test_missing_audit_directory_is_redacted(tmp_path: Path) -> None:
    with pytest.raises(LabAuditPersistenceError, match="Unable to initialize") as exc:
        _persistent_session(tmp_path / _PASSWORD)
    assert _PASSWORD not in str(exc.value)
    assert not list(tmp_path.iterdir())


def test_missing_database_latches_failure_and_never_recreates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[object] = []

    def probe(*args: object) -> ProbeResult:
        calls.append(args[0])
        return ProbeResult.OK

    monkeypatch.setattr(subject, "check_proxy", probe)
    session = _persistent_session(tmp_path)
    view = session.refresh()
    db = tmp_path / f"proxy-lab-{view.session_id}.sqlite3"
    moved = tmp_path / "saved.sqlite3"
    db.rename(moved)
    assert session.snapshot(LabRole.CHILD).ready
    with pytest.raises(LabAuditPersistenceError):
        session.refresh()
    assert session.snapshot(LabRole.CHILD).health is LabHealth.FAILED
    moved.rename(db)
    with pytest.raises(LabAuditPersistenceError):
        session.refresh()
    with pytest.raises(LabProxyNotReadyError):
        session.require_ready(LabRole.PRIMARY)
    with pytest.raises(LabAuditPersistenceError):
        session.close()
    assert session.refresh().health is LabHealth.CLOSED
    assert calls == ["http"]
    assert len(_read_events(db)) == 2


def test_persistence_failure_before_check_stops_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(*_args: object) -> ProbeResult:
        pytest.fail("unavailable audit must prevent a check")

    monkeypatch.setattr(subject, "check_proxy", unexpected)
    session = _persistent_session(tmp_path)
    database = next(tmp_path.glob("*.sqlite3"))
    database.unlink()
    with pytest.raises(LabAuditPersistenceError):
        session.refresh()
    assert not database.exists()
    with pytest.raises(LabAuditPersistenceError):
        session.close()


def test_persistent_audit_concurrent_observations(tmp_path: Path) -> None:
    session = _persistent_session(tmp_path)
    with ThreadPoolExecutor(max_workers=4) as executor:
        views = list(executor.map(session.snapshot, [LabRole.CHILD] * 24))
    session.close()
    rows = _read_events(tmp_path / f"proxy-lab-{views[0].session_id}.sqlite3")
    assert all(view == views[0] for view in views)
    assert [row[1] for row in rows] == [1]
    assert rows[-1][3] == "closed"


def test_cli_persistent_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("STRIX_PROXY_LAB_USERNAME", _USER)
    monkeypatch.setenv("STRIX_PROXY_LAB_PASSWORD", _PASSWORD)
    monkeypatch.setattr(subject, "check_proxy", lambda *_args: ProbeResult.OK)
    rc = subject.main(
        [
            "--protocol",
            "http",
            "--proxy-port",
            "12345",
            "--health-port",
            "12346",
            "--audit-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert _USER not in captured.out
    assert _PASSWORD not in captured.out
    assert captured.err == ""
    payload = json.loads(captured.out)
    session_id = payload["observations"][0]["session_id"]
    rows = _read_events(tmp_path / f"proxy-lab-{session_id}.sqlite3")
    assert len(rows) == 3
    assert rows[-1][3] == "closed"


def test_cli_audit_failure_has_generic_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = subject.main(
        [
            "--protocol",
            "http",
            "--proxy-port",
            "12345",
            "--health-port",
            "12346",
            "--audit-dir",
            str(tmp_path / _PASSWORD),
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"error": "audit_persistence_failed"}
    assert captured.err == ""


def test_persistence_failure_at_check_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _persistent_session(tmp_path)
    database = next(tmp_path.glob("*.sqlite3"))

    def probe(*_args: object) -> ProbeResult:
        assert len(_read_events(database)) == 1
        database.unlink()
        return ProbeResult.OK

    monkeypatch.setattr(subject, "check_proxy", probe)
    with pytest.raises(LabAuditPersistenceError):
        session.refresh()
    assert [record.event for record in session.audit().records] == ["check_started"]
    with pytest.raises(LabProxyNotReadyError):
        session.require_ready(LabRole.PRIMARY)
    with pytest.raises(LabAuditPersistenceError):
        session.close()


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is required for loopback fixtures")
@pytest.mark.parametrize("protocol", ["http", "socks5"])
def test_real_local_session_with_persistence(
    protocol: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture = _http_proxy if protocol == "http" else _socks_proxy
    monkeypatch.setenv("STRIX_PROXY_LAB_USERNAME", _FIXTURE_USER)
    monkeypatch.setenv("STRIX_PROXY_LAB_PASSWORD", _FIXTURE_PASSWORD)
    with _target() as (target_port, hits), fixture(target_port) as (proxy_port, attempts):
        rc = subject.main(
            [
                "--protocol",
                protocol,
                "--proxy-port",
                str(proxy_port),
                "--health-port",
                str(target_port),
                "--audit-dir",
                str(tmp_path),
            ]
        )
        assert rc == 0
        assert attempts == [True]
        assert hits == [PROBE_PATH]
    captured = capsys.readouterr()
    assert _FIXTURE_PASSWORD not in captured.out
    db = next(tmp_path.glob("*.sqlite3"))
    rows = _read_events(db)
    assert len(rows) == 3
    assert rows[-1][3] == "closed"
    assert _FIXTURE_PASSWORD.encode() not in db.read_bytes()


def test_fresh_journal_connection_enables_full_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_connect = sqlite3.connect
    journal = LabAuditJournal(tmp_path, "a" * 32)

    def connect(*args: object, **kwargs: object) -> sqlite3.Connection:
        connection = real_connect(*args, **kwargs)  # type: ignore[arg-type]
        connection.execute("PRAGMA synchronous=NORMAL")
        return connection

    monkeypatch.setattr(sqlite3, "connect", connect)
    with closing(journal._connect()) as connection:
        assert not connection.in_transaction
        assert connection.execute("PRAGMA synchronous").fetchone() == (2,)


def test_snapshot_does_not_wait_for_pending_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _persistent_session(tmp_path)
    entered, release = threading.Event(), threading.Event()
    real_append = LabAuditJournal.append

    def append(journal: LabAuditJournal, record: LabAuditRecord) -> None:
        if record.event == "check_finished":
            entered.set()
            assert release.wait(5)
        real_append(journal, record)

    monkeypatch.setattr(LabAuditJournal, "append", append)
    monkeypatch.setattr(subject, "check_proxy", lambda *_args: ProbeResult.OK)
    with ThreadPoolExecutor(max_workers=2) as executor:
        writer = executor.submit(session.refresh)
        try:
            assert entered.wait(3)
            view = executor.submit(session.snapshot, LabRole.CHILD).result(timeout=1)
            assert view.health is LabHealth.CHECKING
            assert len(session.audit().records) == 1
        finally:
            release.set()
        assert writer.result(timeout=3).ready
    assert len(session.audit().records) == 2
    assert session.snapshot(LabRole.PRIMARY).ready
    assert len(session.audit().records) == 2


def test_foreign_journal_restore_latches_failure_without_contamination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subject, "check_proxy", lambda *_args: ProbeResult.OK)
    first, second = _persistent_session(tmp_path), _persistent_session(tmp_path)
    first_view, second_view = first.refresh(), second.refresh()
    first_path = tmp_path / f"proxy-lab-{first_view.session_id}.sqlite3"
    second_path = tmp_path / f"proxy-lab-{second_view.session_id}.sqlite3"
    backup = tmp_path / "saved.sqlite3"
    first_path.rename(backup)
    shutil.copyfile(second_path, first_path)
    foreign_rows = _read_events(second_path)

    def unexpected(*_args: object) -> ProbeResult:
        pytest.fail("foreign audit journal must prevent network checks")

    monkeypatch.setattr(subject, "check_proxy", unexpected)
    with pytest.raises(LabAuditPersistenceError, match="session mismatch"):
        first.refresh()
    assert first.snapshot(LabRole.PRIMARY).health is LabHealth.FAILED
    assert _read_events(first_path) == foreign_rows
    with closing(sqlite3.connect(first_path)) as connection:
        assert connection.execute("SELECT session_id FROM lab_audit_metadata").fetchall() == [
            (second_view.session_id,)
        ]
    first_path.unlink()
    backup.rename(first_path)
    with pytest.raises(LabAuditPersistenceError):
        first.refresh()
    assert len(_read_events(first_path)) == 2
