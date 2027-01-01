"""Operator-owned proxy health context for isolated loopback laboratories.

Participants receive immutable observations, never a proxy transport, credentials,
or authority to initiate checks. This is not integrated into scan routing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING
from uuid import uuid4

from strix.runtime.proxy_lab_audit import LabAuditJournal, LabAuditPersistenceError
from strix.runtime.proxy_lab_check import ProbeResult, check_proxy


if TYPE_CHECKING:
    from collections.abc import Sequence


_MAX_AUDIT_RECORDS = 128


class LabRole(StrEnum):
    OPERATOR = "operator"
    PRIMARY = "primary_lab_participant"
    CHILD = "child_lab_participant"


class LabHealth(StrEnum):
    UNCHECKED = "unchecked"
    CHECKING = "checking"
    READY = "ready"
    FAILED = "failed"
    STALE = "stale"
    CLOSED = "closed"


class LabProxyNotReadyError(RuntimeError):
    """The local laboratory health prerequisite was not satisfied."""


@dataclass(frozen=True, slots=True)
class LabProxyConfig:
    """Fixed loopback ports; no host, URL, alternative proxy or target field."""

    protocol: str
    proxy_port: int
    health_port: int
    max_age_seconds: int = 30

    def __post_init__(self) -> None:
        if (
            self.protocol not in {"http", "socks5"}
            or not _valid_integer(self.proxy_port, 1, 65535)
            or not _valid_integer(self.health_port, 1, 65535)
            or self.proxy_port == self.health_port
            or not _valid_integer(self.max_age_seconds, 1, 300)
        ):
            raise ValueError("Invalid local laboratory proxy configuration")


def _valid_integer(value: int, minimum: int, maximum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and minimum <= value <= maximum


@dataclass(frozen=True, slots=True)
class LabProxyView:
    session_id: str
    role: LabRole
    config: LabProxyConfig
    health: LabHealth
    result: ProbeResult | None
    checked_at_unix: float | None

    @property
    def ready(self) -> bool:
        return self.health is LabHealth.READY


@dataclass(frozen=True, slots=True)
class LabAuditRecord:
    sequence: int
    observed_at_unix: float
    role: LabRole
    event: str
    health: LabHealth
    result: ProbeResult | None


@dataclass(frozen=True, slots=True)
class LabAuditSnapshot:
    records: tuple[LabAuditRecord, ...]
    discarded: int


class LabProxySession:
    """In-process operator-owned diagnostic state, not a security sandbox.

    Only the operator retains this object. Pass fresh LabProxyView values to
    local lab participants; never pass the session object or its credentials.
    """

    def __init__(
        self,
        config: LabProxyConfig,
        username: str,
        password: str,
        *,
        audit_directory: Path | None = None,
    ) -> None:
        self._config = config
        self._credentials: tuple[str, str] | None = (username, password)
        self._session_id = uuid4().hex
        self._journal = (
            LabAuditJournal(audit_directory, self._session_id)
            if audit_directory is not None
            else None
        )
        self._journal_failed = False
        self._state_lock = Lock()
        self._refresh_lock = Lock()
        self._health = LabHealth.UNCHECKED
        self._result: ProbeResult | None = None
        self._checked_at: float | None = None
        self._checked_monotonic: float | None = None
        self._sequence = 0
        self._records: deque[LabAuditRecord] = deque(maxlen=_MAX_AUDIT_RECORDS)
        self._discarded = 0

    def _effective_health(self) -> LabHealth:
        if self._journal_failed and self._health is not LabHealth.CLOSED:
            return LabHealth.FAILED
        if (
            self._health is LabHealth.READY
            and self._checked_monotonic is not None
            and time.monotonic() - self._checked_monotonic >= self._config.max_age_seconds
        ):
            return LabHealth.STALE
        return self._health

    def _record(self, role: LabRole, event: str) -> None:
        if self._journal_failed:
            raise LabAuditPersistenceError("Local audit journal is unavailable")
        record = LabAuditRecord(
            self._sequence + 1, time.time(), role, event, self._effective_health(), self._result
        )
        if self._journal is not None:
            try:
                self._journal.append(record)
            except LabAuditPersistenceError:
                self._journal_failed = True
                self._result = None
                self._checked_at = None
                self._checked_monotonic = None
                raise
        if len(self._records) == _MAX_AUDIT_RECORDS:
            self._discarded += 1
        self._sequence += 1
        self._records.append(record)

    def _view(self, role: LabRole) -> LabProxyView:
        return LabProxyView(
            self._session_id,
            role,
            self._config,
            self._effective_health(),
            self._result,
            self._checked_at,
        )

    def snapshot(self, role: LabRole) -> LabProxyView:
        """Return a point-in-time, credential-free observation. No network I/O."""
        if not isinstance(role, LabRole):
            raise TypeError("Invalid local laboratory participant role")
        with self._state_lock:
            self._record(role, "observed")
            return self._view(role)

    def require_ready(self, role: LabRole) -> LabProxyView:
        """Fail closed for the local laboratory prerequisite."""
        view = self.snapshot(role)
        if not view.ready:
            raise LabProxyNotReadyError("Local laboratory proxy is not ready")
        return view

    def refresh(self) -> LabProxyView:
        """Explicit operator check; no retry, failover or proxy selection."""
        with self._refresh_lock:
            with self._state_lock:
                credentials = self._credentials
                if self._health is LabHealth.CLOSED or credentials is None:
                    return self._view(LabRole.OPERATOR)
                self._health = LabHealth.CHECKING
                self._result = None
                self._checked_at = None
                self._checked_monotonic = None
                self._record(LabRole.OPERATOR, "check_started")
            try:
                result = check_proxy(
                    self._config.protocol,
                    self._config.proxy_port,
                    self._config.health_port,
                    *credentials,
                )
            except Exception:  # noqa: BLE001 - fail closed without leaking exception contents
                result = ProbeResult.CONNECTION_FAILED
            with self._state_lock:
                self._result = result
                self._health = LabHealth.READY if result is ProbeResult.OK else LabHealth.FAILED
                self._checked_at = time.time()
                self._checked_monotonic = time.monotonic()
                self._record(LabRole.OPERATOR, "check_finished")
                return self._view(LabRole.OPERATOR)

    def audit(self) -> LabAuditSnapshot:
        with self._state_lock:
            return LabAuditSnapshot(tuple(self._records), self._discarded)

    def close(self) -> None:
        """Invalidate the session and release its credential references."""
        with self._refresh_lock, self._state_lock:
            if self._health is LabHealth.CLOSED:
                return
            self._credentials = None
            self._health = LabHealth.CLOSED
            self._result = None
            self._checked_at = None
            self._checked_monotonic = None
            self._record(LabRole.OPERATOR, "closed")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("http", "socks5"), required=True)
    parser.add_argument("--proxy-port", type=int, required=True)
    parser.add_argument("--health-port", type=int, required=True)
    parser.add_argument("--audit-dir", type=Path, help="Existing private local audit directory")
    args = parser.parse_args(argv)
    try:
        config = LabProxyConfig(args.protocol, args.proxy_port, args.health_port)
    except ValueError:
        sys.stdout.write('{"error":"invalid_configuration"}\n')
        return 1
    try:
        session = LabProxySession(
            config,
            os.environ.get("STRIX_PROXY_LAB_USERNAME", ""),
            os.environ.get("STRIX_PROXY_LAB_PASSWORD", ""),
            audit_directory=args.audit_dir,
        )
        try:
            operator = session.refresh()
            observations = [
                asdict(session.snapshot(role)) for role in (LabRole.PRIMARY, LabRole.CHILD)
            ]
        finally:
            session.close()
    except LabAuditPersistenceError:
        sys.stdout.write('{"error":"audit_persistence_failed"}\n')
        return 1
    result = {"observations": observations, "audit": asdict(session.audit())}
    sys.stdout.write(json.dumps(result) + "\n")
    return 0 if operator.ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
