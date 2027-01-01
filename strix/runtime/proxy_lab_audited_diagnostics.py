"""Persist explicit operator-owned loopback diagnostics using one lab journal."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from strix.runtime.proxy_lab_audit import LabAuditJournal, LabAuditPersistenceError
from strix.runtime.proxy_lab_check import ProbeResult
from strix.runtime.proxy_lab_panel import PanelCheckResult, check_panel
from strix.runtime.proxy_lab_session import LabAuditRecord, LabHealth, LabRole
from strix.runtime.proxy_lab_tls_check import check_tls_proxy


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


class DiagnosticKind(StrEnum):
    PANEL = "panel_availability"
    HTTP_CONNECT = "tls_http_connect"
    SOCKS5H = "tls_socks5h"


@dataclass(frozen=True, slots=True)
class DiagnosticReport:
    session_id: str
    diagnostic: DiagnosticKind
    result: ProbeResult


@dataclass(frozen=True, slots=True)
class ExternalUsageReport:
    """Caller-reported lab event, not independent evidence of network traffic."""

    session_id: str
    proxy_alias: UUID
    result: ProbeResult


_PANEL_RESULTS = {
    PanelCheckResult.AVAILABLE: ProbeResult.OK,
    PanelCheckResult.INVALID_CONFIGURATION: ProbeResult.INVALID_CONFIGURATION,
    PanelCheckResult.UNAVAILABLE: ProbeResult.CONNECTION_FAILED,
    PanelCheckResult.UNEXPECTED_RESPONSE: ProbeResult.UNEXPECTED_RESPONSE,
}


_TLS_KINDS = {"http-connect": DiagnosticKind.HTTP_CONNECT, "socks5h": DiagnosticKind.SOCKS5H}


def _tls_kind(protocol: str) -> DiagnosticKind:
    try:
        return _TLS_KINDS[protocol]
    except KeyError:
        raise ValueError("Invalid local diagnostic protocol") from None


class OperatorDiagnosticSession:
    """Correlate multiple local checks within one explicit in-process session.

    Independent from LabProxySession and other operator or CLI sessions.
    """

    def __init__(self, directory: Path) -> None:
        self._session_id = uuid4().hex
        self._journal = LabAuditJournal(directory, self._session_id)
        self._sequence = 0
        self._failed = False
        self._lock = Lock()

    @property
    def session_id(self) -> str:
        return self._session_id

    def _append(self, event: str, health: LabHealth, result: ProbeResult | None) -> None:
        if self._failed:
            raise LabAuditPersistenceError("Local audit journal is unavailable")
        try:
            self._journal.append(
                LabAuditRecord(
                    self._sequence + 1, time.time(), LabRole.OPERATOR, event, health, result
                )
            )
        except LabAuditPersistenceError:
            self._failed = True
            raise
        self._sequence += 1

    def _run(self, kind: DiagnosticKind, check: Callable[[], ProbeResult]) -> DiagnosticReport:
        with self._lock:
            self._append(f"{kind.value}_started", LabHealth.CHECKING, None)
            try:
                result = check()
            except Exception:  # noqa: BLE001 - never record exception contents
                result = ProbeResult.CONNECTION_FAILED
            self._append(
                f"{kind.value}_finished",
                LabHealth.READY if result is ProbeResult.OK else LabHealth.FAILED,
                result,
            )
            return DiagnosticReport(self._session_id, kind, result)

    def record_usage(self, proxy_alias: UUID, result: ProbeResult) -> ExternalUsageReport:
        """Commit a caller-reported local lab event without performing any I/O except audit.

        The UUID is an opaque synthetic lab alias, not a proxy address or credential.
        No claim is made that any traffic was routed.
        """
        if not isinstance(proxy_alias, UUID) or not isinstance(result, ProbeResult):
            raise TypeError("Invalid local laboratory usage event")
        with self._lock:
            self._append(
                f"external_use:{proxy_alias.hex}",
                LabHealth.READY if result is ProbeResult.OK else LabHealth.FAILED,
                result,
            )
            return ExternalUsageReport(self._session_id, proxy_alias, result)

    def panel(self, port: int) -> DiagnosticReport:
        """Check only the fixed local status endpoint."""
        return self._run(DiagnosticKind.PANEL, lambda: _PANEL_RESULTS[check_panel(port)])

    def tls(
        self,
        protocol: str,
        proxy_port: int,
        target_port: int,
        username: str,
        password: str,
        ca_file: Path,
    ) -> DiagnosticReport:
        """Run one of the two fixed local TLS checks."""
        return self._run(
            _tls_kind(protocol),
            lambda: check_tls_proxy(protocol, proxy_port, target_port, username, password, ca_file),
        )


def audited_panel(directory: Path, port: int) -> DiagnosticReport:
    """Check only the fixed local status endpoint and record a normalized result."""
    return OperatorDiagnosticSession(directory).panel(port)


def audited_tls(
    directory: Path,
    protocol: str,
    proxy_port: int,
    target_port: int,
    username: str,
    password: str,
    ca_file: Path,
) -> DiagnosticReport:
    """Run one of the two fixed local TLS diagnostics, never an agent transport."""
    _tls_kind(protocol)  # Reject invalid input before creating a journal.
    return OperatorDiagnosticSession(directory).tls(
        protocol, proxy_port, target_port, username, password, ca_file
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    panel = modes.add_parser("panel")
    panel.add_argument("--port", type=int, required=True)
    tls = modes.add_parser("tls")
    tls.add_argument("--protocol", choices=("http-connect", "socks5h"), required=True)
    tls.add_argument("--proxy-port", type=int, required=True)
    tls.add_argument("--target-port", type=int, required=True)
    tls.add_argument("--ca-file", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.mode == "panel":
            report = audited_panel(args.audit_dir, args.port)
        else:
            report = audited_tls(
                args.audit_dir,
                args.protocol,
                args.proxy_port,
                args.target_port,
                os.environ.get("STRIX_PROXY_LAB_USERNAME", ""),
                os.environ.get("STRIX_PROXY_LAB_PASSWORD", ""),
                args.ca_file,
            )
    except LabAuditPersistenceError:
        sys.stdout.write('{"error":"audit_persistence_failed"}\n')
        return 1
    sys.stdout.write(json.dumps(asdict(report)) + "\n")
    return 0 if report.result is ProbeResult.OK else 1


if __name__ == "__main__":
    raise SystemExit(main())
