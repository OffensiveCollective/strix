"""Optional durable audit journal for the isolated loopback diagnostic."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path

    from strix.runtime.proxy_lab_session import LabAuditRecord


class LabAuditPersistenceError(RuntimeError):
    """The local diagnostic journal could not be created or committed."""


class LabAuditJournal:
    """One private, operator-owned SQLite database per diagnostic session.

    The destination directory must already exist and be trusted by the operator.
    Each event commits individually. This is not a tamper-proof security log.
    """

    def __init__(self, directory: Path, session_id: str) -> None:
        if len(session_id) != 32 or any(c not in "0123456789abcdef" for c in session_id):
            raise LabAuditPersistenceError("Invalid local audit session ID")
        self._session_id = session_id
        try:
            self.path = directory.resolve(strict=True) / f"proxy-lab-{session_id}.sqlite3"
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
            with closing(self._connect()) as connection, connection:
                connection.execute("BEGIN")
                connection.execute(
                    """
                    CREATE TABLE lab_audit_metadata (
                        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                        session_id TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    "INSERT INTO lab_audit_metadata (singleton, session_id) VALUES (1, ?)",
                    (self._session_id,),
                )
                connection.execute(
                    """
                    CREATE TABLE lab_audit_events (
                        session_id TEXT NOT NULL,
                        sequence INTEGER PRIMARY KEY,
                        observed_at_unix REAL NOT NULL,
                        role TEXT NOT NULL,
                        event TEXT NOT NULL,
                        health TEXT NOT NULL,
                        result TEXT
                    )
                    """
                )
        except (OSError, sqlite3.Error, ValueError, RuntimeError):
            raise LabAuditPersistenceError("Unable to initialize local audit journal") from None

    def _connect(self) -> sqlite3.Connection:
        # Never silently create a replacement database if the original disappears.
        connection = sqlite3.connect(f"{self.path.as_uri()}?mode=rw", uri=True, timeout=1.0)
        try:
            # Synchronous is connection-local and must be set outside a transaction.
            connection.execute("PRAGMA synchronous=FULL")
        except sqlite3.Error:
            connection.close()
            raise
        return connection

    def append(self, record: LabAuditRecord) -> None:
        try:
            with closing(self._connect()) as connection, connection:
                # Bind identity verification and the write to one transaction.
                connection.execute("BEGIN IMMEDIATE")
                identity = connection.execute(
                    "SELECT session_id FROM lab_audit_metadata WHERE singleton = 1"
                ).fetchone()
                if identity != (self._session_id,):
                    raise LabAuditPersistenceError("Local audit journal session mismatch")
                connection.execute(
                    """
                    INSERT INTO lab_audit_events
                    (session_id, sequence, observed_at_unix, role, event, health, result)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self._session_id,
                        record.sequence,
                        record.observed_at_unix,
                        record.role.value,
                        record.event,
                        record.health.value,
                        record.result.value if record.result is not None else None,
                    ),
                )
        except (OSError, sqlite3.Error, ValueError):
            raise LabAuditPersistenceError("Unable to commit local audit event") from None
