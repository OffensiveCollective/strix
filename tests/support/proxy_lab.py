"""Reusable in-process lab doubles; never execute commands or relay traffic."""

from __future__ import annotations

import json
import socket
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from enum import StrEnum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "proxy_panel_status.json"


def load_panel_fixture(*, state: str = "on") -> dict[str, object]:
    """Return a fresh sanitized fixture with an on/off state variant."""
    if state not in {"on", "off"}:
        raise ValueError("Invalid local panel fixture state")
    value = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("state") != "on":
        raise TypeError("Invalid local panel test fixture")
    value["state"] = state
    return value


class PanelCase(StrEnum):
    OK = "ok"
    TRUNCATED = "truncated"
    EMPTY = "empty"
    HTTP_500 = "http_500"
    INVALID_JSON = "invalid_json"
    DOWN = "down"


@dataclass(slots=True)
class FakePanel:
    port: int
    requests: list[tuple[str, str]] = field(default_factory=list)


@contextmanager
def fake_panel(case: PanelCase = PanelCase.OK, *, body: bytes | None = None) -> Iterator[FakePanel]:
    """Serve one configured response on IPv4 loopback; never forward requests."""
    if case is PanelCase.DOWN:
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            yield FakePanel(int(reserved.getsockname()[1]))
        return

    payload = body if body is not None else json.dumps(load_panel_fixture()).encode()
    if case is PanelCase.TRUNCATED:
        payload = b"{}"
    elif case is PanelCase.EMPTY:
        payload = b""
    elif case is PanelCase.INVALID_JSON:
        payload = b"{"
    status = 500 if case is PanelCase.HTTP_500 else 200

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            panel.requests.append(("GET", self.path))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            length = len(payload) + 10 if case is PanelCase.TRUNCATED else len(payload)
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(payload)

        def log_message(self, _format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        panel = FakePanel(server.server_port)
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            yield panel
        finally:
            server.shutdown()
            worker.join(timeout=3)


@dataclass(frozen=True, slots=True)
class ShellResult:
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""


@dataclass(slots=True)
class RecordingShell:
    """Record synthetic commands in memory and return a configured result."""

    result: ShellResult = field(default_factory=ShellResult)
    calls: list[str | tuple[str, ...]] = field(default_factory=list)

    def run(self, command: str | Sequence[str]) -> ShellResult:
        self.calls.append(command if isinstance(command, str) else tuple(command))
        return self.result
