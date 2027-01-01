"""Read-only, normalized status endpoint for a shared isolated lab namespace.

No inventory, credentials, forwarding, selection, remote host or production
sandbox bridge. Nothing binds or performs I/O unless an operator explicitly
creates and serves the loopback HTTP server.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING

from strix.runtime.proxy_lab_panel import PanelCheckResult, check_panel


if TYPE_CHECKING:
    from strix.runtime.proxy_lab_config import LabConsumerConfig


class _QuietServer(HTTPServer):
    def handle_error(self, request: object, client_address: object) -> None:
        # Never print request or exception contents.
        pass


def create_status_server(config: LabConsumerConfig) -> HTTPServer:
    """Explicitly create a loopback-only read-only availability server.

    Raises ValueError if disabled or misconfigured, OSError on bind failure.
    The caller owns serve_forever(), shutdown() and server_close().
    """
    if not config.enabled or config.panel_port is None or config.bridge_port is None:
        raise ValueError("Local laboratory status bridge is disabled or incomplete")
    panel_port = config.panel_port

    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(2)

        def _reply(self, status: int, payload: str) -> None:
            body = json.dumps({"status": payload}).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path != "/api/status":
                self._reply(404, "not_found")
                return
            result = check_panel(panel_port)
            code = 200 if result is PanelCheckResult.AVAILABLE else 503
            self._reply(code, result.value)

        def _read_only(self) -> None:
            self._reply(405, "read_only")

        do_POST = _read_only  # noqa: N815 - HTTP handler dispatch name
        do_PUT = _read_only  # noqa: N815 - HTTP handler dispatch name
        do_PATCH = _read_only  # noqa: N815 - HTTP handler dispatch name
        do_DELETE = _read_only  # noqa: N815 - HTTP handler dispatch name
        do_CONNECT = _read_only  # noqa: N815 - HTTP handler dispatch name
        do_HEAD = _read_only  # noqa: N815 - HTTP handler dispatch name
        do_OPTIONS = _read_only  # noqa: N815 - HTTP handler dispatch name

        def log_message(self, _format: str, *args: object) -> None:
            pass

    return _QuietServer(("127.0.0.1", config.bridge_port), Handler)
