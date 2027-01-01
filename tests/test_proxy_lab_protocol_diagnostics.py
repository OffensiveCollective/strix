"""Isolated panel and TLS-protocol diagnostics; all test sockets are loopback."""

from __future__ import annotations

import base64
import json
import select
import shutil
import socket
import socketserver
import ssl
import struct
import subprocess
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

import pytest

from strix.runtime.proxy_lab_check import PROBE_BODY, PROBE_PATH, ProbeResult
from strix.runtime.proxy_lab_panel import PanelCheckResult, check_panel
from strix.runtime.proxy_lab_panel import main as panel_main
from strix.runtime.proxy_lab_tls_check import check_tls_proxy
from tests.test_proxy_lab_check import _PASSWORD, _USER, _serve


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


_LOOPBACK = "127.0.0.1"


@contextmanager
def _panel(
    body: bytes,
    status: int = 200,
    content_type: str = "application/json",
    *,
    declared_length: int | None = None,
    include_length: bool = True,
) -> Iterator[tuple[int, list[str]]]:
    hits: list[str] = []

    class Panel(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if include_length:
                length = len(body) if declared_length is None else declared_length
                self.send_header("Content-Length", str(length))
            if status == 302:
                self.send_header("Location", "/never-follow")
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(body)

        def log_message(self, _format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer((_LOOPBACK, 0), Panel)
    with _serve(server):
        yield server.server_port, hits


def test_panel_stdout_is_only_status(capsys: pytest.CaptureFixture[str]) -> None:
    payload = json.dumps({"proxies": [{"username": _USER, "password": _PASSWORD}]}).encode()
    with _panel(payload) as (port, hits):
        assert panel_main(["--port", str(port)]) == 0
    captured = capsys.readouterr()
    assert captured.out == "available\n"
    assert captured.err == ""
    assert _USER not in captured.out
    assert _PASSWORD not in captured.out
    assert hits == ["/api/status"]


@pytest.mark.parametrize(
    ("body", "status", "content_type"),
    [
        (b"{}", 401, "application/json"),
        (b"{}", 302, "application/json"),
        (b"{}", 200, "text/html"),
        (b"not json", 200, "application/json"),
        (b"[]", 200, "application/json"),
        (b"{" + b" " * 65536 + b"}", 200, "application/json"),
    ],
)
def test_panel_rejects_bad_response_without_following(
    body: bytes, status: int, content_type: str
) -> None:
    with _panel(body, status, content_type) as (port, hits):
        assert check_panel(port) is PanelCheckResult.UNEXPECTED_RESPONSE
    assert hits == ["/api/status"]


def test_panel_invalid_port_and_unavailable() -> None:
    assert check_panel(0) is PanelCheckResult.INVALID_CONFIGURATION
    with socket.socket() as reserved:
        reserved.bind((_LOOPBACK, 0))
        assert check_panel(reserved.getsockname()[1]) is PanelCheckResult.UNAVAILABLE


def _certificate(directory: Path, hostname: str) -> tuple[Path, Path]:
    executable = shutil.which("openssl")
    if executable is None:
        pytest.skip("openssl is required for local TLS fixtures")
    directory.mkdir()
    certificate = directory / "cert.pem"
    key = directory / "key.pem"
    subprocess.run(  # noqa: S603 - fixed synthetic test certificate command
        [
            executable,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            f"/CN={hostname}",
            "-addext",
            f"subjectAltName=DNS:{hostname}",
            "-keyout",
            str(key),
            "-out",
            str(certificate),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=15,
    )
    return certificate, key


@pytest.fixture
def certs(tmp_path: Path) -> tuple[Path, Path, Path]:
    certificate, key = _certificate(tmp_path / "trusted", "localhost")
    other, _other_key = _certificate(tmp_path / "untrusted", "localhost")
    return certificate, key, other


@contextmanager
def _tls_target(
    certificate: Path, key: Path, body: bytes = PROBE_BODY
) -> Iterator[tuple[int, list[tuple[str, str]]]]:
    hits: list[tuple[str, str]] = []

    class Target(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append((self.path, self.client_address[0]))
            self.send_response(200 if self.path == PROBE_PATH else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer((_LOOPBACK, 0), Target)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    with _serve(server):
        yield server.server_port, hits


def _exchange_fixture(client: socket.socket, target_port: int) -> None:
    """Bounded test-only relay to the one preconfigured loopback TLS fixture."""
    with socket.create_connection((_LOOPBACK, target_port), timeout=3) as target:
        total = 0
        while total < 131072:
            ready, _, _ = select.select([client, target], [], [], 3)
            if not ready:
                return
            for source in ready:
                data = source.recv(4096)
                if not data:
                    return
                total += len(data)
                destination = target if source is client else client
                destination.sendall(data)


@contextmanager
def _tls_fixture_proxy(
    protocol: str, target_port: int
) -> Iterator[tuple[int, list[bool], list[str]]]:
    attempts: list[bool] = []
    destinations: list[str] = []
    expected = "Basic " + base64.b64encode(f"{_USER}:{_PASSWORD}".encode()).decode()

    class Proxy(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            self.request.settimeout(3)
            with suppress(OSError):
                authorized = self._connect() if protocol == "http-connect" else self._socks()
                if authorized:
                    _exchange_fixture(self.request, target_port)

        def _connect(self) -> bool:
            line = self.rfile.readline(512).decode("ascii")
            if line != f"CONNECT localhost:{target_port} HTTP/1.1\r\n":
                return False
            headers: dict[str, str] = {}
            for _ in range(16):
                raw = self.rfile.readline(512).decode("ascii")
                if raw == "\r\n":
                    break
                key, _, value = raw.partition(":")
                headers[key.lower()] = value.strip()
            else:
                return False
            authorized = headers.get("proxy-authorization") == expected
            attempts.append(authorized)
            if not authorized:
                self.wfile.write(
                    b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\n\r\n"
                )
                return False
            destinations.append("localhost")
            self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            return True

        def _socks(self) -> bool:  # noqa: PLR0911 - fixture rejects each invalid stage
            greeting = self.rfile.read(2)
            if len(greeting) != 2 or greeting[0] != 5:
                return False
            if 2 not in self.rfile.read(greeting[1]):
                return False
            self.wfile.write(b"\x05\x02")
            auth = self.rfile.read(2)
            if len(auth) != 2 or auth[0] != 1:
                return False
            user = self.rfile.read(auth[1])
            size = self.rfile.read(1)
            if not size:
                return False
            password = self.rfile.read(size[0])
            authorized = user == _USER.encode() and password == _PASSWORD.encode()
            attempts.append(authorized)
            self.wfile.write(b"\x01\x00" if authorized else b"\x01\x01")
            if not authorized:
                return False
            expected_request = b"\x05\x01\x00\x03\x09localhost" + struct.pack("!H", target_port)
            if self.rfile.read(len(expected_request)) != expected_request:
                return False
            destinations.append("localhost")
            self.wfile.write(b"\x05\x00\x00\x01\x7f\x00\x00\x01\x00\x00")
            return True

    server = socketserver.ThreadingTCPServer((_LOOPBACK, 0), Proxy)
    with _serve(server):
        yield int(server.server_address[1]), attempts, destinations


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is required")
@pytest.mark.parametrize("protocol", ["http-connect", "socks5h"])
def test_tls_protocols_reach_only_local_target(
    protocol: str, certs: tuple[Path, Path, Path]
) -> None:
    certificate, key, _other = certs
    with (
        _tls_target(certificate, key) as (target_port, hits),
        _tls_fixture_proxy(protocol, target_port) as (proxy_port, attempts, destinations),
    ):
        result = check_tls_proxy(protocol, proxy_port, target_port, _USER, _PASSWORD, certificate)
        assert result is ProbeResult.OK
    assert attempts == [True]
    assert destinations == ["localhost"]
    assert hits == [(PROBE_PATH, _LOOPBACK)]


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is required")
@pytest.mark.parametrize("protocol", ["http-connect", "socks5h"])
def test_tls_untrusted_ca_fails_before_health_request(
    protocol: str, certs: tuple[Path, Path, Path]
) -> None:
    certificate, key, other = certs
    with (
        _tls_target(certificate, key) as (target_port, hits),
        _tls_fixture_proxy(protocol, target_port) as (proxy_port, attempts, destinations),
    ):
        result = check_tls_proxy(protocol, proxy_port, target_port, _USER, _PASSWORD, other)
        assert result is not ProbeResult.OK
    assert attempts == [True]
    assert destinations == ["localhost"]
    assert hits == []


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is required")
@pytest.mark.parametrize("protocol", ["http-connect", "socks5h"])
def test_tls_bad_credentials_do_not_reach_target(
    protocol: str, certs: tuple[Path, Path, Path]
) -> None:
    certificate, key, _other = certs
    with (
        _tls_target(certificate, key) as (target_port, hits),
        _tls_fixture_proxy(protocol, target_port) as (proxy_port, attempts, destinations),
    ):
        result = check_tls_proxy(
            protocol, proxy_port, target_port, _USER, "wrong-fixture-value", certificate
        )
        assert result is not ProbeResult.OK
    assert attempts == [False]
    assert destinations == []
    assert hits == []


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is required")
@pytest.mark.parametrize("protocol", ["http-connect", "socks5h"])
def test_tls_unavailable_proxy_never_falls_back_to_direct(
    protocol: str, certs: tuple[Path, Path, Path]
) -> None:
    certificate, key, _other = certs
    with _tls_target(certificate, key) as (target_port, hits), socket.socket() as reserved:
        reserved.bind((_LOOPBACK, 0))
        assert (
            check_tls_proxy(
                protocol, reserved.getsockname()[1], target_port, _USER, _PASSWORD, certificate
            )
            is not ProbeResult.OK
        )
    assert hits == []


def test_tls_invalid_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(_name: str) -> str:
        pytest.fail("invalid inputs must not start curl")

    monkeypatch.setattr(shutil, "which", unexpected)
    assert (
        check_tls_proxy("socks5h", 12345, 12346, _USER, _PASSWORD, tmp_path / "missing.pem")
        is ProbeResult.INVALID_CONFIGURATION
    )
    cert = tmp_path / "empty.pem"
    cert.touch()
    assert (
        check_tls_proxy("http", 12345, 12346, _USER, _PASSWORD, cert)
        is ProbeResult.INVALID_CONFIGURATION
    )


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is required")
@pytest.mark.parametrize("protocol", ["http-connect", "socks5h"])
def test_tls_hostname_mismatch_fails_closed(protocol: str, tmp_path: Path) -> None:
    certificate, key = _certificate(tmp_path / "mismatch", "not-localhost.invalid")
    with (
        _tls_target(certificate, key) as (target_port, hits),
        _tls_fixture_proxy(protocol, target_port) as (proxy_port, attempts, destinations),
    ):
        result = check_tls_proxy(protocol, proxy_port, target_port, _USER, _PASSWORD, certificate)
        assert result is not ProbeResult.OK
    assert attempts == [True]
    assert destinations == ["localhost"]
    assert hits == []


def test_tls_credentials_stay_out_of_argv_and_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ca = tmp_path / "fixture.pem"
    ca.write_bytes(b"synthetic ca")
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/curl")
    monkeypatch.setenv("STRIX_PROXY_LAB_USERNAME", _USER)
    monkeypatch.setenv("STRIX_PROXY_LAB_PASSWORD", _PASSWORD)

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        assert _USER not in " ".join(command)
        assert _PASSWORD not in " ".join(command)
        assert "--insecure" not in command
        assert "--proto" in command
        assert "=https" in command
        assert isinstance(kwargs["input"], bytes)
        assert _USER.encode() in kwargs["input"]
        assert "STRIX_PROXY_LAB_USERNAME" not in repr(kwargs["env"])
        assert "STRIX_PROXY_LAB_PASSWORD" not in repr(kwargs["env"])
        return subprocess.CompletedProcess(command, 0, PROBE_BODY + b"\n200")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert check_tls_proxy("socks5h", 12345, 12346, _USER, _PASSWORD, ca) is ProbeResult.OK


def test_unreadable_ca_is_invalid_before_curl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ca = tmp_path / "fixture.pem"
    ca.write_bytes(b"synthetic ca")

    def denied(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("fixture")

    def unexpected(_name: str) -> str:
        pytest.fail("invalid CA must not start curl")

    monkeypatch.setattr(type(ca), "open", denied)
    monkeypatch.setattr(shutil, "which", unexpected)
    assert check_tls_proxy("socks5h", 12345, 12346, _USER, _PASSWORD, ca) is (
        ProbeResult.INVALID_CONFIGURATION
    )


def test_ca_load_error_is_configuration_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ca = tmp_path / "invalid.pem"
    ca.write_bytes(b"invalid PEM fixture")
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/curl")

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        assert kwargs["timeout"] == 10
        assert command[command.index("--connect-timeout") + 1] == "2"
        assert command[command.index("--max-time") + 1] == "5"
        return subprocess.CompletedProcess(command, 77, b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert check_tls_proxy("http-connect", 12345, 12346, _USER, _PASSWORD, ca) is (
        ProbeResult.INVALID_CONFIGURATION
    )


def test_panel_rejects_truncated_declared_body() -> None:
    with _panel(b"{}", declared_length=10) as (port, hits):
        assert check_panel(port) is PanelCheckResult.UNEXPECTED_RESPONSE
    assert hits == ["/api/status"]


@pytest.mark.parametrize(
    ("body", "expected"),
    [(b"{}", PanelCheckResult.AVAILABLE), (b"{", PanelCheckResult.UNEXPECTED_RESPONSE)],
)
def test_panel_close_delimited_body_without_length(body: bytes, expected: PanelCheckResult) -> None:
    with _panel(body, include_length=False) as (port, hits):
        assert check_panel(port) is expected
    assert hits == ["/api/status"]


def test_tls_null_ca_path_is_invalid_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(_name: str) -> str:
        pytest.fail("invalid CA path must not start curl")

    monkeypatch.setattr(shutil, "which", unexpected)
    assert (
        check_tls_proxy("socks5h", 12345, 12346, _USER, _PASSWORD, tmp_path / "bad\x00.pem")
        is ProbeResult.INVALID_CONFIGURATION
    )
