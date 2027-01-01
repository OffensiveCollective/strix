"""Real loopback protocol fixtures for the opt-in lab check.

The proxy fixtures can forward only the one test health request, never
arbitrary traffic or an external destination.
"""

from __future__ import annotations

import base64
import http.client
import shutil
import socket
import socketserver
import struct
import subprocess
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

import pytest

from strix.runtime.proxy_lab_check import (
    PROBE_BODY,
    PROBE_PATH,
    ProbeResult,
    ValidatedProxyCredentials,
    check_proxy,
    curl_config,
    main,
)


if TYPE_CHECKING:
    from collections.abc import Iterator


_USER = "lab-fixture-user"
_PASSWORD = 'lab-fixture:secret"\\'  # noqa: S105 - synthetic fixture only
_LOOPBACK = "127.0.0.1"


@contextmanager
def _serve(server: socketserver.BaseServer) -> Iterator[None]:
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield
    finally:
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()


def _get_fixed_response(port: int) -> tuple[int, bytes]:
    client = http.client.HTTPConnection(_LOOPBACK, port, timeout=2)
    try:
        client.request("GET", PROBE_PATH)
        response = client.getresponse()
        return response.status, response.read(257)
    finally:
        client.close()


@contextmanager
def _target(body: bytes = PROBE_BODY, status: int = 200) -> Iterator[tuple[int, list[str]]]:
    hits: list[str] = []

    class Target(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            self.send_response(status if self.path == PROBE_PATH else 404)
            self.send_header("Content-Length", str(len(body)))
            if status == 302:
                self.send_header("Location", "/different-path")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer((_LOOPBACK, 0), Target)
    with _serve(server):
        yield server.server_port, hits


@contextmanager
def _http_proxy(target_port: int) -> Iterator[tuple[int, list[bool]]]:
    attempts: list[bool] = []
    expected = "Basic " + base64.b64encode(f"{_USER}:{_PASSWORD}".encode("ascii")).decode("ascii")

    class Proxy(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            authorized = self.headers.get("Proxy-Authorization") == expected
            attempts.append(authorized)
            if not authorized:
                self.send_response(407)
                self.send_header("Proxy-Authenticate", 'Basic realm="lab"')
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path != f"http://{_LOOPBACK}:{target_port}{PROBE_PATH}":
                self.send_error(403)
                return
            status, body = _get_fixed_response(target_port)
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer((_LOOPBACK, 0), Proxy)
    with _serve(server):
        yield server.server_port, attempts


@contextmanager
def _socks_proxy(target_port: int) -> Iterator[tuple[int, list[bool]]]:
    attempts: list[bool] = []

    class Proxy(socketserver.StreamRequestHandler):
        def handle(self) -> None:  # noqa: PLR0911 - reject at each fixture protocol stage
            self.request.settimeout(3)
            greeting = self.rfile.read(2)
            if len(greeting) != 2 or greeting[0] != 5:
                return
            methods = self.rfile.read(greeting[1])
            if 2 not in methods:
                self.wfile.write(b"\x05\xff")
                return
            self.wfile.write(b"\x05\x02")
            auth = self.rfile.read(2)
            if len(auth) != 2 or auth[0] != 1:
                return
            user = self.rfile.read(auth[1])
            password_length = self.rfile.read(1)
            if not password_length:
                return
            password = self.rfile.read(password_length[0])
            authorized = user == _USER.encode("ascii") and password == _PASSWORD.encode("ascii")
            attempts.append(authorized)
            self.wfile.write(b"\x01\x00" if authorized else b"\x01\x01")
            if not authorized:
                return
            expected = (
                b"\x05\x01\x00\x01" + socket.inet_aton(_LOOPBACK) + struct.pack("!H", target_port)
            )
            if self.rfile.read(len(expected)) != expected:
                return
            self.wfile.write(b"\x05\x00\x00\x01" + b"\x7f\x00\x00\x01\x00\x00")
            line = self.rfile.readline(512)
            if line != f"GET {PROBE_PATH} HTTP/1.1\r\n".encode("ascii"):
                return
            for _ in range(16):
                header = self.rfile.readline(512)
                if header == b"\r\n":
                    break
            else:
                return
            status, body = _get_fixed_response(target_port)
            response = f"HTTP/1.1 {status} Lab\r\nContent-Length: {len(body)}\r\n\r\n"
            self.wfile.write(response.encode("ascii") + body)

    server = socketserver.ThreadingTCPServer((_LOOPBACK, 0), Proxy)
    with _serve(server):
        yield int(server.server_address[1]), attempts


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is required for loopback fixtures")
@pytest.mark.parametrize("protocol", ["http", "socks5"])
def test_authenticated_proxy_reaches_only_health_endpoint(protocol: str) -> None:
    with _target() as (target_port, hits):
        fixture = _http_proxy if protocol == "http" else _socks_proxy
        with fixture(target_port) as (proxy_port, attempts):
            result = check_proxy(protocol, proxy_port, target_port, _USER, _PASSWORD)
            assert result is ProbeResult.OK
            assert attempts == [True]
            assert hits == [PROBE_PATH]


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is required for loopback fixtures")
@pytest.mark.parametrize("protocol", ["http", "socks5"])
def test_bad_password_does_not_reach_target(protocol: str) -> None:
    with _target() as (target_port, hits):
        fixture = _http_proxy if protocol == "http" else _socks_proxy
        with fixture(target_port) as (proxy_port, attempts):
            result = check_proxy(protocol, proxy_port, target_port, _USER, "wrong-fixture-value")
            assert result != ProbeResult.OK
            assert attempts == [False]
            assert hits == []


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is required for loopback fixtures")
def test_unexpected_content_fails_health_check() -> None:
    with (
        _target(body=b"incorrect") as (target_port, hits),
        _http_proxy(target_port) as (proxy_port, _attempts),
    ):
        assert (
            check_proxy("http", proxy_port, target_port, _USER, _PASSWORD)
            is ProbeResult.UNEXPECTED_RESPONSE
        )
        assert hits == [PROBE_PATH]


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is required for loopback fixtures")
def test_does_not_follow_redirect() -> None:
    with (
        _target(status=302) as (target_port, hits),
        _http_proxy(target_port) as (proxy_port, attempts),
    ):
        assert (
            check_proxy("http", proxy_port, target_port, _USER, _PASSWORD)
            is ProbeResult.UNEXPECTED_RESPONSE
        )
        assert hits == [PROBE_PATH]
        assert attempts == [True]


@pytest.mark.parametrize(
    ("protocol", "proxy_port", "target_port", "username", "password"),
    [
        ("other", 10001, 10002, _USER, _PASSWORD),
        ("http", 0, 10002, _USER, _PASSWORD),
        ("http", 10001, 65536, _USER, _PASSWORD),
        ("socks5", 10001, 10001, _USER, _PASSWORD),
        ("http", 10001, 10002, "", _PASSWORD),
        ("socks5", 10001, 10002, _USER, ""),
        ("http", 10001, 10002, "bad:username", _PASSWORD),
        ("http", 10001, 10002, _USER, "bad\nvalue"),
        ("socks5", 10001, 10002, _USER, "x" * 256),
    ],
)
def test_invalid_configuration_never_starts_curl(
    protocol: str,
    proxy_port: int,
    target_port: int,
    username: str,
    password: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(_name: str) -> str:
        pytest.fail("curl lookup must not happen for invalid configuration")

    monkeypatch.setattr(shutil, "which", unexpected)
    assert (
        check_proxy(protocol, proxy_port, target_port, username, password)
        is ProbeResult.INVALID_CONFIGURATION
    )


def test_cli_error_does_not_expose_credentials(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("STRIX_PROXY_LAB_USERNAME", _USER)
    monkeypatch.setenv("STRIX_PROXY_LAB_PASSWORD", _PASSWORD)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert main(["--protocol", "http", "--proxy-port", "10001", "--target-port", "10002"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "curl_unavailable\n"
    assert captured.err == ""
    assert _USER not in captured.out
    assert _PASSWORD not in captured.out


@pytest.mark.skipif(shutil.which("curl") is None, reason="curl is required for loopback fixtures")
@pytest.mark.parametrize("protocol", ["http", "socks5"])
def test_unavailable_proxy_does_not_fall_back_to_direct(protocol: str) -> None:
    with _target() as (target_port, hits), socket.socket() as reserved:
        reserved.bind((_LOOPBACK, 0))
        proxy_port = reserved.getsockname()[1]
        assert check_proxy(protocol, proxy_port, target_port, _USER, _PASSWORD) != ProbeResult.OK
        assert hits == []


def test_credentials_not_in_child_arguments_or_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/curl")
    monkeypatch.setenv("STRIX_PROXY_LAB_USERNAME", _USER)
    monkeypatch.setenv("STRIX_PROXY_LAB_PASSWORD", _PASSWORD)

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        assert _USER not in " ".join(command)
        assert _PASSWORD not in " ".join(command)
        assert "STRIX_PROXY_LAB_USERNAME" not in repr(kwargs["env"])
        assert "STRIX_PROXY_LAB_PASSWORD" not in repr(kwargs["env"])
        assert isinstance(kwargs["input"], bytes)
        assert _USER.encode("ascii") in kwargs["input"]
        return subprocess.CompletedProcess(command, 0, PROBE_BODY + b"\n200")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert check_proxy("socks5", 10001, 10002, _USER, _PASSWORD) is ProbeResult.OK


def test_timeout_is_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/curl")

    def expired(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired(command, 7)

    monkeypatch.setattr(subprocess, "run", expired)
    assert check_proxy("http", 10001, 10002, _USER, _PASSWORD) is ProbeResult.TIMEOUT


def test_curl_config_accepts_validated_redacted_credentials() -> None:
    credentials = ValidatedProxyCredentials.from_raw(_USER, _PASSWORD)
    assert credentials is not None
    assert _USER not in repr(credentials)
    assert _PASSWORD not in repr(credentials)
    assert _USER not in str(credentials)
    assert _PASSWORD not in str(credentials)
    assert curl_config(credentials).startswith(b'proxy-user = "')
    assert _USER.encode("ascii") in curl_config(credentials)


def test_invalid_credentials_cannot_create_validated_pair() -> None:
    with pytest.raises(ValueError, match="Invalid local laboratory proxy credentials"):
        ValidatedProxyCredentials("bad:username", _PASSWORD)
    assert ValidatedProxyCredentials.from_raw(_USER, "") is None
