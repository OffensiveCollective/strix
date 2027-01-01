"""Opt-in loopback-only proxy health check for an isolated development lab.

This module performs one fixed HTTP health request. It is not a scan transport
and is not connected to agent, browser, or tool routing.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence


PROBE_PATH = "/strix-proxy-lab-health"
PROBE_BODY = b"strix-proxy-lab-ok\n"
_LOOPBACK = "127.0.0.1"
CURL_CONNECT_TIMEOUT_SECONDS = 2
CURL_TOTAL_TIMEOUT_SECONDS = 5
# Total curl time includes connection time; allow time for process startup/exit.
CURL_PROCESS_TIMEOUT_SECONDS = 10


class ProbeResult(StrEnum):
    OK = "ok"
    INVALID_CONFIGURATION = "invalid_configuration"
    CURL_UNAVAILABLE = "curl_unavailable"
    CONNECTION_FAILED = "connection_failed"
    TIMEOUT = "timeout"
    UNEXPECTED_RESPONSE = "unexpected_response"


def valid_port(port: int) -> bool:
    return isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535


def valid_credential(value: str) -> bool:
    return (
        1 <= len(value) <= 255 and value.isascii() and all(32 <= ord(char) <= 126 for char in value)
    )


@dataclass(frozen=True, slots=True, repr=False)
class ValidatedProxyCredentials:
    """Internal immutable credential pair; never include its fields in logs."""

    username: str
    password: str

    def __post_init__(self) -> None:
        if (
            not valid_credential(self.username)
            or not valid_credential(self.password)
            or ":" in self.username
        ):
            raise ValueError("Invalid local laboratory proxy credentials")

    @classmethod
    def from_raw(cls, username: str, password: str) -> ValidatedProxyCredentials | None:
        try:
            return cls(username, password)
        except ValueError:
            return None


def curl_config(credentials: ValidatedProxyCredentials) -> bytes:
    """Serialize a validated pair for curl stdin; never log the returned bytes."""
    username, password = credentials.username, credentials.password
    escaped = f"{username}:{password}".replace("\\", "\\\\").replace('"', '\\"')
    return f'proxy-user = "{escaped}"\n'.encode("ascii")


def check_proxy(
    protocol: str,
    proxy_port: int,
    target_port: int,
    username: str,
    password: str,
) -> ProbeResult:
    """Check one fixed loopback proxy against one loopback health endpoint."""
    credentials = ValidatedProxyCredentials.from_raw(username, password)
    if (
        protocol not in {"http", "socks5"}
        or not valid_port(proxy_port)
        or not valid_port(target_port)
        or proxy_port == target_port
        or credentials is None
    ):
        return ProbeResult.INVALID_CONFIGURATION
    executable = shutil.which("curl")
    if executable is None:
        return ProbeResult.CURL_UNAVAILABLE

    command = [
        executable,
        "--disable",  # Ignore user curl configuration files.
        "--config",
        "-",
        "--proxy",
        f"{protocol}://{_LOOPBACK}:{proxy_port}",
        "--noproxy",
        "",
        "--url",
        f"http://{_LOOPBACK}:{target_port}{PROBE_PATH}",
        "--proto",
        "=http",
        "--request",
        "GET",
        "--connect-timeout",
        str(CURL_CONNECT_TIMEOUT_SECONDS),
        "--max-time",
        str(CURL_TOTAL_TIMEOUT_SECONDS),
        "--max-filesize",
        "256",
        "--max-redirs",
        "0",
        "--silent",
        "--write-out",
        "\\n%{http_code}",
    ]
    if protocol == "http":
        command.append("--proxy-basic")

    try:
        completed = subprocess.run(  # noqa: S603 - fixed loopback command and argv
            command,
            input=curl_config(credentials),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=CURL_PROCESS_TIMEOUT_SECONDS,
            env={"PATH": os.defpath, "LC_ALL": "C"},
        )
    except subprocess.TimeoutExpired:
        return ProbeResult.TIMEOUT
    except OSError:
        return ProbeResult.CONNECTION_FAILED

    return result_from_curl(completed)


def result_from_curl(completed: subprocess.CompletedProcess[bytes]) -> ProbeResult:
    if completed.returncode == 28:  # curl's operation timeout.
        return ProbeResult.TIMEOUT
    if completed.returncode == 77:  # curl could not read or load the local CA file.
        return ProbeResult.INVALID_CONFIGURATION
    if completed.returncode != 0:
        return ProbeResult.CONNECTION_FAILED
    if completed.stdout != PROBE_BODY + b"\n200":
        return ProbeResult.UNEXPECTED_RESPONSE
    return ProbeResult.OK


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("http", "socks5"), required=True)
    parser.add_argument("--proxy-port", type=int, required=True)
    parser.add_argument("--target-port", type=int, required=True)
    args = parser.parse_args(argv)
    result = check_proxy(
        args.protocol,
        args.proxy_port,
        args.target_port,
        os.environ.get("STRIX_PROXY_LAB_USERNAME", ""),
        os.environ.get("STRIX_PROXY_LAB_PASSWORD", ""),
    )
    sys.stdout.write(f"{result.value}\n")
    return 0 if result is ProbeResult.OK else 1


if __name__ == "__main__":
    raise SystemExit(main())
