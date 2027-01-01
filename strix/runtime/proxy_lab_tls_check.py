"""Certificate-verified HTTPS diagnostic through one fixed loopback lab proxy."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from strix.runtime.proxy_lab_check import (
    PROBE_PATH,
    ProbeResult,
    _curl_config,
    _result_from_curl,
    _valid_credential,
    _valid_port,
)


if TYPE_CHECKING:
    from collections.abc import Sequence


def _resolved_ca(ca_file: Path) -> Path | None:
    try:
        path = ca_file.resolve(strict=True)
        return path if path.is_file() else None
    except (OSError, RuntimeError):
        return None


def check_tls_proxy(
    protocol: str,
    proxy_port: int,
    target_port: int,
    username: str,
    password: str,
    ca_file: Path,
) -> ProbeResult:
    """Probe only https://localhost at the fixed health path, with explicit CA trust.

    The proxy must also be on IPv4 loopback. SOCKS5h receives only the fixed
    localhost hostname. This is a local diagnostic, not an agent transport.
    """
    if (
        protocol not in {"http-connect", "socks5h"}
        or not _valid_port(proxy_port)
        or not _valid_port(target_port)
        or proxy_port == target_port
        or not _valid_credential(username)
        or not _valid_credential(password)
        or ":" in username
    ):
        return ProbeResult.INVALID_CONFIGURATION
    ca_path = _resolved_ca(ca_file)
    if ca_path is None:
        return ProbeResult.INVALID_CONFIGURATION
    executable = shutil.which("curl")
    if executable is None:
        return ProbeResult.CURL_UNAVAILABLE
    proxy_scheme = "http" if protocol == "http-connect" else "socks5h"
    command = [
        executable,
        "--disable",
        "--config",
        "-",
        "--proxy",
        f"{proxy_scheme}://127.0.0.1:{proxy_port}",
        "--noproxy",
        "",
        "--url",
        f"https://localhost:{target_port}{PROBE_PATH}",
        "--proto",
        "=https",
        "--cacert",
        str(ca_path),
        "--request",
        "GET",
        "--connect-timeout",
        "2",
        "--max-time",
        "5",
        "--max-filesize",
        "256",
        "--max-redirs",
        "0",
        "--silent",
        "--write-out",
        "\\n%{http_code}",
    ]
    if protocol == "http-connect":
        command.extend(("--proxy-basic", "--proxytunnel"))
    try:
        completed = subprocess.run(  # noqa: S603 - fixed loopback diagnostic command
            command,
            input=_curl_config(username, password),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=7,
            env={"PATH": os.defpath, "LC_ALL": "C"},
        )
    except subprocess.TimeoutExpired:
        return ProbeResult.TIMEOUT
    except OSError:
        return ProbeResult.CONNECTION_FAILED
    return _result_from_curl(completed)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=("http-connect", "socks5h"), required=True)
    parser.add_argument("--proxy-port", type=int, required=True)
    parser.add_argument("--target-port", type=int, required=True)
    parser.add_argument("--ca-file", type=Path, required=True)
    args = parser.parse_args(argv)
    result = check_tls_proxy(
        args.protocol,
        args.proxy_port,
        args.target_port,
        os.environ.get("STRIX_PROXY_LAB_USERNAME", ""),
        os.environ.get("STRIX_PROXY_LAB_PASSWORD", ""),
        args.ca_file,
    )
    sys.stdout.write(f"{result.value}\n")
    return 0 if result is ProbeResult.OK else 1


if __name__ == "__main__":
    raise SystemExit(main())
