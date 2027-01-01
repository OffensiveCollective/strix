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
    CURL_CONNECT_TIMEOUT_SECONDS,
    CURL_PROCESS_TIMEOUT_SECONDS,
    CURL_TOTAL_TIMEOUT_SECONDS,
    PROBE_PATH,
    ProbeResult,
    ValidatedProxyCredentials,
    curl_config,
    result_from_curl,
    valid_port,
)


if TYPE_CHECKING:
    from collections.abc import Sequence


def _resolved_ca(ca_file: Path) -> Path | None:
    try:
        path = ca_file.resolve(strict=True)
        if not path.is_file():
            return None
        with path.open("rb") as stream:
            if not stream.read(1):
                return None
    except (OSError, RuntimeError, ValueError):
        return None
    else:
        return path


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
    localhost hostname, which SOCKS5h resolves on the proxy itself. This only
    works when the proxy and target share the laboratory network namespace.
    This is a local diagnostic, not an agent transport.
    """
    credentials = ValidatedProxyCredentials.from_raw(username, password)
    if (
        protocol not in {"http-connect", "socks5h"}
        or not valid_port(proxy_port)
        or not valid_port(target_port)
        or proxy_port == target_port
        or credentials is None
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
    if protocol == "http-connect":
        command.extend(("--proxy-basic", "--proxytunnel"))
    try:
        completed = subprocess.run(  # noqa: S603 - fixed loopback diagnostic command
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
