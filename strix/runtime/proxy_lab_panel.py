"""Read-only loopback panel availability diagnostic, not a proxy inventory client."""

from __future__ import annotations

import argparse
import http.client
import json
import sys
from enum import StrEnum
from typing import TYPE_CHECKING

from strix.runtime.proxy_lab_check import valid_port


if TYPE_CHECKING:
    from collections.abc import Sequence


_STATUS_PATH = "/api/status"
_MAX_BODY = 65536


class PanelCheckResult(StrEnum):
    AVAILABLE = "available"
    INVALID_CONFIGURATION = "invalid_configuration"
    UNAVAILABLE = "unavailable"
    UNEXPECTED_RESPONSE = "unexpected_response"


def _validate_response(response: http.client.HTTPResponse) -> PanelCheckResult:
    if response.status != 200:
        return PanelCheckResult.UNEXPECTED_RESPONSE
    if (
        response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
        != "application/json"
    ):
        return PanelCheckResult.UNEXPECTED_RESPONSE
    try:
        declared = response.getheader("Content-Length")
        expected_length = int(declared) if declared is not None else None
        body = response.read(_MAX_BODY + 1)
    except (ValueError, http.client.IncompleteRead):
        return PanelCheckResult.UNEXPECTED_RESPONSE
    if len(body) > _MAX_BODY or (expected_length is not None and len(body) != expected_length):
        return PanelCheckResult.UNEXPECTED_RESPONSE
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        return PanelCheckResult.UNEXPECTED_RESPONSE
    return (
        PanelCheckResult.AVAILABLE
        if isinstance(value, dict)
        else PanelCheckResult.UNEXPECTED_RESPONSE
    )


def check_panel(port: int) -> PanelCheckResult:
    """Check only that a local status endpoint returns a bounded JSON object.

    Never return, retain, or log inventory entries, URLs, credentials, or
    response details. This does not interpret provider-specific status fields.

    Verify Content-Length when present. Without a declared length, a valid
    close-delimited JSON prefix cannot be distinguished from a complete body.
    Bytes beyond a shorter declared length are not part of the parsed response.
    """
    if not valid_port(port):
        return PanelCheckResult.INVALID_CONFIGURATION
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("GET", _STATUS_PATH, headers={"Accept": "application/json"})
        response = connection.getresponse()
        return _validate_response(response)
    except (OSError, http.client.HTTPException):
        return PanelCheckResult.UNAVAILABLE
    finally:
        connection.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args(argv)
    result = check_panel(args.port)
    sys.stdout.write(f"{result.value}\n")
    return 0 if result is PanelCheckResult.AVAILABLE else 1


if __name__ == "__main__":
    raise SystemExit(main())
