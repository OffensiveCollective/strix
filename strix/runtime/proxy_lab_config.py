"""Explicit, disabled-by-default settings for the isolated consumer lab."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Mapping


def _port(raw: str | None) -> int | None:
    if raw is None or raw == "":
        return None
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 5:
        raise ValueError("Invalid local laboratory port")
    return int(raw)


def _valid_port(port: int | None) -> bool:
    return port is None or (type(port) is int and 1024 <= port <= 65535)


@dataclass(frozen=True, slots=True)
class LabConsumerConfig:
    """No network or filesystem operations occur when parsing settings."""

    enabled: bool = False
    panel_host: str = "127.0.0.1"
    panel_port: int | None = None
    bridge_port: int | None = None
    audit_directory: Path | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.enabled, bool)
            or self.panel_host != "127.0.0.1"
            or not _valid_port(self.panel_port)
            or not _valid_port(self.bridge_port)
            or (self.panel_port is not None and self.panel_port == self.bridge_port)
            or (self.enabled and (self.panel_port is None or self.bridge_port is None))
        ):
            raise ValueError("Invalid local laboratory consumer configuration")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str] | None = None) -> LabConsumerConfig:
        env = os.environ if environment is None else environment
        enabled = env.get("STRIX_PROXY_LAB_PANEL_ENABLED", "0")
        if enabled not in {"0", "1"}:
            raise ValueError("Invalid local laboratory enable flag")
        directory = env.get("STRIX_PROXY_LAB_AUDIT_DIR", "")
        return cls(
            enabled=enabled == "1",
            panel_host=env.get("STRIX_PROXY_LAB_PANEL_HOST", "127.0.0.1"),
            panel_port=_port(env.get("STRIX_PROXY_LAB_PANEL_PORT")),
            bridge_port=_port(env.get("STRIX_PROXY_LAB_BRIDGE_PORT")),
            audit_directory=Path(directory) if directory else None,
        )
