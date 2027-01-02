"""Detect egress blocks from tool output and decide when a rotation is due.

The scanner never rotates on a single error. A block is only recognised from
signals a target actually emits: HTTP 403/429/503 bursts, interstitial block
pages served by CDNs, or the proxy itself refusing connections. One decisive
block page is enough; status codes need a small burst inside a short window.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import StrEnum


SIGNAL_WINDOW_SECONDS = 120.0
SIGNAL_BURST_THRESHOLD = 3
_MAX_EVENTS = 32


class BlockKind(StrEnum):
    STATUS = "status"
    INTERSTITIAL = "interstitial"
    PROXY_FAILURE = "proxy_failure"


class BlockSignal(StrEnum):
    FORBIDDEN = "http_403"
    RATE_LIMITED = "http_429"
    UNAVAILABLE = "http_503"
    CDN_INTERSTITIAL = "cdn_interstitial"
    ACCESS_DENIED = "access_denied"
    CAPTCHA = "captcha"
    CAIDO_UPSTREAM_FAILURE = "caido_upstream_failure"
    PROXY_REFUSED = "proxy_refused"
    PROXY_TIMEOUT = "proxy_timeout"


# Caido answers its own proxy failures with an HTML page. The egress is gone even
# though the sandbox still reaches Caido, so this is decisive on its own.
_CAIDO_FAILURE = re.compile(
    r"proxy encountered an unhandled error|caido.*could not acquire a connection"
    r"|<title>caido</title>[\s\S]{0,4000}(?:unhandled error|could not acquire)",
    re.I,
)


# A single match is decisive: these bodies are served instead of the resource.
_DECISIVE: tuple[tuple[BlockSignal, re.Pattern[str]], ...] = (
    (
        BlockSignal.CDN_INTERSTITIAL,
        re.compile(
            r"just a moment|checking your browser|attention required"
            r"|cf-error-details|cf_chl_",
            re.I,
        ),
    ),
    (
        BlockSignal.ACCESS_DENIED,
        re.compile(
            r"access denied|request blocked|blocked by|you have been blocked"
            r"|forbidden: you don",
            re.I,
        ),
    ),
    (
        BlockSignal.CAPTCHA,
        re.compile(r"captcha|are you a robot|recaptcha|hcaptcha|g-recaptcha", re.I),
    ),
)

# These are ambient: one hit means nothing, a burst does.
_AMBIENT: tuple[tuple[BlockSignal, re.Pattern[str]], ...] = (
    (
        BlockSignal.FORBIDDEN,
        re.compile(
            r"(?:^|\s)(?:http/\d(?:\.\d)?\s+)?403\b|status(?: code)?[: ]+403"
            r"|\b403 forbidden\b",
            re.I,
        ),
    ),
    (
        BlockSignal.RATE_LIMITED,
        re.compile(
            r"(?:^|\s)(?:http/\d(?:\.\d)?\s+)?429\b|status(?: code)?[: ]+429"
            r"|too many requests|rate limit(?:ed| exceeded)",
            re.I,
        ),
    ),
    (
        BlockSignal.UNAVAILABLE,
        re.compile(
            r"(?:^|\s)(?:http/\d(?:\.\d)?\s+)?503\b|status(?: code)?[: ]+503"
            r"|service (?:temporarily )?unavailable",
            re.I,
        ),
    ),
    (
        BlockSignal.PROXY_REFUSED,
        re.compile(
            r"proxy connect aborted|curl: \(5[67]\)|connection refused"
            r"|proxy error|cannot connect to proxy",
            re.I,
        ),
    ),
    (
        BlockSignal.PROXY_TIMEOUT,
        re.compile(r"curl: \(28\)|operation timed out|proxy.*timed out", re.I),
    ),
)


def classify(output: str) -> tuple[BlockSignal, BlockKind] | None:
    """Return the strongest block signal in ``output``, or ``None``."""
    if not output:
        return None
    if _CAIDO_FAILURE.search(output):
        return BlockSignal.CAIDO_UPSTREAM_FAILURE, BlockKind.PROXY_FAILURE
    for signal, pattern in _DECISIVE:
        if pattern.search(output):
            return signal, BlockKind.INTERSTITIAL
    for signal, pattern in _AMBIENT:
        if pattern.search(output):
            kind = (
                BlockKind.PROXY_FAILURE
                if signal in (BlockSignal.PROXY_REFUSED, BlockSignal.PROXY_TIMEOUT)
                else BlockKind.STATUS
            )
            return signal, kind
    return None


_KINDS: dict[BlockSignal, BlockKind] = {
    BlockSignal.CDN_INTERSTITIAL: BlockKind.INTERSTITIAL,
    BlockSignal.ACCESS_DENIED: BlockKind.INTERSTITIAL,
    BlockSignal.CAPTCHA: BlockKind.INTERSTITIAL,
    BlockSignal.PROXY_REFUSED: BlockKind.PROXY_FAILURE,
    BlockSignal.PROXY_TIMEOUT: BlockKind.PROXY_FAILURE,
    BlockSignal.CAIDO_UPSTREAM_FAILURE: BlockKind.PROXY_FAILURE,
}


def kind_of(signal: BlockSignal) -> BlockKind:
    """Return how much weight a signal carries on its own."""
    return _KINDS.get(signal, BlockKind.STATUS)


@dataclass
class ProxyWatch:
    """Track block signals for the active proxy and decide when to rotate."""

    window_seconds: float = SIGNAL_WINDOW_SECONDS
    threshold: int = SIGNAL_BURST_THRESHOLD
    _events: list[tuple[float, BlockSignal]] = field(default_factory=list)

    def observe(self, output: str, *, now: float | None = None) -> BlockSignal | None:
        """Record one tool output; return the signal when a rotation is due."""
        hit = classify(output)
        if hit is None:
            return None
        signal, kind = hit
        stamp = time.monotonic() if now is None else now
        self._events.append((stamp, signal))
        self._events = self._events[-_MAX_EVENTS:]
        # Interstitials and a dead proxy are decisive; a status code is ambient.
        if kind is not BlockKind.STATUS:
            return signal
        horizon = stamp - self.window_seconds
        recent = [event for at, event in self._events if at >= horizon]
        if len(recent) >= self.threshold:
            return signal
        return None

    def reset(self) -> None:
        """Forget observed signals, called once a rotation is applied."""
        self._events.clear()

    @property
    def observed(self) -> tuple[BlockSignal, ...]:
        return tuple(signal for _, signal in self._events)
