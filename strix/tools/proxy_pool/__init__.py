"""Operator proxy pool tooling.

The panel is the only source of truth for the proxy pool. Proxy URLs carry
credentials, so they never leave :mod:`strix.tools.proxy_pool.panel_client`
in a log, report, or tool result.
"""

from __future__ import annotations
