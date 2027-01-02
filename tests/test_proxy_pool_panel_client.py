"""Tests for the operator panel inventory reader."""

from __future__ import annotations

import pytest

from strix.tools.proxy_pool.panel_client import (
    PanelClient,
    PanelResponseError,
    PanelUnavailableError,
    ProxyEndpoint,
    mask_proxy_url,
    parse_status,
)


RAW_STATUS = {
    "state": "on",
    "current": "socks5://operator:hunter2@192.0.2.10:1338",
    "exit_ip": "198.51.100.10",
    "proxies": [
        {"url": "socks5://operator:hunter2@192.0.2.10:1338"},
        {"url": "socks5://operator:hunter2@192.0.2.10:2938"},
    ],
    "live": {
        "socks5://operator:hunter2@192.0.2.10:1338": {
            "ok": True,
            "ms": 1266,
            "ip": "198.51.100.10",
        },
        "socks5://operator:hunter2@192.0.2.10:2938": {
            "ok": False,
            "ms": 3429,
            "ip": "198.51.100.11",
        },
    },
}


def test_parse_reads_live_state_and_inventory() -> None:
    status = parse_status(RAW_STATUS, fetched_at_unix=1.0)

    assert status.state == "on"
    assert status.egress_enabled is True
    assert status.exit_ip == "198.51.100.10"
    assert [proxy.alive for proxy in status.proxies] == [True, False]
    assert [proxy.proxy_id for proxy in status.proxies] == [
        "192.0.2.10:1338",
        "192.0.2.10:2938",
    ]
    assert status.proxies[0].latency_ms == 1266
    assert status.proxies[0].exit_ip == "198.51.100.10"
    assert status.fetched_at_unix == 1.0


def test_credentials_never_appear_in_masked_forms_or_repr() -> None:
    status = parse_status(RAW_STATUS, fetched_at_unix=1.0)

    for proxy in status.proxies:
        assert "hunter2" not in proxy.masked_url
        assert "operator" not in proxy.masked_url
        assert "hunter2" not in repr(proxy)
        assert "operator" not in repr(proxy)

    assert status.current_masked is not None
    assert "hunter2" not in status.current_masked
    assert "hunter2" not in repr(status)


def test_mask_keeps_scheme_host_and_port() -> None:
    assert mask_proxy_url("socks5://operator:hunter2@192.0.2.10:1338") == "socks5://192.0.2.10:1338"


def test_socks5_promotes_to_socks5h_for_remote_dns() -> None:
    proxy = ProxyEndpoint(url="socks5://u:p@192.0.2.10:1338", alive=True)

    assert proxy.connect_url().startswith("socks5h://")
    assert proxy.connect_url(dns_remote=False).startswith("socks5://")


def test_alive_filters_dead_proxies() -> None:
    status = parse_status(RAW_STATUS)

    assert [proxy.proxy_id for proxy in status.alive] == ["192.0.2.10:1338"]


def test_missing_live_section_marks_everything_dead() -> None:
    status = parse_status({"proxies": [{"url": "socks5://u:p@h:1"}], "state": "off"})

    assert status.proxies[0].alive is False
    assert status.alive == ()
    assert status.egress_enabled is False


def test_invalid_documents_raise() -> None:
    with pytest.raises(PanelResponseError):
        parse_status([])
    with pytest.raises(PanelResponseError):
        parse_status({"live": {}})


def test_entries_without_a_usable_url_are_skipped() -> None:
    status = parse_status({"proxies": [{"url": "nonsense"}, {}, {"url": 7}], "live": {}})

    assert status.proxies == ()


def test_unreachable_panel_raises_unavailable() -> None:
    client = PanelClient(host="127.0.0.1", port=1, timeout=0.2)

    with pytest.raises(PanelUnavailableError):
        client.fetch()


def test_unexpected_state_and_ip_values_are_dropped() -> None:
    status = parse_status(
        {
            "state": "socks5://operator:hunter2@192.0.2.10:1080",
            "exit_ip": "operator:hunter2@192.0.2.10",
            "current": "socks5://operator:hunter2@192.0.2.10:1080",
            "proxies": [],
            "live": {},
        }
    )

    assert status.state == "unknown"
    assert status.exit_ip is None
    assert status.current_masked == "socks5://192.0.2.10:1080"
    assert "hunter2" not in repr(status)


def test_load_bearing_tokens_survive() -> None:
    assert parse_status({"proxies": [], "live": {}, "state": "on"}).state == "on"
    assert parse_status({"proxies": [], "live": {}, "state": "off"}).state == "off"


@pytest.mark.parametrize("state", ["fixture-state", "enabled", "unknown-value", "ON ", ""])
def test_state_outside_the_contract_is_rejected(state: str) -> None:
    assert parse_status({"proxies": [], "live": {}, "state": state}).state == "unknown"


@pytest.mark.parametrize(
    "value",
    ["fe80::1%eth0", "10.0.0.1/24", "999.1.1.1", "not-an-ip", "  "],
)
def test_malformed_ip_values_are_rejected(value: str) -> None:
    assert parse_status({"proxies": [], "live": {}, "exit_ip": value}).exit_ip is None


def test_ipv6_exit_ip_is_accepted() -> None:
    status = parse_status({"proxies": [], "live": {}, "exit_ip": "2001:db8::1"})

    assert status.exit_ip == "2001:db8::1"


@pytest.mark.parametrize(
    "current",
    [
        "not a url",
        "file:///etc/passwd",
        "socks5://host-without-port",
        "socks5://192.0.2.10:99999",
    ],
)
def test_current_outside_the_proxy_contract_is_dropped(current: str) -> None:
    assert parse_status({"proxies": [], "live": {}, "current": current}).current_masked is None


def test_current_with_credentials_is_masked_not_dropped() -> None:
    status = parse_status({"proxies": [], "live": {}, "current": "socks5://u:p@192.0.2.10:1080"})

    assert status.current_masked == "socks5://192.0.2.10:1080"


@pytest.mark.parametrize(
    "value",
    [
        "http://[::1",
        "socks5://[not-an-ipv6",
        "http://[::1]:99999",
        "socks5://192.0.2.10:1080/extra/path?x=1#frag",
        "socks5://192.0.2.10:1080/secret",
    ],
)
def test_malformed_or_pathed_urls_never_raise_and_smuggle_nothing(value: str) -> None:
    status = parse_status(
        {"proxies": [{"url": value}], "live": {value: {"ok": True}}, "current": value}
    )

    assert status.proxies == ()
    assert status.current_masked is None
    assert "extra" not in repr(status)
    assert "secret" not in repr(status)


def test_proxy_entry_requires_the_advertised_shape() -> None:
    status = parse_status(
        {
            "proxies": [
                {"url": "socks5://u:p@192.0.2.10:1080"},
                {"url": "http://u:p@192.0.2.11:3128/path"},
                {"url": "not-a-url"},
            ],
            "live": {},
        }
    )

    assert [proxy.proxy_id for proxy in status.proxies] == ["192.0.2.10:1080"]
