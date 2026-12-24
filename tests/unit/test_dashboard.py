"""Tests for the web dashboard's link detection, log endpoint and page."""

from __future__ import annotations

import re

import pytest

from p2p_ml_swarm.discovery.port_detector import LINK_DESCRIPTIONS, classify_link
from p2p_ml_swarm.online_server import api
from p2p_ml_swarm.online_server.webapp_html import DASHBOARD_HTML


@pytest.mark.parametrize(
    ("name", "description", "ip", "expected"),
    [
        ("Ethernet 4", "USB4(TM) P2P Network Adapter", "192.168.20.1", "Thunderbolt / USB4 Link"),
        ("thunderbolt0", "", None, "Thunderbolt / USB4 Link"),
        ("Ethernet 5", "Remote NDIS Compatible Device", "192.168.55.100", "USB Network Link"),
        ("Ethernet 6", "Remote NDIS Compatible Device", "192.168.42.10", "USB Mobile Tether (RNDIS)"),
        ("Ethernet 7", "UsbNcm Host Device", "192.168.55.100", "USB Network Link"),
        ("Wi-Fi", "Intel(R) Wi-Fi 6", "192.168.1.5", "Wi-Fi LAN Link"),
        ("Ethernet", "Realtek PCIe GbE", None, "Ethernet Cable Link"),
        ("vEthernet (WSL)", "Hyper-V Virtual Ethernet Adapter", "172.29.0.1", "Virtual Network Link"),
    ],
)
def test_classify_link(name, description, ip, expected):
    assert classify_link(name, description, ip) == expected
    assert expected in LINK_DESCRIPTIONS


def test_log_returns_only_new_lines_of_the_same_run(monkeypatch):
    monkeypatch.setattr(api, "_training_state", {**api._training_state, "run_id": "run-2"})
    monkeypatch.setattr(api, "_training_log", [])
    api._log_training("one")
    api._log_training("two", step=1, loss=0.5)

    new = api.get_web_training_log(since=1, run_id="run-2")
    assert [e["message"] for e in new["entries"]] == ["two"]
    assert new["entries"][0]["loss"] == 0.5
    # A page still showing an older run gets the current run from its first line
    assert len(api.get_web_training_log(since=1, run_id="run-1")["entries"]) == 2


def test_page_loads_nothing_from_the_internet():
    assert not re.search(r"""(?:src|href)=["']https?://|@import|url\(""", DASHBOARD_HTML)
