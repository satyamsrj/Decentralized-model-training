"""Cluster Communication and Training Link Detector for Local ML Swarm.

Strictly discovers network communication links, USB tethering interfaces,
and hardware data ports that are eligible for distributed ML model training.
Filters out all unrelated consumer accessories (earbuds, audio, webcams, mice).
"""

from __future__ import annotations

import logging
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional
import psutil

logger = logging.getLogger(__name__)


def find_subnet_peer(iface_ip: str) -> Optional[Dict[str, str]]:
    """Query ARP table to discover the peer device connected to this interface subnet."""
    if not iface_ip or iface_ip.startswith("127."):
        return None
    try:
        cmd = ["arp", "-a", "-N", iface_ip] if platform.system() == "Windows" else ["arp", "-n"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1.0, check=False)
        if proc.returncode == 0 and proc.stdout:
            for line in proc.stdout.splitlines():
                parts = line.strip().split()
                if len(parts) >= 3 and re.match(r"^\d+\.\d+\.\d+\.\d+$", parts[0]):
                    ip = parts[0]
                    mac = parts[1]
                    entry_type = parts[2].lower()
                    if (
                        ip != iface_ip
                        and not ip.endswith(".255")
                        and not ip.startswith("224.")
                        and not ip.startswith("239.")
                        and not ip.startswith("255.")
                        and "ff-ff-ff-ff-ff-ff" not in mac.lower()
                    ):
                        return {"peer_ip": ip, "peer_mac": mac, "type": entry_type}
    except Exception as exc:
        logger.debug("ARP peer lookup failed for %s: %s", iface_ip, exc)
    return None


def _windows_adapter_descriptions() -> Dict[str, str]:
    """Map each Windows connection name ("Ethernet 3") to its hardware description.

    The name alone cannot tell a USB4 or USB network link from an Ethernet port.
    """
    if platform.system() != "Windows":
        return {}
    import winreg

    adapters = (
        r"SYSTEM\CurrentControlSet\Control\Network\{4D36E972-E325-11CE-BFC1-08002BE10318}"
    )
    descriptions: Dict[str, str] = {}
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, adapters) as root:
        for index in range(winreg.QueryInfoKey(root)[0]):
            try:
                with winreg.OpenKey(root, winreg.EnumKey(root, index) + r"\Connection") as key:
                    name = winreg.QueryValueEx(key, "Name")[0]
                    device = winreg.QueryValueEx(key, "PnPInstanceID")[0]
                with winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE, rf"SYSTEM\CurrentControlSet\Enum\{device}"
                ) as key:
                    # Stored as "@file.inf,%id%;Readable name"
                    descriptions[name] = winreg.QueryValueEx(key, "DeviceDesc")[0].split(";")[-1]
            except OSError:
                continue  # Removed or virtual adapter without a device entry
    return descriptions


def classify_link(name: str, description: str = "", ipv4: Optional[str] = None) -> str:
    """Return the link type for a network adapter."""
    text = f"{name} {description}".lower()
    if "thunderbolt" in text or "usb4" in text:
        return "Thunderbolt / USB4 Link"
    # 192.168.42.x is the standard Android USB tethering subnet
    if (ipv4 or "").startswith("192.168.42.") or any(
        k in name.lower() for k in ("usb", "rndis", "remote ndis", "ncm", "ecm")
    ):
        return "USB Mobile Tether (RNDIS)"
    if any(k in text for k in ("remote ndis", "rndis", "usbncm", "usb ncm", "usb ecm")):
        return "USB Network Link"  # e.g. Raspberry Pi or Jetson in USB device mode
    if any(k in text for k in ("wi-fi", "wireless", "wlan")):
        return "Wi-Fi LAN Link"
    if "vethernet" in text or "virtual" in text:
        return "Virtual Network Link"
    if "ethernet" in name.lower() or "local area connection" in name.lower():
        return "Ethernet Cable Link"
    return "Virtual Network Link"


LINK_DESCRIPTIONS = {
    "Thunderbolt / USB4 Link": "Direct Thunderbolt or USB4 cable to another computer",
    "USB Mobile Tether (RNDIS)": "Direct USB cable network link to mobile phone / worker",
    "USB Network Link": "Direct USB cable network link to a board such as a Raspberry Pi or Jetson",
    "Wi-Fi LAN Link": "Wireless local cluster network link",
    "Ethernet Cable Link": "Wired high-speed network link",
    "Virtual Network Link": "Private overlay / VPN adapter",
}


@dataclass
class ClusterTrainingLink:
    """Represents a validated communication link or adapter for distributed training."""

    device_id: str
    name: str
    link_type: str      # "USB Mobile Tether (RNDIS)", "USB-Ethernet Adapter", "Wi-Fi LAN", "Ethernet Cable"
    status: str         # "CONNECTED", "DISCONNECTED"
    ip_address: Optional[str]
    is_training_ready: bool
    description: str
    peer_ip: Optional[str] = None
    peer_mac: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "category": self.link_type,
            "status": self.status,
            "ip_address": self.ip_address,
            "port_location": self.ip_address or "Pending IP Assignment",
            "is_training_ready": self.is_training_ready,
            "description": self.description,
            "peer_ip": self.peer_ip,
            "peer_mac": self.peer_mac,
        }


def detect_connected_ports() -> List[Dict[str, Any]]:
    """Scan and return ONLY interfaces and data links usable for distributed ML training.

    Excludes all audio accessories, earbuds, input devices, webcams, and internal buses.
    """
    links: List[ClusterTrainingLink] = []
    seen_keys = set()

    # 1. Inspect System Network Adapters (psutil)
    try:
        net_stats = psutil.net_if_stats()
        net_addrs = psutil.net_if_addrs()
        adapter_descriptions = _windows_adapter_descriptions()

        for iface_name, addrs in net_addrs.items():
            name_lower = iface_name.lower()
            if "loopback" in name_lower:
                continue

            stat = net_stats.get(iface_name)
            is_up = stat.isup if stat else False
            ipv4 = None
            for a in addrs:
                if a.family.name == "AF_INET" and not a.address.startswith("127."):
                    ipv4 = a.address
                    break

            link_type = classify_link(iface_name, adapter_descriptions.get(iface_name, ""), ipv4)
            desc = LINK_DESCRIPTIONS[link_type]
            is_usb = "USB" in link_type
            is_wifi = "Wi-Fi" in link_type

            # Check if training-ready (must be link UP and have assigned IPv4)
            is_ready = bool(is_up and ipv4 and not ipv4.startswith("169.254"))

            # Discover peer device on this interface subnet (e.g. phone via USB tether)
            peer_info = find_subnet_peer(ipv4) if (is_ready and ipv4) else None
            peer_ip = peer_info.get("peer_ip") if peer_info else None
            peer_mac = peer_info.get("peer_mac") if peer_info else None

            # Only show if UP or if it is a USB / Wi-Fi adapter
            if is_up or is_usb or is_wifi:
                dev_key = f"net-{iface_name}"
                if dev_key not in seen_keys:
                    seen_keys.add(dev_key)
                    links.append(
                        ClusterTrainingLink(
                            device_id=dev_key,
                            name=iface_name,
                            link_type=link_type,
                            status="CONNECTED" if is_up else "DISCONNECTED",
                            ip_address=ipv4,
                            is_training_ready=is_ready,
                            description=desc,
                            peer_ip=peer_ip,
                            peer_mac=peer_mac,
                        )
                    )
    except Exception as exc:
        logger.debug("Network interface probe error: %s", exc)

    # 2. Check for Hardware USB Data / Serial Bridges on Windows (e.g. CP210x, FTDI)
    if platform.system() == "Windows":
        try:
            proc = subprocess.run(
                ["pnputil", "/enum-devices", "/class", "Ports", "/connected"],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                current_name = ""
                current_id = ""
                for line in proc.stdout.splitlines():
                    line = line.strip()
                    if line.startswith("Instance ID:"):
                        current_id = line.split(":", 1)[1].strip()
                    elif line.startswith("Device Description:"):
                        current_name = line.split(":", 1)[1].strip()
                        # Only include real USB-to-UART / hardware bridges, NOT Bluetooth serial
                        if "bluetooth" not in current_name.lower() and "usb" in current_name.lower():
                            dev_key = f"port-{current_id}"
                            if dev_key not in seen_keys:
                                seen_keys.add(dev_key)
                                links.append(
                                    ClusterTrainingLink(
                                        device_id=dev_key,
                                        name=current_name,
                                        link_type="USB Serial Data Port",
                                        status="CONNECTED",
                                        ip_address=None,
                                        is_training_ready=False,
                                        description="Physical USB serial communication port",
                                    )
                                )
        except Exception as exc:
            logger.debug("Ports check error: %s", exc)

    return [l.to_dict() for l in links]
