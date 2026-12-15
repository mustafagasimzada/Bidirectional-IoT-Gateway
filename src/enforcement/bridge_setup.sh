#!/usr/bin/env bash
#
# src/enforcement/bridge_setup.sh
#
# Configures a transparent Layer-2/Layer-3 bridge between two network
# interfaces (typically eth0 <-> wlan0, e.g. a Raspberry-Pi-class gateway
# sitting between an upstream router and a local IoT device network), so
# that the gateway can inspect and selectively drop bidirectional traffic
# without requiring any reconfiguration of the devices on either side.
#
# How it fits together
# ---------------------
# 1. This script creates a bridge (default: br0) joining the two given
#    interfaces, so traffic flows transparently across the gateway at
#    L2, exactly as if the two interfaces were directly connected.
# 2. nftables_setup.sh creates a "bridge" family table (nids_filter)
#    hooked at "forward", which filters every frame crossing the bridge
#    against the dynamic blocked_in / quarantined sets (Section 5.4).
# 3. src/gateway.py captures packets on the bridge, computes the
#    1-second feature windows (Eq. 1), runs the combined decision
#    (Eq. 4) and adds offending IPs to those sets (Algorithm 1).
#
# Note: the protected side (LAN_IFACE, e.g. wlan0) must be an access
# point (hostapd) or wired port; a Wi-Fi interface in client mode cannot
# be bridged.
#
# Usage
# -----
#   sudo ./src/enforcement/bridge_setup.sh up   [WAN_IFACE] [LAN_IFACE] [BRIDGE_NAME]
#   sudo ./src/enforcement/bridge_setup.sh down  [BRIDGE_NAME]
#   sudo ./src/enforcement/bridge_setup.sh status [BRIDGE_NAME]
#
# Defaults: WAN_IFACE=eth0, LAN_IFACE=wlan0, BRIDGE_NAME=br0
#
# Requires: iproute2 (the `ip` command), root privileges.
#
# Note on wlan0: most Wi-Fi chipsets cannot act as a transparent L2
# bridge member in managed/client mode due to the 4-address-frame
# requirement of 802.11. If wlan0 is operating as an access point (AP)
# this works as expected; if it is a client/station interface, consider
# routed (L3) forwarding with NAT instead, or use a wired second NIC /
# USB Ethernet adapter for the LAN-facing leg.

set -euo pipefail

WAN_IFACE="${2:-eth0}"
LAN_IFACE="${3:-wlan0}"
BRIDGE_NAME="${4:-br0}"

require_root() {
    if [[ "${EUID}" -ne 0 ]]; then
        echo "[ERROR] This script must be run as root (try: sudo $0 $*)" >&2
        exit 1
    fi
}

require_ip_tool() {
    if ! command -v ip >/dev/null 2>&1; then
        echo "[ERROR] iproute2 ('ip' command) not found." >&2
        exit 1
    fi
}

bring_up() {
    local wan="$1" lan="$2" br="$3"

    echo "[*] Creating bridge '${br}' joining '${wan}' and '${lan}' ..."

    ip link add name "${br}" type bridge

    echo "[*] Disabling existing IP addresses on member interfaces (bridge takes over L2/L3) ..."
    ip addr flush dev "${wan}" || true
    ip addr flush dev "${lan}" || true

    echo "[*] Attaching '${wan}' and '${lan}' to bridge '${br}' ..."
    ip link set dev "${wan}" master "${br}"
    ip link set dev "${lan}" master "${br}"

    echo "[*] Enabling IPv4 forwarding ..."
    sysctl -w net.ipv4.ip_forward=1 >/dev/null

    echo "[*] Bringing interfaces up ..."
    ip link set dev "${wan}" up
    ip link set dev "${lan}" up
    ip link set dev "${br}" up

    echo "[OK] Bridge '${br}' is up, joining '${wan}' <-> '${lan}'."
    echo "     Run src/enforcement/nftables_setup.sh install to attach enforcement rules."
    echo "     Then start detection + enforcement: sudo python3 -m src.gateway --iface ${br} --device-ip <protected_device_ip>"
}

bring_down() {
    local br="$1"

    if ! ip link show "${br}" >/dev/null 2>&1; then
        echo "[*] Bridge '${br}' does not exist, nothing to do."
        return 0
    fi

    echo "[*] Detaching member interfaces from bridge '${br}' ..."
    for member in $(ls "/sys/class/net/${br}/brif/" 2>/dev/null || true); do
        ip link set dev "${member}" nomaster
    done

    echo "[*] Removing bridge '${br}' ..."
    ip link set dev "${br}" down
    ip link delete "${br}" type bridge

    echo "[OK] Bridge '${br}' removed. Member interfaces are back to standalone mode"
    echo "     (you will likely need to re-run dhclient / your network manager on them)."
}

show_status() {
    local br="$1"

    if ! ip link show "${br}" >/dev/null 2>&1; then
        echo "Bridge '${br}' does not exist."
        return 0
    fi

    echo "Bridge '${br}' status:"
    ip link show "${br}"
    echo
    echo "Member interfaces:"
    ls "/sys/class/net/${br}/brif/" 2>/dev/null || echo "(none)"
}

main() {
    require_ip_tool

    case "${1:-}" in
        up)
            require_root "$@"
            bring_up "${WAN_IFACE}" "${LAN_IFACE}" "${BRIDGE_NAME}"
            ;;
        down)
            require_root "$@"
            bring_down "${2:-br0}"
            ;;
        status)
            show_status "${2:-br0}"
            ;;
        *)
            echo "Usage: $0 up [WAN_IFACE] [LAN_IFACE] [BRIDGE_NAME]" >&2
            echo "       $0 down [BRIDGE_NAME]" >&2
            echo "       $0 status [BRIDGE_NAME]" >&2
            exit 1
            ;;
    esac
}

main "$@"
