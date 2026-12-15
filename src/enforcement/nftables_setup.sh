#!/usr/bin/env bash
#
# src/enforcement/nftables_setup.sh
#
# O(1) kernel-level enforcement for the bidirectional gateway
# (Section 5.4 and Table 3 of the paper; steps 4-8 of Algorithm 1).
#
# Two named, timeout-bearing sets are created, exactly as in the paper:
#
#   blocked_in   - source IPs of detected INBOUND attackers.
#                  Packets whose source is in this set are dropped.
#   quarantined  - IPs of protected devices detected as acting as a bot
#                  (OUTBOUND). Packets whose source is in this set are
#                  dropped, i.e. the compromised device is cut off.
#
# Membership tests against a named set are hashed, so the per-packet cost
# of enforcement is constant in the number of blocked addresses (O(1)),
# unlike an ordered iptables rule list (O(n)).
#
# Why the "bridge" family
# -----------------------
# The gateway is a transparent Layer-2 bridge (see bridge_setup.sh).
# Bridged frames do NOT traverse the ip/inet "input"/"output"/"forward"
# hooks unless the br_netfilter module is loaded. The paper's listing
# (Section 5.4) shows the sets in simplified ip-family form; here the same
# two sets live in a "bridge" family table hooked at "forward", which sees
# every frame crossing br0 natively, without br_netfilter. The set names and
# their semantics are unchanged.
#
# Adding entries at runtime (this is what src/gateway.py does):
#
#   nft add element bridge nids_filter blocked_in  { 203.0.113.7 }
#   nft add element bridge nids_filter quarantined { 192.168.50.10 }
#
# Entries expire automatically (BLOCK_TIMEOUT / QUARANTINE_TIMEOUT), so a
# block is temporary and the device is released after remediation.
#
# Usage
# -----
#   sudo ./src/enforcement/nftables_setup.sh install    # create table, sets, chain
#   sudo ./src/enforcement/nftables_setup.sh uninstall  # remove everything
#   sudo ./src/enforcement/nftables_setup.sh status     # show sets and counters
#   ./src/enforcement/nftables_setup.sh print           # print the ruleset only
#
# Environment overrides:
#   BLOCK_TIMEOUT       (default 5m)   lifetime of a blocked_in entry
#   QUARANTINE_TIMEOUT  (default 10m)  lifetime of a quarantined entry
#
# Requires: nftables >= 0.9 (bridge family, set timeouts), root privileges.

set -euo pipefail

TABLE_FAMILY="bridge"
TABLE_NAME="nids_filter"
BLOCK_TIMEOUT="${BLOCK_TIMEOUT:-5m}"
QUARANTINE_TIMEOUT="${QUARANTINE_TIMEOUT:-10m}"

require_root() {
    if [[ "${EUID}" -ne 0 ]]; then
        echo "[ERROR] This script must be run as root (try: sudo $0 ${1:-})" >&2
        exit 1
    fi
}

require_nft() {
    if ! command -v nft >/dev/null 2>&1; then
        echo "[ERROR] nft (nftables) not found. Install it first (e.g. sudo apt install nftables)." >&2
        exit 1
    fi
}

ruleset() {
    cat <<EOF
table ${TABLE_FAMILY} ${TABLE_NAME} {
    # Inbound: attacker source IPs (Algorithm 1, line 5).
    set blocked_in {
        type ipv4_addr
        flags timeout
        timeout ${BLOCK_TIMEOUT}
    }

    # Outbound: compromised protected devices (Algorithm 1, line 7).
    set quarantined {
        type ipv4_addr
        flags timeout
        timeout ${QUARANTINE_TIMEOUT}
    }

    chain forward {
        type filter hook forward priority 0; policy accept;

        # Inbound block: drop everything sent by a detected attacker.
        ip saddr @blocked_in counter drop

        # Dynamic quarantine: drop everything sent by a compromised device.
        ip saddr @quarantined counter drop
    }
}
EOF
}

install_table() {
    echo "[*] Installing nftables table '${TABLE_FAMILY} ${TABLE_NAME}' ..."
    # Recreate from scratch so repeated installs are idempotent.
    nft delete table "${TABLE_FAMILY}" "${TABLE_NAME}" 2>/dev/null || true
    # Loading the whole ruleset from one file is atomic.
    ruleset | nft -f -
    echo "[OK] Installed. blocked_in timeout=${BLOCK_TIMEOUT}, quarantined timeout=${QUARANTINE_TIMEOUT}"
    echo "     Runtime examples:"
    echo "       nft add element ${TABLE_FAMILY} ${TABLE_NAME} blocked_in  { <attacker_ip> }"
    echo "       nft add element ${TABLE_FAMILY} ${TABLE_NAME} quarantined { <device_ip> }"
}

uninstall_table() {
    echo "[*] Removing nftables table '${TABLE_FAMILY} ${TABLE_NAME}' (if present) ..."
    nft delete table "${TABLE_FAMILY}" "${TABLE_NAME}" 2>/dev/null || true
    echo "[OK] Removed."
}

show_status() {
    nft list table "${TABLE_FAMILY}" "${TABLE_NAME}" 2>/dev/null || \
        echo "    (table '${TABLE_FAMILY} ${TABLE_NAME}' does not exist -- run 'install' first)"
}

main() {
    case "${1:-}" in
        install)
            require_nft
            require_root install
            install_table
            ;;
        uninstall)
            require_nft
            require_root uninstall
            uninstall_table
            ;;
        status)
            require_nft
            show_status
            ;;
        print)
            ruleset
            ;;
        *)
            echo "Usage: $0 {install|uninstall|status|print}" >&2
            exit 1
            ;;
    esac
}

main "$@"
