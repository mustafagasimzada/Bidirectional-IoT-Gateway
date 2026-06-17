#!/usr/bin/env bash
#
# src/enforcement/nftables_setup.sh
#
# Sets up the nftables tables, sets, and chains used to enforce the
# gateway's bidirectional detection decisions at the packet-filtering
# layer.
#
# Architecture
# ------------
# The detection pipeline (src/detection/pipeline.py) makes ALLOW/BLOCK
# decisions per 1-second window, keyed by source IP (inbound direction)
# or destination IP (outbound direction). Rather than touching nftables
# rules per packet (far too slow), the pipeline writes offending IPs into
# two dynamic nftables sets with a bounded timeout:
#
#   - inet bidirectional_gw blocked_inbound   (set of source IPs to drop)
#   - inet bidirectional_gw blocked_outbound  (set of destination IPs to drop)
#
# Each set entry expires automatically after BLOCK_TIMEOUT, so a block is
# a temporary quarantine rather than a permanent ban -- if the offending
# host's behavior reverts to normal, it is naturally re-admitted once the
# timeout elapses, and a fresh window of bad behavior will re-add it.
#
# Adding/removing an IP at enforcement time (called from Python, e.g. in
# pipeline post-processing) looks like:
#
#   nft add element inet bidirectional_gw blocked_inbound  { 203.0.113.7 }
#   nft add element inet bidirectional_gw blocked_outbound { 198.51.100.4 }
#
# Usage
# -----
#   sudo ./src/enforcement/nftables_setup.sh install     # create table/sets/chains
#   sudo ./src/enforcement/nftables_setup.sh uninstall    # tear everything down
#   sudo ./src/enforcement/nftables_setup.sh status       # show current sets/rules
#
# Requires: nftables >= 0.9 (set timeouts), root privileges.

set -euo pipefail

TABLE_NAME="bidirectional_gw"
BLOCK_TIMEOUT="${BLOCK_TIMEOUT:-5m}"

require_root() {
    if [[ "${EUID}" -ne 0 ]]; then
        echo "[ERROR] This script must be run as root (try: sudo $0 $*)" >&2
        exit 1
    fi
}

require_nft() {
    if ! command -v nft >/dev/null 2>&1; then
        echo "[ERROR] nft (nftables) not found. Install it first (e.g. apt install nftables)." >&2
        exit 1
    fi
}

install_table() {
    echo "[*] Creating nftables table '${TABLE_NAME}' ..."

    nft add table inet "${TABLE_NAME}"

    echo "[*] Creating dynamic blocklist sets (timeout=${BLOCK_TIMEOUT}) ..."

    nft add set inet "${TABLE_NAME}" blocked_inbound \
        '{ type ipv4_addr; flags timeout; timeout '"${BLOCK_TIMEOUT}"'; }'

    nft add set inet "${TABLE_NAME}" blocked_outbound \
        '{ type ipv4_addr; flags timeout; timeout '"${BLOCK_TIMEOUT}"'; }'

    echo "[*] Creating filter chains ..."

    # Inbound chain: drop traffic from any source IP currently in
    # blocked_inbound. Hooked at the forward chain (the gateway is a
    # bridge/forwarding device, not the final destination -- see
    # bridge_setup.sh).
    nft add chain inet "${TABLE_NAME}" inbound_filter \
        '{ type filter hook forward priority 0 ; }'

    nft add rule inet "${TABLE_NAME}" inbound_filter \
        ip saddr @blocked_inbound counter drop

    # Outbound chain: drop traffic to any destination IP currently in
    # blocked_outbound.
    nft add chain inet "${TABLE_NAME}" outbound_filter \
        '{ type filter hook forward priority 0 ; }'

    nft add rule inet "${TABLE_NAME}" outbound_filter \
        ip daddr @blocked_outbound counter drop

    echo "[OK] nftables enforcement table '${TABLE_NAME}' installed."
    echo "     Add/remove blocked IPs at runtime with, e.g.:"
    echo "       nft add element inet ${TABLE_NAME} blocked_inbound  { <src_ip> }"
    echo "       nft add element inet ${TABLE_NAME} blocked_outbound { <dst_ip> }"
}

uninstall_table() {
    echo "[*] Removing nftables table '${TABLE_NAME}' (if present) ..."
    nft delete table inet "${TABLE_NAME}" 2>/dev/null || true
    echo "[OK] Removed."
}

show_status() {
    echo "[*] Current ruleset for table '${TABLE_NAME}':"
    nft list table inet "${TABLE_NAME}" 2>/dev/null || \
        echo "    (table '${TABLE_NAME}' does not exist -- run 'install' first)"
}

main() {
    require_nft

    case "${1:-}" in
        install)
            require_root
            install_table
            ;;
        uninstall)
            require_root
            uninstall_table
            ;;
        status)
            show_status
            ;;
        *)
            echo "Usage: $0 {install|uninstall|status}" >&2
            exit 1
            ;;
    esac
}

main "$@"
