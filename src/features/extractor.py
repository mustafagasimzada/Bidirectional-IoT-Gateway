"""
src/features/extractor.py

Real-time traffic feature extractor for the bidirectional IoT gateway.

Implements the 7-feature, 1-second sliding-window extraction described in
the paper (see Eq. 1 and data/live/DATA_DICTIONARY.md for full definitions):

    1. packet_count_1s     - number of packets observed in the window
    2. byte_count_1s       - total bytes observed in the window
    3. avg_packet_size_1s  - byte_count_1s / packet_count_1s
    4. avg_interarrival_1s - mean inter-arrival time between packets (sec)
    5. packet_rate_1s      - packet_count_1s normalized by window length
    6. unique_src_ips_1s   - distinct source IPs   (inbound direction)
       unique_dst_ips_1s   - distinct destination IPs (outbound direction)
    7. syn_ratio_1s         - fraction of packets with the TCP SYN flag set

The extractor is direction-aware: for traffic entering the gateway
("inbound") the relevant diversity feature is the number of distinct
source IPs; for traffic leaving the gateway ("outbound") the relevant
diversity feature is the number of distinct destination IPs. This mirrors
the two separate Random Forest models trained in src/models/train_rf.py
and experiments/06-07 (inbound) and experiments/10 (outbound).

This module can be used in two ways:

1. Live capture, via scapy (requires root / capture privileges):

       python src/features/extractor.py --iface eth0 --direction inbound

   Each completed 1-second window is printed as a CSV row to stdout and
   can be piped into src/detection/pipeline.py for real-time decisions.

2. Offline / programmatic use, by feeding pre-captured packet metadata
   (e.g. parsed from a pcap or another tool) into FeatureWindow directly.
   This is the path used by the experiment and training scripts in
   experiments/, which read already-extracted CSVs rather than raw
   packets.

Design note: the implementation intentionally avoids any heavyweight
dependencies beyond scapy, so the same module can run on constrained
gateway hardware (e.g. a Raspberry Pi acting as the bridge described in
src/enforcement/bridge_setup.sh).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

WINDOW_SECONDS = 1.0

FEATURE_COLUMNS_INBOUND = [
    "packet_count_1s",
    "byte_count_1s",
    "avg_packet_size_1s",
    "avg_interarrival_1s",
    "packet_rate_1s",
    "unique_src_ips_1s",
    "syn_ratio_1s",
]

FEATURE_COLUMNS_OUTBOUND = [
    "packet_count_1s",
    "byte_count_1s",
    "avg_packet_size_1s",
    "avg_interarrival_1s",
    "packet_rate_1s",
    "unique_dst_ips_1s",
    "syn_ratio_1s",
]


@dataclass
class PacketRecord:
    """Minimal per-packet metadata needed for feature extraction."""

    timestamp: float
    size_bytes: int
    src_ip: str
    dst_ip: str
    is_syn: bool


@dataclass
class FeatureWindow:
    """
    Accumulates packets for a single 1-second window and computes the
    7-feature vector (Eq. 1) once the window is closed.

    direction must be either "inbound" or "outbound" and determines
    whether unique_src_ips_1s or unique_dst_ips_1s is reported.
    """

    direction: str
    window_start: float
    packets: list = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.direction not in ("inbound", "outbound"):
            raise ValueError("direction must be 'inbound' or 'outbound'")

    def add(self, pkt: PacketRecord) -> None:
        self.packets.append(pkt)

    def source_ips(self) -> set:
        """Distinct source IPs seen in this window (src(W) in Algorithm 1)."""
        return {p.src_ip for p in self.packets}

    def is_expired(self, now: float) -> bool:
        return (now - self.window_start) >= WINDOW_SECONDS

    def to_feature_row(self) -> dict:
        n = len(self.packets)

        if n == 0:
            base = {
                "packet_count_1s": 0,
                "byte_count_1s": 0,
                "avg_packet_size_1s": 0.0,
                "avg_interarrival_1s": 0.0,
                "packet_rate_1s": 0.0,
                "syn_ratio_1s": 0.0,
            }
        else:
            byte_count = sum(p.size_bytes for p in self.packets)
            avg_packet_size = byte_count / n

            timestamps = sorted(p.timestamp for p in self.packets)
            if n > 1:
                gaps = [t2 - t1 for t1, t2 in zip(timestamps[:-1], timestamps[1:])]
                avg_interarrival = sum(gaps) / len(gaps)
            else:
                avg_interarrival = 0.0

            packet_rate = n / WINDOW_SECONDS
            syn_ratio = sum(1 for p in self.packets if p.is_syn) / n

            base = {
                "packet_count_1s": n,
                "byte_count_1s": byte_count,
                "avg_packet_size_1s": round(avg_packet_size, 4),
                "avg_interarrival_1s": round(avg_interarrival, 6),
                "packet_rate_1s": round(packet_rate, 4),
                "syn_ratio_1s": round(syn_ratio, 4),
            }

        if self.direction == "inbound":
            unique_ips = len({p.src_ip for p in self.packets})
            base["unique_src_ips_1s"] = unique_ips
        else:
            unique_ips = len({p.dst_ip for p in self.packets})
            base["unique_dst_ips_1s"] = unique_ips

        return base


class FeatureExtractor:
    """
    Drives the sliding 1-second window over a stream of PacketRecords and
    yields one feature row per completed window (including empty windows,
    so downstream consumers see a steady 1 Hz signal even during silence).
    """

    def __init__(self, direction: str):
        self.direction = direction
        self.current_window: Optional[FeatureWindow] = None
        # The window most recently closed by process()/flush(); lets callers
        # such as src/gateway.py recover src(W) for enforcement.
        self.last_closed_window: Optional[FeatureWindow] = None

    def process(self, pkt: PacketRecord) -> Optional[dict]:
        """
        Feed a single packet in. Returns a completed feature row dict if
        this packet caused the previous window to close, otherwise None.
        """
        if self.current_window is None:
            self.current_window = FeatureWindow(self.direction, pkt.timestamp)

        completed_row = None
        if self.current_window.is_expired(pkt.timestamp):
            completed_row = self.current_window.to_feature_row()
            self.last_closed_window = self.current_window
            self.current_window = FeatureWindow(self.direction, pkt.timestamp)

        self.current_window.add(pkt)
        return completed_row

    def flush(self) -> Optional[dict]:
        """Force-close the current window (e.g. at shutdown)."""
        if self.current_window is None or not self.current_window.packets:
            return None
        row = self.current_window.to_feature_row()
        self.last_closed_window = self.current_window
        self.current_window = None
        return row


def feature_columns_for(direction: str) -> list:
    return FEATURE_COLUMNS_INBOUND if direction == "inbound" else FEATURE_COLUMNS_OUTBOUND


def run_live_capture(iface: str, direction: str, gateway_ip: Optional[str] = None) -> None:
    """
    Capture live traffic on `iface` with scapy and stream 1-second feature
    rows to stdout as CSV. Requires elevated privileges to sniff.

    direction:
      - "inbound"  -> traffic where gateway_ip (if given) is the destination
      - "outbound" -> traffic where gateway_ip (if given) is the source

    If gateway_ip is not provided, all observed traffic on the interface is
    treated as belonging to the requested direction (useful when the
    capture point is already direction-isolated, e.g. a dedicated bridge
    leg as set up by src/enforcement/bridge_setup.sh).
    """
    try:
        from scapy.all import sniff, IP, TCP  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "scapy is required for live capture. Install it with: pip install scapy"
        ) from exc

    extractor = FeatureExtractor(direction)
    columns = feature_columns_for(direction)

    writer = csv.DictWriter(sys.stdout, fieldnames=columns)
    writer.writeheader()
    sys.stdout.flush()

    def handle_packet(pkt) -> None:
        if IP not in pkt:
            return

        ip_layer = pkt[IP]

        if gateway_ip is not None:
            if direction == "inbound" and ip_layer.dst != gateway_ip:
                return
            if direction == "outbound" and ip_layer.src != gateway_ip:
                return

        record = PacketRecord(
            # Kernel capture timestamp when available (more accurate
            # inter-arrival times than the Python-side wall clock).
            timestamp=float(getattr(pkt, "time", time.time())),
            size_bytes=len(pkt),
            src_ip=ip_layer.src,
            dst_ip=ip_layer.dst,
            is_syn=bool(TCP in pkt and pkt[TCP].flags & 0x02),
        )

        completed_row = extractor.process(record)
        if completed_row is not None:
            writer.writerow(completed_row)
            sys.stdout.flush()

    try:
        sniff(iface=iface, prn=handle_packet, store=False)
    except KeyboardInterrupt:
        pass
    finally:
        final_row = extractor.flush()
        if final_row is not None:
            writer.writerow(final_row)
            sys.stdout.flush()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time 1-second 7-feature traffic extractor (Eq. 1)."
    )
    parser.add_argument("--iface", required=True, help="Network interface to capture on, e.g. eth0")
    parser.add_argument(
        "--direction",
        required=True,
        choices=["inbound", "outbound"],
        help="Traffic direction relative to the gateway",
    )
    parser.add_argument(
        "--gateway-ip",
        default=None,
        help="Gateway IP used to disambiguate inbound vs outbound traffic on a shared interface",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    run_live_capture(iface=args.iface, direction=args.direction, gateway_ip=args.gateway_ip)


if __name__ == "__main__":
    main()
