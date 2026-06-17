"""
attack_generation/scapy_traffic.py

Generates two kinds of synthetic traffic with scapy:

  1. Victim scans (attack traffic): a single source probing many distinct
     destination IPs/ports in rapid succession. This is the behavioral
     signature behind the high unique_dst_ips_1s values seen in
     outbound_attack_scan_v3.csv (see data/live/outbound.csv) and is
     what the ip_diversity_scan rule in src/detection/rule_engine.py is
     designed to catch.

  2. Shaped normal flows (benign traffic): traffic generated with
     realistic, device-like timing and packet-size distributions, used
     to populate the normal_*.csv / outbound_*.csv files that make up the
     benign portion of data/live/. "Shaped" here means packet
     inter-arrival times and sizes are drawn from distributions
     resembling real device behavior (steady streaming, periodic
     polling, bursty-but-bounded control traffic) rather than uniform
     random noise, so the resulting feature windows are representative
     of genuine IoT traffic patterns rather than an easy-to-separate
     synthetic artifact.

This script writes raw packets to the wire (requires root) and can
optionally write the same packets to a pcap file for offline feature
extraction / dataset regeneration without re-running a live capture.

IMPORTANT — Lab use only
-------------------------
Only run this against hosts and networks you own or are explicitly
authorized to test. See the same warning in attack_generation/hping3_floods.sh.

Usage
-----
    sudo python attack_generation/scapy_traffic.py scan \
        --target-subnet 192.168.50.0/24 --duration 30

    sudo python attack_generation/scapy_traffic.py normal \
        --target 192.168.50.10 --profile camera --duration 60

    # Write to pcap instead of sending live (no root required):
    python attack_generation/scapy_traffic.py normal \
        --target 192.168.50.10 --profile camera --duration 60 \
        --pcap-out results/normal_camera_sample.pcap --no-send
"""

from __future__ import annotations

import argparse
import ipaddress
import random
import time
from dataclasses import dataclass
from typing import Optional


# ============================================================
# Device traffic profiles
# ============================================================
#
# Each profile loosely models the packet-size and inter-arrival-time
# characteristics of a class of IoT device, consistent with the
# device-named normal capture files in data/live/ (normal_camera_v3.csv,
# normal_doorbell_v3.csv, normal_speaker_v3.csv, normal_bulb_v3.csv,
# normal_thermostat_v3.csv). Values are illustrative shaping parameters,
# not calibrated against any single real device model.

@dataclass(frozen=True)
class TrafficProfile:
    name: str
    packet_size_range: tuple  # (min_bytes, max_bytes)
    interarrival_mean_sec: float  # mean gap between packets
    interarrival_jitter_sec: float  # +/- jitter around the mean
    burstiness: float  # 0.0 = perfectly steady, 1.0 = highly bursty


PROFILES = {
    "camera": TrafficProfile(
        name="camera",
        packet_size_range=(800, 1442),  # steady video streaming, near-MTU packets
        interarrival_mean_sec=0.003,
        interarrival_jitter_sec=0.001,
        burstiness=0.1,
    ),
    "doorbell": TrafficProfile(
        name="doorbell",
        packet_size_range=(60, 1042),  # mostly idle/heartbeat, occasional ring event
        interarrival_mean_sec=0.05,
        interarrival_jitter_sec=0.03,
        burstiness=0.4,
    ),
    "speaker": TrafficProfile(
        name="speaker",
        packet_size_range=(150, 800),  # audio streaming, moderate packet size
        interarrival_mean_sec=0.02,
        interarrival_jitter_sec=0.01,
        burstiness=0.2,
    ),
    "bulb": TrafficProfile(
        name="bulb",
        packet_size_range=(60, 250),  # small control/status messages
        interarrival_mean_sec=0.5,
        interarrival_jitter_sec=0.4,
        burstiness=0.05,
    ),
    "thermostat": TrafficProfile(
        name="thermostat",
        packet_size_range=(60, 300),  # periodic telemetry reporting
        interarrival_mean_sec=0.3,
        interarrival_jitter_sec=0.1,
        burstiness=0.05,
    ),
}


def _sample_interarrival(profile: TrafficProfile) -> float:
    """Sample a (non-negative) inter-arrival gap, occasionally bursty."""
    if random.random() < profile.burstiness:
        # Burst: very short gap, simulating a cluster of packets.
        gap = profile.interarrival_mean_sec * 0.1
    else:
        gap = max(
            0.0001,
            random.gauss(profile.interarrival_mean_sec, profile.interarrival_jitter_sec),
        )
    return gap


def _sample_packet_size(profile: TrafficProfile) -> int:
    lo, hi = profile.packet_size_range
    return random.randint(lo, hi)


def generate_shaped_normal_flow(
    target_ip: str,
    profile_name: str,
    duration_sec: float,
    target_port: int = 443,
    send: bool = True,
    pcap_out: Optional[str] = None,
) -> int:
    """
    Generate benign, device-shaped traffic toward target_ip for
    duration_sec seconds, following the timing/size characteristics of
    PROFILES[profile_name].

    Returns the number of packets generated.
    """
    if profile_name not in PROFILES:
        raise ValueError(f"Unknown profile '{profile_name}'. Choices: {list(PROFILES)}")

    profile = PROFILES[profile_name]
    packets = []

    from scapy.all import IP, TCP, Raw, wrpcap, send as scapy_send  # type: ignore

    start = time.time()
    count = 0

    while (time.time() - start) < duration_sec:
        size = _sample_packet_size(profile)
        payload_size = max(0, size - 54)  # approx Ethernet+IP+TCP header overhead
        pkt = (
            IP(dst=target_ip)
            / TCP(dport=target_port, sport=random.randint(1024, 65535), flags="PA")
            / Raw(load=b"\x00" * payload_size)
        )

        if send:
            scapy_send(pkt, verbose=False)
        if pcap_out is not None:
            packets.append(pkt)

        count += 1
        time.sleep(_sample_interarrival(profile))

    if pcap_out is not None and packets:
        wrpcap(pcap_out, packets)

    return count


def generate_victim_scan(
    target_subnet: str,
    duration_sec: float,
    ports: Optional[list] = None,
    send: bool = True,
    pcap_out: Optional[str] = None,
) -> int:
    """
    Generate a fast scan from a single source against many distinct hosts
    in target_subnet, mimicking the outbound fan-out behavior captured in
    outbound_attack_scan_v3.csv (drives unique_dst_ips_1s sharply upward
    in src/features/extractor.py's window computation).

    Returns the number of packets generated.
    """
    if ports is None:
        ports = [22, 23, 80, 443, 8080]

    network = ipaddress.ip_network(target_subnet, strict=False)
    hosts = [str(h) for h in network.hosts()]
    if not hosts:
        raise ValueError(f"Subnet {target_subnet} has no usable host addresses.")

    from scapy.all import IP, TCP, wrpcap, send as scapy_send  # type: ignore

    packets = []
    start = time.time()
    count = 0

    while (time.time() - start) < duration_sec:
        dst = random.choice(hosts)
        port = random.choice(ports)
        pkt = IP(dst=dst) / TCP(dport=port, sport=random.randint(1024, 65535), flags="S")

        if send:
            scapy_send(pkt, verbose=False)
        if pcap_out is not None:
            packets.append(pkt)

        count += 1
        # Scans are deliberately fast/bursty: minimal, near-zero delay.
        time.sleep(random.uniform(0.0001, 0.002))

    if pcap_out is not None and packets:
        wrpcap(pcap_out, packets)

    return count


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate scan or shaped-normal synthetic traffic for dataset collection.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    scan_parser = subparsers.add_parser("scan", help="Generate a victim scan (attack traffic).")
    scan_parser.add_argument("--target-subnet", required=True, help="CIDR subnet to scan, e.g. 192.168.50.0/24")
    scan_parser.add_argument("--duration", type=float, default=30.0, help="Duration in seconds (default: 30)")
    scan_parser.add_argument("--no-send", action="store_true", help="Build packets without sending them on the wire")
    scan_parser.add_argument("--pcap-out", default=None, help="Optional pcap file to write generated packets to")

    normal_parser = subparsers.add_parser("normal", help="Generate shaped normal traffic (benign).")
    normal_parser.add_argument("--target", required=True, help="Destination IP for the simulated device traffic")
    normal_parser.add_argument("--profile", required=True, choices=list(PROFILES), help="Device traffic profile to emulate")
    normal_parser.add_argument("--port", type=int, default=443, help="Destination port (default: 443)")
    normal_parser.add_argument("--duration", type=float, default=60.0, help="Duration in seconds (default: 60)")
    normal_parser.add_argument("--no-send", action="store_true", help="Build packets without sending them on the wire")
    normal_parser.add_argument("--pcap-out", default=None, help="Optional pcap file to write generated packets to")

    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.mode == "scan":
        count = generate_victim_scan(
            target_subnet=args.target_subnet,
            duration_sec=args.duration,
            send=not args.no_send,
            pcap_out=args.pcap_out,
        )
        print(f"[OK] Generated {count} scan packets against subnet {args.target_subnet}.")

    elif args.mode == "normal":
        count = generate_shaped_normal_flow(
            target_ip=args.target,
            profile_name=args.profile,
            duration_sec=args.duration,
            target_port=args.port,
            send=not args.no_send,
            pcap_out=args.pcap_out,
        )
        print(f"[OK] Generated {count} shaped '{args.profile}' packets toward {args.target}.")


if __name__ == "__main__":
    main()
