"""
src/gateway.py

End-to-end bidirectional gateway: the runnable implementation of
Algorithm 1 in the paper ("Bidirectional Edge-Based IoT Security Gateway:
Simultaneous Inbound DDoS Protection and Outbound Botnet Detection on
Raspberry Pi 4", Gasimzada & Badalov, ICIT '26).

For every packet crossing the bridge:

  * dst == DEVICE_IP  -> inbound  window (attack arriving at the device)
  * src == DEVICE_IP  -> outbound window (device acting as a bot)

When a 1-second window closes:

  1: x   <- ExtractFeatures(W)                  (src/features/extractor.py, Eq. 1)
  2: hit <- RF_delta(x) v R_delta(x)            (src/detection/pipeline.py, Eq. 2, 4)
  3: if hit and not G_delta(x):                 (src/detection/guard.py, Eq. 3)
  5:     inbound  -> nftAdd(blocked_in,  src(W))
  7:     outbound -> nftAdd(quarantined, DEVICE_IP)

Enforcement uses the nftables sets created by
src/enforcement/nftables_setup.sh (O(1) kernel lookups, auto-expiring).

Modes
-----
Live (on the Raspberry Pi, as root, after bridge_setup.sh and
nftables_setup.sh install):

    sudo python3 -m src.gateway --iface br0 --device-ip 192.168.50.10

Add --dry-run to print the nft commands instead of executing them, and
--log decisions.jsonl to keep a per-window decision log.

Replay (no root, no network; runs the exact same decision function over
a feature CSV such as data/live/inbound.csv):

    python3 -m src.gateway --replay data/live/inbound.csv --direction inbound

Safety
------
* The protected device's own IP and every --allow IP are never added to
  blocked_in (e.g. pass the upstream router so a spoofed flood cannot
  make the gateway cut off its own uplink).
* At most --max-block-ips source addresses are added per window.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from typing import Iterable, Optional

if __package__ in (None, ""):
    # Allow `python src/gateway.py ...` as well as `python -m src.gateway ...`.
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.detection.pipeline import DetectionPipeline, FinalDecision, load_pipeline_from_files
from src.features.extractor import (
    FEATURE_COLUMNS_INBOUND,
    FEATURE_COLUMNS_OUTBOUND,
    FeatureExtractor,
    PacketRecord,
)

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DEFAULT_MODELS = {
    "inbound": os.path.join(REPO_ROOT, "models", "random_forest_inbound_live.joblib"),
    "outbound": os.path.join(REPO_ROOT, "models", "random_forest_outbound_live.joblib"),
}
FEATURES = {"inbound": FEATURE_COLUMNS_INBOUND, "outbound": FEATURE_COLUMNS_OUTBOUND}

NFT_FAMILY = "bridge"
NFT_TABLE = "nids_filter"


class NftEnforcer:
    """Adds addresses to the blocked_in / quarantined nftables sets."""

    def __init__(self, dry_run: bool = False, protected_ips: Iterable[str] = ()):
        self.dry_run = dry_run
        self.protected_ips = set(protected_ips)

    def _add(self, set_name: str, ips: Iterable[str]) -> list:
        ips = sorted(set(ips))
        if not ips:
            return []
        cmd = ["nft", "add", "element", NFT_FAMILY, NFT_TABLE, set_name, "{ " + ", ".join(ips) + " }"]
        if self.dry_run:
            print("[dry-run] " + " ".join(cmd), flush=True)
        else:
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"[nft error] {proc.stderr.strip()}", file=sys.stderr, flush=True)
                return []
        return ips

    def block_inbound(self, source_ips: Iterable[str], limit: int) -> list:
        candidates = [ip for ip in source_ips if ip not in self.protected_ips]
        return self._add("blocked_in", candidates[:limit])

    def quarantine(self, device_ip: str) -> list:
        return self._add("quarantined", [device_ip])


class BidirectionalGateway:
    """Routes packets into per-direction windows and applies Algorithm 1."""

    def __init__(
        self,
        device_ip: str,
        pipelines: dict,
        enforcer: NftEnforcer,
        max_block_ips: int = 1024,
        log_file=None,
    ):
        self.device_ip = device_ip
        self.pipelines = pipelines
        self.enforcer = enforcer
        self.max_block_ips = max_block_ips
        self.log_file = log_file
        self.extractors = {d: FeatureExtractor(d) for d in pipelines}
        self.stats = {d: {"windows": 0, "blocked": 0} for d in pipelines}

    def direction_of(self, pkt: PacketRecord) -> Optional[str]:
        if pkt.dst_ip == self.device_ip:
            return "inbound"
        if pkt.src_ip == self.device_ip:
            return "outbound"
        return None

    def on_packet(self, pkt: PacketRecord) -> None:
        direction = self.direction_of(pkt)
        if direction is None or direction not in self.extractors:
            return
        extractor = self.extractors[direction]
        row = extractor.process(pkt)
        if row is not None:
            self.on_window(direction, row, extractor.last_closed_window.source_ips())

    def flush(self) -> None:
        for direction, extractor in self.extractors.items():
            row = extractor.flush()
            if row is not None:
                self.on_window(direction, row, extractor.last_closed_window.source_ips())

    def on_window(self, direction: str, features: dict, source_ips: set) -> None:
        result = self.pipelines[direction].decide(features)
        self.stats[direction]["windows"] += 1

        enforced = []
        if result.decision == FinalDecision.BLOCK:
            self.stats[direction]["blocked"] += 1
            if direction == "inbound":
                enforced = self.enforcer.block_inbound(sorted(source_ips), self.max_block_ips)
            else:
                enforced = self.enforcer.quarantine(self.device_ip)

        record = {
            "ts": round(time.time(), 3),
            "direction": direction,
            "decision": result.decision.value,
            "rf": bool(result.rf_verdict),
            "p_attack": round(result.model_probability or 0.0, 4),
            "rules": list(result.rule_result.triggered_rules),
            "guard_veto": bool(result.guard_result.vetoed),
            "enforced": enforced,
            "features": features,
        }
        if result.decision == FinalDecision.BLOCK:
            print(
                f"[BLOCK] {direction:8s} p={record['p_attack']:.2f} rules={record['rules']} "
                f"enforced={len(enforced)} ip(s)",
                flush=True,
            )
        if self.log_file is not None:
            self.log_file.write(json.dumps(record) + "\n")
            self.log_file.flush()


def run_live(args, pipelines: dict) -> None:
    try:
        from scapy.all import IP, TCP, sniff  # type: ignore
    except ImportError as exc:
        raise SystemExit("scapy is required for live capture: pip install scapy") from exc

    if not args.dry_run and os.geteuid() != 0:
        raise SystemExit("Live enforcement needs root (packet capture + nft). Use sudo, or --dry-run.")

    log_file = open(args.log, "a", encoding="utf-8") if args.log else None
    enforcer = NftEnforcer(dry_run=args.dry_run, protected_ips=[args.device_ip, *args.allow])
    gateway = BidirectionalGateway(args.device_ip, pipelines, enforcer, args.max_block_ips, log_file)

    def handle(pkt) -> None:
        if IP not in pkt:
            return
        ip = pkt[IP]
        gateway.on_packet(
            PacketRecord(
                timestamp=float(pkt.time),
                size_bytes=len(pkt),
                src_ip=ip.src,
                dst_ip=ip.dst,
                is_syn=bool(TCP in pkt and pkt[TCP].flags & 0x02),
            )
        )

    print(
        f"[*] Gateway running on {args.iface}, protecting {args.device_ip} "
        f"({'dry-run' if args.dry_run else 'enforcing'}). Ctrl+C to stop.",
        flush=True,
    )
    # Treat SIGTERM (e.g. `systemctl stop`) like Ctrl+C so the last window is
    # still evaluated and the summary is printed.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    bpf = f"ip host {args.device_ip}"
    try:
        try:
            # Kernel-side BPF filter: only packets to/from the device reach Python.
            sniff(iface=args.iface, filter=bpf, prn=handle, store=False)
        except Exception as exc:  # scapy raises Scapy_Exception/OSError/ImportError here
            if "pcap" not in str(exc).lower() and "filter" not in str(exc).lower():
                raise
            # Compiling a BPF filter needs libpcap/tcpdump. Without it, capture
            # everything; on_packet() already ignores traffic not involving the device.
            print("[!] libpcap not found (sudo apt install libpcap0.8); capturing without a BPF filter.", flush=True)
            sniff(iface=args.iface, prn=handle, store=False)
    except KeyboardInterrupt:
        pass
    finally:
        gateway.flush()
        for direction, s in gateway.stats.items():
            print(f"[*] {direction}: {s['windows']} windows, {s['blocked']} blocked", flush=True)
        if log_file is not None:
            log_file.close()


def run_replay(args, pipeline: DetectionPipeline) -> dict:
    """Apply Eq. 4 to every row of a feature CSV and summarise the decisions."""
    import pandas as pd

    df = pd.read_csv(args.replay)
    decisions = pipeline.decide_batch(df)
    df = df.assign(rf=decisions["rf"], rules=decisions["rules"], guard=decisions["guard"], block=decisions["block"])

    summary = {"rows": int(len(df)), "blocked": int(df["block"].sum())}
    if "label" in df.columns:
        attack = df["label"] == 1
        normal = ~attack
        summary["tpr"] = float(df.loc[attack, "block"].mean()) if attack.any() else None
        summary["fpr"] = float(df.loc[normal, "block"].mean()) if normal.any() else None

    group = "source_file" if "source_file" in df.columns else None
    print(f"Replay: {args.replay} (direction={pipeline.direction})")
    if group:
        table = df.groupby(group).agg(
            rows=("block", "size"), block_rate=("block", "mean"), rf=("rf", "mean"),
            rules=("rules", "mean"), guard_veto=("guard", "mean"),
        )
        print(table.round(4).to_string())
    print(json.dumps(summary, indent=2))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Bidirectional IoT security gateway (Algorithm 1).")
    p.add_argument("--iface", help="Bridge interface to capture on (live mode), e.g. br0")
    p.add_argument("--device-ip", help="IP of the protected IoT device (MY_IP in the paper)")
    p.add_argument("--allow", nargs="*", default=[], help="IPs that must never be blocked (e.g. upstream router)")
    p.add_argument("--direction", choices=["inbound", "outbound", "both"], default="both")
    p.add_argument("--inbound-model", default=DEFAULT_MODELS["inbound"])
    p.add_argument("--outbound-model", default=DEFAULT_MODELS["outbound"])
    p.add_argument("--max-block-ips", type=int, default=1024, help="Max source IPs added to blocked_in per window")
    p.add_argument("--dry-run", action="store_true", help="Print nft commands instead of running them")
    p.add_argument("--log", help="Append one JSON line per window to this file")
    p.add_argument("--replay", help="Feature CSV to evaluate offline instead of live capture")
    return p


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    models = {"inbound": args.inbound_model, "outbound": args.outbound_model}

    if args.replay:
        if args.direction == "both":
            raise SystemExit("--replay needs --direction inbound or --direction outbound")
        pipeline = load_pipeline_from_files(models[args.direction], args.direction, FEATURES[args.direction])
        run_replay(args, pipeline)
        return

    if not args.iface or not args.device_ip:
        raise SystemExit("Live mode needs --iface and --device-ip (or use --replay CSV).")
    directions = ["inbound", "outbound"] if args.direction == "both" else [args.direction]
    pipelines = {d: load_pipeline_from_files(models[d], d, FEATURES[d]) for d in directions}
    run_live(args, pipelines)


if __name__ == "__main__":
    main()
