"""
src/detection/guard.py

Large-payload guard (implements Eq. 3 in the paper).

Motivation
----------
The rule engine (src/detection/rule_engine.py) and the Random Forest model
(src/models/train_rf.py) both operate on *windowed, aggregated* features
(packet_count_1s, packet_rate_1s, etc.). This is effective against
volumetric and behavioral attacks (floods, scans), but a single
oversized packet -- e.g. a crafted fragment used in amplification or
buffer-overflow-style attacks -- can slip through a 1-second aggregate
largely unnoticed if it is surrounded by otherwise normal traffic.

The guard is therefore a stateless, per-packet check that runs
independently of the windowing logic and can veto a window's decision
based on a single packet exceeding a safe size ceiling, regardless of
what the rule engine or the ML model conclude. It is intentionally the
simplest, cheapest component in the pipeline -- a single comparison --
so it can run inline on every packet without meaningfully affecting
gateway throughput.

Threshold provenance
---------------------
MAX_SAFE_PAYLOAD_BYTES defaults to 1500, the standard Ethernet MTU. This
is a protocol-derived ceiling rather than a value fit to the observed
dataset: the largest avg_packet_size_1s seen in either inbound.csv or
outbound.csv is 1442 bytes (an MTU-sized frame on a standard Ethernet
link), confirming that 1500 bytes is already a safe, non-overfit ceiling
for "this packet is unusually large" rather than a value that happens to
work only on this specific capture. Deployments using jumbo frames should
override this value accordingly (see GuardConfig).

Eq. 3 (informal): for each packet p in a window,
    guard_block(p) = 1 if size_bytes(p) > MAX_SAFE_PAYLOAD_BYTES else 0
A window is guard-flagged if any packet within it trips the guard.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional


# Standard Ethernet MTU. See module docstring for why this is not a
# dataset-fit value.
MAX_SAFE_PAYLOAD_BYTES = 1500


@dataclass(frozen=True)
class GuardConfig:
    max_safe_payload_bytes: int = MAX_SAFE_PAYLOAD_BYTES


@dataclass(frozen=True)
class GuardResult:
    blocked: bool
    offending_packet_count: int
    max_observed_size: int
    reason: str


def check_packet(size_bytes: int, config: Optional[GuardConfig] = None) -> bool:
    """
    Eq. 3 applied to a single packet. Returns True if the packet should
    be blocked on size grounds alone.
    """
    if config is None:
        config = GuardConfig()
    return size_bytes > config.max_safe_payload_bytes


def check_window(packet_sizes: Iterable[int], config: Optional[GuardConfig] = None) -> GuardResult:
    """
    Apply the guard across all packets observed in a 1-second window.

    Parameters
    ----------
    packet_sizes : Iterable[int]
        Per-packet sizes (bytes) observed during the window. This is a
        finer-grained signal than avg_packet_size_1s (which only reports
        the window's mean), since a single oversized packet can be
        averaged out by many small ones.
    config : GuardConfig, optional
        Override the default MTU-based ceiling.

    Returns
    -------
    GuardResult
        blocked is True if at least one packet in the window exceeded the
        safe payload ceiling.
    """
    if config is None:
        config = GuardConfig()

    sizes = list(packet_sizes)
    if not sizes:
        return GuardResult(
            blocked=False,
            offending_packet_count=0,
            max_observed_size=0,
            reason="empty_window",
        )

    offending = [s for s in sizes if s > config.max_safe_payload_bytes]
    max_size = max(sizes)

    if offending:
        return GuardResult(
            blocked=True,
            offending_packet_count=len(offending),
            max_observed_size=max_size,
            reason=f"{len(offending)} packet(s) exceeded {config.max_safe_payload_bytes} bytes "
            f"(max observed: {max_size} bytes)",
        )

    return GuardResult(
        blocked=False,
        offending_packet_count=0,
        max_observed_size=max_size,
        reason="all_packets_within_safe_size",
    )


def check_window_from_avg(avg_packet_size_1s: float, config: Optional[GuardConfig] = None) -> GuardResult:
    """
    Fallback path for when only the aggregated avg_packet_size_1s feature
    is available (e.g. when consuming pre-extracted CSV rows from
    data/live/ rather than raw per-packet captures).

    This is strictly less sensitive than check_window(), since an average
    cannot reveal a single oversized packet hidden among smaller ones --
    it is provided for convenience when re-scoring historical/offline
    feature rows, not as the primary enforcement path. Live deployments
    should prefer check_window() with true per-packet sizes.
    """
    if config is None:
        config = GuardConfig()

    blocked = avg_packet_size_1s > config.max_safe_payload_bytes
    return GuardResult(
        blocked=blocked,
        offending_packet_count=1 if blocked else 0,
        max_observed_size=int(avg_packet_size_1s),
        reason=(
            f"avg_packet_size_1s={avg_packet_size_1s:.1f} exceeded "
            f"{config.max_safe_payload_bytes} bytes (approximate, average-based check)"
            if blocked
            else "avg_packet_size_1s_within_safe_range"
        ),
    )
