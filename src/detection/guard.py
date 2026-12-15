"""
src/detection/guard.py

Large-payload guard (implements G_delta(x) of Eq. 3 in the paper:
"Bidirectional Edge-Based IoT Security Gateway: Simultaneous Inbound
DDoS Protection and Outbound Botnet Detection on Raspberry Pi 4",
Gasimzada & Badalov, ICIT '26).

Eq. 3:
    G_delta(x) = (s_bar >= 1000) ^ (rho < 0.10) ^ (u <= 2)

Where:
    s_bar = avg_packet_size_1s
    rho   = syn_ratio_1s
    u     = unique_src_ips_1s (inbound) or unique_dst_ips_1s (outbound)

Role and soundness argument (Section 5.3)
---------------------------------------------
The guard is the final veto in the combined decision D_delta(x) =
(RF_delta(x) v R_delta(x)) ^ not G_delta(x) (Eq. 4): it fires only on
windows that look like legitimate high-bitrate streaming -- large
packets, a negligible SYN ratio, and very few distinct peers (e.g. a
camera or doorbell talking to one server). Concretely, this is what
removes the Random Forest's residual false positive on the ~764 pkt/s,
1,438 B 4K camera stream (Table 12: RF-only incurs a 0.4% FPR with a
4K-camera false positive; the combined system + guard restores 0% FPR
without losing recall).

The guard is sound by construction: because every attack payload
observed in this work satisfies avg_packet_size_1s <= 60 B, no attack
window can simultaneously satisfy s_bar >= 1000, so G_delta(x) can only
flip a false positive to a negative -- it can never mask a real flood.
Formally (paper, Section 5.3):

    TPR(D_delta) = TPR(RF_delta v R_delta)
    FPR(D_delta) <= FPR(RF_delta v R_delta)

This is exactly the behaviour quantified in the ablation study
(experiments/ablation.py, Table 12 / Figure 5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class GuardThresholds:
    """Tunable thresholds for G_delta(x) (Eq. 3). Defaults match the paper."""

    min_avg_packet_size: float = 1000.0  # s_bar >= 1000
    max_syn_ratio: float = 0.10  # rho < 0.10
    max_unique_ips: float = 2.0  # u <= 2


DEFAULT_GUARD_THRESHOLDS = GuardThresholds()


@dataclass(frozen=True)
class GuardResult:
    vetoed: bool  # True if G_delta(x) fired (window looks like legitimate streaming)
    reason: str


def evaluate(
    features: dict,
    direction: str,
    thresholds: Optional[GuardThresholds] = None,
) -> GuardResult:
    """
    Apply the Eq. 3 large-payload guard to a single 1-second feature
    window.

    Parameters
    ----------
    features : dict
        A feature row as produced by src/features/extractor.py,
        containing at minimum: avg_packet_size_1s, syn_ratio_1s, and
        either unique_src_ips_1s (inbound) or unique_dst_ips_1s
        (outbound).
    direction : str
        "inbound" or "outbound".
    thresholds : GuardThresholds, optional
        Override the paper-default thresholds.

    Returns
    -------
    GuardResult
        vetoed is True if G_delta(x) evaluates to true, i.e. the
        window matches the legitimate-high-bitrate-streaming profile
        and any BLOCK verdict from the rule engine / RF model should
        be overridden to ALLOW (see src/detection/pipeline.py, Eq. 4).
    """
    if thresholds is None:
        thresholds = DEFAULT_GUARD_THRESHOLDS

    diversity_key = "unique_src_ips_1s" if direction == "inbound" else "unique_dst_ips_1s"

    avg_packet_size = float(features.get("avg_packet_size_1s", 0.0))
    syn_ratio = float(features.get("syn_ratio_1s", 0.0))
    unique_ips = float(features.get(diversity_key, 0.0))

    vetoed = (
        avg_packet_size >= thresholds.min_avg_packet_size
        and syn_ratio < thresholds.max_syn_ratio
        and unique_ips <= thresholds.max_unique_ips
    )

    if vetoed:
        return GuardResult(
            vetoed=True,
            reason=(
                f"legitimate_streaming_profile "
                f"(avg_packet_size_1s={avg_packet_size:.1f} >= {thresholds.min_avg_packet_size}, "
                f"syn_ratio_1s={syn_ratio:.3f} < {thresholds.max_syn_ratio}, "
                f"{diversity_key}={unique_ips:.0f} <= {thresholds.max_unique_ips})"
            ),
        )

    return GuardResult(vetoed=False, reason="guard_not_triggered")


def evaluate_frame(frame, direction: str, thresholds: Optional[GuardThresholds] = None):
    """
    Vectorised Eq. 3 over many windows at once. Returns a boolean pandas
    Series: True where the guard G_delta(x) fires (veto). Row-for-row
    identical to calling `evaluate` on each row.
    """
    if thresholds is None:
        thresholds = DEFAULT_GUARD_THRESHOLDS

    diversity_key = "unique_src_ips_1s" if direction == "inbound" else "unique_dst_ips_1s"
    return (
        (frame["avg_packet_size_1s"].astype(float) >= thresholds.min_avg_packet_size)
        & (frame["syn_ratio_1s"].astype(float) < thresholds.max_syn_ratio)
        & (frame[diversity_key].astype(float) <= thresholds.max_unique_ips)
    )
