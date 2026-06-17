"""
src/detection/rule_engine.py

Threshold-based rule engine for the bidirectional IoT gateway
(implements the decision logic shown in Figure 2 of the paper).

The rule engine is the *fast path* of the detection pipeline: it makes an
immediate ALLOW/BLOCK decision from cheap, interpretable thresholds on the
7-feature window (see data/live/DATA_DICTIONARY.md), without needing a
model inference call. It is designed to catch the loud, high-confidence
attack patterns (floods, scans) cheaply, leaving subtler cases to the
Random Forest classifier in src/models/train_rf.py and the large-payload
guard in src/detection/guard.py. The three signals are combined into a
final decision in src/detection/pipeline.py (Eq. 4 / Algorithm 1).

Threshold provenance
---------------------
Default thresholds below are not arbitrary: they were derived from the
empirical feature distributions of the live dataset in data/live/ (see
the analysis embedded in this module's docstring history / experiments
notebooks). Specifically:

  - SYN_RATIO_THRESHOLD = 0.5
        Normal traffic in both inbound.csv and outbound.csv has
        syn_ratio_1s == 0.0 for every single window (std = 0). Attack
        traffic is bimodal at 0.0 (UDP-style floods) and 1.0 (SYN-style
        floods), so 0.5 cleanly separates "majority-SYN" windows from
        everything else without any risk of false-triggering on benign
        traffic.

  - PACKET_RATE_THRESHOLD_INBOUND = 850
        The maximum packet_rate_1s observed for *normal* inbound traffic
        across all device captures is 850 pkt/s (camera streaming peak).
        Attack traffic starts at the 25th percentile of ~1024 pkt/s, well
        clear of this ceiling.

  - PACKET_RATE_THRESHOLD_OUTBOUND = 350
        Mirrors the same logic for outbound traffic: normal outbound
        traffic tops out at 350 pkt/s; attack traffic is bimodal but a
        meaningful fraction already exceeds this rate.

  - DIVERSITY_THRESHOLD = 5
        Normal traffic almost always touches a single peer IP per window
        (median 1, max 2). Scan/flood-style attacks fan out across many
        distinct IPs per window. A threshold of 5 distinct IPs in a
        single 1-second window is already far outside any benign
        behavior observed in the dataset.

These are intentionally configurable (not hard-coded magic numbers
buried in logic) so they can be re-tuned per deployment without touching
the decision logic itself, and so the ablation study in
experiments/ablation.py can sweep them.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class RuleVerdict(Enum):
    ALLOW = "allow"
    BLOCK = "block"
    UNCERTAIN = "uncertain"  # no rule fired decisively; defer to ML model


@dataclass(frozen=True)
class RuleThresholds:
    """
    Tunable thresholds for the rule engine. Separate inbound/outbound
    packet-rate ceilings are kept because the two directions have
    different normal-traffic baselines (see module docstring).
    """

    syn_ratio_threshold: float = 0.5
    packet_rate_threshold_inbound: float = 850.0
    packet_rate_threshold_outbound: float = 350.0
    diversity_threshold: int = 5


@dataclass(frozen=True)
class RuleResult:
    verdict: RuleVerdict
    reason: str
    triggered_rules: tuple


# Default, dataset-derived thresholds (see module docstring for provenance).
DEFAULT_THRESHOLDS = RuleThresholds()


def _packet_rate_threshold(direction: str, thresholds: RuleThresholds) -> float:
    if direction == "inbound":
        return thresholds.packet_rate_threshold_inbound
    if direction == "outbound":
        return thresholds.packet_rate_threshold_outbound
    raise ValueError("direction must be 'inbound' or 'outbound'")


def evaluate(
    features: dict,
    direction: str,
    thresholds: Optional[RuleThresholds] = None,
) -> RuleResult:
    """
    Apply the Figure-2 rule cascade to a single 1-second feature window.

    Parameters
    ----------
    features : dict
        A feature row as produced by src/features/extractor.py, containing
        at minimum: packet_rate_1s, syn_ratio_1s, and either
        unique_src_ips_1s (inbound) or unique_dst_ips_1s (outbound).
    direction : str
        "inbound" or "outbound".
    thresholds : RuleThresholds, optional
        Override the default thresholds (useful for the ablation study
        and per-deployment tuning).

    Returns
    -------
    RuleResult
        verdict is BLOCK if any rule fires with high confidence, ALLOW if
        the window is unambiguously benign (very low packet rate and no
        SYN activity), or UNCERTAIN if neither extreme is reached -- in
        which case the combined pipeline (Eq. 4) should consult the
        Random Forest model and the large-payload guard before deciding.
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    diversity_key = "unique_src_ips_1s" if direction == "inbound" else "unique_dst_ips_1s"

    packet_rate = float(features.get("packet_rate_1s", 0.0))
    syn_ratio = float(features.get("syn_ratio_1s", 0.0))
    diversity = float(features.get(diversity_key, 0.0))

    rate_threshold = _packet_rate_threshold(direction, thresholds)

    triggered = []

    # Rule 1: SYN-flood signature -- majority of packets in the window
    # carry the SYN flag, combined with an elevated packet rate.
    if syn_ratio >= thresholds.syn_ratio_threshold and packet_rate >= rate_threshold:
        triggered.append("syn_flood_signature")

    # Rule 2: volumetric flood -- packet rate alone exceeds the
    # dataset-derived ceiling for benign traffic in this direction,
    # regardless of SYN ratio (covers UDP-style floods).
    if packet_rate >= rate_threshold:
        triggered.append("volumetric_flood")

    # Rule 3: scan / fan-out signature -- a single window touches an
    # unusually large number of distinct peer IPs (port/host scanning,
    # or botnet-style outbound fan-out).
    if diversity >= thresholds.diversity_threshold:
        triggered.append("ip_diversity_scan")

    if triggered:
        return RuleResult(
            verdict=RuleVerdict.BLOCK,
            reason="; ".join(triggered),
            triggered_rules=tuple(triggered),
        )

    # Confident ALLOW: very low rate and zero SYN activity -- clearly
    # within the observed benign envelope. Anything in between (e.g.
    # moderate rate, no SYN, low diversity) is left UNCERTAIN rather than
    # forced to ALLOW, so the ML model gets a chance to catch subtler
    # attacks that don't trip the blunt rule thresholds.
    if packet_rate < (rate_threshold * 0.1) and syn_ratio == 0.0 and diversity < thresholds.diversity_threshold:
        return RuleResult(verdict=RuleVerdict.ALLOW, reason="low_rate_benign_profile", triggered_rules=())

    return RuleResult(verdict=RuleVerdict.UNCERTAIN, reason="no_rule_fired", triggered_rules=())
