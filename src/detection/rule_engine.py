"""
src/detection/rule_engine.py

Deterministic threshold-based rule engine (implements the rule predicate
R_delta(x) of Eq. 2, and the logic shown in Figure 2, in the paper:
"Bidirectional Edge-Based IoT Security Gateway: Simultaneous Inbound
DDoS Protection and Outbound Botnet Detection on Raspberry Pi 4",
Gasimzada & Badalov, ICIT '26).

Role in the pipeline
---------------------
The rule engine is not a fallback for when the Random Forest is
unavailable: per Eq. 4, its verdict is UNIONED with the RF verdict
(D = (RF v R) ^ not G), so it adds deterministic coverage alongside the
classifier rather than only being consulted when the classifier is
uncertain. In particular, it is the component that deterministically
catches randomised-source floods via the unique-IP clause, a pattern
the inbound Random Forest underweights (Table 10: unique_src_ips_1s
importance is only 0.01%, because the rule engine is relied upon to
handle this case).

Eq. 2 (paper):
    R_delta(x) = (u >= u_delta)
                 v (r >= r_delta ^ s_bar <= 300)
                 v (c >= 50 ^ rho >= 0.70)

    with (u_in, r_in) = (20, 300) inbound,
         (u_out, r_out) = (inf, 500) outbound
         (the unique-source clause is inbound-only, since the unique-IP
         feature there is unique_src_ips_1s; outbound relies on
         unique_dst_ips_1s for victim-scan detection instead, which is
         not gated through this same clause -- see Section 5.3).

Where:
    u     = unique_src_ips_1s (inbound) or unique_dst_ips_1s (outbound)
    r     = packet_rate_1s
    s_bar = avg_packet_size_1s
    c     = packet_count_1s
    rho   = syn_ratio_1s

Threshold provenance (Section 5.3, "Threshold justification")
----------------------------------------------------------------
- Volumetric rate thresholds (300 inbound, 500 outbound) and the
  unique-source threshold (20) were set from the observed training
  distributions: legitimate flows used <= 1 source IP, while
  randomised-source floods exceeded 400 distinct sources per second,
  so 20 sits in a wide empty margin between the two.
- The small-packet gate (<= 300 B) reflects that all attack payloads
  observed were <= 60 B, so the volumetric rules fire only on
  small-and-fast traffic, never on legitimate high-bitrate streaming
  (e.g. the ~764 pkt/s, 1,438 B 4K camera).
- The SYN-flood clause (packet_count_1s >= 50 and syn_ratio_1s >= 0.70)
  catches majority-SYN windows once enough packets have been observed
  to make the ratio statistically meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class RuleVerdict(Enum):
    ALLOW = "allow"
    BLOCK = "block"


@dataclass(frozen=True)
class RuleThresholds:
    """
    Tunable thresholds for the rule predicate R_delta(x) (Eq. 2).
    Defaults are exactly the values reported in the paper (Section 5.3).
    """

    # Volumetric rate thresholds (packets/sec), direction-specific.
    rate_threshold_inbound: float = 300.0
    rate_threshold_outbound: float = 500.0

    # Small-packet gate (bytes): volumetric rules only fire when the
    # mean packet size is at or below this ceiling.
    small_packet_gate: float = 300.0

    # Unique-source-IP threshold (inbound only; Eq. 2's u >= u_delta
    # clause). Outbound's u_delta is infinity, i.e. this clause never
    # fires outbound -- victim scanning there is instead reflected in
    # the RF model's use of unique_dst_ips_1s (Table 11), not in this
    # rule clause.
    unique_src_threshold_inbound: float = 20.0

    # SYN-flood clause: packet_count_1s >= packet_count_gate AND
    # syn_ratio_1s >= syn_ratio_threshold.
    packet_count_gate: float = 50.0
    syn_ratio_threshold: float = 0.70


@dataclass(frozen=True)
class RuleResult:
    verdict: RuleVerdict
    reason: str
    triggered_rules: tuple


DEFAULT_THRESHOLDS = RuleThresholds()


def _rate_threshold(direction: str, thresholds: RuleThresholds) -> float:
    if direction == "inbound":
        return thresholds.rate_threshold_inbound
    if direction == "outbound":
        return thresholds.rate_threshold_outbound
    raise ValueError("direction must be 'inbound' or 'outbound'")


def evaluate(
    features: dict,
    direction: str,
    thresholds: Optional[RuleThresholds] = None,
) -> RuleResult:
    """
    Apply the Eq. 2 rule predicate R_delta(x) to a single 1-second
    feature window.

    Parameters
    ----------
    features : dict
        A feature row as produced by src/features/extractor.py,
        containing at minimum: packet_count_1s, packet_rate_1s,
        avg_packet_size_1s, syn_ratio_1s, and (inbound only)
        unique_src_ips_1s.
    direction : str
        "inbound" or "outbound".
    thresholds : RuleThresholds, optional
        Override the paper-default thresholds (used by
        experiments/ablation.py for sensitivity sweeps).

    Returns
    -------
    RuleResult
        verdict is BLOCK if R_delta(x) evaluates to true (any of the
        three Eq. 2 disjuncts fires), otherwise ALLOW. Note this is a
        standalone rule-engine verdict; the combined system also
        unions this with the RF verdict and applies the guard veto
        (see src/detection/pipeline.py, Eq. 4).
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    packet_count = float(features.get("packet_count_1s", 0.0))
    packet_rate = float(features.get("packet_rate_1s", 0.0))
    avg_packet_size = float(features.get("avg_packet_size_1s", 0.0))
    syn_ratio = float(features.get("syn_ratio_1s", 0.0))

    rate_threshold = _rate_threshold(direction, thresholds)

    triggered = []

    # Disjunct 1: u >= u_delta (unique-source clause, inbound-only;
    # outbound's u_delta = infinity so this clause never fires there).
    if direction == "inbound":
        unique_src = float(features.get("unique_src_ips_1s", 0.0))
        if unique_src >= thresholds.unique_src_threshold_inbound:
            triggered.append("rand_source_flood")

    # Disjunct 2: r >= r_delta AND s_bar <= 300 (volumetric flood,
    # gated by the small-packet condition so high-bitrate legitimate
    # video is never flagged by rate alone).
    if packet_rate >= rate_threshold and avg_packet_size <= thresholds.small_packet_gate:
        triggered.append("volumetric_small_packet_flood")

    # Disjunct 3: c >= 50 AND rho >= 0.70 (SYN flood).
    if packet_count >= thresholds.packet_count_gate and syn_ratio >= thresholds.syn_ratio_threshold:
        triggered.append("syn_flood")

    if triggered:
        return RuleResult(
            verdict=RuleVerdict.BLOCK,
            reason="; ".join(triggered),
            triggered_rules=tuple(triggered),
        )

    return RuleResult(verdict=RuleVerdict.ALLOW, reason="no_rule_fired", triggered_rules=())


def evaluate_frame(frame, direction: str, thresholds: Optional[RuleThresholds] = None):
    """
    Vectorised Eq. 2 over many windows at once.

    `frame` is a pandas DataFrame of feature rows (same columns as
    `evaluate`). Returns a boolean pandas Series: True where R_delta(x)
    fires. Row-for-row identical to calling `evaluate` on each row; used by
    experiments/ablation.py and src/gateway.py --replay so that evaluating
    tens of thousands of windows takes milliseconds instead of minutes.
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    rate_threshold = _rate_threshold(direction, thresholds)
    count = frame["packet_count_1s"].astype(float)
    rate = frame["packet_rate_1s"].astype(float)
    size = frame["avg_packet_size_1s"].astype(float)
    syn = frame["syn_ratio_1s"].astype(float)

    fired = (rate >= rate_threshold) & (size <= thresholds.small_packet_gate)
    fired |= (count >= thresholds.packet_count_gate) & (syn >= thresholds.syn_ratio_threshold)
    if direction == "inbound":
        fired |= frame["unique_src_ips_1s"].astype(float) >= thresholds.unique_src_threshold_inbound
    return fired
