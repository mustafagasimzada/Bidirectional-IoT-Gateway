"""
src/detection/pipeline.py

Combined bidirectional decision pipeline (implements Algorithm 1 and
Eq. 4 in the paper: "Bidirectional Edge-Based IoT Security Gateway:
Simultaneous Inbound DDoS Protection and Outbound Botnet Detection on
Raspberry Pi 4", Gasimzada & Badalov, ICIT '26).

Eq. 4 (combined, guarded decision):

    D_delta(x) = (RF_delta(x) v R_delta(x)) ^ not G_delta(x)

i.e. the final verdict is the UNION of the Random Forest verdict and
the deterministic rule predicate (Eq. 2), vetoed by the large-payload
guard (Eq. 3). This is a union, not a fallback chain: both the RF model
and the rule engine are always evaluated, and either one alone is
sufficient to trigger a BLOCK candidate, which the guard can then only
suppress (never escalate). The soundness argument (Section 5.3) is
that every observed attack window has avg_packet_size_1s <= 60 B, so
the guard can never fire on a true attack -- it can only remove false
positives on legitimate high-bitrate streaming.

Algorithm 1 (paper):

    Require: packet window W, direction delta, model RF_delta
    1: x <- ExtractFeatures(W)                  # O(N), Eq. 1
    2: hit <- RF_delta(x) v R_delta(x)           # O(T*d) inference
    3: if hit and not G_delta(x) then
    4:     if delta == in:
    5:         nftAdd(blocked_in, src(W))        # O(1) kernel
    6:     else:
    7:         nftAdd(quarantined, MY_IP)        # O(1) kernel
    8:     end if
    9: end if

This module implements steps 1-3 (the decision). Steps 4-8
(enforcement) are implemented in src/gateway.py, which adds offending
IPs to the nftables sets created by src/enforcement/nftables_setup.sh.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Optional

from .guard import GuardResult, GuardThresholds, evaluate as evaluate_guard
from .guard import evaluate_frame as evaluate_guard_frame
from .rule_engine import RuleResult, RuleThresholds, RuleVerdict, evaluate as evaluate_rules
from .rule_engine import evaluate_frame as evaluate_rules_frame


class FinalDecision(Enum):
    ALLOW = "allow"
    BLOCK = "block"


@dataclass(frozen=True)
class PipelineResult:
    decision: FinalDecision
    rf_verdict: bool  # RF_delta(x)
    rule_result: RuleResult  # R_delta(x), plus the triggered-rule reason
    guard_result: GuardResult  # G_delta(x), plus the veto reason
    model_probability: Optional[float] = None  # P(attack), when the RF model is evaluated


class DetectionPipeline:
    """
    Wraps a trained per-direction Random Forest model (joblib-loaded)
    together with the rule engine and guard to produce the combined
    decision D_delta(x) (Eq. 4) for a single 1-second feature window.
    """

    def __init__(
        self,
        model,
        direction: str,
        feature_order: Iterable[str],
        rule_thresholds: Optional[RuleThresholds] = None,
        guard_thresholds: Optional[GuardThresholds] = None,
        rf_block_threshold: float = 0.5,
    ):
        """
        Parameters
        ----------
        model : a fitted scikit-learn-compatible classifier with
            predict_proba, e.g. loaded via:
                import joblib
                model = joblib.load("models/random_forest_inbound_live.joblib")
        direction : "inbound" or "outbound"
        feature_order : the exact ordered list of feature column names
            the model was trained on (must match training-time column
            order).
        rule_thresholds : optional override for RuleThresholds (Eq. 2).
        guard_thresholds : optional override for GuardThresholds (Eq. 3).
        rf_block_threshold : probability threshold above which the RF
            model's vote is treated as RF_delta(x) = 1 (default 0.5).
        """
        if direction not in ("inbound", "outbound"):
            raise ValueError("direction must be 'inbound' or 'outbound'")

        self.model = model
        self.direction = direction
        self.feature_order = list(feature_order)
        self.rule_thresholds = rule_thresholds
        self.guard_thresholds = guard_thresholds
        self.rf_block_threshold = rf_block_threshold

    def _run_model(self, features: dict) -> float:
        """Return P(attack) from the Random Forest model for this window."""
        import pandas as pd

        row = pd.DataFrame([{col: features[col] for col in self.feature_order}])
        proba = self.model.predict_proba(row)[0]
        # Convention: class index 1 is "attack" (see DATA_DICTIONARY.md label semantics).
        return float(proba[1])

    def decide(self, features: dict) -> PipelineResult:
        """
        Produce the combined decision D_delta(x) (Eq. 4) for one
        1-second window.

        Parameters
        ----------
        features : dict
            A feature row as produced by src/features/extractor.py.
        """
        attack_probability = self._run_model(features)
        rf_verdict = attack_probability >= self.rf_block_threshold

        rule_result = evaluate_rules(features, self.direction, self.rule_thresholds)
        guard_result = evaluate_guard(features, self.direction, self.guard_thresholds)

        # hit = RF_delta(x) v R_delta(x)
        hit = rf_verdict or (rule_result.verdict == RuleVerdict.BLOCK)

        # D_delta(x) = hit ^ not G_delta(x)
        final_block = hit and not guard_result.vetoed

        return PipelineResult(
            decision=FinalDecision.BLOCK if final_block else FinalDecision.ALLOW,
            rf_verdict=rf_verdict,
            rule_result=rule_result,
            guard_result=guard_result,
            model_probability=attack_probability,
        )

    def decide_batch(self, frame):
        """
        Vectorised Eq. 4 for many windows at once.

        Parameters
        ----------
        frame : pandas.DataFrame with (at least) the model's feature columns.

        Returns
        -------
        pandas.DataFrame with boolean columns ``rf`` (RF_delta), ``rules``
        (R_delta), ``guard`` (G_delta) and ``block`` (D_delta), aligned with
        ``frame.index``. Row-for-row identical to calling ``decide`` on each
        row, but orders of magnitude faster for offline evaluation.
        """
        import pandas as pd

        proba = self.model.predict_proba(frame[self.feature_order])[:, 1]
        rf = pd.Series(proba >= self.rf_block_threshold, index=frame.index)
        rules = evaluate_rules_frame(frame, self.direction, self.rule_thresholds)
        guard = evaluate_guard_frame(frame, self.direction, self.guard_thresholds)
        block = (rf | rules) & ~guard
        return pd.DataFrame({"rf": rf, "rules": rules, "guard": guard, "block": block, "p_attack": proba})


def load_pipeline_from_files(
    model_path: str,
    direction: str,
    feature_order: Iterable[str],
    **kwargs,
) -> DetectionPipeline:
    """
    Convenience loader: joblib-loads a trained model from disk and wraps
    it in a DetectionPipeline.

    Example
    -------
        from src.detection.pipeline import load_pipeline_from_files
        from src.features.extractor import FEATURE_COLUMNS_INBOUND

        pipeline = load_pipeline_from_files(
            "models/random_forest_inbound_live.joblib",
            direction="inbound",
            feature_order=FEATURE_COLUMNS_INBOUND,
        )
        result = pipeline.decide(feature_row)
    """
    import joblib

    model = joblib.load(model_path)
    return DetectionPipeline(model=model, direction=direction, feature_order=feature_order, **kwargs)
