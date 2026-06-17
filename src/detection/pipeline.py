"""
src/detection/pipeline.py

Combined decision pipeline (implements Algorithm 1 / Eq. 4 in the paper).

This module ties together the three independent detection signals into a
single bidirectional enforcement decision per 1-second window:

  1. Rule engine (src/detection/rule_engine.py)
     Cheap, interpretable threshold rules. Can return a confident BLOCK
     or ALLOW, or UNCERTAIN if neither extreme is reached.

  2. Large-payload guard (src/detection/guard.py)
     Stateless per-packet size check. Can veto a window independently of
     the windowed statistics (catches single oversized packets that
     aggregate features might dilute).

  3. Random Forest classifier (src/models/train_rf.py)
     Learned model over the full 7-feature vector. Consulted whenever the
     rule engine is UNCERTAIN, since it can capture more nuanced patterns
     than fixed thresholds.

Eq. 4 (informal combined decision rule):

    decision(window) =
        BLOCK   if guard.blocked == True                         (guard veto)
        BLOCK   if rule_engine.verdict == BLOCK                   (confident rule hit)
        ALLOW   if rule_engine.verdict == ALLOW                   (confident rule pass)
        RF(window) otherwise                                      (defer to ML model)

This ordering reflects a deliberate design choice: the guard is checked
first because it represents a hard safety ceiling that should never be
overridden by a lower-confidence model vote; the rule engine is checked
next because a confident rule verdict is cheap and explainable; the ML
model is the fallback for the residual, harder-to-separate cases, which
is also where most of its added value over a pure rule-based system
shows up empirically (see experiments/ablation.py and
results/leave_one_device_out_results.csv for the rules-vs-RF-vs-combined
comparison).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Optional

from .rule_engine import RuleResult, RuleThresholds, RuleVerdict, evaluate as evaluate_rules
from .guard import GuardConfig, GuardResult, check_window, check_window_from_avg


class FinalDecision(Enum):
    ALLOW = "allow"
    BLOCK = "block"


@dataclass(frozen=True)
class PipelineResult:
    decision: FinalDecision
    source: str  # "guard", "rule_engine", or "random_forest"
    reason: str
    rule_result: RuleResult
    guard_result: GuardResult
    model_probability: Optional[float] = None  # P(attack), only set when the RF model is consulted


class DetectionPipeline:
    """
    Wraps a trained Random Forest model (joblib-loaded) together with the
    rule engine and guard to produce a single ALLOW/BLOCK decision per
    1-second feature window, per Algorithm 1.
    """

    def __init__(
        self,
        model,
        direction: str,
        feature_order: Iterable[str],
        rule_thresholds: Optional[RuleThresholds] = None,
        guard_config: Optional[GuardConfig] = None,
        rf_block_threshold: float = 0.5,
    ):
        """
        Parameters
        ----------
        model : a fitted scikit-learn-compatible classifier with
            predict_proba, e.g. loaded via:
                import joblib
                model = joblib.load("models/random_forest_outbound_v4_raw.joblib")
        direction : "inbound" or "outbound"
        feature_order : the exact ordered list of feature column names the
            model was trained on (must match training-time column order).
        rule_thresholds : optional override for RuleThresholds.
        guard_config : optional override for GuardConfig.
        rf_block_threshold : probability threshold above which the RF
            model's vote is treated as BLOCK (default 0.5).
        """
        if direction not in ("inbound", "outbound"):
            raise ValueError("direction must be 'inbound' or 'outbound'")

        self.model = model
        self.direction = direction
        self.feature_order = list(feature_order)
        self.rule_thresholds = rule_thresholds
        self.guard_config = guard_config
        self.rf_block_threshold = rf_block_threshold

    def _run_model(self, features: dict) -> float:
        """Return P(attack) from the Random Forest model for this window."""
        import pandas as pd

        row = pd.DataFrame([{col: features[col] for col in self.feature_order}])
        proba = self.model.predict_proba(row)[0]
        # Convention: class index 1 is "attack" (see DATA_DICTIONARY.md label semantics).
        return float(proba[1])

    def decide(
        self,
        features: dict,
        packet_sizes: Optional[Iterable[int]] = None,
    ) -> PipelineResult:
        """
        Produce a final ALLOW/BLOCK decision for one 1-second window.

        Parameters
        ----------
        features : dict
            A feature row as produced by src/features/extractor.py.
        packet_sizes : Iterable[int], optional
            Per-packet sizes observed in the window, for the large-payload
            guard. If not provided, the guard falls back to an
            average-based approximation using avg_packet_size_1s (less
            sensitive; see guard.check_window_from_avg).
        """
        # Step 1: guard veto (Eq. 3) -- highest priority, independent check.
        if packet_sizes is not None:
            guard_result = check_window(packet_sizes, self.guard_config)
        else:
            guard_result = check_window_from_avg(
                features.get("avg_packet_size_1s", 0.0), self.guard_config
            )

        rule_result = evaluate_rules(features, self.direction, self.rule_thresholds)

        if guard_result.blocked:
            return PipelineResult(
                decision=FinalDecision.BLOCK,
                source="guard",
                reason=guard_result.reason,
                rule_result=rule_result,
                guard_result=guard_result,
            )

        # Step 2: confident rule verdicts short-circuit the pipeline.
        if rule_result.verdict == RuleVerdict.BLOCK:
            return PipelineResult(
                decision=FinalDecision.BLOCK,
                source="rule_engine",
                reason=rule_result.reason,
                rule_result=rule_result,
                guard_result=guard_result,
            )

        if rule_result.verdict == RuleVerdict.ALLOW:
            return PipelineResult(
                decision=FinalDecision.ALLOW,
                source="rule_engine",
                reason=rule_result.reason,
                rule_result=rule_result,
                guard_result=guard_result,
            )

        # Step 3: rule engine is UNCERTAIN -- defer to the Random Forest model.
        attack_probability = self._run_model(features)
        decision = (
            FinalDecision.BLOCK if attack_probability >= self.rf_block_threshold else FinalDecision.ALLOW
        )

        return PipelineResult(
            decision=decision,
            source="random_forest",
            reason=f"rf_attack_probability={attack_probability:.4f} (threshold={self.rf_block_threshold})",
            rule_result=rule_result,
            guard_result=guard_result,
            model_probability=attack_probability,
        )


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
        from src.features.extractor import FEATURE_COLUMNS_OUTBOUND

        pipeline = load_pipeline_from_files(
            "models/random_forest_outbound_v4_raw.joblib",
            direction="outbound",
            feature_order=FEATURE_COLUMNS_OUTBOUND,
        )
        result = pipeline.decide(feature_row)
    """
    import joblib

    model = joblib.load(model_path)
    return DetectionPipeline(model=model, direction=direction, feature_order=feature_order, **kwargs)
