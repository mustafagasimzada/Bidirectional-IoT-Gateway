"""
src/detection — combined rule-based + ML intrusion detection logic
(Eq. 2-4, Algorithm 1, Figure 2 in the paper).

Exposes:
  - rule_engine: deterministic rule predicate R_delta(x) (Eq. 2, Figure 2)
  - guard: large-payload guard G_delta(x) (Eq. 3)
  - pipeline: combined decision D_delta(x) = (RF v R) ^ not G (Eq. 4 / Algorithm 1)
"""

from .rule_engine import RuleResult, RuleThresholds, RuleVerdict, evaluate as evaluate_rules
from .guard import GuardResult, GuardThresholds, evaluate as evaluate_guard
from .pipeline import DetectionPipeline, FinalDecision, PipelineResult, load_pipeline_from_files

__all__ = [
    "RuleResult",
    "RuleThresholds",
    "RuleVerdict",
    "evaluate_rules",
    "GuardResult",
    "GuardThresholds",
    "evaluate_guard",
    "DetectionPipeline",
    "FinalDecision",
    "PipelineResult",
    "load_pipeline_from_files",
]
