"""
src/detection — combined rule-based + ML intrusion detection logic.

Exposes:
  - rule_engine: threshold-based fast-path detection (Figure 2)
  - guard: large-payload guard (Eq. 3)
  - pipeline: combined decision pipeline (Algorithm 1 / Eq. 4)
"""

from .rule_engine import RuleResult, RuleThresholds, RuleVerdict, evaluate
from .guard import GuardConfig, GuardResult, check_window, check_window_from_avg, check_packet
from .pipeline import DetectionPipeline, FinalDecision, PipelineResult, load_pipeline_from_files

__all__ = [
    "RuleResult",
    "RuleThresholds",
    "RuleVerdict",
    "evaluate",
    "GuardConfig",
    "GuardResult",
    "check_window",
    "check_window_from_avg",
    "check_packet",
    "DetectionPipeline",
    "FinalDecision",
    "PipelineResult",
    "load_pipeline_from_files",
]
