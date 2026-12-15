"""Unit tests for Eq. 1-4 and Algorithm 1 (see the paper, Section 5)."""

import os

import numpy as np
import pandas as pd
import pytest

from src.detection import guard, rule_engine
from src.detection.pipeline import DetectionPipeline, FinalDecision
from src.features.extractor import (
    FEATURE_COLUMNS_INBOUND,
    FEATURE_COLUMNS_OUTBOUND,
    FeatureExtractor,
    PacketRecord,
)
from src.gateway import BidirectionalGateway, NftEnforcer

REPO = os.path.join(os.path.dirname(__file__), "..")


class ConstantModel:
    """Stand-in for a fitted RF: always returns the same P(attack)."""

    def __init__(self, p_attack: float):
        self.p = p_attack

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 1 - self.p), np.full(n, self.p)])


def window(**overrides):
    base = {
        "packet_count_1s": 10,
        "byte_count_1s": 1000,
        "avg_packet_size_1s": 100.0,
        "avg_interarrival_1s": 0.1,
        "packet_rate_1s": 10.0,
        "unique_src_ips_1s": 1,
        "unique_dst_ips_1s": 1,
        "syn_ratio_1s": 0.0,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------- Eq. 2
@pytest.mark.parametrize(
    "direction,features,expected",
    [
        ("inbound", window(), False),
        ("inbound", window(unique_src_ips_1s=20), True),  # u >= 20
        ("outbound", window(unique_dst_ips_1s=500), False),  # u_out = infinity
        ("inbound", window(packet_rate_1s=300, avg_packet_size_1s=60), True),  # r >= 300, s <= 300
        ("inbound", window(packet_rate_1s=764, avg_packet_size_1s=1438), False),  # 4K camera: size gate
        ("outbound", window(packet_rate_1s=400, avg_packet_size_1s=60), False),  # below r_out = 500
        ("outbound", window(packet_rate_1s=500, avg_packet_size_1s=60), True),
        ("inbound", window(packet_count_1s=50, syn_ratio_1s=0.70), True),  # SYN clause
        ("inbound", window(packet_count_1s=49, syn_ratio_1s=0.99), False),
    ],
)
def test_rule_predicate_eq2(direction, features, expected):
    verdict = rule_engine.evaluate(features, direction).verdict
    assert (verdict == rule_engine.RuleVerdict.BLOCK) is expected


# ---------------------------------------------------------------- Eq. 3
def test_guard_eq3_fires_only_on_large_low_syn_few_peers():
    stream = window(avg_packet_size_1s=1438, syn_ratio_1s=0.0, unique_src_ips_1s=1)
    assert guard.evaluate(stream, "inbound").vetoed
    assert not guard.evaluate({**stream, "syn_ratio_1s": 0.10}, "inbound").vetoed
    assert not guard.evaluate({**stream, "unique_src_ips_1s": 3}, "inbound").vetoed
    assert not guard.evaluate({**stream, "avg_packet_size_1s": 999}, "inbound").vetoed


# ---------------------------------------------------------------- Eq. 4
def test_combined_decision_is_guarded_union():
    flood = window(packet_rate_1s=900, avg_packet_size_1s=60, packet_count_1s=900, syn_ratio_1s=0.9)
    camera = window(packet_rate_1s=764, avg_packet_size_1s=1438, packet_count_1s=764)

    rf_says_attack = DetectionPipeline(ConstantModel(0.9), "inbound", FEATURE_COLUMNS_INBOUND)
    rf_says_normal = DetectionPipeline(ConstantModel(0.1), "inbound", FEATURE_COLUMNS_INBOUND)

    # Rules alone are enough to block a flood (union).
    assert rf_says_normal.decide(flood).decision == FinalDecision.BLOCK
    # The guard removes an RF false positive on the 4K camera (Table 12).
    assert rf_says_attack.decide(camera).decision == FinalDecision.ALLOW


def test_batch_decision_matches_per_window_decision():
    rng = np.random.default_rng(0)
    n = 400
    frame = pd.DataFrame(
        {
            "packet_count_1s": rng.integers(0, 1200, n),
            "byte_count_1s": rng.integers(0, 1_500_000, n),
            "avg_packet_size_1s": rng.choice([42, 60, 75, 201, 1033, 1438], n).astype(float),
            "avg_interarrival_1s": rng.random(n) / 100,
            "packet_rate_1s": rng.integers(0, 1300, n).astype(float),
            "unique_src_ips_1s": rng.choice([1, 2, 3, 25, 500], n),
            "syn_ratio_1s": rng.choice([0.0, 0.05, 0.5, 0.75, 1.0], n),
        }
    )

    class RandomModel:
        def predict_proba(self, X):
            p = (X["packet_rate_1s"].to_numpy() % 7) / 6.0
            return np.column_stack([1 - p, p])

    pipe = DetectionPipeline(RandomModel(), "inbound", FEATURE_COLUMNS_INBOUND)
    batch = pipe.decide_batch(frame)["block"].tolist()
    single = [pipe.decide(row).decision == FinalDecision.BLOCK for row in frame.to_dict("records")]
    assert batch == single


# ---------------------------------------------------------------- Eq. 1
def test_feature_extraction_eq1():
    ex = FeatureExtractor("inbound")
    pkts = [
        PacketRecord(timestamp=0.0, size_bytes=60, src_ip="1.1.1.1", dst_ip="10.0.0.2", is_syn=True),
        PacketRecord(timestamp=0.2, size_bytes=60, src_ip="1.1.1.2", dst_ip="10.0.0.2", is_syn=True),
        PacketRecord(timestamp=0.4, size_bytes=180, src_ip="1.1.1.2", dst_ip="10.0.0.2", is_syn=False),
    ]
    for p in pkts:
        assert ex.process(p) is None
    row = ex.flush()
    assert row["packet_count_1s"] == 3
    assert row["byte_count_1s"] == 300
    assert row["avg_packet_size_1s"] == pytest.approx(100.0)
    assert row["avg_interarrival_1s"] == pytest.approx(0.2)
    assert row["packet_rate_1s"] == pytest.approx(3.0)
    assert row["unique_src_ips_1s"] == 2
    assert row["syn_ratio_1s"] == pytest.approx(2 / 3, abs=1e-4)
    assert ex.last_closed_window.source_ips() == {"1.1.1.1", "1.1.1.2"}
    assert set(row) == set(FEATURE_COLUMNS_INBOUND)


def test_outbound_window_uses_destination_count():
    ex = FeatureExtractor("outbound")
    for i in range(5):
        ex.process(PacketRecord(i * 0.01, 54, "10.0.0.2", f"8.8.8.{i}", True))
    assert set(ex.flush()) == set(FEATURE_COLUMNS_OUTBOUND)


# ---------------------------------------------------------------- Algorithm 1
class RecordingEnforcer(NftEnforcer):
    def __init__(self, protected):
        super().__init__(dry_run=True, protected_ips=protected)
        self.calls = []

    def _add(self, set_name, ips):
        ips = sorted(set(ips))
        self.calls.append((set_name, ips))
        return ips


def _flood(gw, src_ips, dst, t0, n=600):
    for i in range(n):
        gw.on_packet(PacketRecord(t0 + i / n, 60, src_ips[i % len(src_ips)], dst, True))


def test_algorithm1_blocks_attackers_and_quarantines_device():
    device, router = "10.0.0.2", "10.0.0.1"
    pipes = {
        "inbound": DetectionPipeline(ConstantModel(0.0), "inbound", FEATURE_COLUMNS_INBOUND),
        "outbound": DetectionPipeline(ConstantModel(0.0), "outbound", FEATURE_COLUMNS_OUTBOUND),
    }
    enforcer = RecordingEnforcer([device, router])
    gw = BidirectionalGateway(device, pipes, enforcer)

    # Inbound SYN flood whose sources include a spoofed router address.
    _flood(gw, ["203.0.113.7", "203.0.113.8", router], device, t0=0.0)
    # Outbound flood from the device.
    for i in range(600):
        gw.on_packet(PacketRecord(1.0 + i / 600, 54, device, "198.51.100.4", True))
    gw.flush()

    assert ("blocked_in", ["203.0.113.7", "203.0.113.8"]) in enforcer.calls  # router never blocked
    assert ("quarantined", [device]) in enforcer.calls


def test_released_models_replay_without_false_positives():
    """Integration check on the published data and models (Section 8)."""
    from src.detection.pipeline import load_pipeline_from_files

    for direction, cols in (("inbound", FEATURE_COLUMNS_INBOUND), ("outbound", FEATURE_COLUMNS_OUTBOUND)):
        model = os.path.join(REPO, "models", f"random_forest_{direction}_live.joblib")
        df = pd.read_csv(os.path.join(REPO, "data", "live", f"{direction}.csv"))
        block = load_pipeline_from_files(model, direction, cols).decide_batch(df)["block"]
        assert block[df["label"] == 0].mean() == 0.0
        assert block[df["label"] == 1].mean() > 0.99
