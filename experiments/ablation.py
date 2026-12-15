"""
experiments/ablation.py

Ablation study comparing three detection configurations on held-out
device/attack profiles from data/live/inbound.csv and
data/live/outbound.csv, reproducing the rules-only vs. RF-only vs.
combined comparison of Table 12 / Figure 5 in the paper
("Bidirectional Edge-Based IoT Security Gateway: Simultaneous Inbound
DDoS Protection and Outbound Botnet Detection on Raspberry Pi 4",
Gasimzada & Badalov, ICIT '26):

  1. Rules-only  : the deterministic rule predicate R_delta(x) alone
                    (src/detection/rule_engine.py, Eq. 2).
  2. RF-only     : the trained Random Forest model RF_delta(x) alone
                    (src/models/train_rf.py output), bypassing both the
                    rule engine and the guard.
  3. Combined    : the full guarded-union decision D_delta(x) =
                    (RF_delta(x) v R_delta(x)) ^ not G_delta(x)
                    (src/detection/pipeline.py, Eq. 4 / Algorithm 1).

Per the paper, neither component suffices alone: rules alone miss
attacks the classifier would catch (Table 12 reports 88.5% TPR for
rules-only on the paper's inbound test set), and the RF alone
introduces a false positive on high-bitrate legitimate video (Table 12:
99.8% TPR but 0.4% FPR, flagging the 4K camera) that the large-payload
guard removes in the combined system (100% TPR, 0% FPR). This script
reproduces that comparison on whatever data/live/ rows are currently
published; see README.md for how the currently published row counts
compare to the paper's full reported totals.

Evaluation uses the profile-based test split in data/live/splits/
(Section 8.4): models are evaluated only on device/attack profiles
held out of training, which is what makes a low measured FPR credible.

Usage
-----
    python experiments/ablation.py --direction inbound
    python experiments/ablation.py --direction outbound
    python experiments/ablation.py --direction both

Outputs a comparison table to stdout and writes
results/ablation_{direction}.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.detection.pipeline import DetectionPipeline
from src.detection.rule_engine import evaluate_frame as evaluate_rules_frame

RANDOM_STATE = 42  # kept for reference; not used now that splits are profile-based

FEATURES_BY_DIRECTION = {
    "inbound": [
        "packet_count_1s",
        "byte_count_1s",
        "avg_packet_size_1s",
        "avg_interarrival_1s",
        "packet_rate_1s",
        "unique_src_ips_1s",
        "syn_ratio_1s",
    ],
    "outbound": [
        "packet_count_1s",
        "byte_count_1s",
        "avg_packet_size_1s",
        "avg_interarrival_1s",
        "packet_rate_1s",
        "unique_dst_ips_1s",
        "syn_ratio_1s",
    ],
}

MODEL_PATH_BY_DIRECTION = {
    "inbound": "models/random_forest_inbound_live.joblib",
    "outbound": "models/random_forest_outbound_live.joblib",
}


def _score(y_true, y_pred, label: str) -> dict:
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return {
        "configuration": label,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
    }


def run_all_configurations(model, test_df: pd.DataFrame, direction: str, features: list) -> dict:
    """
    Evaluate the three Table 12 configurations on every held-out window.

    Uses the vectorised Eq. 2-4 implementation (DetectionPipeline.decide_batch),
    which is row-for-row identical to DetectionPipeline.decide but evaluates
    thousands of windows in milliseconds. Returns predictions and the mean
    per-window decision time for each configuration.
    """
    pipeline = DetectionPipeline(model=model, direction=direction, feature_order=features)
    n = max(len(test_df), 1)

    t0 = time.perf_counter()
    rules = evaluate_rules_frame(test_df, direction)
    rules_ms = (time.perf_counter() - t0) * 1000 / n

    t0 = time.perf_counter()
    rf = pd.Series(model.predict(test_df[features]) == 1, index=test_df.index)
    rf_ms = (time.perf_counter() - t0) * 1000 / n

    t0 = time.perf_counter()
    combined = pipeline.decide_batch(test_df)["block"]
    combined_ms = (time.perf_counter() - t0) * 1000 / n

    return {
        "rules_only": (rules.astype(int), rules_ms),
        "rf_only": (rf.astype(int), rf_ms),
        "combined": (combined.astype(int), combined_ms),
    }


def run_ablation_for_direction(direction: str) -> pd.DataFrame:
    print("\n" + "=" * 90)
    print(f"ABLATION STUDY — direction={direction}")
    print("=" * 90)

    features = FEATURES_BY_DIRECTION[direction]
    csv_path = f"data/live/{direction}.csv"
    df = pd.read_csv(csv_path)

    # Profile-based split (Section 8.4): evaluate on held-out device/attack
    # profiles never seen during training, matching the protocol used to
    # train the models loaded below and to produce the paper's Table 12.
    splits_dir = "data/live/splits"
    test_idx_path = os.path.join(splits_dir, f"{direction}_test_idx.txt")
    if not os.path.exists(test_idx_path):
        raise FileNotFoundError(
            f"Profile-based split file not found: {test_idx_path}. "
            f"Run: python data/live/splits/generate_splits.py"
        )
    with open(test_idx_path, "r", encoding="utf-8") as f:
        test_idx = [int(line) for line in f if line.strip()]
    test_idx = [i for i in test_idx if i < len(df)]

    keep = features + ["label"] + (["source_file"] if "source_file" in df.columns else [])
    test_df = df.loc[test_idx, keep].copy()
    y_test = test_df["label"].astype(int)

    model_path = MODEL_PATH_BY_DIRECTION[direction]
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Could not find trained model at {model_path}. "
            f"Run: python src/models/train_rf.py --direction {direction}"
        )
    model = joblib.load(model_path)

    # Held-out windows from the high-rate 4K camera profile, if any: Table 12
    # reports whether each configuration false-positives on this profile.
    camera = (
        test_df["source_file"].str.contains("camera", case=False) & (y_test == 0)
        if "source_file" in test_df.columns
        else pd.Series(False, index=test_df.index)
    )
    print("Held-out profiles: " + ", ".join(sorted(test_df.get("source_file", pd.Series(dtype=str)).unique())))

    results = []
    for label, (pred, ms) in run_all_configurations(model, test_df, direction, features).items():
        row = {**_score(y_test, pred, label), "decision_time_ms_per_window": ms}
        row["camera_false_positives"] = int(pred[camera].sum()) if camera.any() else "n/a (camera not held out)"
        results.append(row)

    results_df = pd.DataFrame(results)
    results_df.insert(0, "direction", direction)

    print(results_df.rename(columns={"recall": "TPR", "false_positive_rate": "FPR"}).to_string(index=False))

    os.makedirs("results", exist_ok=True)
    out_path = f"results/ablation_{direction}.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}")

    return results_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the rules-vs-RF-vs-combined ablation study (Table 12).")
    parser.add_argument("--direction", choices=["inbound", "outbound", "both"], default="both")
    args = parser.parse_args()

    directions = ["inbound", "outbound"] if args.direction == "both" else [args.direction]
    for direction in directions:
        run_ablation_for_direction(direction)


if __name__ == "__main__":
    main()
