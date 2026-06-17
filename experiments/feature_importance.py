"""
experiments/feature_importance.py

Computes and tabulates Random Forest feature importance for the live
inbound and outbound models (Table 10/11), and cross-references it
against the rule-engine thresholds in src/detection/rule_engine.py to
sanity-check that the rules target the features the model itself relies
on most heavily.

Usage
-----
    python experiments/feature_importance.py --direction inbound
    python experiments/feature_importance.py --direction outbound
    python experiments/feature_importance.py --direction both

Requires the corresponding trained model to already exist, i.e.:
    python src/models/train_rf.py --direction inbound
    python src/models/train_rf.py --direction outbound

Outputs: results/feature_importance_{direction}_table.csv
"""

from __future__ import annotations

import argparse
import os

import joblib
import pandas as pd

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

# Which Eq. 2 (rule engine) / Eq. 3 (guard) clause targets each feature,
# for cross-referencing model-learned importance against the
# hand-designed thresholds (Section 5.3).
RULE_COVERAGE = {
    "packet_rate_1s": "Eq. 2 disjunct 2: volumetric flood (rate >= r_delta, gated by small-packet condition)",
    "syn_ratio_1s": "Eq. 2 disjunct 3: SYN flood (packet_count >= 50 and syn_ratio >= 0.70)",
    "unique_src_ips_1s": "Eq. 2 disjunct 1: randomised-source flood (inbound only, u >= 20)",
    "unique_dst_ips_1s": "(not gated by a rule clause outbound; relied on by the RF model for victim-scan detection)",
    "packet_count_1s": "Eq. 2 disjunct 3 (count component of the SYN-flood clause)",
    "byte_count_1s": "(not directly thresholded; informs avg_packet_size_1s)",
    "avg_packet_size_1s": "Eq. 2 disjunct 2 (small-packet gate, <=300B) and Eq. 3 guard (>=1000B, legitimate streaming)",
    "avg_interarrival_1s": "(not directly thresholded; informs packet_rate_1s)",
}


def compute_feature_importance(direction: str) -> pd.DataFrame:
    model_path = MODEL_PATH_BY_DIRECTION[direction]
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Could not find trained model at {model_path}. "
            f"Run: python src/models/train_rf.py --direction {direction}"
        )

    model = joblib.load(model_path)
    features = FEATURES_BY_DIRECTION[direction]

    if not hasattr(model, "feature_importances_"):
        raise ValueError(f"Loaded model at {model_path} has no feature_importances_ attribute.")

    table = pd.DataFrame(
        {
            "feature": features,
            "importance": model.feature_importances_,
            "covered_by_rule_engine": [RULE_COVERAGE.get(f, "") for f in features],
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    table.insert(0, "direction", direction)
    table["rank"] = range(1, len(table) + 1)

    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute feature importance tables (Table 10/11) for live RF models.")
    parser.add_argument("--direction", choices=["inbound", "outbound", "both"], default="both")
    args = parser.parse_args()

    directions = ["inbound", "outbound"] if args.direction == "both" else [args.direction]

    os.makedirs("results", exist_ok=True)
    all_tables = []

    for direction in directions:
        table = compute_feature_importance(direction)
        print(f"\n=== Feature importance — {direction} ===")
        print(table.to_string(index=False))

        out_path = f"results/feature_importance_{direction}_table.csv"
        table.to_csv(out_path, index=False)
        print(f"Saved -> {out_path}")

        all_tables.append(table)

    if len(all_tables) > 1:
        combined = pd.concat(all_tables, ignore_index=True)
        combined_path = "results/feature_importance_combined_table.csv"
        combined.to_csv(combined_path, index=False)
        print(f"\nSaved combined table -> {combined_path}")


if __name__ == "__main__":
    main()
