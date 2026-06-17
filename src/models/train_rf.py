"""
src/models/train_rf.py

Unified Random Forest training script for the bidirectional gateway's
live detection models (inbound and outbound), consuming the canonical
combined datasets in data/live/inbound.csv and data/live/outbound.csv.

This script intentionally trains with a fixed, modest hyperparameter
configuration (n_estimators=100, max_depth=10) rather than the larger
configurations used in the exploratory experiment scripts under
experiments/ (e.g. n_estimators=150, max_depth=18 in
experiments/04_expB_train_ciciot_without_number.py). The shallower,
smaller forest here is deliberately chosen for the *live, on-gateway*
models: it keeps inference latency and memory footprint low enough to
run inline on constrained gateway hardware (see
src/enforcement/bridge_setup.sh), trading a small amount of peak
accuracy for predictable real-time performance. The larger forests in
experiments/ are used for offline benchmarking against public datasets
(CICIoT2023, N-BaIoT) where inference cost is not a deployment
constraint.

Usage
-----
    python src/models/train_rf.py --direction inbound
    python src/models/train_rf.py --direction outbound

Each run reads the corresponding data/live/{direction}.csv, trains a
RandomForestClassifier, evaluates it on a held-out split, and writes the
trained model to models/random_forest_{direction}_live.joblib plus a
metrics/feature-importance report to results/.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TEST_SIZE = 0.20

N_ESTIMATORS = 100
MAX_DEPTH = 10

DATA_DIR = "data/live"
MODELS_DIR = "models"
RESULTS_DIR = "results"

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

LABEL_COL = "label"


def print_section(title: str) -> None:
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def load_dataset(direction: str) -> tuple[pd.DataFrame, pd.Series]:
    csv_path = os.path.join(DATA_DIR, f"{direction}.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Could not find {csv_path}. Make sure data/live/{direction}.csv exists."
        )

    df = pd.read_csv(csv_path)
    features = FEATURES_BY_DIRECTION[direction]

    missing = [c for c in features + [LABEL_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset {csv_path} is missing expected columns: {missing}")

    df[features] = df[features].apply(pd.to_numeric, errors="coerce")
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=features + [LABEL_COL])

    X = df[features]
    y = df[LABEL_COL].astype(int)
    return X, y


def train_and_evaluate(direction: str) -> dict:
    print_section(f"TRAINING LIVE RANDOM FOREST MODEL — direction={direction}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    X, y = load_dataset(direction)
    features = FEATURES_BY_DIRECTION[direction]

    print(f"Loaded {len(X)} samples ({len(features)} features).")
    print("Label distribution:")
    print(y.value_counts().sort_index())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )

    train_start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - train_start

    pred_start = time.time()
    y_pred = model.predict(X_test)
    prediction_time = time.time() - pred_start

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    print(f"\nAccuracy:            {acc:.6f}")
    print(f"Precision (attack):  {precision:.6f}")
    print(f"Recall (attack):     {recall:.6f}")
    print(f"F1 (attack):         {f1:.6f}")
    print(f"False positive rate: {fpr:.6f}")
    print(f"False negative rate: {fnr:.6f}")
    print(f"Train time (s):      {train_time:.3f}")
    print(f"Prediction time (s): {prediction_time:.3f}")

    report = classification_report(y_test, y_pred, target_names=["Normal", "Attack"], digits=6)
    print("\nClassification report:")
    print(report)
    print("Confusion matrix:")
    print(cm)

    model_path = os.path.join(MODELS_DIR, f"random_forest_{direction}_live.joblib")
    joblib.dump(model, model_path)
    print(f"\nSaved model -> {model_path}")

    importance_df = pd.DataFrame(
        {"feature": features, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    importance_path = os.path.join(RESULTS_DIR, f"feature_importance_{direction}_live.csv")
    importance_df.to_csv(importance_path, index=False)
    print(f"Saved feature importance -> {importance_path}")

    metrics_row = {
        "direction": direction,
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "train_time_sec": train_time,
        "prediction_time_sec": prediction_time,
        "model_path": model_path,
    }
    metrics_path = os.path.join(RESULTS_DIR, f"train_rf_{direction}_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_row, f, indent=2)
    print(f"Saved metrics -> {metrics_path}")

    return metrics_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the live inbound/outbound Random Forest models.")
    parser.add_argument(
        "--direction",
        choices=["inbound", "outbound", "both"],
        default="both",
        help="Which direction's model to train (default: both).",
    )
    args = parser.parse_args()

    directions = ["inbound", "outbound"] if args.direction == "both" else [args.direction]
    for direction in directions:
        train_and_evaluate(direction)


if __name__ == "__main__":
    main()
