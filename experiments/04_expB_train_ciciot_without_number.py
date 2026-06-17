import os
import glob
import time
import json
import joblib
import warnings

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

DATA_DIR = "data/CICIoT2023"
MODELS_DIR = "models/expB_without_number"
REPORTS_DIR = "reports/expB_without_number"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_STATE = 42
CHUNKSIZE = 250_000

# Maximum balanced setup based on your CICIoT2023 label count
SAMPLES_PER_CLASS = 1_051_373

LABEL_COL = "Label"

# Experiment B:
# Same CICIoT2023 features as Experiment A, but WITHOUT "Number".
FEATURES = [
    "Header_Length",
    "Protocol Type",
    "Time_To_Live",
    "Rate",
    "fin_flag_number",
    "syn_flag_number",
    "rst_flag_number",
    "psh_flag_number",
    "ack_flag_number",
    "ack_count",
    "syn_count",
    "fin_count",
    "rst_count",
    "HTTP",
    "HTTPS",
    "DNS",
    "TCP",
    "UDP",
    "ICMP",
    "Tot sum",
    "Min",
    "Max",
    "AVG",
    "Std",
    "Tot size",
    "IAT",
    "Variance",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title: str) -> None:
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def clean_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    df[feature_cols] = df[feature_cols].fillna(0)

    return df


def save_text(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


# ============================================================
# STEP 1 — FIND FILES
# ============================================================

print_section("EXPERIMENT B — CICIoT2023 WITHOUT 'Number' FEATURE")

files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))

if not files:
    raise FileNotFoundError(
        f"No CSV files found in {DATA_DIR}. "
        f"Make sure Merged01.csv ... Merged63.csv are inside data/CICIoT2023."
    )

print(f"CSV files found: {len(files)}")
print(f"Samples per class target: {SAMPLES_PER_CLASS}")
print(f"Number of features used: {len(FEATURES)}")
print("\nRemoved feature:")
print(" - Number")


# ============================================================
# STEP 2 — BUILD BALANCED DATASET
# ============================================================

print_section("STEP 2 — BUILDING BALANCED BINARY DATASET")

needed_cols = FEATURES + [LABEL_COL]

benign_parts = []
malicious_parts = []

benign_count = 0
malicious_count = 0

start_loading = time.time()

for file_index, file_path in enumerate(files, start=1):
    print(f"\n[{file_index}/{len(files)}] Reading {os.path.basename(file_path)}")

    reader = pd.read_csv(
        file_path,
        usecols=needed_cols,
        chunksize=CHUNKSIZE,
        low_memory=False,
    )

    for chunk_index, chunk in enumerate(reader, start=1):
        chunk = clean_features(chunk, FEATURES)

        labels = chunk[LABEL_COL].astype(str).str.upper().str.strip()

        # Binary labels:
        # BENIGN -> 0
        # all other labels -> 1
        chunk["binary_label"] = np.where(labels == "BENIGN", 0, 1)

        benign_chunk = chunk[chunk["binary_label"] == 0]
        malicious_chunk = chunk[chunk["binary_label"] == 1]

        if benign_count < SAMPLES_PER_CLASS and len(benign_chunk) > 0:
            need = SAMPLES_PER_CLASS - benign_count
            take_n = min(need, len(benign_chunk))

            sampled_benign = benign_chunk.sample(
                n=take_n,
                random_state=RANDOM_STATE,
            )

            benign_parts.append(sampled_benign)
            benign_count += len(sampled_benign)

        if malicious_count < SAMPLES_PER_CLASS and len(malicious_chunk) > 0:
            need = SAMPLES_PER_CLASS - malicious_count
            take_n = min(need, len(malicious_chunk))

            sampled_malicious = malicious_chunk.sample(
                n=take_n,
                random_state=RANDOM_STATE,
            )

            malicious_parts.append(sampled_malicious)
            malicious_count += len(sampled_malicious)

        print(
            f"  chunk {chunk_index}: collected benign={benign_count}, "
            f"malicious={malicious_count}",
            end="\r",
        )

        if benign_count >= SAMPLES_PER_CLASS and malicious_count >= SAMPLES_PER_CLASS:
            break

    if benign_count >= SAMPLES_PER_CLASS and malicious_count >= SAMPLES_PER_CLASS:
        break

loading_time = time.time() - start_loading

print("\n\nFinished collecting dataset.")
print(f"Benign samples collected:    {benign_count}")
print(f"Malicious samples collected: {malicious_count}")
print(f"Loading/sampling time: {loading_time:.2f} seconds")

df = pd.concat(benign_parts + malicious_parts, ignore_index=True)
df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

X = df[FEATURES]
y = df["binary_label"].astype(int)

print("\nFinal balanced dataset:")
print("X shape:", X.shape)
print("y distribution:")
print(y.value_counts().sort_index())


# ============================================================
# STEP 3 — TRAIN/TEST SPLIT
# ============================================================

print_section("STEP 3 — TRAIN/TEST SPLIT")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)


# ============================================================
# STEP 4 — DEFINE MODELS
# ============================================================

print_section("STEP 4 — DEFINING MODELS")

models = {
    "logistic_regression": Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
        ]
    ),

    "decision_tree": DecisionTreeClassifier(
        max_depth=15,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=18,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    ),
}

for model_name in models:
    print(" -", model_name)


# ============================================================
# STEP 5 — TRAIN AND EVALUATE
# ============================================================

print_section("STEP 5 — TRAINING AND EVALUATING MODELS")

results = []

best_model_name = None
best_model = None
best_f1 = -1.0

for name, model in models.items():
    print_section(f"TRAINING MODEL: {name}")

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

    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Benign", "Malicious"],
        digits=6,
    )

    print(f"Accuracy:             {acc:.6f}")
    print(f"Precision malicious:  {precision:.6f}")
    print(f"Recall malicious:     {recall:.6f}")
    print(f"F1 malicious:         {f1:.6f}")
    print(f"False positive rate:  {false_positive_rate:.6f}")
    print(f"False negative rate:  {false_negative_rate:.6f}")
    print(f"Train time:           {train_time:.2f} seconds")
    print(f"Prediction time:      {prediction_time:.2f} seconds")

    print("\nClassification report:")
    print(report)

    print("Confusion matrix:")
    print(cm)

    # Save model
    model_path = os.path.join(MODELS_DIR, f"{name}_expB_without_number.joblib")
    joblib.dump(model, model_path)

    # Save report
    report_path = os.path.join(REPORTS_DIR, f"classification_report_{name}.txt")
    save_text(report_path, report)

    # Save confusion matrix
    cm_df = pd.DataFrame(
        cm,
        index=["Actual_Benign", "Actual_Malicious"],
        columns=["Pred_Benign", "Pred_Malicious"],
    )
    cm_path = os.path.join(REPORTS_DIR, f"confusion_matrix_{name}.csv")
    cm_df.to_csv(cm_path)

    results.append(
        {
            "experiment": "ExpB_without_Number",
            "model": name,
            "accuracy": acc,
            "precision_malicious": precision,
            "recall_malicious": recall,
            "f1_malicious": f1,
            "false_positive_rate": false_positive_rate,
            "false_negative_rate": false_negative_rate,
            "train_time_sec": train_time,
            "prediction_time_sec": prediction_time,
            "model_path": model_path,
        }
    )

    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name
        best_model = model


# ============================================================
# STEP 6 — SAVE COMPARISON
# ============================================================

print_section("STEP 6 — SAVING MODEL COMPARISON")

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="f1_malicious", ascending=False)

comparison_path = os.path.join(REPORTS_DIR, "expB_model_comparison_without_number.csv")
results_df.to_csv(comparison_path, index=False)

print(results_df)

best_model_path = os.path.join(MODELS_DIR, "best_expB_without_number_model.joblib")
joblib.dump(best_model, best_model_path)

print("\nBest model:", best_model_name)
print("Best F1-score:", best_f1)


# ============================================================
# STEP 7 — FEATURE IMPORTANCE
# ============================================================

print_section("STEP 7 — SAVING FEATURE IMPORTANCE")

rf_model = models["random_forest"]

if hasattr(rf_model, "feature_importances_"):
    rf_importance_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance": rf_model.feature_importances_,
        }
    ).sort_values(by="importance", ascending=False)

    rf_importance_path = os.path.join(
        REPORTS_DIR,
        "feature_importance_random_forest_without_number.csv",
    )
    rf_importance_df.to_csv(rf_importance_path, index=False)

    print("\nRandom Forest feature importance without Number:")
    print(rf_importance_df)

dt_model = models["decision_tree"]

if hasattr(dt_model, "feature_importances_"):
    dt_importance_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance": dt_model.feature_importances_,
        }
    ).sort_values(by="importance", ascending=False)

    dt_importance_path = os.path.join(
        REPORTS_DIR,
        "feature_importance_decision_tree_without_number.csv",
    )
    dt_importance_df.to_csv(dt_importance_path, index=False)

    print("\nDecision Tree feature importance without Number:")
    print(dt_importance_df)


# ============================================================
# STEP 8 — SAVE METADATA
# ============================================================

print_section("STEP 8 — SAVING METADATA")

metadata = {
    "experiment": "Experiment B",
    "purpose": "Check whether high CICIoT2023 performance depends on suspicious feature 'Number'.",
    "dataset": "CICIoT2023",
    "task": "binary classification",
    "label_mapping": {
        "BENIGN": 0,
        "all_other_labels": 1,
    },
    "removed_features": ["Number"],
    "features_used": FEATURES,
    "samples_per_class": SAMPLES_PER_CLASS,
    "actual_benign_samples": int(benign_count),
    "actual_malicious_samples": int(malicious_count),
    "total_samples_used": int(len(df)),
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
    "models_trained": list(models.keys()),
    "best_model": best_model_name,
    "best_f1_score": float(best_f1),
    "best_model_path": best_model_path,
}

metadata_path = os.path.join(MODELS_DIR, "expB_without_number_metadata.json")

with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)


# ============================================================
# FINAL OUTPUT
# ============================================================

print_section("EXPERIMENT B DONE")

print("Saved model comparison:")
print(f" - {comparison_path}")

print("\nSaved best model:")
print(f" - {best_model_path}")

print("\nSaved metadata:")
print(f" - {metadata_path}")

print("\nNext thing to check:")
print("Compare ExpA vs ExpB.")
print("If performance stays close to ExpA, then the result is more trustworthy.")
print("If performance drops a lot, then ExpA was strongly dependent on 'Number'.")