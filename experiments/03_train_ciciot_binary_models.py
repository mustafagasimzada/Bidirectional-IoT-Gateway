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
# PROJECT PATHS
# ============================================================

DATA_DIR = "data/CICIoT2023"
MODELS_DIR = "models"
REPORTS_DIR = "reports"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_STATE = 42
CHUNKSIZE = 250_000

# Maximum balanced setting for your dataset:
# BENIGN rows = 1,051,373
# We sample the same number of malicious rows.
SAMPLES_PER_CLASS = 1_051_373

LABEL_COL = "Label"

# CICIoT2023 features available in your merged CSV files.
# These are NOT exactly the same as our live 7 features.
# This script is for offline public-dataset evaluation.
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
    "Number",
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
    """
    Replace inf values, convert to numeric, fill missing values.
    """
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    df[feature_cols] = df[feature_cols].fillna(0)

    return df


def save_text(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


# ============================================================
# STEP 1 — FIND CSV FILES
# ============================================================

print_section("STEP 1 — FINDING CICIoT2023 CSV FILES")

files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))

if not files:
    raise FileNotFoundError(
        f"No CSV files found in {DATA_DIR}. "
        f"Make sure Merged01.csv ... Merged63.csv are inside this folder."
    )

print(f"CSV files found: {len(files)}")
print("First 5 files:")
for f in files[:5]:
    print(" -", f)


# ============================================================
# STEP 2 — BUILD MAXIMUM BALANCED BINARY DATASET
# ============================================================

print_section("STEP 2 — BUILDING BALANCED BINARY DATASET")

print(f"Target benign samples:    {SAMPLES_PER_CLASS}")
print(f"Target malicious samples: {SAMPLES_PER_CLASS}")

needed_cols = FEATURES + [LABEL_COL]

benign_parts = []
malicious_parts = []

benign_count = 0
malicious_count = 0

start_loading = time.time()

for file_index, file_path in enumerate(files, start=1):
    print(f"\n[{file_index}/{len(files)}] Reading {os.path.basename(file_path)}")

    try:
        reader = pd.read_csv(
            file_path,
            usecols=needed_cols,
            chunksize=CHUNKSIZE,
            low_memory=False,
        )
    except ValueError as e:
        print(f"[ERROR] Column mismatch in {file_path}")
        print(e)
        raise

    for chunk_index, chunk in enumerate(reader, start=1):
        # Clean feature columns
        chunk = clean_features(chunk, FEATURES)

        # Clean label column
        labels = chunk[LABEL_COL].astype(str).str.upper().str.strip()

        # Binary labels:
        # BENIGN -> 0
        # everything else -> 1
        chunk["binary_label"] = np.where(labels == "BENIGN", 0, 1)

        benign_chunk = chunk[chunk["binary_label"] == 0]
        malicious_chunk = chunk[chunk["binary_label"] == 1]

        # Collect benign rows
        if benign_count < SAMPLES_PER_CLASS and len(benign_chunk) > 0:
            need = SAMPLES_PER_CLASS - benign_count
            take_n = min(need, len(benign_chunk))

            sampled_benign = benign_chunk.sample(
                n=take_n,
                random_state=RANDOM_STATE,
            )

            benign_parts.append(sampled_benign)
            benign_count += len(sampled_benign)

        # Collect malicious rows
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

if benign_count == 0 or malicious_count == 0:
    raise RuntimeError("Could not collect both benign and malicious samples.")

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

print("\nTrain label distribution:")
print(y_train.value_counts().sort_index())

print("\nTest label distribution:")
print(y_test.value_counts().sort_index())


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
# STEP 5 — TRAIN AND EVALUATE MODELS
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

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Benign", "Malicious"],
        digits=6,
    )

    print(f"Accuracy:        {acc:.6f}")
    print(f"Precision:       {precision:.6f}")
    print(f"Recall:          {recall:.6f}")
    print(f"F1-score:        {f1:.6f}")
    print(f"Train time:      {train_time:.2f} seconds")
    print(f"Prediction time: {prediction_time:.2f} seconds")

    print("\nClassification report:")
    print(report)

    print("Confusion matrix:")
    print(cm)

    # Save model
    model_path = os.path.join(MODELS_DIR, f"{name}_ciciot_binary.joblib")
    joblib.dump(model, model_path)

    # Save classification report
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

    # Calculate false positive rate and false negative rate
    tn, fp, fn, tp = cm.ravel()

    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    results.append(
        {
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
# STEP 6 — SAVE MODEL COMPARISON
# ============================================================

print_section("STEP 6 — SAVING MODEL COMPARISON")

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="f1_malicious", ascending=False)

comparison_path = os.path.join(REPORTS_DIR, "ciciot_model_comparison.csv")
results_df.to_csv(comparison_path, index=False)

print(results_df)

print("\nBest model:", best_model_name)
print("Best F1-score:", best_f1)

best_model_path = os.path.join(MODELS_DIR, "best_ciciot_binary_model.joblib")
joblib.dump(best_model, best_model_path)


# ============================================================
# STEP 7 — FEATURE IMPORTANCE
# ============================================================

print_section("STEP 7 — SAVING FEATURE IMPORTANCE")

# Random Forest feature importance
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
        "feature_importance_random_forest.csv",
    )
    rf_importance_df.to_csv(rf_importance_path, index=False)

    print("\nRandom Forest feature importance:")
    print(rf_importance_df)

# Decision Tree feature importance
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
        "feature_importance_decision_tree.csv",
    )
    dt_importance_df.to_csv(dt_importance_path, index=False)

    print("\nDecision Tree feature importance:")
    print(dt_importance_df)


# ============================================================
# STEP 8 — SAVE METADATA
# ============================================================

print_section("STEP 8 — SAVING METADATA")

metadata = {
    "dataset": "CICIoT2023",
    "dataset_files": len(files),
    "task": "binary classification",
    "label_mapping": {
        "BENIGN": 0,
        "all_other_labels": 1,
    },
    "samples_per_class": SAMPLES_PER_CLASS,
    "actual_benign_samples": int(benign_count),
    "actual_malicious_samples": int(malicious_count),
    "total_samples_used": int(len(df)),
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
    "features": FEATURES,
    "models_trained": list(models.keys()),
    "best_model": best_model_name,
    "best_f1_score": float(best_f1),
    "best_model_path": best_model_path,
    "note": (
        "This CICIoT2023 model is for offline public-dataset evaluation. "
        "The final live Raspberry Pi deployment model should be trained again "
        "using the live 7-feature Raspberry Pi dataset."
    ),
}

metadata_path = os.path.join(MODELS_DIR, "ciciot_binary_metadata.json")

with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)


# ============================================================
# FINAL OUTPUT
# ============================================================

print_section("DONE")

print("Saved models:")
print(f" - {os.path.join(MODELS_DIR, 'logistic_regression_ciciot_binary.joblib')}")
print(f" - {os.path.join(MODELS_DIR, 'decision_tree_ciciot_binary.joblib')}")
print(f" - {os.path.join(MODELS_DIR, 'random_forest_ciciot_binary.joblib')}")
print(f" - {best_model_path}")

print("\nSaved reports:")
print(f" - {comparison_path}")
print(f" - {os.path.join(REPORTS_DIR, 'classification_report_logistic_regression.txt')}")
print(f" - {os.path.join(REPORTS_DIR, 'classification_report_decision_tree.txt')}")
print(f" - {os.path.join(REPORTS_DIR, 'classification_report_random_forest.txt')}")
print(f" - {os.path.join(REPORTS_DIR, 'confusion_matrix_logistic_regression.csv')}")
print(f" - {os.path.join(REPORTS_DIR, 'confusion_matrix_decision_tree.csv')}")
print(f" - {os.path.join(REPORTS_DIR, 'confusion_matrix_random_forest.csv')}")
print(f" - {os.path.join(REPORTS_DIR, 'feature_importance_random_forest.csv')}")
print(f" - {os.path.join(REPORTS_DIR, 'feature_importance_decision_tree.csv')}")
print(f" - {metadata_path}")

print("\nBest model selected by F1-score:")
print(f" - {best_model_name}")