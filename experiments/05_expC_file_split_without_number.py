import os
import glob
import time
import json
import joblib
import warnings

import numpy as np
import pandas as pd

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
MODELS_DIR = "models/expC_file_split_without_number"
REPORTS_DIR = "reports/expC_file_split_without_number"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_STATE = 42
CHUNKSIZE = 250_000

# File-based split
# Train: Merged01.csv - Merged50.csv
# Test:  Merged51.csv - Merged63.csv
TRAIN_FILE_COUNT = 50

LABEL_COL = "Label"

# Experiment C uses the cleaner feature set from Experiment B:
# same features, but WITHOUT "Number".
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


def count_labels(files: list[str], split_name: str) -> tuple[int, int]:
    """
    Count benign and malicious rows in a group of files.
    """
    print_section(f"COUNTING LABELS FOR {split_name}")

    benign_count = 0
    malicious_count = 0

    for i, file_path in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] Counting {os.path.basename(file_path)}")

        reader = pd.read_csv(
            file_path,
            usecols=[LABEL_COL],
            chunksize=CHUNKSIZE,
            low_memory=False,
        )

        for chunk in reader:
            labels = chunk[LABEL_COL].astype(str).str.upper().str.strip()
            benign_count += int((labels == "BENIGN").sum())
            malicious_count += int((labels != "BENIGN").sum())

    print(f"\n{split_name} benign rows:    {benign_count}")
    print(f"{split_name} malicious rows: {malicious_count}")

    return benign_count, malicious_count


def build_balanced_split(
    files: list[str],
    split_name: str,
    target_per_class: int,
    malicious_sampling_probability: float,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build a balanced binary dataset from given files.

    We keep all benign rows up to target_per_class.
    We sample malicious rows across all files using a probability, then finally
    sample exactly target_per_class malicious rows.
    """
    print_section(f"BUILDING BALANCED DATASET FOR {split_name}")

    print(f"Target benign rows:    {target_per_class}")
    print(f"Target malicious rows: {target_per_class}")
    print(f"Malicious sampling probability: {malicious_sampling_probability:.6f}")

    needed_cols = FEATURES + [LABEL_COL]

    benign_parts = []
    malicious_parts = []

    benign_collected = 0
    malicious_collected = 0

    rng = np.random.default_rng(RANDOM_STATE)

    start_time = time.time()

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
            chunk["binary_label"] = np.where(labels == "BENIGN", 0, 1)

            benign_chunk = chunk[chunk["binary_label"] == 0]
            malicious_chunk = chunk[chunk["binary_label"] == 1]

            # Collect benign rows
            if benign_collected < target_per_class and len(benign_chunk) > 0:
                need = target_per_class - benign_collected
                take_n = min(need, len(benign_chunk))

                benign_take = benign_chunk.sample(
                    n=take_n,
                    random_state=RANDOM_STATE,
                )

                benign_parts.append(benign_take)
                benign_collected += len(benign_take)

            # Probabilistically sample malicious rows across all files
            if len(malicious_chunk) > 0:
                mask = rng.random(len(malicious_chunk)) < malicious_sampling_probability
                malicious_take = malicious_chunk[mask]

                if len(malicious_take) > 0:
                    malicious_parts.append(malicious_take)
                    malicious_collected += len(malicious_take)

            print(
                f"  chunk {chunk_index}: benign={benign_collected}, "
                f"malicious_sampled={malicious_collected}",
                end="\r",
            )

    elapsed = time.time() - start_time

    print("\n\nFinished reading split.")
    print(f"Collected benign rows:            {benign_collected}")
    print(f"Collected malicious candidate rows: {malicious_collected}")
    print(f"Time: {elapsed:.2f} seconds")

    if benign_collected < target_per_class:
        raise RuntimeError(
            f"Not enough benign rows in {split_name}. "
            f"Needed {target_per_class}, got {benign_collected}."
        )

    if malicious_collected < target_per_class:
        raise RuntimeError(
            f"Not enough sampled malicious rows in {split_name}. "
            f"Needed {target_per_class}, got {malicious_collected}. "
            f"Increase malicious_sampling_probability multiplier."
        )

    benign_df = pd.concat(benign_parts, ignore_index=True)
    malicious_df = pd.concat(malicious_parts, ignore_index=True)

    # Make exactly balanced
    benign_df = benign_df.sample(
        n=target_per_class,
        random_state=RANDOM_STATE,
    )

    malicious_df = malicious_df.sample(
        n=target_per_class,
        random_state=RANDOM_STATE,
    )

    df = pd.concat([benign_df, malicious_df], ignore_index=True)
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    X = df[FEATURES]
    y = df["binary_label"].astype(int)

    print(f"\nFinal {split_name} dataset:")
    print("X shape:", X.shape)
    print("y distribution:")
    print(y.value_counts().sort_index())

    return X, y


# ============================================================
# STEP 1 — FIND FILES
# ============================================================

print_section("EXPERIMENT C — FILE-BASED SPLIT WITHOUT 'Number'")

all_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))

if not all_files:
    raise FileNotFoundError(
        f"No CSV files found in {DATA_DIR}. "
        f"Make sure Merged01.csv ... Merged63.csv are inside data/CICIoT2023."
    )

train_files = all_files[:TRAIN_FILE_COUNT]
test_files = all_files[TRAIN_FILE_COUNT:]

print(f"Total CSV files: {len(all_files)}")
print(f"Train files: {len(train_files)}")
print(f"Test files:  {len(test_files)}")

print("\nTrain file range:")
print(" -", os.path.basename(train_files[0]), "to", os.path.basename(train_files[-1]))

print("\nTest file range:")
print(" -", os.path.basename(test_files[0]), "to", os.path.basename(test_files[-1]))

print("\nRemoved feature:")
print(" - Number")


# ============================================================
# STEP 2 — COUNT LABELS
# ============================================================

train_benign_count, train_malicious_count = count_labels(train_files, "TRAIN")
test_benign_count, test_malicious_count = count_labels(test_files, "TEST")

# Maximum balanced split:
# Use all benign rows available in each split and sample same number of malicious rows.
train_target_per_class = train_benign_count
test_target_per_class = test_benign_count

# Sample malicious rows across all files.
# Multiplier 1.30 gives buffer, then we sample exact target at the end.
train_malicious_sampling_probability = min(
    1.0,
    (train_target_per_class / train_malicious_count) * 1.30,
)

test_malicious_sampling_probability = min(
    1.0,
    (test_target_per_class / test_malicious_count) * 1.30,
)

print_section("SPLIT TARGETS")

print(f"Train target per class: {train_target_per_class}")
print(f"Test target per class:  {test_target_per_class}")

print(f"Train malicious sampling probability: {train_malicious_sampling_probability:.6f}")
print(f"Test malicious sampling probability:  {test_malicious_sampling_probability:.6f}")


# ============================================================
# STEP 3 — BUILD TRAIN AND TEST DATASETS
# ============================================================

X_train, y_train = build_balanced_split(
    files=train_files,
    split_name="TRAIN",
    target_per_class=train_target_per_class,
    malicious_sampling_probability=train_malicious_sampling_probability,
)

X_test, y_test = build_balanced_split(
    files=test_files,
    split_name="TEST",
    target_per_class=test_target_per_class,
    malicious_sampling_probability=test_malicious_sampling_probability,
)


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

print_section("STEP 5 — TRAINING ON Merged01-50 AND TESTING ON Merged51-63")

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

    model_path = os.path.join(MODELS_DIR, f"{name}_expC_file_split.joblib")
    joblib.dump(model, model_path)

    report_path = os.path.join(REPORTS_DIR, f"classification_report_{name}.txt")
    save_text(report_path, report)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual_Benign", "Actual_Malicious"],
        columns=["Pred_Benign", "Pred_Malicious"],
    )

    cm_path = os.path.join(REPORTS_DIR, f"confusion_matrix_{name}.csv")
    cm_df.to_csv(cm_path)

    results.append(
        {
            "experiment": "ExpC_file_split_without_Number",
            "train_files": "Merged01-Merged50",
            "test_files": "Merged51-Merged63",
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

comparison_path = os.path.join(REPORTS_DIR, "expC_model_comparison_file_split.csv")
results_df.to_csv(comparison_path, index=False)

print(results_df)

best_model_path = os.path.join(MODELS_DIR, "best_expC_file_split_model.joblib")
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
        "feature_importance_random_forest_file_split.csv",
    )
    rf_importance_df.to_csv(rf_importance_path, index=False)

    print("\nRandom Forest feature importance:")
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
        "feature_importance_decision_tree_file_split.csv",
    )
    dt_importance_df.to_csv(dt_importance_path, index=False)

    print("\nDecision Tree feature importance:")
    print(dt_importance_df)


# ============================================================
# STEP 8 — SAVE METADATA
# ============================================================

print_section("STEP 8 — SAVING METADATA")

metadata = {
    "experiment": "Experiment C",
    "purpose": "File-based generalization test. Train on Merged01-Merged50, test on unseen Merged51-Merged63.",
    "dataset": "CICIoT2023",
    "task": "binary classification",
    "label_mapping": {
        "BENIGN": 0,
        "all_other_labels": 1,
    },
    "removed_features": ["Number"],
    "features_used": FEATURES,
    "train_files": [os.path.basename(f) for f in train_files],
    "test_files": [os.path.basename(f) for f in test_files],
    "train_target_per_class": int(train_target_per_class),
    "test_target_per_class": int(test_target_per_class),
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
    "models_trained": list(models.keys()),
    "best_model": best_model_name,
    "best_f1_score": float(best_f1),
    "best_model_path": best_model_path,
}

metadata_path = os.path.join(MODELS_DIR, "expC_file_split_metadata.json")

with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)


# ============================================================
# FINAL OUTPUT
# ============================================================

print_section("EXPERIMENT C DONE")

print("Saved model comparison:")
print(f" - {comparison_path}")

print("\nSaved best model:")
print(f" - {best_model_path}")

print("\nSaved metadata:")
print(f" - {metadata_path}")

print("\nNow compare Exp A, Exp B, and Exp C.")
print("If Exp C remains strong, your CICIoT2023 offline results are much more defensible.")
