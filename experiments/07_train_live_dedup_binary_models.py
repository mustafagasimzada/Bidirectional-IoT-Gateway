import os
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

DATA_DIR = "data/live_v3/raw"

MODELS_DIR = "models/live_dedup"
REPORTS_DIR = "reports/live_dedup"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


# ============================================================
# FILES
# ============================================================

NORMAL_FILES = [
    "normal_camera_v3.csv",
    "normal_bulb_v3.csv",
    "normal_doorbell_v3.csv",
    "normal_thermostat_v3.csv",
    "normal_speaker_v3.csv",
]

ATTACK_FILES = [
    "attack_syn_real_v3.csv",
    "attack_syn_rand_v3.csv",
    "attack_udp_v3.csv",
]


# ============================================================
# SETTINGS
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURES = [
    "packet_count_1s",
    "byte_count_1s",
    "avg_packet_size_1s",
    "avg_interarrival_1s",
    "packet_rate_1s",
    "unique_src_ips_1s",
    "syn_ratio_1s",
]

LABEL_COL = "label"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_section(title: str) -> None:
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def read_csv_file(path: str, expected_label: int) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path)

    required_cols = FEATURES + [LABEL_COL]
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        raise ValueError(f"{path} is missing columns: {missing_cols}")

    df = df[required_cols].copy()

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce")

    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=FEATURES + [LABEL_COL])

    # Force label for safety.
    df[LABEL_COL] = expected_label

    return df


def save_text(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def save_confusion_matrix(cm: np.ndarray, path: str) -> None:
    cm_df = pd.DataFrame(
        cm,
        index=["Actual_Normal", "Actual_Attack"],
        columns=["Pred_Normal", "Pred_Attack"],
    )
    cm_df.to_csv(path)


def print_and_save_logistic_regression_importance(
    model: Pipeline,
    features: list[str],
    output_path: str,
) -> pd.DataFrame:
    """
    Logistic Regression does not have feature_importances_.
    Instead, we use coefficients.

    Coefficient meaning:
    - Positive coefficient: higher feature value pushes prediction toward attack.
    - Negative coefficient: higher feature value pushes prediction toward normal.
    - Absolute coefficient: strength/importance.
    """
    lr_model = model.named_steps["model"]
    coefficients = lr_model.coef_[0]

    importance_df = pd.DataFrame(
        {
            "feature": features,
            "coefficient": coefficients,
            "absolute_importance": np.abs(coefficients),
            "direction": [
                "toward_attack" if c > 0 else "toward_normal" if c < 0 else "neutral"
                for c in coefficients
            ],
        }
    ).sort_values(by="absolute_importance", ascending=False)

    importance_df.to_csv(output_path, index=False)

    print("\nLogistic Regression coefficient importance:")
    print(importance_df)

    print("\nCoefficient meaning:")
    print(" - Positive coefficient  => higher value pushes prediction toward ATTACK")
    print(" - Negative coefficient  => higher value pushes prediction toward NORMAL")
    print(" - Absolute importance   => strength of the effect")

    return importance_df


def print_and_save_tree_importance(
    model,
    features: list[str],
    output_path: str,
    title: str,
) -> pd.DataFrame:
    importance_df = pd.DataFrame(
        {
            "feature": features,
            "importance": model.feature_importances_,
        }
    ).sort_values(by="importance", ascending=False)

    importance_df.to_csv(output_path, index=False)

    print(f"\n{title}:")
    print(importance_df)

    return importance_df


# ============================================================
# STEP 1 — LOAD RAW LIVE DATASET
# ============================================================

print_section("LIVE EXPERIMENT 2 — DUPLICATE-REMOVED LIVE DATASET")

normal_dfs = []
attack_dfs = []

print("\nLoading normal files:")
for file_name in NORMAL_FILES:
    path = os.path.join(DATA_DIR, file_name)
    df = read_csv_file(path, expected_label=0)
    normal_dfs.append(df)
    print(f" - {file_name}: {len(df)} rows")

print("\nLoading attack files:")
for file_name in ATTACK_FILES:
    path = os.path.join(DATA_DIR, file_name)
    df = read_csv_file(path, expected_label=1)
    attack_dfs.append(df)
    print(f" - {file_name}: {len(df)} rows")

normal_df_raw = pd.concat(normal_dfs, ignore_index=True)
attack_df_raw = pd.concat(attack_dfs, ignore_index=True)

print("\nRaw dataset:")
print(f"Normal rows: {len(normal_df_raw)}")
print(f"Attack rows: {len(attack_df_raw)}")
print(f"Total rows:  {len(normal_df_raw) + len(attack_df_raw)}")

print("\nDuplicate row counts before removing duplicates:")
print(f"Normal duplicate rows: {normal_df_raw.duplicated().sum()} / {len(normal_df_raw)}")
print(f"Attack duplicate rows: {attack_df_raw.duplicated().sum()} / {len(attack_df_raw)}")


# ============================================================
# STEP 2 — REMOVE DUPLICATES
# ============================================================

print_section("STEP 2 — REMOVING EXACT DUPLICATE ROWS")

normal_df = normal_df_raw.drop_duplicates().reset_index(drop=True)
attack_df = attack_df_raw.drop_duplicates().reset_index(drop=True)

removed_normal = len(normal_df_raw) - len(normal_df)
removed_attack = len(attack_df_raw) - len(attack_df)

print("After duplicate removal:")
print(f"Normal unique rows: {len(normal_df)}")
print(f"Attack unique rows: {len(attack_df)}")
print(f"Total unique rows:  {len(normal_df) + len(attack_df)}")

print("\nRemoved rows:")
print(f"Normal removed duplicates: {removed_normal}")
print(f"Attack removed duplicates: {removed_attack}")


# ============================================================
# STEP 3 — BALANCE DEDUPLICATED DATASET
# ============================================================

print_section("STEP 3 — BALANCING DEDUPLICATED DATASET")

samples_per_class = min(len(normal_df), len(attack_df))

normal_balanced = normal_df.sample(
    n=samples_per_class,
    random_state=RANDOM_STATE,
)

attack_balanced = attack_df.sample(
    n=samples_per_class,
    random_state=RANDOM_STATE,
)

df = pd.concat([normal_balanced, attack_balanced], ignore_index=True)
df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

print(f"Samples per class: {samples_per_class}")
print(f"Final deduplicated balanced dataset rows: {len(df)}")

print("\nLabel distribution:")
print(df[LABEL_COL].value_counts().sort_index())

print("\nDuplicate rows after balancing:")
print(f"{df.duplicated().sum()} / {len(df)}")


# ============================================================
# STEP 4 — BASIC FEATURE SUMMARY
# ============================================================

print_section("STEP 4 — BASIC FEATURE SUMMARY")

summary = df.groupby(LABEL_COL)[FEATURES].agg(["mean", "std", "min", "max"])
summary_path = os.path.join(REPORTS_DIR, "live_dedup_feature_summary.csv")
summary.to_csv(summary_path)

print(summary)
print(f"\nSaved feature summary to: {summary_path}")


# ============================================================
# STEP 5 — TRAIN/TEST SPLIT
# ============================================================

print_section("STEP 5 — TRAIN/TEST SPLIT")

X = df[FEATURES]
y = df[LABEL_COL].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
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
# STEP 6 — DEFINE MODELS
# ============================================================

print_section("STEP 6 — DEFINING MODELS")

models = {
    "logistic_regression": Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                ),
            ),
        ]
    ),

    "decision_tree": DecisionTreeClassifier(
        max_depth=8,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    ),
}

for model_name in models:
    print(" -", model_name)


# ============================================================
# STEP 7 — TRAIN AND EVALUATE
# ============================================================

print_section("STEP 7 — TRAINING AND EVALUATING MODELS")

results = []
trained_models = {}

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
        target_names=["Normal", "Attack"],
        digits=6,
    )

    print(f"Accuracy:             {acc:.6f}")
    print(f"Precision attack:     {precision:.6f}")
    print(f"Recall attack:        {recall:.6f}")
    print(f"F1 attack:            {f1:.6f}")
    print(f"False positive rate:  {false_positive_rate:.6f}")
    print(f"False negative rate:  {false_negative_rate:.6f}")
    print(f"Train time:           {train_time:.4f} seconds")
    print(f"Prediction time:      {prediction_time:.4f} seconds")

    print("\nClassification report:")
    print(report)

    print("Confusion matrix:")
    print(cm)

    model_path = os.path.join(MODELS_DIR, f"{name}_live_dedup_binary.joblib")
    joblib.dump(model, model_path)

    report_path = os.path.join(REPORTS_DIR, f"classification_report_{name}.txt")
    save_text(report_path, report)

    cm_path = os.path.join(REPORTS_DIR, f"confusion_matrix_{name}.csv")
    save_confusion_matrix(cm, cm_path)

    results.append(
        {
            "experiment": "Live_Deduplicated_Balanced",
            "model": name,
            "accuracy": acc,
            "precision_attack": precision,
            "recall_attack": recall,
            "f1_attack": f1,
            "false_positive_rate": false_positive_rate,
            "false_negative_rate": false_negative_rate,
            "train_time_sec": train_time,
            "prediction_time_sec": prediction_time,
            "model_path": model_path,
        }
    )

    trained_models[name] = model

    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name
        best_model = model


# ============================================================
# STEP 8 — SAVE MODEL COMPARISON
# ============================================================

print_section("STEP 8 — SAVING MODEL COMPARISON")

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="f1_attack", ascending=False)

comparison_path = os.path.join(REPORTS_DIR, "live_dedup_model_comparison.csv")
results_df.to_csv(comparison_path, index=False)

print(results_df)

best_model_path = os.path.join(MODELS_DIR, "best_live_dedup_model.joblib")
joblib.dump(best_model, best_model_path)

print("\nBest model:", best_model_name)
print("Best F1-score:", best_f1)


# ============================================================
# STEP 9 — FEATURE IMPORTANCE / COEFFICIENTS FOR ALL 3 MODELS
# ============================================================

print_section("STEP 9 — FEATURE IMPORTANCE FOR ALL 3 MODELS")

# 1. Logistic Regression coefficients
logistic_model = trained_models["logistic_regression"]
logistic_importance_path = os.path.join(
    REPORTS_DIR,
    "feature_importance_logistic_regression_coefficients.csv",
)
logistic_importance_df = print_and_save_logistic_regression_importance(
    model=logistic_model,
    features=FEATURES,
    output_path=logistic_importance_path,
)

# 2. Decision Tree feature importance
decision_tree_model = trained_models["decision_tree"]
decision_tree_importance_path = os.path.join(
    REPORTS_DIR,
    "feature_importance_decision_tree.csv",
)
decision_tree_importance_df = print_and_save_tree_importance(
    model=decision_tree_model,
    features=FEATURES,
    output_path=decision_tree_importance_path,
    title="Decision Tree feature importance",
)

# 3. Random Forest feature importance
random_forest_model = trained_models["random_forest"]
random_forest_importance_path = os.path.join(
    REPORTS_DIR,
    "feature_importance_random_forest.csv",
)
random_forest_importance_df = print_and_save_tree_importance(
    model=random_forest_model,
    features=FEATURES,
    output_path=random_forest_importance_path,
    title="Random Forest feature importance",
)


# ============================================================
# STEP 10 — SAVE METADATA
# ============================================================

print_section("STEP 10 — SAVING METADATA")

metadata = {
    "experiment": "Live Experiment 2",
    "name": "Duplicate-removed live dataset, balanced binary classification",
    "task": "binary classification",
    "label_mapping": {
        "normal": 0,
        "attack": 1,
    },
    "normal_files": NORMAL_FILES,
    "attack_files": ATTACK_FILES,
    "features": FEATURES,
    "raw_normal_rows": int(len(normal_df_raw)),
    "raw_attack_rows": int(len(attack_df_raw)),
    "unique_normal_rows": int(len(normal_df)),
    "unique_attack_rows": int(len(attack_df)),
    "removed_normal_duplicates": int(removed_normal),
    "removed_attack_duplicates": int(removed_attack),
    "samples_per_class_after_balancing": int(samples_per_class),
    "total_rows_after_balancing": int(len(df)),
    "duplicate_rows_after_balancing": int(df.duplicated().sum()),
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
    "models_trained": list(models.keys()),
    "best_model": best_model_name,
    "best_f1_score": float(best_f1),
    "best_model_path": best_model_path,
    "feature_importance_files": {
        "logistic_regression_coefficients": logistic_importance_path,
        "decision_tree": decision_tree_importance_path,
        "random_forest": random_forest_importance_path,
    },
    "note": (
        "Logistic Regression uses coefficients as feature importance. "
        "Decision Tree and Random Forest use feature_importances_. "
        "This experiment removes exact duplicate rows before balancing and training."
    ),
}

metadata_path = os.path.join(MODELS_DIR, "live_dedup_metadata.json")

with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)


# ============================================================
# DONE
# ============================================================

print_section("LIVE EXPERIMENT 2 DONE")

print("Saved model comparison:")
print(f" - {comparison_path}")

print("\nSaved models:")
print(f" - {os.path.join(MODELS_DIR, 'logistic_regression_live_dedup_binary.joblib')}")
print(f" - {os.path.join(MODELS_DIR, 'decision_tree_live_dedup_binary.joblib')}")
print(f" - {os.path.join(MODELS_DIR, 'random_forest_live_dedup_binary.joblib')}")
print(f" - {best_model_path}")

print("\nSaved feature importance files:")
print(f" - {logistic_importance_path}")
print(f" - {decision_tree_importance_path}")
print(f" - {random_forest_importance_path}")

print("\nSaved metadata:")
print(f" - {metadata_path}")