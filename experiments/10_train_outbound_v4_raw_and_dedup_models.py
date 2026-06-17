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

DATA_DIR = "data/live_v3/outbound_v4"

BASE_MODELS_DIR = "models/outbound_v4"
BASE_REPORTS_DIR = "reports/outbound_v4"

os.makedirs(BASE_MODELS_DIR, exist_ok=True)
os.makedirs(BASE_REPORTS_DIR, exist_ok=True)


# ============================================================
# FILES
# ============================================================

NORMAL_FILES = [
    "outbound_camera_v3.csv",
    "outbound_doorbell_v3.csv",
    "outbound_speaker_v3.csv",
]

ATTACK_FILES = [
    "outbound_attack_v3.csv",
    "outbound_attack_udp_v3.csv",
    "outbound_attack_scan_v3.csv",
    "outbound_attack_rand_v3.csv",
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
    "unique_dst_ips_1s",
    "syn_ratio_1s",
]

LABEL_COL = "label"


# ============================================================
# HELPERS
# ============================================================

def print_section(title: str) -> None:
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def read_csv_file(path: str, expected_label: int) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path)

    # Compatibility fix:
    # One uploaded rand attack file may contain unique_src_ips_1s instead of unique_dst_ips_1s.
    # For outbound detection we need unique_dst_ips_1s.
    if "unique_dst_ips_1s" not in df.columns and "unique_src_ips_1s" in df.columns:
        print(f"[WARNING] {os.path.basename(path)} has unique_src_ips_1s, not unique_dst_ips_1s.")
        print("[WARNING] Renaming unique_src_ips_1s -> unique_dst_ips_1s for training compatibility.")
        print("[WARNING] Confirm with Mustafa whether this column really means destination IP count.")
        df = df.rename(columns={"unique_src_ips_1s": "unique_dst_ips_1s"})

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

    # Force correct binary label for safety.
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
    )

    total_abs = importance_df["absolute_importance"].sum()

    if total_abs > 0:
        importance_df["normalized_importance_out_of_1"] = (
            importance_df["absolute_importance"] / total_abs
        )
    else:
        importance_df["normalized_importance_out_of_1"] = 0.0

    importance_df = importance_df.sort_values(
        by="absolute_importance",
        ascending=False,
    )

    importance_df.to_csv(output_path, index=False)

    print("\nLogistic Regression coefficient importance:")
    print(importance_df)

    print("\nCoefficient meaning:")
    print(" - Positive coefficient  => higher value pushes prediction toward ATTACK")
    print(" - Negative coefficient  => higher value pushes prediction toward NORMAL")
    print(" - Normalized importance => importance out of 1")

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


def load_outbound_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    print_section("LOADING OUTBOUND V4 DATASET")

    normal_dfs = []
    attack_dfs = []

    print("\nLoading outbound normal files:")
    for file_name in NORMAL_FILES:
        path = os.path.join(DATA_DIR, file_name)
        df = read_csv_file(path, expected_label=0)
        normal_dfs.append(df)
        print(f" - {file_name}: {len(df)} rows, duplicates={df.duplicated().sum()}")

    print("\nLoading outbound attack files:")
    for file_name in ATTACK_FILES:
        path = os.path.join(DATA_DIR, file_name)
        df = read_csv_file(path, expected_label=1)
        attack_dfs.append(df)
        print(f" - {file_name}: {len(df)} rows, duplicates={df.duplicated().sum()}")

    normal_df = pd.concat(normal_dfs, ignore_index=True)
    attack_df = pd.concat(attack_dfs, ignore_index=True)

    print("\nRaw outbound dataset:")
    print(f"Normal rows: {len(normal_df)}")
    print(f"Attack rows: {len(attack_df)}")
    print(f"Total rows:  {len(normal_df) + len(attack_df)}")

    print("\nDuplicate row counts:")
    print(f"Normal duplicate rows: {normal_df.duplicated().sum()} / {len(normal_df)}")
    print(f"Attack duplicate rows: {attack_df.duplicated().sum()} / {len(attack_df)}")

    print("\nLabel distribution:")
    full_df = pd.concat([normal_df, attack_df], ignore_index=True)
    print(full_df[LABEL_COL].value_counts().sort_index())

    return normal_df, attack_df


def run_experiment(
    experiment_name: str,
    normal_df_input: pd.DataFrame,
    attack_df_input: pd.DataFrame,
    remove_duplicates: bool,
) -> None:
    print_section(f"STARTING EXPERIMENT: {experiment_name.upper()}")

    models_dir = os.path.join(BASE_MODELS_DIR, experiment_name)
    reports_dir = os.path.join(BASE_REPORTS_DIR, experiment_name)

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    normal_df = normal_df_input.copy()
    attack_df = attack_df_input.copy()

    raw_normal_rows = len(normal_df)
    raw_attack_rows = len(attack_df)

    raw_normal_duplicates = int(normal_df.duplicated().sum())
    raw_attack_duplicates = int(attack_df.duplicated().sum())

    if remove_duplicates:
        print_section("REMOVING DUPLICATES")

        normal_df = normal_df.drop_duplicates().reset_index(drop=True)
        attack_df = attack_df.drop_duplicates().reset_index(drop=True)

        print(f"Normal unique rows: {len(normal_df)}")
        print(f"Attack unique rows: {len(attack_df)}")
        print(f"Removed normal duplicates: {raw_normal_rows - len(normal_df)}")
        print(f"Removed attack duplicates: {raw_attack_rows - len(attack_df)}")
    else:
        print_section("USING RAW DATASET WITHOUT REMOVING DUPLICATES")
        print("No duplicate removal applied.")

    # Check suspicious transition rows in attack data:
    # Attack rows that look like normal large-packet non-SYN traffic.
    print_section("CHECKING POSSIBLE NORMAL-LIKE TRANSITION ROWS IN ATTACK DATA")

    possible_transition_rows = attack_df[
        (attack_df["syn_ratio_1s"] == 0) &
        (attack_df["avg_packet_size_1s"] > 200)
    ]

    print(f"Possible transition rows inside attack data: {len(possible_transition_rows)}")

    if len(possible_transition_rows) > 0:
        print("\nFirst few possible transition rows:")
        print(possible_transition_rows.head())

    # Balance classes:
    # Normal has 6000, attacks have 8000 in raw.
    # We use min class count.
    print_section("BALANCING DATASET")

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
    print(f"Final balanced dataset rows: {len(df)}")

    print("\nLabel distribution:")
    print(df[LABEL_COL].value_counts().sort_index())

    print("\nDuplicate rows after balancing:")
    print(f"{df.duplicated().sum()} / {len(df)}")

    # Feature summary
    print_section("FEATURE SUMMARY")

    summary = df.groupby(LABEL_COL)[FEATURES].agg(["mean", "std", "min", "max"])
    summary_path = os.path.join(reports_dir, f"{experiment_name}_feature_summary.csv")
    summary.to_csv(summary_path)

    print(summary)
    print(f"\nSaved feature summary to: {summary_path}")

    # Train/test split
    print_section("TRAIN/TEST SPLIT")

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

    # Define models
    print_section("DEFINING MODELS")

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

    # Train/evaluate
    print_section("TRAINING AND EVALUATING MODELS")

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
            target_names=["Outbound_Normal", "Outbound_Attack"],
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

        model_path = os.path.join(models_dir, f"{name}_{experiment_name}.joblib")
        joblib.dump(model, model_path)

        report_path = os.path.join(reports_dir, f"classification_report_{name}.txt")
        save_text(report_path, report)

        cm_path = os.path.join(reports_dir, f"confusion_matrix_{name}.csv")
        save_confusion_matrix(cm, cm_path)

        results.append(
            {
                "experiment": experiment_name,
                "remove_duplicates": remove_duplicates,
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

    # Save comparison
    print_section("SAVING MODEL COMPARISON")

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="f1_attack", ascending=False)

    comparison_path = os.path.join(reports_dir, f"{experiment_name}_model_comparison.csv")
    results_df.to_csv(comparison_path, index=False)

    print(results_df)

    best_model_path = os.path.join(models_dir, f"best_{experiment_name}_model.joblib")
    joblib.dump(best_model, best_model_path)

    print("\nBest model:", best_model_name)
    print("Best F1-score:", best_f1)

    # Feature importance
    print_section("FEATURE IMPORTANCE FOR ALL 3 MODELS")

    logistic_model = trained_models["logistic_regression"]
    logistic_importance_path = os.path.join(
        reports_dir,
        "feature_importance_logistic_regression_coefficients.csv",
    )
    print_and_save_logistic_regression_importance(
        model=logistic_model,
        features=FEATURES,
        output_path=logistic_importance_path,
    )

    decision_tree_model = trained_models["decision_tree"]
    decision_tree_importance_path = os.path.join(
        reports_dir,
        "feature_importance_decision_tree.csv",
    )
    print_and_save_tree_importance(
        model=decision_tree_model,
        features=FEATURES,
        output_path=decision_tree_importance_path,
        title="Decision Tree feature importance",
    )

    random_forest_model = trained_models["random_forest"]
    random_forest_importance_path = os.path.join(
        reports_dir,
        "feature_importance_random_forest.csv",
    )
    print_and_save_tree_importance(
        model=random_forest_model,
        features=FEATURES,
        output_path=random_forest_importance_path,
        title="Random Forest feature importance",
    )

    # Save selected features JSON
    selected_features = {
        "direction": "outbound",
        "experiment": experiment_name,
        "remove_duplicates": remove_duplicates,
        "task": "binary classification",
        "label_mapping": {
            "0": "normal_outbound",
            "1": "botnet_like_outbound_attack",
        },
        "features": FEATURES,
        "best_model": best_model_name,
        "best_model_path": best_model_path,
        "note": (
            "Outbound model uses unique_dst_ips_1s. "
            "This model detects simulated outbound botnet-like traffic including SYN, UDP, scan, and rand-style attacks."
        ),
    }

    selected_features_path = os.path.join(
        models_dir,
        f"selected_features_{experiment_name}.json",
    )

    with open(selected_features_path, "w", encoding="utf-8") as f:
        json.dump(selected_features, f, indent=4)

    # Save metadata
    metadata = {
        "experiment": experiment_name,
        "direction": "outbound",
        "remove_duplicates": remove_duplicates,
        "task": "binary classification",
        "label_mapping": {
            "normal_outbound": 0,
            "outbound_attack": 1,
        },
        "normal_files": NORMAL_FILES,
        "attack_files": ATTACK_FILES,
        "features": FEATURES,
        "raw_normal_rows": int(raw_normal_rows),
        "raw_attack_rows": int(raw_attack_rows),
        "raw_normal_duplicates": int(raw_normal_duplicates),
        "raw_attack_duplicates": int(raw_attack_duplicates),
        "normal_rows_used_before_balancing": int(len(normal_df)),
        "attack_rows_used_before_balancing": int(len(attack_df)),
        "samples_per_class_after_balancing": int(samples_per_class),
        "total_rows_after_balancing": int(len(df)),
        "duplicate_rows_after_balancing": int(df.duplicated().sum()),
        "possible_transition_rows_in_attack": int(len(possible_transition_rows)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "models_trained": list(models.keys()),
        "best_model": best_model_name,
        "best_f1_score": float(best_f1),
        "best_model_path": best_model_path,
        "selected_features_path": selected_features_path,
        "important_note": (
            "This outbound dataset should be described as simulated outbound botnet-like traffic, "
            "not real Mirai-infected camera traffic."
        ),
    }

    metadata_path = os.path.join(models_dir, f"{experiment_name}_metadata.json")

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print_section(f"EXPERIMENT DONE: {experiment_name.upper()}")

    print("Saved model comparison:")
    print(f" - {comparison_path}")

    print("\nSaved best model:")
    print(f" - {best_model_path}")

    print("\nSaved selected features:")
    print(f" - {selected_features_path}")

    print("\nSaved metadata:")
    print(f" - {metadata_path}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    normal_df_all, attack_df_all = load_outbound_dataset()

    run_experiment(
        experiment_name="outbound_v4_raw",
        normal_df_input=normal_df_all,
        attack_df_input=attack_df_all,
        remove_duplicates=False,
    )

    run_experiment(
        experiment_name="outbound_v4_dedup",
        normal_df_input=normal_df_all,
        attack_df_input=attack_df_all,
        remove_duplicates=True,
    )

    print_section("ALL OUTBOUND V4 EXPERIMENTS DONE")

    print("Raw model folder:")
    print(" - models/outbound_v4/outbound_v4_raw")

    print("\nDedup model folder:")
    print(" - models/outbound_v4/outbound_v4_dedup")

    print("\nFor Mustafa live deployment, usually send RAW-trained best model:")
    print(" - models/outbound_v4/outbound_v4_raw/best_outbound_v4_raw_model.joblib")
    print(" - models/outbound_v4/outbound_v4_raw/selected_features_outbound_v4_raw.json")