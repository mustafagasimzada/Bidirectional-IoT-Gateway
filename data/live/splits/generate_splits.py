"""
data/live/splits/generate_splits.py

Generates profile-based (device/attack-type aware) train/test index
files for data/live/inbound.csv and data/live/outbound.csv.

Why profile-based rather than random row splits
--------------------------------------------------
A naive random row-level train/test split risks leaking
device-specific traffic signatures between train and test: rows from
the same capture session (e.g. normal_camera_v3.csv) are highly
correlated in time and behavior, so a model could "memorize" a
session's idiosyncrasies rather than learning generalizable attack
signatures. Splitting by source_file (i.e. by device/profile) instead
ensures that, for held-out profiles, the model has never seen that
device's specific traffic pattern during training -- closer to the
leave-one-device-out evaluation in results/leave_one_device_out_results.csv,
but producing one fixed, reproducible split rather than a full
leave-one-out sweep (the latter is handled separately by
experiments/stage1_nbaiot.py-style scripts when needed).

Output
------
For each direction, writes two plain-text files containing row indices
(0-based, relative to the corresponding data/live/{direction}.csv after
reading with pandas.read_csv) into TRAIN and TEST:

    data/live/splits/inbound_train_idx.txt
    data/live/splits/inbound_test_idx.txt
    data/live/splits/outbound_train_idx.txt
    data/live/splits/outbound_test_idx.txt

By default, roughly 80% of *profiles* (not rows) go to train and 20% to
test, separately within the normal and attack profile groups, so both
splits contain a mix of normal and attack traffic rather than, e.g., all
attack profiles ending up in test.

Usage
-----
    python data/live/splits/generate_splits.py
    python data/live/splits/generate_splits.py --seed 7 --test-frac 0.25
"""

from __future__ import annotations

import argparse
import os
import random

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..")
SPLITS_DIR = os.path.dirname(__file__)


def split_profiles(profiles: list, test_frac: float, rng: random.Random) -> tuple:
    profiles = sorted(profiles)  # deterministic ordering before shuffling
    rng.shuffle(profiles)

    n_test = max(1, round(len(profiles) * test_frac))
    test_profiles = set(profiles[:n_test])
    train_profiles = set(profiles[n_test:])
    return train_profiles, test_profiles


def generate_split_for_direction(direction: str, test_frac: float, seed: int) -> dict:
    csv_path = os.path.join(DATA_DIR, f"{direction}.csv")
    df = pd.read_csv(csv_path)

    if "source_file" not in df.columns or "label" not in df.columns:
        raise ValueError(f"{csv_path} must contain 'source_file' and 'label' columns.")

    normal_profiles = sorted(df.loc[df["label"] == 0, "source_file"].unique().tolist())
    attack_profiles = sorted(df.loc[df["label"] == 1, "source_file"].unique().tolist())

    rng = random.Random(seed)

    normal_train, normal_test = split_profiles(normal_profiles, test_frac, rng)
    attack_train, attack_test = split_profiles(attack_profiles, test_frac, rng)

    train_profiles = normal_train | attack_train
    test_profiles = normal_test | attack_test

    train_idx = df.index[df["source_file"].isin(train_profiles)].tolist()
    test_idx = df.index[df["source_file"].isin(test_profiles)].tolist()

    train_path = os.path.join(SPLITS_DIR, f"{direction}_train_idx.txt")
    test_path = os.path.join(SPLITS_DIR, f"{direction}_test_idx.txt")

    with open(train_path, "w", encoding="utf-8") as f:
        f.write("\n".join(str(i) for i in train_idx))
        f.write("\n")

    with open(test_path, "w", encoding="utf-8") as f:
        f.write("\n".join(str(i) for i in test_idx))
        f.write("\n")

    summary = {
        "direction": direction,
        "train_profiles": sorted(train_profiles),
        "test_profiles": sorted(test_profiles),
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "train_label_balance": df.loc[train_idx, "label"].value_counts().to_dict(),
        "test_label_balance": df.loc[test_idx, "label"].value_counts().to_dict(),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate profile-based train/test splits for data/live/.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for profile shuffling (default: 42)")
    parser.add_argument("--test-frac", type=float, default=0.2, help="Fraction of profiles assigned to test (default: 0.2)")
    args = parser.parse_args()

    for direction in ["inbound", "outbound"]:
        summary = generate_split_for_direction(direction, args.test_frac, args.seed)
        print(f"=== {direction} ===")
        print(f"  Train profiles ({len(summary['train_profiles'])}): {summary['train_profiles']}")
        print(f"  Test profiles  ({len(summary['test_profiles'])}): {summary['test_profiles']}")
        print(f"  Train rows: {summary['train_rows']}  | label balance: {summary['train_label_balance']}")
        print(f"  Test rows:  {summary['test_rows']}  | label balance: {summary['test_label_balance']}")
        print()


if __name__ == "__main__":
    main()
