import pandas as pd
import glob
import os
from collections import Counter

DATA_DIR = "data/CICIoT2023"
files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))

label_counter = Counter()
total_rows = 0

print("=" * 80)
print("Checking CICIoT2023 label distribution")
print("=" * 80)

for i, file_path in enumerate(files, start=1):
    print(f"[{i}/{len(files)}] Reading labels from {os.path.basename(file_path)}")

    for chunk in pd.read_csv(file_path, usecols=["Label"], chunksize=200_000):
        labels = chunk["Label"].astype(str).str.upper().str.strip()
        label_counter.update(labels)
        total_rows += len(chunk)

print("\nTotal rows:", total_rows)

print("\nLabels:")
for label, count in label_counter.most_common():
  print(f"{str(label):30s} {count}")