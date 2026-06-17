import pandas as pd
import glob
import os

DATA_DIR = "data/CICIoT2023"

files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))

print("=" * 80)
print("CICIoT2023 Dataset Check")
print("=" * 80)

print(f"Number of CSV files found: {len(files)}")

if len(files) == 0:
    print("[ERROR] No CSV files found.")
    print("Make sure your files are inside: data/CICIoT2023/")
    exit()

print("\nFirst 5 files:")
for f in files[:5]:
    print(" -", f)

first_file = files[0]
print("\nReading first file:", first_file)

df = pd.read_csv(first_file, nrows=5)

print("\nColumns:")
for col in df.columns:
    print(" -", col)

print("\nFirst 5 rows:")
print(df.head())

if "label" in df.columns:
    print("\nLabel values in first file:")
    print(df["label"].value_counts())
elif "Label" in df.columns:
    print("\nLabel values in first file:")
    print(df["Label"].value_counts())
else:
    print("\n[WARNING] No label column found in first file.")