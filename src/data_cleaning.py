
import pandas as pd
from pathlib import Path


# 1. Define input and output file paths
input_path = Path("data/raw/server_telemetry.csv")
output_path = Path("data/processed/server_telemetry_cleaned.csv")

# 2. Load raw data
df = pd.read_csv(input_path)

print("Original dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())


# 3. Check missing values
print("\nMissing values per column:")
print(df.isnull().sum())


# 4. Remove duplicate records
duplicate_count = df.duplicated().sum()
df = df.drop_duplicates()

print("\nDuplicate records removed:", duplicate_count)


# 5. Convert timestamp into datetime format
df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

# 6. Convert metric columns into numeric values
metric_columns = [
    "cpu_utilization",
    "memory_utilization",
    "disk_utilization",
    "network_traffic_mbps",
    "temperature_c",
]

for column in metric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# 7. Remove rows with missing or invalid values
required_columns = [
    "timestamp",
    "server_id",
] + metric_columns

before_missing_removal = len(df)

df = df.dropna(subset=required_columns)

missing_rows_removed = before_missing_removal - len(df)


# 8. Validate metric ranges
valid_rows = (
    df["cpu_utilization"].between(0, 100)
    & df["memory_utilization"].between(0, 100)
    & df["disk_utilization"].between(0, 100)
    & (df["network_traffic_mbps"] >= 0)
    & df["temperature_c"].between(0, 120)
)

before_validation = len(df)

df = df[valid_rows].copy()

invalid_rows_removed = before_validation - len(df)


# 9. Sort records by server and timestamp
df = df.sort_values(
    by=["server_id", "timestamp"]
).reset_index(drop=True)


# 10. Save cleaned data
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)


# 11. Print data quality summary
print("\n========== DATA QUALITY REPORT ==========")
print("Original rows:", before_missing_removal + duplicate_count)
print("Duplicates removed:", duplicate_count)
print("Rows with missing/invalid required values removed:", missing_rows_removed)
print("Rows with out-of-range metrics removed:", invalid_rows_removed)
print("Cleaned rows:", len(df))
print("Final dataset shape:", df.shape)
print("Cleaned file saved to:", output_path)
print("=========================================")
