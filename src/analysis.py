
import pandas as pd
from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_PATH = Path("data/processed/server_telemetry_cleaned.csv")
OUTPUT_DIR = Path("data/processed")

CPU_THRESHOLD = 85
MEMORY_THRESHOLD = 85


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data(file_path):
    """Load cleaned telemetry data."""

    df = pd.read_csv(file_path)

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    print(f"Loaded {len(df)} telemetry records.")

    return df


# ==========================================
# 3. SERVER PERFORMANCE SUMMARY
# ==========================================

def generate_server_summary(df):
    """Calculate average and maximum metrics per server."""

    summary = (
        df.groupby("server_id")
        .agg(
            avg_cpu=("cpu_utilization", "mean"),
            max_cpu=("cpu_utilization", "max"),
            avg_memory=("memory_utilization", "mean"),
            max_memory=("memory_utilization", "max"),
            avg_temperature=("temperature_c", "mean"),
            max_temperature=("temperature_c", "max"),
            avg_network=("network_traffic_mbps", "mean")
        )
        .round(2)
        .reset_index()
        .sort_values("avg_cpu", ascending=False)
    )

    return summary


# ==========================================
# 4. DETECT ABNORMAL METRICS
# ==========================================

def detect_incidents(df):
    """Identify records exceeding operational thresholds."""

    incidents = df[
        (df["cpu_utilization"] >= CPU_THRESHOLD)
        | (df["memory_utilization"] >= MEMORY_THRESHOLD)
    ].copy()

    # Assign incident types
    incidents["incident_type"] = incidents.apply(
        lambda row: (
            "HIGH_CPU_AND_MEMORY"
            if row["cpu_utilization"] >= CPU_THRESHOLD
            and row["memory_utilization"] >= MEMORY_THRESHOLD
            else "HIGH_CPU"
            if row["cpu_utilization"] >= CPU_THRESHOLD
            else "HIGH_MEMORY"
        ),
        axis=1
    )

    return incidents


# ==========================================
# 5. GENERATE INCIDENT SUMMARY
# ==========================================

def summarize_incidents(incidents):

    if incidents.empty:
        return pd.DataFrame(
            columns=[
                "server_id",
                "incident_type",
                "event_count",
                "first_seen",
                "last_seen",
                "max_cpu",
                "max_memory",
                "max_temperature",
            ]
        )

    summary = (
        incidents.groupby(["server_id", "incident_type"])
        .agg(
            event_count=("timestamp", "count"),
            first_seen=("timestamp", "min"),
            last_seen=("timestamp", "max"),
            max_cpu=("cpu_utilization", "max"),
            max_memory=("memory_utilization", "max"),
            max_temperature=("temperature_c", "max")
        )
        .round(2)
        .reset_index()
    )

    return summary


# ==========================================
# 6. SAVE REPORTS
# ==========================================

def save_reports(server_summary, incidents, incident_summary):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    server_summary.to_csv(
        OUTPUT_DIR / "server_summary.csv",
        index=False
    )

    incidents.to_csv(
        OUTPUT_DIR / "detected_incidents.csv",
        index=False
    )

    incident_summary.to_csv(
        OUTPUT_DIR / "incident_summary.csv",
        index=False
    )

    print("\nReports saved successfully!")


# ==========================================
# 7. MAIN WORKFLOW
# ==========================================

def main():

    df = load_data(INPUT_PATH)

    server_summary = generate_server_summary(df)

    incidents = detect_incidents(df)

    incident_summary = summarize_incidents(incidents)

    print("\n========== SERVER PERFORMANCE ==========")
    print(server_summary.to_string(index=False))

    print("\n========== INCIDENT SUMMARY ==========")
    print(incident_summary.to_string(index=False))

    print("\nTotal incident records:", len(incidents))

    save_reports(
        server_summary,
        incidents,
        incident_summary
    )


if __name__ == "__main__":
    main()
