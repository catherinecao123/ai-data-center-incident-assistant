
import pandas as pd
from pathlib import Path

INPUT_PATH = Path("data/processed/server_telemetry_cleaned.csv")
OUTPUT_DIR = Path("data/processed")

# Absolute operational thresholds
CPU_THRESHOLD = 85
MEMORY_THRESHOLD = 85
TEMPERATURE_THRESHOLD = 80

# Statistical anomaly threshold
ROBUST_Z_THRESHOLD = 3.5

# Telemetry is generated every 5 minutes.
# Allow a 10-minute gap when grouping consecutive anomalies.
MAX_GAP_MINUTES = 10

METRIC_COLUMNS = [
    "cpu_utilization",
    "memory_utilization",
    "disk_utilization",
    "network_traffic_mbps",
    "temperature_c",
]


def load_data(file_path):
    """Load cleaned telemetry data."""
    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    print(f"Loaded {len(df)} telemetry records.")

    return df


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
            avg_network=("network_traffic_mbps", "mean"),
        )
        .round(2)
        .reset_index()
        .sort_values("avg_cpu", ascending=False)
    )

    return summary


def calculate_robust_z_score(series):
    """
    Calculate robust z-scores using median and MAD.

    MAD = Median Absolute Deviation.

    Robust z-scores help identify unusual values without
    being overly influenced by extreme readings.
    """
    median_value = series.median()

    absolute_deviation = (series - median_value).abs()
    mad = absolute_deviation.median()

    if mad > 0:
        robust_z = 0.6745 * (series - median_value) / mad
    else:
        # Fallback when the median absolute deviation is zero.
        standard_deviation = series.std()

        if standard_deviation > 0:
            robust_z = (
                series - median_value
            ) / standard_deviation
        else:
            robust_z = pd.Series(
                0.0,
                index=series.index
            )

    return robust_z


def detect_anomalies(df):
    """
    Detect unusual telemetry readings using:
    1. Absolute operational thresholds
    2. Statistical deviations from each server's baseline
    """
    df = df.copy()

    # Store statistical anomaly scores.
    score_columns = []

    for metric in METRIC_COLUMNS:
        score_column = f"{metric}_robust_z"
        score_columns.append(score_column)

        df[score_column] = (
            df.groupby("server_id")[metric]
            .transform(calculate_robust_z_score)
        )

    # Absolute operational thresholds.
    df["high_cpu"] = (
        df["cpu_utilization"] >= CPU_THRESHOLD
    )

    df["high_memory"] = (
        df["memory_utilization"] >= MEMORY_THRESHOLD
    )

    df["high_temperature"] = (
        df["temperature_c"] >= TEMPERATURE_THRESHOLD
    )

    # Statistical anomalies.
    df["cpu_anomaly"] = (
        df["cpu_utilization_robust_z"]
        >= ROBUST_Z_THRESHOLD
    )

    df["memory_anomaly"] = (
        df["memory_utilization_robust_z"]
        >= ROBUST_Z_THRESHOLD
    )

    df["disk_anomaly"] = (
        df["disk_utilization_robust_z"]
        >= ROBUST_Z_THRESHOLD
    )

    df["network_anomaly"] = (
        df["network_traffic_mbps_robust_z"]
        >= ROBUST_Z_THRESHOLD
    )

    df["temperature_anomaly"] = (
        df["temperature_c_robust_z"]
        >= ROBUST_Z_THRESHOLD
    )

    # Combine absolute thresholds and statistical anomalies.
    df["cpu_flag"] = df["high_cpu"] | df["cpu_anomaly"]

    df["memory_flag"] = (
        df["high_memory"] | df["memory_anomaly"]
    )

    df["temperature_flag"] = (
        df["high_temperature"]
        | df["temperature_anomaly"]
    )

    df["disk_flag"] = df["disk_anomaly"]

    df["network_flag"] = df["network_anomaly"]

    flag_columns = [
        "cpu_flag",
        "memory_flag",
        "disk_flag",
        "network_flag",
        "temperature_flag",
    ]

    # Count how many different metrics are abnormal.
    df["anomaly_count"] = df[flag_columns].sum(axis=1)

    # Create a readable list of anomaly types.
    def get_anomaly_types(row):
        anomaly_types = []

        if row["cpu_flag"]:
            anomaly_types.append("HIGH_CPU")

        if row["memory_flag"]:
            anomaly_types.append("HIGH_MEMORY")

        if row["disk_flag"]:
            anomaly_types.append("HIGH_DISK")

        if row["network_flag"]:
            anomaly_types.append("HIGH_NETWORK")

        if row["temperature_flag"]:
            anomaly_types.append("HIGH_TEMPERATURE")

        return ", ".join(anomaly_types)

    df["anomaly_types"] = df.apply(
        get_anomaly_types,
        axis=1
    )

    # Keep only abnormal telemetry records.
    anomalies = df[df["anomaly_count"] > 0].copy()

    return anomalies


def assign_severity(row):
    """Assign severity based on anomaly count and metric values."""
    if (
        row["cpu_utilization"] >= 95
        or row["memory_utilization"] >= 95
        or row["temperature_c"] >= 90
        or row["anomaly_count"] >= 3
    ):
        return "CRITICAL"

    if (
        row["cpu_utilization"] >= 85
        or row["memory_utilization"] >= 85
        or row["temperature_c"] >= 80
        or row["anomaly_count"] >= 2
    ):
        return "HIGH"

    return "MEDIUM"


def group_incidents(anomalies):
    """
    Group consecutive anomalous readings from the same server
    into incident windows.
    """
    if anomalies.empty:
        return pd.DataFrame(
            columns=[
                "server_id",
                "incident_id",
                "incident_types",
                "severity",
                "event_count",
                "first_seen",
                "last_seen",
                "duration_minutes",
                "max_cpu",
                "max_memory",
                "max_temperature",
                "max_network",
            ]
        )

    anomalies = anomalies.copy()

    anomalies = anomalies.sort_values(
        ["server_id", "timestamp"]
    )

    incident_groups = []

    for server_id, server_data in anomalies.groupby("server_id"):
        server_data = server_data.copy()

        # Time difference from the previous abnormal reading.
        time_gap = server_data["timestamp"].diff()

        # Start a new incident if the gap is too large.
        new_incident = (
            time_gap.isna()
            | (
                time_gap
                > pd.Timedelta(minutes=MAX_GAP_MINUTES)
            )
        )

        server_data["incident_group"] = (
            new_incident.cumsum()
        )

        for group_number, incident_data in server_data.groupby(
            "incident_group"
        ):
            incident_types = sorted(
                set(
                    incident_type
                    for types in incident_data["anomaly_types"]
                    for incident_type in types.split(", ")
                )
            )

            severity_values = incident_data.apply(
                assign_severity,
                axis=1
            )

            severity_order = {
                "MEDIUM": 1,
                "HIGH": 2,
                "CRITICAL": 3,
            }

            highest_severity = max(
                severity_values,
                key=lambda value: severity_order[value]
            )

            first_seen = incident_data["timestamp"].min()
            last_seen = incident_data["timestamp"].max()

            duration_minutes = (
                last_seen - first_seen
            ).total_seconds() / 60

            incident_groups.append(
                {
                    "server_id": server_id,
                    "incident_id": (
                        f"{server_id}-INC-{group_number:03d}"
                    ),
                    "incident_types": ", ".join(
                        incident_types
                    ),
                    "severity": highest_severity,
                    "event_count": len(incident_data),
                    "first_seen": first_seen,
                    "last_seen": last_seen,
                    "duration_minutes": duration_minutes,
                    "max_cpu": incident_data[
                        "cpu_utilization"
                    ].max(),
                    "max_memory": incident_data[
                        "memory_utilization"
                    ].max(),
                    "max_temperature": incident_data[
                        "temperature_c"
                    ].max(),
                    "max_network": incident_data[
                        "network_traffic_mbps"
                    ].max(),
                }
            )

    incident_windows = pd.DataFrame(incident_groups)

    return incident_windows


def save_reports(
    server_summary,
    anomalies,
    incident_windows,
):
    """Save analysis outputs to the processed data directory."""
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    server_summary.to_csv(
        OUTPUT_DIR / "server_summary.csv",
        index=False
    )

    anomalies.to_csv(
        OUTPUT_DIR / "detected_incidents.csv",
        index=False
    )

    incident_windows.to_csv(
        OUTPUT_DIR / "incident_windows.csv",
        index=False
    )

    print("\nReports saved successfully!")


def main():
    df = load_data(INPUT_PATH)

    server_summary = generate_server_summary(df)

    anomalies = detect_anomalies(df)

    incident_windows = group_incidents(anomalies)

    print("\n========== SERVER PERFORMANCE ==========")
    print(server_summary.to_string(index=False))

    print("\n========== DETECTED ANOMALIES ==========")
    print("Total abnormal telemetry records:", len(anomalies))

    if not anomalies.empty:
        print(
            anomalies[
                [
                    "timestamp",
                    "server_id",
                    "anomaly_types",
                    "anomaly_count",
                ]
            ].to_string(index=False)
        )

    print("\n========== INCIDENT WINDOWS ==========")

    if not incident_windows.empty:
        print(
            incident_windows[
                [
                    "server_id",
                    "incident_id",
                    "incident_types",
                    "severity",
                    "event_count",
                    "first_seen",
                    "last_seen",
                ]
            ].to_string(index=False)
        )
    else:
        print("No incidents detected.")

    print(
        "\nTotal incident windows:",
        len(incident_windows)
    )

    save_reports(
        server_summary,
        anomalies,
        incident_windows,
    )


if __name__ == "__main__":
    main()
