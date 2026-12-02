
from pathlib import Path

import pandas as pd


# Resolve paths relative to the project directory,
# not the terminal's current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

TELEMETRY_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "server_telemetry_cleaned.csv"
)

INCIDENT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "incident_summary.csv"
)

METRIC_COLUMNS = [
    "cpu_utilization",
    "memory_utilization",
    "disk_utilization",
    "network_traffic_mbps",
    "temperature_c",
]


def load_telemetry():
    """Load cleaned server telemetry."""
    if not TELEMETRY_PATH.exists():
        raise FileNotFoundError(
            f"Telemetry file not found: {TELEMETRY_PATH}"
        )

    df = pd.read_csv(TELEMETRY_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    return df


def load_incidents():
    """Load detected incident summaries."""
    if not INCIDENT_PATH.exists():
        raise FileNotFoundError(
            f"Incident summary not found: {INCIDENT_PATH}"
        )

    return pd.read_csv(INCIDENT_PATH)


def list_incidents(server_id=None, incident_type=None, limit=20):
    """
    Retrieve incident summaries.

    Optional filters:
    - server_id: e.g. DC-102
    - incident_type: e.g. HIGH_CPU
    - limit: maximum number of results
    """
    if limit < 1:
        raise ValueError("limit must be at least 1.")

    incidents = load_incidents()

    if server_id:
        incidents = incidents[
            incidents["server_id"].astype(str).str.upper()
            == server_id.upper()
        ]

    if incident_type:
        incidents = incidents[
            incidents["incident_type"].astype(str).str.upper()
            == incident_type.upper()
        ]

    incidents = incidents.head(limit)

    return {
        "total_returned": len(incidents),
        "incidents": incidents.to_dict(orient="records"),
    }


def get_server_metrics(server_id):
    """
    Retrieve daily performance statistics for one server.
    """
    df = load_telemetry()

    server_df = df[
        df["server_id"].astype(str).str.upper()
        == server_id.upper()
    ].copy()

    if server_df.empty:
        return {
            "error": f"No telemetry found for server {server_id}."
        }

    summary = {}

    for metric in METRIC_COLUMNS:
        summary[metric] = {
            "average": round(float(server_df[metric].mean()), 2),
            "minimum": round(float(server_df[metric].min()), 2),
            "maximum": round(float(server_df[metric].max()), 2),
        }

    return {
        "server_id": server_id.upper(),
        "record_count": len(server_df),
        "first_timestamp": str(server_df["timestamp"].min()),
        "last_timestamp": str(server_df["timestamp"].max()),
        "metrics": summary,
    }


def get_incident_telemetry(
    server_id,
    start_time,
    end_time,
    limit=50
):
    """
    Retrieve detailed telemetry within a specified time window.
    """
    df = load_telemetry()

    start = pd.to_datetime(start_time)
    end = pd.to_datetime(end_time)

    if start > end:
        raise ValueError("start_time must be earlier than end_time.")

    if limit < 1:
        raise ValueError("limit must be at least 1.")

    filtered = df[
        (df["server_id"].astype(str).str.upper()
         == server_id.upper())
        & (df["timestamp"] >= start)
        & (df["timestamp"] <= end)
    ].copy()

    filtered = filtered.sort_values("timestamp")

    total_matches = len(filtered)

    # Limit the returned records to keep tool responses manageable.
    filtered = filtered.head(limit)

    filtered["timestamp"] = filtered["timestamp"].astype(str)

    return {
        "server_id": server_id.upper(),
        "requested_start_time": str(start),
        "requested_end_time": str(end),
        "total_matching_records": total_matches,
        "records_returned": len(filtered),
        "telemetry": filtered.to_dict(orient="records"),
    }


def compare_servers(metric="cpu_utilization"):
    """
    Compare average and maximum values across all servers.
    """
    if metric not in METRIC_COLUMNS:
        raise ValueError(
            f"Unsupported metric: {metric}. "
            f"Choose from: {METRIC_COLUMNS}"
        )

    df = load_telemetry()

    comparison = (
        df.groupby("server_id")
        .agg(
            average=(metric, "mean"),
            maximum=(metric, "max"),
            minimum=(metric, "min"),
        )
        .round(2)
        .reset_index()
        .sort_values("average", ascending=False)
    )

    return {
        "metric": metric,
        "server_comparison": comparison.to_dict(
            orient="records"
        ),
    }


if __name__ == "__main__":
    print("Testing incident tools...\n")

    print("1. Incidents:")
    print(list_incidents(server_id="DC-102"))

    print("\n2. Server metrics:")
    print(get_server_metrics("DC-102"))

    print("\n3. Server comparison:")
    print(compare_servers("cpu_utilization"))
