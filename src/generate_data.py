
import csv
import random
import math
from datetime import datetime, timedelta
from pathlib import Path


# Make the sample data reproducible
random.seed(42)

# Where to save the generated CSV file
output_path = Path("data/raw/server_telemetry.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

# Generate data for 5 fictional servers
server_ids = [
    "DC-101",
    "DC-102",
    "DC-103",
    "DC-104",
    "DC-105",
]

# Generate 24 hours of data, one record every 5 minutes
start_time = datetime(2026, 11, 30, 0, 0, 0)
interval = timedelta(minutes=5)
records_per_server = 24 * 60 // 5


with output_path.open("w", newline="") as csvfile:
    fieldnames = [
        "timestamp",
        "server_id",
        "cpu_utilization",
        "memory_utilization",
        "disk_utilization",
        "network_traffic_mbps",
        "temperature_c",
    ]

    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()

    for server_id in server_ids:
        for i in range(records_per_server):

            timestamp = start_time + i * interval

            # Normal operating metrics
            cpu = random.uniform(25, 65)
            memory = random.uniform(40, 75)
            disk = random.uniform(50, 80)
            network = random.uniform(100, 500)
            temperature = random.uniform(35, 65)

            # Simulate a CPU incident on DC-102
            if (
                server_id == "DC-102"
                and timestamp.hour == 14
            ):
                cpu = random.uniform(90, 99)
                network = random.uniform(600, 900)
                temperature = random.uniform(70, 85)

            # Simulate a memory incident on DC-104
            if (
                server_id == "DC-104"
                and timestamp.hour == 18
            ):
                memory = random.uniform(90, 98)

            # Add a small daily pattern to CPU utilization
            daily_pattern = 5 * math.sin(
                2 * math.pi * timestamp.hour / 24
            )
            cpu += daily_pattern

            # Keep utilization values within realistic limits
            cpu = max(0, min(cpu, 100))
            memory = max(0, min(memory, 100))
            disk = max(0, min(disk, 100))

            writer.writerow({
                "timestamp": timestamp.isoformat(),
                "server_id": server_id,
                "cpu_utilization": round(cpu, 2),
                "memory_utilization": round(memory, 2),
                "disk_utilization": round(disk, 2),
                "network_traffic_mbps": round(network, 2),
                "temperature_c": round(temperature, 2),
            })

print(f"Sample data generated: {output_path}")




import pandas as pd
import numpy as np

np.random.seed(42)

# Generate timestamps for 7 days
timestamps = pd.date_range(
    start="2026-11-01",
    periods=7 * 24 * 12,
    freq="5min"
)

servers = [
    f"DC-{i:03d}"
    for i in range(101, 111)
]

records = []

for server in servers:
    for timestamp in timestamps:

        cpu = np.random.normal(50, 10)
        memory = np.random.normal(65, 8)
        temperature = np.random.normal(65, 5)

        records.append({
            "timestamp": timestamp,
            "server_id": server,
            "cpu_usage": cpu,
            "memory_usage": memory,
            "temperature": temperature
        })

df = pd.DataFrame(records)

# Inject abnormal CPU usage
anomaly_rows = df.sample(100, random_state=42).index

df.loc[anomaly_rows, "cpu_usage"] = np.random.uniform(
    90, 100, size=len(anomaly_rows)
)

# Save raw data
df.to_csv("data/raw/telemetry.csv", index=False)

print(df.head())
print(f"Total records: {len(df)}")
