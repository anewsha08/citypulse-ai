"""
data_gen.py — Synthetic CNG Fleet Dataset Generator
Generates 500 rows of realistic waste management truck telemetry data.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

zones = ["North", "South", "East", "West", "Central"]
n = 500

dates = [datetime(2024, 1, 1) + timedelta(days=i % 90) for i in range(n)]
trucks = [f"TRK-{str(i % 20 + 1).zfill(3)}" for i in range(n)]

# CNG pressure: nominal 200-250 bar, occasional anomalies
pressure = np.random.normal(225, 15, n)
pressure[np.random.choice(n, 12)] = np.random.choice([155, 270, 290], 12)

data = pd.DataFrame({
    "date": dates,
    "truck_id": trucks,
    "zone": np.random.choice(zones, n),
    "bin_fill_pct": np.random.randint(20, 100, n),
    "fuel_kg": np.round(np.random.normal(18, 4, n), 2),
    "tank_pressure_bar": np.round(pressure, 1),
    "temp_celsius": np.random.randint(18, 42, n),
    "missed_pickup": np.random.choice([0, 1], n, p=[0.88, 0.12])
})

os.makedirs("data", exist_ok=True)
data.to_csv("data/fleet_logs.csv", index=False)
print(f"✅ Generated {len(data)} rows → data/fleet_logs.csv")
print(f"   Zones: {data['zone'].value_counts().to_dict()}")
print(f"   Pressure anomalies: {len(data[(data['tank_pressure_bar'] < 185) | (data['tank_pressure_bar'] > 265)])}")
print(f"   Missed pickups: {data['missed_pickup'].sum()} ({data['missed_pickup'].mean()*100:.1f}%)")
