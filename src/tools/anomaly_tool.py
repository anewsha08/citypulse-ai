"""
anomaly_tool.py — Statistical CNG pressure & fuel anomaly detector.
Uses IQR + threshold-based detection mirroring Cummins sensor validation patterns.
"""
import pandas as pd
import numpy as np
from langchain.tools import BaseTool


class AnomalyDetectorTool(BaseTool):
    name: str = "anomaly_detector"
    description: str = (
        "Detects CNG tank pressure anomalies and abnormal fuel consumption in the fleet. "
        "Returns a structured report with truck IDs, severity levels (LOW/MEDIUM/HIGH/CRITICAL), "
        "and recommended actions. Use when asked about safety, anomalies, or abnormal readings."
    )

    # CNG operating thresholds (bar)
    PRESSURE_CRITICAL_LOW: float = 170.0
    PRESSURE_WARNING_LOW: float = 185.0
    PRESSURE_WARNING_HIGH: float = 260.0
    PRESSURE_CRITICAL_HIGH: float = 275.0

    def _classify_pressure(self, val: float) -> tuple[str, str]:
        """Returns (severity, description)."""
        if val < self.PRESSURE_CRITICAL_LOW:
            return "CRITICAL", "Severe under-pressure — possible tank leak or sensor fault"
        if val < self.PRESSURE_WARNING_LOW:
            return "HIGH", "Low pressure — inspect regulator and refuel immediately"
        if val > self.PRESSURE_CRITICAL_HIGH:
            return "CRITICAL", "Over-pressure — relief valve may be stuck; pull vehicle NOW"
        if val > self.PRESSURE_WARNING_HIGH:
            return "MEDIUM", "Elevated pressure — schedule inspection within 24 h"
        return "NORMAL", "Within operating range"

    def _run(self, query: str = "") -> str:
        df = pd.read_csv("data/fleet_logs.csv")
        df["date"] = pd.to_datetime(df["date"])

        lines = ["=" * 60, "  CITYPULSE AI — ANOMALY DETECTION REPORT", "=" * 60]

        # ── 1. Pressure anomalies ──────────────────────────────────
        pressure_mask = (
            (df["tank_pressure_bar"] < self.PRESSURE_WARNING_LOW) |
            (df["tank_pressure_bar"] > self.PRESSURE_WARNING_HIGH)
        )
        p_df = df[pressure_mask].copy()
        p_df["severity"], p_df["note"] = zip(
            *p_df["tank_pressure_bar"].apply(self._classify_pressure)
        )

        lines.append(f"\n🔵 CNG TANK PRESSURE — {len(p_df)} anomaly event(s) detected")
        if p_df.empty:
            lines.append("   ✅ All tanks operating within safe range (185–260 bar)")
        else:
            for _, r in p_df.sort_values("severity").iterrows():
                icon = "🚨" if r["severity"] == "CRITICAL" else "⚠️"
                lines.append(
                    f"   {icon} [{r['severity']}] {r['truck_id']} | Zone: {r['zone']} | "
                    f"{r['tank_pressure_bar']} bar | {r['date'].date()}"
                )
                lines.append(f"      → {r['note']}")

        # ── 2. Fuel anomalies (>2σ from mean) ─────────────────────
        fuel_mean = df["fuel_kg"].mean()
        fuel_std = df["fuel_kg"].std()
        fuel_mask = (
            (df["fuel_kg"] > fuel_mean + 2 * fuel_std) |
            (df["fuel_kg"] < fuel_mean - 2 * fuel_std)
        )
        f_df = df[fuel_mask].copy()

        lines.append(f"\n⛽ FUEL CONSUMPTION — {len(f_df)} outlier record(s)")
        lines.append(f"   Fleet baseline: {fuel_mean:.2f} ± {fuel_std:.2f} kg/trip")
        if f_df.empty:
            lines.append("   ✅ All trucks within ±2σ of fleet average")
        else:
            for _, r in f_df.iterrows():
                direction = "HIGH" if r["fuel_kg"] > fuel_mean else "LOW"
                sigma = abs(r["fuel_kg"] - fuel_mean) / fuel_std
                lines.append(
                    f"   ⚠️ {r['truck_id']} | {r['fuel_kg']:.2f} kg ({direction}, "
                    f"{sigma:.1f}σ) | Zone: {r['zone']} | {r['date'].date()}"
                )

        # ── 3. Missed-pickup hotspots ──────────────────────────────
        zone_miss = df.groupby("zone")["missed_pickup"].mean().sort_values(ascending=False)
        fleet_miss = df["missed_pickup"].mean()
        hotspots = zone_miss[zone_miss > fleet_miss * 1.3]

        lines.append(f"\n🗺️  ROUTE ANOMALIES — Zones with miss rate >130% of fleet average")
        if hotspots.empty:
            lines.append("   ✅ All zones within acceptable miss-rate range")
        else:
            for zone, rate in hotspots.items():
                lines.append(
                    f"   ⚠️ {zone} zone: {rate*100:.1f}% miss rate "
                    f"(fleet avg: {fleet_miss*100:.1f}%)"
                )

        # ── 4. Summary ─────────────────────────────────────────────
        total = len(p_df) + len(f_df) + len(hotspots)
        criticals = len(p_df[p_df.get("severity", pd.Series()) == "CRITICAL"]) if not p_df.empty else 0
        lines.append("\n" + "=" * 60)
        lines.append(f"  SUMMARY: {total} anomalies | {criticals} CRITICAL action(s) required")
        lines.append("=" * 60)

        return "\n".join(lines)

    async def _arun(self, query: str = "") -> str:
        return self._run(query)
