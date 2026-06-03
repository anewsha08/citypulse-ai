"""
fleet_tool.py — Pandas-powered fleet data query tool for LangChain ReAct agent.
Handles zone summaries, truck-level KPIs, fuel stats, and missed pickup analysis.
"""
import pandas as pd
from langchain.tools import BaseTool


class FleetQueryTool(BaseTool):
    name: str = "fleet_query"
    description: str = (
        "Query the CNG waste fleet logs CSV. Use for questions about missed pickups, "
        "fuel consumption, bin fill levels, zone performance, or truck-level KPIs. "
        "Input: a plain-English question about fleet data."
    )

    def _load(self) -> pd.DataFrame:
        df = pd.read_csv("data/fleet_logs.csv")
        df["date"] = pd.to_datetime(df["date"])
        return df

    def _run(self, query: str) -> str:
        df = self._load()
        q = query.lower()

        # --- Missed pickup queries ---
        if "missed" in q or "pickup" in q:
            zones_list = ["North", "South", "East", "West", "Central"]
            matched_zone = next((z for z in zones_list if z.lower() in q), None)
            if matched_zone:
                sub = df[df["zone"] == matched_zone]
                missed = sub["missed_pickup"].sum()
                total = len(sub)
                rate = missed / total * 100
                return (
                    f"Zone {matched_zone}: {int(missed)} missed pickups out of "
                    f"{total} trips ({rate:.1f}% miss rate). "
                    f"Fleet average miss rate: {df['missed_pickup'].mean()*100:.1f}%."
                )
            by_zone = df.groupby("zone")["missed_pickup"].agg(["sum", "count"])
            by_zone["rate_%"] = (by_zone["sum"] / by_zone["count"] * 100).round(1)
            by_zone.columns = ["missed", "trips", "rate_%"]
            worst = by_zone["rate_%"].idxmax()
            return (
                f"Missed pickups by zone:\n{by_zone.to_string()}\n"
                f"Highest miss rate: {worst} ({by_zone.loc[worst, 'rate_%']}%)"
            )

        # --- Fuel queries ---
        if "fuel" in q or "consumption" in q or "kg" in q:
            if "truck" in q or "highest" in q or "most" in q or "top" in q:
                by_truck = df.groupby("truck_id")["fuel_kg"].mean().sort_values(ascending=False)
                top5 = by_truck.head(5)
                fleet_avg = df["fuel_kg"].mean()
                top_truck = top5.index[0]
                top_val = top5.iloc[0]
                pct_above = (top_val - fleet_avg) / fleet_avg * 100
                return (
                    f"Top 5 fuel-consuming trucks (avg kg/trip):\n{top5.to_string()}\n"
                    f"Fleet average: {fleet_avg:.2f} kg | "
                    f"{top_truck} is {pct_above:.1f}% above average."
                )
            stats = df["fuel_kg"].describe()
            return (
                f"Fleet fuel consumption:\n"
                f"  Mean: {stats['mean']:.2f} kg  |  Max: {stats['max']:.2f} kg  "
                f"|  Min: {stats['min']:.2f} kg  |  Std: {stats['std']:.2f} kg"
            )

        # --- Pressure queries ---
        if "pressure" in q or "cng" in q or "tank" in q:
            anomalies = df[
                (df["tank_pressure_bar"] < 185) | (df["tank_pressure_bar"] > 265)
            ]
            if anomalies.empty:
                return "✅ No tank pressure anomalies detected. All readings within 185–265 bar."
            cols = ["truck_id", "zone", "tank_pressure_bar", "date"]
            return (
                f"⚠️ {len(anomalies)} pressure anomaly records found:\n"
                f"{anomalies[cols].to_string(index=False)}"
            )

        # --- Zone performance summary ---
        if "zone" in q or "summary" in q or "performance" in q:
            summary = df.groupby("zone").agg(
                trips=("truck_id", "count"),
                missed_pickups=("missed_pickup", "sum"),
                miss_rate_pct=("missed_pickup", lambda x: round(x.mean() * 100, 1)),
                avg_fuel_kg=("fuel_kg", lambda x: round(x.mean(), 2)),
                avg_bin_fill=("bin_fill_pct", lambda x: round(x.mean(), 1)),
            )
            best_zone = summary["miss_rate_pct"].idxmin()
            return (
                f"Zone performance summary:\n{summary.to_string()}\n"
                f"Best performing zone: {best_zone} (lowest miss rate)"
            )

        # --- Generic overview ---
        overview = df.describe(include="all").loc[["count", "mean", "min", "max"]]
        return (
            f"Fleet dataset overview ({len(df)} records, "
            f"{df['truck_id'].nunique()} trucks, {df['zone'].nunique()} zones):\n"
            f"{overview.to_string()}"
        )

    async def _arun(self, query: str) -> str:  # async passthrough
        return self._run(query)
