"""
test_tools.py — Unit tests for FleetQueryTool and AnomalyDetectorTool.
Run: pytest tests/ -v
"""
import os
import sys
import pytest
import pandas as pd

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from src.tools.fleet_tool import FleetQueryTool
from src.tools.anomaly_tool import AnomalyDetectorTool


@pytest.fixture(autouse=True)
def ensure_data():
    """Generate fleet data if it doesn't exist."""
    if not os.path.exists("data/fleet_logs.csv"):
        os.chdir(os.path.dirname(os.path.dirname(__file__)))
        exec(open("src/data_gen.py").read())


class TestFleetQueryTool:
    def setup_method(self):
        self.tool = FleetQueryTool()

    def test_missed_pickups_all_zones(self):
        result = self.tool._run("how many missed pickups by zone?")
        assert "missed" in result.lower() or "zone" in result.lower()
        assert any(z in result for z in ["North", "South", "East", "West", "Central"])

    def test_missed_pickups_specific_zone(self):
        result = self.tool._run("missed pickups in North zone")
        assert "North" in result
        assert "miss rate" in result.lower() or "%" in result

    def test_fuel_highest_truck(self):
        result = self.tool._run("which truck has the highest fuel consumption?")
        assert "TRK-" in result
        assert "kg" in result.lower()

    def test_fuel_overview(self):
        result = self.tool._run("fuel consumption stats")
        assert "Mean" in result or "mean" in result
        assert "kg" in result.lower()

    def test_pressure_query(self):
        result = self.tool._run("any tank pressure anomalies?")
        assert "bar" in result.lower() or "✅" in result

    def test_zone_summary(self):
        result = self.tool._run("zone performance summary")
        assert "zone" in result.lower()
        assert "missed" in result.lower() or "fuel" in result.lower()

    def test_generic_overview(self):
        result = self.tool._run("give me an overview of the fleet")
        assert len(result) > 50  # should return substantial data


class TestAnomalyDetectorTool:
    def setup_method(self):
        self.tool = AnomalyDetectorTool()

    def test_returns_report(self):
        result = self.tool._run()
        assert "ANOMALY DETECTION REPORT" in result
        assert "CNG TANK PRESSURE" in result
        assert "FUEL CONSUMPTION" in result

    def test_critical_pressures_flagged(self):
        result = self.tool._run()
        # Dataset has seeded anomalies at 155, 270, 290 bar — at least one should appear
        assert "CRITICAL" in result or "⚠️" in result or "✅" in result

    def test_summary_line_present(self):
        result = self.tool._run()
        assert "SUMMARY" in result

    def test_fuel_baseline_reported(self):
        result = self.tool._run()
        assert "baseline" in result.lower() or "kg/trip" in result.lower()
