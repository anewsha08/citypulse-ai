"""
test_prompts.py — Tests for prompt template rendering in prompt_engine.py.
"""
import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from src.prompt_engine import (
    QUERY_TEMPLATE,
    ANOMALY_TEMPLATE,
    SUMMARY_TEMPLATE,
    MAINTENANCE_TEMPLATE,
)


class TestPromptTemplates:
    def test_query_template_renders(self):
        prompt = QUERY_TEMPLATE.format(
            question="Which zone had the most missed pickups?",
            context="500 rows, 20 trucks, 5 zones",
        )
        assert "CityPulse AI" in prompt
        assert "Which zone" in prompt
        assert "step by step" in prompt

    def test_anomaly_template_renders(self):
        prompt = ANOMALY_TEMPLATE.format(
            anomalies="TRK-012: 155 bar (CRITICAL)",
            question="What should I do about TRK-012?",
        )
        assert "Risk Level" in prompt
        assert "TRK-012" in prompt
        assert "Recommended Action" in prompt

    def test_summary_template_renders(self):
        prompt = SUMMARY_TEMPLATE.format(
            zone="North",
            stats="missed=3, fuel_avg=18.2kg, trips=95",
        )
        assert "North" in prompt
        assert "action item" in prompt.lower()

    def test_maintenance_template_renders(self):
        prompt = MAINTENANCE_TEMPLATE.format(
            truck_id="TRK-007",
            readings="pressure=155bar, fuel=26.3kg",
        )
        assert "TRK-007" in prompt
        assert "IMMEDIATE" in prompt or "Priority" in prompt

    def test_all_templates_have_no_unformatted_vars(self):
        """Ensure no leftover {placeholders} after formatting."""
        import re
        templates_rendered = [
            QUERY_TEMPLATE.format(question="test", context="test ctx"),
            ANOMALY_TEMPLATE.format(anomalies="none", question="test"),
            SUMMARY_TEMPLATE.format(zone="East", stats="ok"),
            MAINTENANCE_TEMPLATE.format(truck_id="TRK-001", readings="normal"),
        ]
        for rendered in templates_rendered:
            leftover = re.findall(r"\{[^}]+\}", rendered)
            assert not leftover, f"Unformatted variable found: {leftover}"
