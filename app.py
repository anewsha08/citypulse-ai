"""
app.py — Flask REST API for CityPulse AI fleet intelligence agent.
Exposes /query (POST) and /anomalies (GET) endpoints.
"""
import os
import sys
sys.path.insert(0, "src")

from flask import Flask, request, jsonify
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
_executor = None  # lazy-loaded on first request


def get_executor():
    global _executor
    if _executor is None:
        from src.agent import build_agent
        _executor = build_agent()
    return _executor


@app.route("/health")
def health():
    return jsonify({"status": "running", "model": "CityPulse AI v1.0"})


@app.route("/query", methods=["POST"])
def query():
    """Ask any fleet question — agent picks the right tool automatically."""
    body = request.get_json(silent=True)
    if not body or "question" not in body:
        return jsonify({"error": "Request body must include a 'question' field"}), 400
    try:
        result = get_executor().invoke({"input": body["question"]})
        return jsonify({"answer": result["output"], "status": "ok"})
    except Exception as exc:
        return jsonify({"error": str(exc), "status": "error"}), 500


@app.route("/anomalies", methods=["GET"])
def anomalies():
    """Dedicated endpoint — always runs the full anomaly scan."""
    try:
        from src.tools.anomaly_tool import AnomalyDetectorTool
        report = AnomalyDetectorTool()._run()
        return jsonify({"report": report, "status": "ok"})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/summary/<zone>", methods=["GET"])
def zone_summary(zone: str):
    """Get a quick performance summary for a specific zone."""
    try:
        from src.tools.fleet_tool import FleetQueryTool
        result = FleetQueryTool()._run(f"zone performance summary for {zone}")
        return jsonify({"zone": zone, "summary": result, "status": "ok"})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
