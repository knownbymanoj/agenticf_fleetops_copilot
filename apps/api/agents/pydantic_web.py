"""Run a pydantic-ai web UI that exposes the simulator/agent tools.

This module creates a small Agent whose tools call the local FastAPI
endpoints we added earlier. Run this app on a different port than the
main FastAPI server. The web UI lets you call the tools interactively.

Available Tools (4 focused, simplified for interview demo):
  - get_fleet_snapshot()          → Current fleet state with live risks
  - rank_vehicles_by_risk(top_n)  → Top N at-risk trucks
  - inspect_vehicle(vehicle_code) → Full vehicle inspection: risk + SHAP explanation + top features

Usage (PowerShell):
  # 1) Start the main API (provides endpoints the tools call)
  uvicorn apps.api.main:app --reload --port 8000

  # 2) Start the pydantic web UI
  dotenv -f .env run uvicorn apps.api.agents.pydantic_web:app --reload --port 7932

Open http://127.0.0.1:7932 in your browser.
"""
from __future__ import annotations
import logging
import requests
from pydantic_ai import Agent

logger = logging.getLogger(__name__)

# Langfuse tracing (optional; gracefully handles missing credentials)
langfuse = None
try:
    from langfuse import get_client
    langfuse = get_client()
    if langfuse.auth_check():
        logger.info("✓ Langfuse client authenticated and ready for tracing")
    else:
        logger.warning("⚠ Langfuse authentication failed; proceeding without tracing")
        langfuse = None
except Exception as e:
    logger.warning(f"⚠ Langfuse not available ({type(e).__name__}); proceeding without tracing")

# Optional Pydantic-AI instrumentation (only if Langfuse was initialized)
if langfuse:
    try:
        Agent.instrument_all()
    except Exception as e:
        logger.warning(f"Could not instrument Agent for tracing: {e}")

# NOTE: Replace the model name below with a model you have access to, or
# if you only want to use the UI to call tools, leave as-is — tools will
# still be callable directly from the UI.
DEFAULT_MODEL = "google-gla:gemini-3.1-flash-lite-preview"

agent = Agent(
    DEFAULT_MODEL,
    instructions="FleetOps Copilot (dev web UI). Query the fleet simulator and predictive maintenance model using tools below."
)

@agent.tool_plain
def get_fleet_snapshot() -> dict:
    """Return current fleet snapshot with live risk scores.

    Shows all vehicles in the simulated fleet with their current status,
    fuel level, route progress, and real-time predictive maintenance risk.
    """
    try:
        return requests.get("http://127.0.0.1:8000/api/simulator/state", timeout=25).json()
    except Exception as e:
        return {"error": f"Failed to fetch fleet snapshot: {e}"}


@agent.tool_plain
def rank_vehicles_by_risk(top_n: int = 10) -> dict:
    """Rank vehicles by failure risk (highest first).

    Returns the top N vehicles most likely to need maintenance, with risk
    scores and classes from the predictive maintenance model.
    """
    try:
        state = requests.get("http://127.0.0.1:8000/api/simulator/state", timeout=10).json()
        ranked = sorted(
            state,
            key=lambda x: (x.get("prediction", {}).get("risk_score") or 0.0),
            reverse=True
        )
        return {
            "top_n": top_n,
            "vehicles": ranked[:top_n],
            "timestamp": "current"
        }
    except Exception as e:
        return {"error": f"Failed to rank vehicles: {e}"}


@agent.tool_plain
def inspect_vehicle(vehicle_code: str) -> dict:
    """Comprehensive inspection of a single vehicle.

    Returns:
    - Live vehicle state (status, fuel, route progress)
    - Risk score, class, and probabilities
    - Top contributing features (top 10)
    - SHAP explanation with top features and chart
    - Feature values and SHAP impact

    Perfect for interviewer walkthrough: one call shows risk + explanation.
    """
    try:
        # Get live vehicle state + SHAP explanation from PdM service
        vehicle_data = requests.get(
            f"http://127.0.0.1:8000/api/simulator/vehicle/{vehicle_code}",
            timeout=10
        )
        if vehicle_data.status_code != 200:
            return {"error": f"Vehicle {vehicle_code} not found"}

        vehicle = vehicle_data.json()

        # Request SHAP explanation (includes top features + optional chart image)
        shap_data = requests.get(
            f"http://127.0.0.1:8000/api/pdm/shap/vehicle/{vehicle_code}?as_image=true&top_n=10",
            timeout=30
        )
        shap_info = shap_data.json() if shap_data.status_code == 200 else {}

        # Combine into single inspection report
        return {
            "vehicle_code": vehicle_code,
            "status": vehicle.get("status"),
            "fuel_level_pct": vehicle.get("fuel_level_pct"),
            "route_progress_pct": vehicle.get("route_progress_pct"),
            "route": vehicle.get("route"),
            "prediction": vehicle.get("prediction"),
            "top_features": vehicle.get("top_features"),
            "shap_explanation": {
                "predicted_class": shap_info.get("predicted_class"),
                "top_shap_features": shap_info.get("top_features", []),
                "shap_image_url": shap_info.get("image_url"),
            },
            "source": "simulator + pdm_model"
        }
    except Exception as e:
        return {"error": f"Failed to inspect vehicle {vehicle_code}: {e}"}


# Expose the web UI ASGI app
app = agent.to_web()

