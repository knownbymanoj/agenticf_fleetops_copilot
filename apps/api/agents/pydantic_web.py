"""Run a pydantic-ai web UI that exposes the simulator/agent tools.

This module creates a small Agent whose tools call the local FastAPI
endpoints we added earlier. Run this app on a different port than the
main FastAPI server. The web UI lets you call the tools interactively.

Usage (PowerShell):
  # 1) Start the main API (provides endpoints the tools call)
  uvicorn apps.api.main:app --reload --port 8000

  # 2) Start the pydantic web UI with loaded env variables of langfuse tracing with pydantic ai implmentation
  dotenv -f .env run uvicorn apps.api.agents.pydantic_web:app --reload --port 7932

Open http://127.0.0.1:7932 in your browser.
"""
from __future__ import annotations
import requests
from pydantic_ai import Agent

from langfuse import get_client

langfuse = get_client()

# Verify connection
if langfuse.auth_check():
    print("Langfuse client is authenticated and ready!")
else:
    print("Authentication failed. Please check your credentials and host.")

Agent.instrument_all()

# NOTE: Replace the model name below with a model you have access to, or
# if you only want to use the UI to call tools, leave as-is — tools will
# still be callable directly from the UI.
DEFAULT_MODEL = "google-gla:gemini-3.1-flash-lite-preview"

agent = Agent(DEFAULT_MODEL, instructions="FleetOps Copilot (dev web UI). Use tools below to query simulator and PdM services.")


@agent.tool_plain
def get_fleet_snapshot() -> dict:
    """Return current fleet snapshot by calling the simulator state endpoint.

    This returns real-time simulated data derived from Component X profiles
    (preferred) and the PdM model if available.
    """
    return requests.get("http://127.0.0.1:8000/api/simulator/state", timeout=25).json()


@agent.tool_plain
def get_vehicle_detail(vehicle_code: str) -> dict:
    return requests.get(f"http://127.0.0.1:8000/api/vehicle/{vehicle_code}", timeout=5).json()


@agent.tool_plain
def detect_delayed_vehicles() -> dict:
    return requests.get("http://127.0.0.1:8000/api/fleet/snapshot", timeout=5).json()


@agent.tool_plain
def get_failure_risk(vehicle_code: str) -> dict:
    # Prefer simulator-generated live state; fetch and filter
    try:
        state = requests.get("http://127.0.0.1:8000/api/simulator/state", timeout=10).json()
        for v in state:
            if v.get("vehicle_code") == vehicle_code:
                return {"vehicle": v, "source": "simulator"}
    except Exception:
        pass
    # Fallback to DB-backed ranking endpoint
    return requests.get(f"http://127.0.0.1:8000/api/fleet/risks?top_n=30", timeout=5).json()


@agent.tool_plain
def rank_vehicles_by_risk(top_n: int = 10) -> dict:
    # Use simulator live state for ranking when available
    try:
        state = requests.get("http://127.0.0.1:8000/api/simulator/state", timeout=10).json()
        # sort by prediction.risk_score desc
        ranked = sorted(state, key=lambda x: (x.get("prediction", {}).get("risk_score") or 0.0), reverse=True)
        return {"ranked": ranked[:top_n]}
    except Exception:
        return requests.get(f"http://127.0.0.1:8000/api/fleet/risks?top_n={top_n}", timeout=5).json()


@agent.tool_plain
def explain_risk(vehicle_code: str) -> dict:
    # Prefer simulator live single-vehicle endpoint if available
    try:
        v = requests.get(f"http://127.0.0.1:8000/api/simulator/vehicle/{vehicle_code}", timeout=10)
        if v.status_code == 200:
            return {"vehicle": v.json(), "source": "simulator"}
    except Exception:
        pass
    # Fallback to DB-backed detail
    return requests.get(f"http://127.0.0.1:8000/api/vehicle/{vehicle_code}", timeout=5).json()


@agent.tool_plain
def get_shap_summary(vehicle_code: str | None = None) -> dict:
    """Return SHAP metadata and image URLs for display in the web UI."""
    try:
        if vehicle_code:
            # request per-vehicle SHAP (generates image if configured)
            return requests.get(f"http://127.0.0.1:8000/api/pdm/shap/vehicle/{vehicle_code}?as_image=true", timeout=30).json()
        return requests.get(f"http://127.0.0.1:8000/api/pdm/shap?vehicle_code={vehicle_code or ''}", timeout=10).json()
    except Exception as e:
        return {"error": str(e)}


# Expose the web UI ASGI app
app = agent.to_web()

