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
        response = requests.get("http://127.0.0.1:8000/api/simulator/state", timeout=45)
        response.raise_for_status()
        data = response.json()
        
        # Check if we got an empty list (timeout fallback)
        if isinstance(data, list) and len(data) == 0:
            return {
                "warning": "Database query timed out. Ensure the FastAPI server is running on port 8000 and the database is reachable.",
                "vehicles": [],
                "count": 0
            }
        
        return {
            "vehicles": data if isinstance(data, list) else [data],
            "count": len(data) if isinstance(data, list) else 1,
            "timestamp": "current"
        }
    except requests.exceptions.Timeout:
        return {"error": "Request to fleet snapshot timed out after 45 seconds. Database may be slow/unreachable."}
    except requests.exceptions.ConnectionError:
        return {"error": "Failed to connect to FastAPI server at http://127.0.0.1:8000. Is the server running? Use: uvicorn apps.api.main:app --reload --port 8000"}
    except Exception as e:
        return {"error": f"Failed to fetch fleet snapshot: {type(e).__name__}: {e}"}


@agent.tool_plain
def rank_vehicles_by_risk(top_n: int = 10) -> dict:
    """Rank vehicles by failure risk (highest first).

    Returns the top N vehicles most likely to need maintenance, with risk
    scores and classes from the predictive maintenance model.
    """
    try:
        response = requests.get("http://127.0.0.1:8000/api/simulator/state", timeout=45)
        response.raise_for_status()
        state = response.json()

        if not isinstance(state, list):
            return {"error": "Unexpected response format from fleet state endpoint"}

        if len(state) == 0:
            return {
                "warning": "Database query timed out or no vehicles available",
                "top_n": top_n,
                "vehicles": [],
                "timestamp": "current"
            }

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
    except requests.exceptions.Timeout:
        return {"error": "Request timed out after 45 seconds. Database may be slow/unreachable."}
    except requests.exceptions.ConnectionError:
        return {"error": "Failed to connect to FastAPI server at http://127.0.0.1:8000. Is the server running?"}
    except Exception as e:
        return {"error": f"Failed to rank vehicles: {type(e).__name__}: {e}"}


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
            timeout=30
        )
        if vehicle_data.status_code == 404:
            return {"error": f"Vehicle {vehicle_code} not found"}
        elif vehicle_data.status_code != 200:
            return {"error": f"Failed to fetch vehicle {vehicle_code}: HTTP {vehicle_data.status_code}"}

        vehicle = vehicle_data.json()

        # Request SHAP explanation (includes top features + optional chart image)
        try:
            shap_data = requests.get(
                f"http://127.0.0.1:8000/api/pdm/shap/vehicle/{vehicle_code}?as_image=true&top_n=10",
                timeout=30
            )
            shap_info = shap_data.json() if shap_data.status_code == 200 else {}
        except Exception as shap_error:
            logger.warning(f"SHAP explanation failed for {vehicle_code}: {shap_error}")
            shap_info = {}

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
    except requests.exceptions.Timeout:
        return {"error": f"Request timed out after 30 seconds. Database or SHAP computation may be slow."}
    except requests.exceptions.ConnectionError:
        return {"error": f"Failed to connect to FastAPI server at http://127.0.0.1:8000. Is the server running?"}
    except Exception as e:
        return {"error": f"Failed to inspect vehicle {vehicle_code}: {type(e).__name__}: {e}"}


# Expose the web UI ASGI app
app = agent.to_web()

