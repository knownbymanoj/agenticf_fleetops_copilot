"""FastAPI app exposing agent and simulator endpoints used during development.

Endpoints:
 - POST /api/chat -> simple chat that uses the CopilotAgent.ask rule-based handler
 - GET  /api/fleet/snapshot -> current fleet snapshot
 - GET  /api/fleet/risks -> top-n vehicles by risk
 - GET  /api/vehicle/{vehicle_code} -> vehicle detail + risk history
 - POST /api/simulator/tick?n=1 -> advance simulator n ticks
 - POST /api/simulator/run -> start a background simulator run
 - GET  /api/health -> basic liveness
"""
from __future__ import annotations
import asyncio
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from apps.api.agents.copilot import copilot_agent
from apps.api.services import pdm_service
from apps.api.simulator.simulator import FleetSimulator
from apps.api.simulator.profiles import get_feature_vector, FEATURE_COLS
import joblib
import numpy as np
import shap
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import base64

app = FastAPI()

# Mount model artifact directories so the web UI can fetch SHAP images.
import os
if os.path.isdir("models"):
    app.mount("/artifacts/models", StaticFiles(directory="models"), name="models")
if os.path.isdir("apps/api/models"):
    app.mount("/artifacts/api_models", StaticFiles(directory="apps/api/models"), name="api_models")

# singleton simulator (loads model once)
_simulator = FleetSimulator()


# ============ SHAP Helper Functions ============

def _find_model_path() -> str | None:
    """Search for champion PdM model in common locations. Returns path or None."""
    candidates = [
        r"D:\2026\agentic_fleetops_copilot\models\champion_pdm_model.joblib"
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def _compute_shap(model, X: pd.DataFrame, cols: list, top_n: int = 10) -> tuple[list, str | None, int]:
    """Compute SHAP values for a feature matrix. Returns (sorted_features, error_msg, pred_class).

    The champion XGBoost model (multi:softprob, 5 classes) produces SHAP values
    with shape (n_samples, n_features, n_classes) — confirmed in notebook 03.
    Per-vehicle extraction: shap_values[0, :, pred_class] → 1-D (n_features,).
    """
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)  # shape: (n_samples, n_features, n_classes)
    except Exception as e:
        return [], f"SHAP computation failed: {e}", 0

    # Predicted class
    try:
        probs = model.predict_proba(X)[0]
        pred_class = int(probs.argmax())
    except Exception:
        pred_class = 0

    # Extract 1-D SHAP values for this sample and predicted class
    # shap_values shape = (n_samples, n_features, n_classes)
    # → shap_values[0, :, pred_class] gives (n_features,)
    try:
        sv = np.array(shap_values)[0, :, pred_class]   # (n_features,)
    except Exception as e:
        return [], f"SHAP value extraction failed: {e}", pred_class

    # Build ranked feature list
    feature_vals = X.iloc[0].to_dict()
    feats = [
        {
            "feature": name,
            "feature_value": float(feature_vals.get(name, 0.0)),
            "shap_value": float(s),
            "abs_shap": abs(float(s)),
        }
        for name, s in zip(cols, sv)
    ]

    feats_sorted = sorted(feats, key=lambda x: x["abs_shap"], reverse=True)[:top_n]
    return feats_sorted, None, pred_class


def _save_shap_chart(feats_sorted: list, vehicle_code: str, pred_class: int) -> str | None:
    """Save SHAP bar chart and return public URL. Returns None if it fails."""
    try:
        names = [f["feature"] for f in feats_sorted][::-1]
        vals = [f["shap_value"] for f in feats_sorted][::-1]
        plt.figure(figsize=(8, max(3, len(names) * 0.4)))
        colors = ["#d62728" if v < 0 else "#1f77b4" for v in vals]
        plt.barh(names, vals, color=colors)
        plt.xlabel("SHAP value")
        plt.title(f"SHAP explanation — {vehicle_code} (class {pred_class})")
        plt.tight_layout()

        out_dir = r"D:\2026\agentic_fleetops_copilot\models"
        os.makedirs(out_dir, exist_ok=True)
        img_path = os.path.join(out_dir, f"shap_vehicle_{vehicle_code}.png")
        plt.savefig(img_path, bbox_inches="tight", dpi=150)
        plt.close()

        if os.path.exists(img_path):
            return rf"D:\2026\agentic_fleetops_copilot\models\shap_vehicle_{vehicle_code}.png"
    except Exception:
        pass
    return None


class ChatRequest(BaseModel):
    message: str


@app.post("/api/chat")
async def chat(req: ChatRequest):
    res = await copilot_agent.ask(req.message)
    return res


@app.get("/api/fleet/snapshot")
async def fleet_snapshot() -> Any:
    return await copilot_agent.get_fleet_snapshot()


@app.get("/api/fleet/risks")
async def fleet_risks(top_n: int = Query(10, ge=1, le=100)) -> Any:
    return await pdm_service.rank_vehicles_by_risk(top_n=top_n)


@app.get("/api/vehicle/{vehicle_code}")
async def vehicle_detail(vehicle_code: str) -> Any:
    info = await copilot_agent.get_vehicle_detail(vehicle_code)
    if info is None:
        raise HTTPException(status_code=404, detail="vehicle not found")
    return info


@app.post("/api/simulator/tick")
async def simulator_tick(n: int = Query(1, ge=1, le=100)) -> Any:
    results = []
    for _ in range(n):
        results.append(await _simulator.tick())
    return {"ticks_run": n, "results": results}


@app.get("/api/simulator/state")
async def simulator_state() -> Any:
    """Return a non-persistent snapshot of the current simulated fleet state
    produced by the FleetSimulator using Component X profiles.
    """
    return await _simulator.current_state()


@app.get("/api/simulator/vehicle/{vehicle_code}")
async def simulator_vehicle_state(vehicle_code: str) -> Any:
    state = await _simulator.vehicle_state(vehicle_code)
    if state is None:
        raise HTTPException(status_code=404, detail="vehicle not found")
    return state


@app.get("/api/pdm/shap")
async def pdm_shap_summary(vehicle_code: str | None = None) -> Any:
    """Return SHAP metadata and image URLs for the champion model.

    If `vehicle_code` is provided we currently return global class-4 SHAP
    artefacts (summary and beeswarm) and the list of top_shap_features from
    model metadata. Per-vehicle SHAP is not yet supported.
    """
    import json
    # search metadata file in common locations
    meta = None
    p = r"D:\2026\agentic_fleetops_copilot\models\champion_pdm_v1_metadata.json"
    if os.path.exists(p):
        with open(p, "r") as f:
            meta = json.load(f)
    return {"metadata": meta}


@app.get("/api/pdm/shap/vehicle/{vehicle_code}")
async def pdm_shap_vehicle(
    vehicle_code: str,
    top_n: int = Query(10, ge=1, le=50),
    as_image: bool = Query(False),
    as_base64: bool = Query(False),
) -> Any:
    """Compute SHAP explanation for a single vehicle's current feature vector.

    Returns top_n features by absolute SHAP value. If as_image=True, generates
    a PNG bar chart and returns its URL. If as_base64=True, returns PNG inline.
    """
    # Find model
    model_path = _find_model_path()
    if model_path is None:
        raise HTTPException(status_code=404, detail="Champion PdM model not found on disk")

    # Get vehicle live state
    state = await _simulator.vehicle_state(vehicle_code)
    if state is None:
        raise HTTPException(status_code=404, detail="vehicle not found")

    # Prepare feature vector
    comp_id = state.get("component_x_vehicle_id") or 1
    ts = state.get("current_time_step") or 0
    feat = get_feature_vector(int(comp_id), int(ts))

    # Load model FIRST so we can extract its exact expected feature list
    try:
        model = joblib.load(model_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

    # Extract feature names the model was trained on — most reliable source of truth
    cols = None
    try:
        if hasattr(model, "get_booster"):
            booster = model.get_booster()
            if hasattr(booster, "feature_names") and booster.feature_names:
                cols = list(booster.feature_names)
        if cols is None and hasattr(model, "feature_names_in_"):
            cols = list(model.feature_names_in_)
    except Exception:
        pass
    # Fallback chain: FEATURE_COLS from profiles, then whatever the feature dict has
    if not cols:
        cols = FEATURE_COLS if FEATURE_COLS else list(feat.keys())

    # Build aligned feature matrix — all expected cols present, extras dropped, missing padded 0
    X = pd.DataFrame([feat])
    for c in cols:
        if c not in X.columns:
            X[c] = 0.0
    X = X[cols]  # exact column count and order the booster expects

    # Compute SHAP
    feats_sorted, error_msg, pred_class = _compute_shap(model, X, cols, top_n)
    if error_msg:
        raise HTTPException(status_code=500, detail=error_msg)

    result = {
        "vehicle_code": vehicle_code,
        "predicted_class": pred_class,
        "top_features": feats_sorted
    }

    # Generate chart image if requested
    if as_image or as_base64:
        img_url = _save_shap_chart(feats_sorted, vehicle_code, pred_class)
        if img_url:
            result["image_url"] = img_url

            if as_base64:
                try:
                    img_path = rf"D:\2026\agentic_fleetops_copilot\models\shap_vehicle_{vehicle_code}.png"
                    with open(img_path, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode("ascii")
                    result["image_base64"] = b64
                except Exception as e:
                    result["image_error"] = str(e)
        else:
            result["image_error"] = "Could not save chart"

    return result


@app.post("/api/simulator/run")
async def simulator_run(n_ticks: int = 20, delay_seconds: float = 3.0):
    asyncio.create_task(_simulator.run(n_ticks=n_ticks, delay_seconds=delay_seconds))
    return {"status": "started", "n_ticks": n_ticks, "delay_seconds": delay_seconds}


@app.get("/api/health")
async def health():
    return {"status": "ok"}

