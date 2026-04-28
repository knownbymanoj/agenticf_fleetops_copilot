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
import shap
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import base64

app = FastAPI()

# Mount model artifact directories so the web UI can fetch SHAP images.
# Try both repository-level `models/` and `apps/api/models/` if present.
import os
if os.path.isdir("models"):
    app.mount("/artifacts/models", StaticFiles(directory="models"), name="models")
if os.path.isdir("apps/api/models"):
    app.mount("/artifacts/api_models", StaticFiles(directory="apps/api/models"), name="api_models")

# singleton simulator (loads model once)
_simulator = FleetSimulator()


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
    candidates = ["apps/api/models/champion_pdm_v1_metadata.json", "models/champion_pdm_v1_metadata.json"]
    meta = None
    for p in candidates:
        if os.path.exists(p):
            with open(p, "r") as f:
                meta = json.load(f)
            break

    # build image URLs if files exist
    imgs = {}
    img_candidates = [
        ("/artifacts/api_models/shap_class4_summary.png", "apps/api/models/shap_class4_summary.png"),
        ("/artifacts/api_models/shap_class4_beeswarm.png", "apps/api/models/shap_class4_beeswarm.png"),
        ("/artifacts/models/shap_class4_summary.png", "models/shap_class4_summary.png"),
        ("/artifacts/models/shap_class4_beeswarm.png", "models/shap_class4_beeswarm.png"),
    ]
    for url, path in img_candidates:
        if os.path.exists(path):
            imgs[url.split('/')[-1]] = url

    return {"metadata": meta, "images": imgs}


@app.get("/api/pdm/shap/vehicle/{vehicle_code}")
async def pdm_shap_vehicle(
    vehicle_code: str,
    top_n: int = Query(10, ge=1, le=50),
    as_image: bool = Query(False),
    as_base64: bool = Query(False),
) -> Any:
    """Compute SHAP explanation for a single vehicle's current feature vector.

    Returns top_n features by absolute SHAP value. If as_image=True the
    server will generate a PNG bar chart and return its public URL (served
    from /artifacts/api_models/). If as_base64=True the PNG bytes are
    returned inline as base64 under `image_base64`.
    """
    # locate model artifact
    candidates = ["apps/api/models/champion_pdm_v1.joblib", "models/champion_pdm_v1.joblib", "apps/api/models/champion_pdm_model.joblib"]
    model_path = None
    for p in candidates:
        if os.path.exists(p):
            model_path = p
            break

    if model_path is None:
        raise HTTPException(status_code=404, detail="Champion PdM model not found on disk")

    # get vehicle live state via simulator helper (so we reuse same logic)
    state = await _simulator.vehicle_state(vehicle_code)
    if state is None:
        raise HTTPException(status_code=404, detail="vehicle not found")

    # prepare feature vector for model
    comp_id = state.get("component_x_vehicle_id") or 1
    ts = state.get("current_time_step") or 0
    feat = get_feature_vector(int(comp_id), int(ts))

    # Ensure FEATURE_COLS are available; if not, use keys from feat
    cols = FEATURE_COLS if FEATURE_COLS else list(feat.keys())
    X = pd.DataFrame([feat])
    # Add any missing columns with zeros
    for c in cols:
        if c not in X.columns:
            X[c] = 0.0
    X = X[cols]

    # load model and compute SHAP values
    try:
        model = joblib.load(model_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SHAP computation failed: {e}")

    # shap_values may be a list (one per class) or array; prefer class of interest
    # Pick predicted class by model if possible
    try:
        probs = model.predict_proba(X)[0]
        pred_class = int(probs.argmax())
    except Exception:
        pred_class = 4 if isinstance(shap_values, list) and len(shap_values) > 4 else 0

    if isinstance(shap_values, list):
        # list of arrays per class
        sv = shap_values[pred_class][0]
    else:
        # single array (samples x features)
        sv = shap_values[0]

    feature_vals = X.iloc[0].to_dict()
    feats = []
    for name, val, s in zip(cols, [feature_vals.get(c, 0.0) for c in cols], sv):
        feats.append({"feature": name, "feature_value": float(val), "shap_value": float(s), "abs_shap": abs(float(s))})

    feats_sorted = sorted(feats, key=lambda x: x["abs_shap"], reverse=True)[:top_n]

    result = {"vehicle_code": vehicle_code, "predicted_class": pred_class, "top_features": feats_sorted}

    # Optionally save an image bar chart to apps/api/models
    if as_image or as_base64:
        try:
            names = [f["feature"] for f in feats_sorted][::-1]
            vals = [f["shap_value"] for f in feats_sorted][::-1]
            plt.figure(figsize=(8, max(3, len(names) * 0.4)))
            colors = ["#d62728" if v < 0 else "#1f77b4" for v in vals]
            plt.barh(names, vals, color=colors)
            plt.xlabel("SHAP value")
            plt.title(f"SHAP explanation — {vehicle_code} (class {pred_class})")
            plt.tight_layout()

            out_dir = "apps/api/models"
            os.makedirs(out_dir, exist_ok=True)
            img_path = os.path.join(out_dir, f"shap_vehicle_{vehicle_code}.png")
            plt.savefig(img_path, bbox_inches="tight", dpi=150)
            plt.close()

            if os.path.exists(img_path):
                public_url = f"/artifacts/api_models/shap_vehicle_{vehicle_code}.png"
                result["image_url"] = public_url

            if as_base64:
                with open(img_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("ascii")
                result["image_base64"] = b64
        except Exception as e:
            result["image_error"] = str(e)

    return result


@app.post("/api/simulator/run")
async def simulator_run(n_ticks: int = 20, delay_seconds: float = 3.0):
    asyncio.create_task(_simulator.run(n_ticks=n_ticks, delay_seconds=delay_seconds))
    return {"status": "started", "n_ticks": n_ticks, "delay_seconds": delay_seconds}


@app.get("/api/health")
async def health():
    return {"status": "ok"}

