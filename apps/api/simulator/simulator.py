"""
Fleet simulator: advances a small fleet and writes VehicleRiskSnapshot rows.

This implementation is robust to missing ML artifacts: if a champion model is
not present it falls back to a light heuristic so you can test the simulator
without the full notebook/model outputs.
"""
from __future__ import annotations
import asyncio
import logging
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import select

from apps.api.db.engine import async_session
from apps.api.db.models import (
    Vehicle,
    VehicleRiskSnapshot,
    VehicleStatus,
    Route,
    Hub,
)
from apps.api.simulator.profiles import get_feature_vector, load_readouts

logger = logging.getLogger(__name__)

MODEL_PATH = Path("apps/api/models/champion_pdm_v1.joblib")
MODEL_VERSION = "champion_pdm_v1"


class PdMInferenceEngine:
    """Wraps the champion model if available, otherwise uses a heuristic."""

    def __init__(self):
        self.model = None
        self.feature_cols = []
        if MODEL_PATH.exists():
            try:
                self.model = joblib.load(MODEL_PATH)
                logger.info("Loaded PdM model from %s", MODEL_PATH)
            except Exception as e:
                logger.exception("Failed to load PdM model: %s", e)

    def predict(self, feature_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Return a dict with risk_class (int), risk_score (0-1), probabilities (dict).

        If no model is available we approximate a risk score by summing a few
        features and mapping to classes.
        """
        # If model present and it supports predict_proba, use it
        if self.model is not None:
            try:
                # Ensure consistent ordering — if the model expects specific cols
                # the profiles loader should have set FEATURE_COLS; otherwise rely
                # on the dict order.
                X = pd.DataFrame([feature_dict]).fillna(0.0)
                proba = self.model.predict_proba(X)[0]
                risk_class = int(np.argmax(proba))
                risk_score = float(proba[-1])
                return {"risk_class": risk_class, "risk_score": risk_score, "probabilities": {str(i): float(p) for i, p in enumerate(proba)}}
            except Exception:
                logger.exception("Model prediction failed, falling back to heuristic")

        # Heuristic fallback: use top few feature magnitudes to estimate risk
        vals = np.array([abs(float(v)) for v in list(feature_dict.values())[:12]])
        score = float(min(0.99, np.tanh(vals.mean() * 2.5)))
        # map to 0-4 classes
        if score > 0.80:
            risk_class = 4
        elif score > 0.60:
            risk_class = 3
        elif score > 0.40:
            risk_class = 2
        elif score > 0.20:
            risk_class = 1
        else:
            risk_class = 0

        probs = {str(i): float(0.0) for i in range(5)}
        probs[str(risk_class)] = 0.9
        probs["4"] = float(score) if risk_class == 4 else probs["4"]
        return {"risk_class": risk_class, "risk_score": score, "probabilities": probs}


class FleetSimulator:
    FUEL_BURN_PER_TICK = 0.02  # fuel expressed 0.0-1.0 in DB
    PROGRESS_PER_TICK = 8.0   # percent points
    BREAKDOWN_PROBABILITY = 0.005
    MAINTENANCE_TICKS = 3

    def __init__(self):
        self.pdm = PdMInferenceEngine()
        self._maintenance_countdown: dict[str, int] = {}
        # Component X readouts (test set) pool used to assign degradation profiles
        self._readouts = load_readouts()
        self._component_pool = []
        if not self._readouts.empty:
            try:
                self._component_pool = list(self._readouts["vehicle_id"].unique())
            except Exception:
                self._component_pool = []

        # In-memory mapping: simulated vehicle.id -> component_x_vehicle_id
        self._vehicle_component_map: dict[str, int] = {}
        # Per-vehicle current index into its trajectory (stores actual time_step value)
        self._vehicle_time_index: dict[str, int] = {}

    async def _ensure_profile(self, vehicle: Vehicle) -> tuple[int, int]:
        """Ensure vehicle has a Component X profile assigned; return (comp_id, current_ts).

        If this is the first time seeing this vehicle, assign a random Component X
        degradation profile and initialize the time index near the end of that trajectory.
        Returns the component_x vehicle_id and current time_step.
        """
        if vehicle.id not in self._vehicle_component_map:
            # 1. Check if DB already has an assignment (survives restarts)
            if vehicle.component_x_vehicle_id:
                comp_vid = int(vehicle.component_x_vehicle_id)
                start_ts = vehicle.component_x_time_step or 0
            elif self._component_pool:
                # 2. First time ever — assign randomly and WRITE to DB
                comp_vid = int(random.choice(self._component_pool))
                # pick a starting time_step near the end of that vehicle's trajectory
                traj = self._readouts[self._readouts["vehicle_id"] == comp_vid].sort_values("time_step")
                start_ts = 0
                if not traj.empty:
                    start_idx = max(0, len(traj) - random.randint(5, 20))
                    try:
                        start_ts = int(traj.iloc[start_idx]["time_step"])
                    except Exception:
                        start_ts = int(traj["time_step"].iloc[-1])

                vehicle.component_x_vehicle_id = str(comp_vid)
                vehicle.component_x_time_step = start_ts
            else:
                comp_vid, start_ts = 0, 0

            self._vehicle_component_map[vehicle.id] = comp_vid
            self._vehicle_time_index[vehicle.id] = start_ts

        comp_id = self._vehicle_component_map.get(vehicle.id, 0)
        current_ts = self._vehicle_time_index.get(vehicle.id, 0)
        return comp_id, current_ts

    async def _build_route_info(self, vehicle: Vehicle, session) -> dict | None:
        """Build route metadata (hub from/to, distance, ETA) if vehicle has current_route_id.

        NOTE: Prefer _build_route_info_cached (batch version) when iterating many
        vehicles to avoid N+1 queries.
        """
        if not getattr(vehicle, "current_route_id", None):
            return None
        try:
            route = (await session.execute(select(Route).where(Route.id == vehicle.current_route_id))).scalars().first()
            if route is not None:
                hub_from = (await session.execute(select(Hub).where(Hub.id == route.hub_from_id))).scalars().first()
                hub_to = (await session.execute(select(Hub).where(Hub.id == route.hub_to_id))).scalars().first()
                return {
                    "route_id": route.id,
                    "hub_from": hub_from.name if hub_from else None,
                    "hub_to": hub_to.name if hub_to else None,
                    "distance_km": route.distance_km,
                    "estimated_hours": route.estimated_hours,
                }
        except Exception:
            pass
        return None

    @staticmethod
    async def _preload_routes_and_hubs(session) -> tuple[dict, dict]:
        """Fetch all routes and hubs in two bulk queries.

        Returns (routes_by_id, hubs_by_id) dicts for O(1) lookup per vehicle,
        eliminating N+1 round trips to the database.
        """
        try:
            all_routes = (await session.execute(select(Route))).scalars().all()
            all_hubs = (await session.execute(select(Hub))).scalars().all()
            return (
                {r.id: r for r in all_routes},
                {h.id: h for h in all_hubs},
            )
        except Exception:
            return {}, {}

    @staticmethod
    def _route_info_from_cache(vehicle: Vehicle, routes_by_id: dict, hubs_by_id: dict) -> dict | None:
        """Build route info dict using pre-fetched route/hub dicts (no DB I/O)."""
        rid = getattr(vehicle, "current_route_id", None)
        if not rid:
            return None
        route = routes_by_id.get(rid)
        if route is None:
            return None
        hub_from = hubs_by_id.get(route.hub_from_id)
        hub_to = hubs_by_id.get(route.hub_to_id)
        return {
            "route_id": route.id,
            "hub_from": hub_from.name if hub_from else None,
            "hub_to": hub_to.name if hub_to else None,
            "distance_km": route.distance_km,
            "estimated_hours": route.estimated_hours,
        }

    async def tick(self) -> Dict[str, Any]:
        async with async_session() as session:
            vehicles = (await session.execute(select(Vehicle))).scalars().all()
            snapshots_written = 0
            status_changes = []

            for vehicle in vehicles:
                new_status, snapshot = await self._process_vehicle(vehicle, session)
                if new_status != vehicle.status:
                    status_changes.append({"vehicle_code": vehicle.vehicle_code, "from": vehicle.status, "to": new_status})
                    vehicle.status = new_status

                if snapshot is not None:
                    session.add(snapshot)
                    snapshots_written += 1

            await session.commit()

        logger.info("Tick complete — %d snapshots written, %d status changes", snapshots_written, len(status_changes))
        return {"snapshots_written": snapshots_written, "status_changes": status_changes}

    async def _process_vehicle(self, vehicle: Vehicle, session) -> tuple[str, VehicleRiskSnapshot | None]:
        # Maintenance countdown
        if vehicle.status == VehicleStatus.maintenance:
            remaining = self._maintenance_countdown.get(vehicle.id, 0)
            if remaining <= 1:
                self._maintenance_countdown.pop(vehicle.id, None)
                vehicle.fuel_level_pct = 1.0
                vehicle.last_maintenance_at = datetime.now(timezone.utc)
                return VehicleStatus.idle, None
            else:
                self._maintenance_countdown[vehicle.id] = remaining - 1
                return VehicleStatus.maintenance, None

        # Assign a Component X profile to this vehicle (using shared helper)
        comp_id, current_ts = await self._ensure_profile(vehicle)

        # Get the feature vector at the vehicle's current time_step
        feature_dict = get_feature_vector(comp_id or 1, current_ts)
        # advance the vehicle's internal time index for next tick (if trajectory exists)
        if comp_id and vehicle.id in self._vehicle_time_index:
            # step forward to the next available time_step if possible
            traj = self._readouts[self._readouts["vehicle_id"] == comp_id].sort_values("time_step")
            if not traj.empty:
                # find next row index
                rows = traj[traj["time_step"] > current_ts]
                if not rows.empty:
                    self._vehicle_time_index[vehicle.id] = int(rows["time_step"].iloc[0])
                else:
                    # stay at last time_step
                    self._vehicle_time_index[vehicle.id] = int(traj["time_step"].iloc[-1])
            vehicle.component_x_time_step = self._vehicle_time_index[vehicle.id]
        prediction = self.pdm.predict(feature_dict)

        # Build snapshot
        snapshot = VehicleRiskSnapshot(
            id=str(uuid.uuid4()),
            vehicle_id=vehicle.id,
            timestamp=datetime.now(timezone.utc),
            risk_score=float(prediction.get("risk_score", 0.0)),
            risk_class=int(prediction.get("risk_class", 0)),
            top_contributing_features={k: float(v) for k, v in list(feature_dict.items())[:5]},
            model_version=MODEL_VERSION,
        )

        # Progress & fuel
        if vehicle.status == VehicleStatus.in_transit:
            vehicle.route_progress_pct = min(100.0, (getattr(vehicle, "route_progress_pct", 0.0) or 0.0) + self.PROGRESS_PER_TICK)
            vehicle.fuel_level_pct = max(0.0, (vehicle.fuel_level_pct or 1.0) - self.FUEL_BURN_PER_TICK)
            if vehicle.route_progress_pct >= 100.0:
                vehicle.route_progress_pct = 0.0
                return VehicleStatus.idle, snapshot

        if vehicle.status == VehicleStatus.idle:
            # dispatch
            vehicle.route_progress_pct = 0.0
            return VehicleStatus.in_transit, snapshot

        # Random breakdown
        if random.random() < self.BREAKDOWN_PROBABILITY:
            self._maintenance_countdown[vehicle.id] = self.MAINTENANCE_TICKS
            return VehicleStatus.breakdown, snapshot

        # High-risk escalation -> mark as maintenance to align with existing enums
        if prediction.get("risk_class", 0) >= 3:
            # schedule maintenance
            self._maintenance_countdown[vehicle.id] = self.MAINTENANCE_TICKS
            return VehicleStatus.maintenance, snapshot

        return vehicle.status, snapshot

    async def run(self, n_ticks: int = 10, delay_seconds: float = 5.0):
        logger.info("Starting simulator — %d ticks, %.1fs delay", n_ticks, delay_seconds)
        for i in range(n_ticks):
            result = await self.tick()
            logger.info("Tick %d/%d — %s", i + 1, n_ticks, result)
            if i < n_ticks - 1:
                await asyncio.sleep(delay_seconds)
        logger.info("Simulator run complete")

    async def current_state(self) -> list[dict]:
        """Return a list representing the current simulated fleet state without
        writing any snapshots to the database.

        Routes and hubs are bulk-fetched in 2 queries (instead of 3 per vehicle)
        to avoid N+1 database round trips.
        """
        out = []
        async with async_session() as session:
            vehicles = (await session.execute(select(Vehicle))).scalars().all()

            # Bulk-fetch routes and hubs once — eliminates ~60 sequential DB round trips
            routes_by_id, hubs_by_id = await self._preload_routes_and_hubs(session)

            needs_commit = False
            for vehicle in vehicles:
                was_unassigned = not vehicle.component_x_vehicle_id
                comp_id, current_ts = await self._ensure_profile(vehicle)

                if was_unassigned and vehicle.component_x_vehicle_id:
                    needs_commit = True

                feature_dict = get_feature_vector(comp_id or 1, current_ts)
                pred = self.pdm.predict(feature_dict)

                route_info = self._route_info_from_cache(vehicle, routes_by_id, hubs_by_id)

                out.append({
                    "vehicle_id": vehicle.id,
                    "vehicle_code": vehicle.vehicle_code,
                    "status": vehicle.status.value if vehicle.status is not None else None,
                    "fuel_level_pct": vehicle.fuel_level_pct,
                    "route_progress_pct": getattr(vehicle, "route_progress_pct", None),
                    "component_x_vehicle_id": comp_id,
                    "current_time_step": current_ts,
                    "prediction": {
                        "risk_score": pred.get("risk_score"),
                        "risk_class": pred.get("risk_class"),
                        "probabilities": pred.get("probabilities"),
                    },
                    "top_features": {k: float(v) for k, v in list(feature_dict.items())[:5]},
                    "route": route_info,
                })

            if needs_commit:
                await session.commit()
        return out

    async def vehicle_state(self, vehicle_code: str) -> dict | None:
        """Return live state for a single vehicle by vehicle_code."""
        async with async_session() as session:
            v = (await session.execute(select(Vehicle).where(Vehicle.vehicle_code == vehicle_code))).scalars().first()
            if v is None:
                return None

            comp_id, current_ts = await self._ensure_profile(v)

            feature_dict = get_feature_vector(comp_id or 1, current_ts)
            pred = self.pdm.predict(feature_dict)

            # Single vehicle — use the per-vehicle helper (only 2-3 DB queries)
            route_info = await self._build_route_info(v, session)

            return {
                "vehicle_id": v.id,
                "vehicle_code": v.vehicle_code,
                "status": v.status.value if v.status is not None else None,
                "fuel_level_pct": v.fuel_level_pct,
                "route_progress_pct": getattr(v, "route_progress_pct", None),
                "component_x_vehicle_id": comp_id,
                "current_time_step": current_ts,
                "prediction": {
                    "risk_score": pred.get("risk_score"),
                    "risk_class": pred.get("risk_class"),
                    "probabilities": pred.get("probabilities"),
                },
                "top_features": {k: float(v) for k, v in list(feature_dict.items())[:10]},
                "route": route_info,
            }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sim = FleetSimulator()
    try:
        asyncio.run(sim.run(n_ticks=5, delay_seconds=1.0))
    except Exception as e:
        logger.exception("Simulator run failed (DB may be unreachable): %s", e)
        # Fallback: run an in-memory demo that does not require DB connectivity
        async def _demo():
            from types import SimpleNamespace
            # create 5 in-memory vehicles
            demo_vehicles = [SimpleNamespace(id=f"demo-{i}", vehicle_code=f"T{i:02d}", status=VehicleStatus.idle, fuel_level_pct=1.0, route_progress_pct=0.0) for i in range(1, 6)]
            # assign Component X profiles where available
            readouts = load_readouts()
            pool = list(readouts["vehicle_id"].unique()) if not readouts.empty else []

            for v in demo_vehicles:
                comp_vid = int(random.choice(pool)) if pool else 0
                # pick a time_step
                ts = 0
                if pool:
                    traj = readouts[readouts["vehicle_id"] == comp_vid].sort_values("time_step")
                    if not traj.empty:
                        ts = int(traj["time_step"].iloc[-1])
                feat = get_feature_vector(comp_vid or 1, ts)
                pred = sim.pdm.predict(feat)
                print(f"Demo vehicle {v.vehicle_code} -> comp_id={comp_vid} risk={pred['risk_score']:.3f} class={pred['risk_class']} probs={pred['probabilities']}")

        asyncio.run(_demo())

