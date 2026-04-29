"""PdM-related utilities for agents and API endpoints.

This module exposes functions that return the latest risk information for a
vehicle from the database. For live risk scoring (simulator-based inference),
use the /api/simulator/vehicle/{code} endpoint or the inspect_vehicle() tool.
"""
from __future__ import annotations
from typing import Any, Dict
from datetime import datetime, timezone

from sqlalchemy import select

from apps.api.db.engine import async_session
from apps.api.db.models import Vehicle, VehicleRiskSnapshot


async def get_failure_risk(vehicle_code: str) -> Dict[str, Any] | None:
    """Return the latest failure risk for a vehicle by vehicle_code.

    Looks up persisted risk snapshots. If none exist, returns a safe default.
    For live risk (simulator-based), use the /api/simulator/vehicle/{code} endpoint
    or the inspect_vehicle() tool in pydantic_web.py.
    """
    async with async_session() as session:
        v = (
            await session.execute(select(Vehicle).where(Vehicle.vehicle_code == vehicle_code))
        ).scalars().first()

        if v is None:
            return None

        # Get latest snapshot from DB
        latest = (
            await session.execute(
                select(VehicleRiskSnapshot)
                .where(VehicleRiskSnapshot.vehicle_id == v.id)
                .order_by(VehicleRiskSnapshot.timestamp.desc())
            )
        ).scalars().first()

        if latest is not None:
            return {
                "vehicle_id": v.id,
                "vehicle_code": v.vehicle_code,
                "risk_score": latest.risk_score,
                "risk_class": latest.risk_class,
                "probabilities": getattr(latest, "raw_class_probabilities", None),
                "top_features": latest.top_contributing_features,
                "model_version": latest.model_version,
                "timestamp": latest.timestamp.isoformat() if latest.timestamp else None,
            }

        # No snapshot in DB — return safe fallback (do not attempt inference here)
        return {
            "vehicle_id": v.id,
            "vehicle_code": v.vehicle_code,
            "risk_score": 0.0,
            "risk_class": 0,
            "probabilities": {"0": 1.0},
            "top_features": {},
            "model_version": "none",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


async def rank_vehicles_by_risk(top_n: int = 10) -> list[Dict[str, Any]]:
    """Return top_n vehicles by most recent risk_score (desc)."""
    async with async_session() as session:
        vehicles = (await session.execute(select(Vehicle))).scalars().all()
        out = []
        for v in vehicles:
            latest = (
                await session.execute(
                    select(VehicleRiskSnapshot)
                    .where(VehicleRiskSnapshot.vehicle_id == v.id)
                    .order_by(VehicleRiskSnapshot.timestamp.desc())
                )
            ).scalars().first()
            out.append({
                "vehicle_id": v.id,
                "vehicle_code": v.vehicle_code,
                "risk_score": latest.risk_score if latest else 0.0,
                "risk_class": latest.risk_class if latest else 0,
            })

        out = sorted(out, key=lambda x: x["risk_score"] or 0.0, reverse=True)
        return out[:top_n]


async def explain_risk(vehicle_code_or_id: str) -> str:
    """Return a short natural-language explanation for the vehicle's top features.

    This is a lightweight proxy for SHAP-based explanations (uses stored
    top_contributing_features if available).
    """
    info = await get_failure_risk(vehicle_code_or_id)
    if not info:
        return "No data available for that vehicle."

    top = info.get("top_features") or {}
    if not top:
        return f"Vehicle {info.get('vehicle_code')} has risk {info.get('risk_score'):.2f} (class {info.get('risk_class')}). No top feature data available."

    pairs = [f"{k}={v:.3f}" for k, v in top.items()]
    return f"Vehicle {info.get('vehicle_code')} risk {info.get('risk_score'):.2f} (class {info.get('risk_class')}). Top features: " + ", ".join(pairs)

