"""Fleet data access utilities used by agents and API endpoints.

These wrap SQLAlchemy async calls and return plain Python dicts that are
easy for agents or HTTP endpoints to consume.
"""
from __future__ import annotations
from datetime import datetime, timezone
from typing import List, Dict, Any

from sqlalchemy import select

from apps.api.db.engine import async_session
from apps.api.db.models import Vehicle, VehicleRiskSnapshot, RouteAssignment, RouteStatus


async def get_fleet_snapshot() -> List[Dict[str, Any]]:
    """Return a list of vehicles with their latest risk snapshot (if any)."""
    async with async_session() as session:
        vehicles = (await session.execute(select(Vehicle))).scalars().all()

        out: List[Dict[str, Any]] = []
        for v in vehicles:
            latest = (
                await session.execute(
                    select(VehicleRiskSnapshot)
                    .where(VehicleRiskSnapshot.vehicle_id == v.id)
                    .order_by(VehicleRiskSnapshot.timestamp.desc())
                )
            ).scalars().first()

            out.append({
                "id": v.id,
                "vehicle_code": v.vehicle_code,
                "status": v.status.value if v.status is not None else None,
                "fuel_level_pct": v.fuel_level_pct,
                "route_progress_pct": getattr(v, "route_progress_pct", None),
                "odometer_km": v.odometer_km,
                "last_risk": {
                    "risk_score": latest.risk_score if latest else None,
                    "risk_class": latest.risk_class if latest else None,
                    "timestamp": latest.timestamp.isoformat() if latest else None,
                },
            })

        return out


async def get_all_vehicle_risks(top_n: int | None = None) -> List[Dict[str, Any]]:
    """Return vehicles ranked by most recent risk_score (desc).

    If top_n is provided, limit the result.
    """
    data = await get_fleet_snapshot()
    # sort by last_risk.risk_score (None -> -1)
    def _score(x):
        s = x.get("last_risk", {}).get("risk_score")
        return -1.0 if s is None else float(s)

    ranked = sorted(data, key=_score, reverse=True)
    if top_n:
        ranked = ranked[:top_n]
    return ranked


async def get_vehicle_detail(vehicle_code_or_id: str) -> Dict[str, Any] | None:
    """Return detailed vehicle info and recent risk history.

    Accepts either the database `id` or the human-facing `vehicle_code`.
    """
    async with async_session() as session:
        # try by vehicle_code first
        v = (
            await session.execute(select(Vehicle).where(Vehicle.vehicle_code == vehicle_code_or_id))
        ).scalars().first()
        if v is None:
            v = (
                await session.execute(select(Vehicle).where(Vehicle.id == vehicle_code_or_id))
            ).scalars().first()

        if v is None:
            return None

        snaps = (
            await session.execute(
                select(VehicleRiskSnapshot)
                .where(VehicleRiskSnapshot.vehicle_id == v.id)
                .order_by(VehicleRiskSnapshot.timestamp.desc())
                .limit(20)
            )
        ).scalars().all()

        return {
            "id": v.id,
            "vehicle_code": v.vehicle_code,
            "status": v.status.value if v.status is not None else None,
            "fuel_level_pct": v.fuel_level_pct,
            "route_progress_pct": getattr(v, "route_progress_pct", None),
            "odometer_km": v.odometer_km,
            "last_maintenance_at": v.last_maintenance_at.isoformat() if v.last_maintenance_at else None,
            "risk_history": [
                {
                    "timestamp": s.timestamp.isoformat(),
                    "risk_score": s.risk_score,
                    "risk_class": s.risk_class,
                    "top_contributing_features": s.top_contributing_features,
                    "model_version": s.model_version,
                }
                for s in snaps
            ],
        }


async def detect_delayed_vehicles() -> List[Dict[str, Any]]:
    """Return vehicles with overdue ETA (route assignment ETA < now and not completed)."""
    now = datetime.now(timezone.utc)
    async with async_session() as session:
        rows = (
            await session.execute(
                select(RouteAssignment).where(
                    RouteAssignment.eta < now,
                    RouteAssignment.actual_arrival_time == None,
                    RouteAssignment.status != RouteStatus.completed,
                )
            )
        ).scalars().all()

        out = []
        for r in rows:
            out.append({
                "route_assignment_id": r.id,
                "vehicle_id": r.vehicle_id,
                "route_id": r.route_id,
                "departure_time": r.departure_time.isoformat(),
                "eta": r.eta.isoformat(),
                "status": r.status.value if r.status is not None else None,
            })
        return out

