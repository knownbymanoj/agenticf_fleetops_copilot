"""Simple Copilot agent that exposes tools for Phase 4 testing.

This is a lightweight, deterministic orchestrator that calls the underlying
tool functions (fleet and pdm services). It intentionally does not depend on
an LLM so you can unit-test tools and endpoints without external AI.
"""
from __future__ import annotations
from typing import Any

from apps.api.services import fleet_service, pdm_service


class CopilotAgent:
    def __init__(self):
        # placeholder for LLM/model in future
        pass

    async def get_fleet_snapshot(self) -> list[dict]:
        return await fleet_service.get_fleet_snapshot()

    async def get_vehicle_detail(self, vehicle_code_or_id: str) -> dict | None:
        return await fleet_service.get_vehicle_detail(vehicle_code_or_id)

    async def detect_delayed_vehicles(self) -> list[dict]:
        return await fleet_service.detect_delayed_vehicles()

    async def get_failure_risk(self, vehicle_code_or_id: str) -> dict | None:
        return await pdm_service.get_failure_risk(vehicle_code_or_id)

    async def rank_vehicles_by_risk(self, top_n: int = 10) -> list[dict]:
        return await pdm_service.rank_vehicles_by_risk(top_n=top_n)

    async def explain_risk(self, vehicle_code_or_id: str) -> str:
        return await pdm_service.explain_risk(vehicle_code_or_id)

    async def ask(self, message: str) -> dict[str, Any]:
        """A tiny rule-based handler for simple fleet questions used in tests.

        - if message mentions "risk" -> return top 5 vehicles by risk
        - if message mentions "why" or "why is" and a vehicle code like T## -> explain
        - if message mentions "delayed" -> detect delayed vehicles
        - otherwise return a fleet snapshot
        """
        m = message.lower()
        if "risk" in m:
            ranked = await self.rank_vehicles_by_risk(top_n=5)
            return {"intent": "rank_risks", "top": ranked}

        # simple vehicle code extraction (T followed by digits)
        import re
        mveh = re.search(r"t\d{1,3}", message.lower())
        if ("why" in m or "explain" in m) and mveh:
            return {"intent": "explain", "explanation": await self.explain_risk(mveh.group(0).upper())}

        if "delayed" in m or "late" in m:
            delayed = await self.detect_delayed_vehicles()
            return {"intent": "delayed", "delayed": delayed}

        # fallback
        snap = await self.get_fleet_snapshot()
        return {"intent": "snapshot", "snapshot": snap}


# singleton for use by FastAPI endpoints
copilot_agent = CopilotAgent()

