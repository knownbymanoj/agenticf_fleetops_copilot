import asyncio
import uuid
import random
from datetime import datetime, timezone, timedelta
from apps.api.db.engine import async_session
from apps.api.db.models import Hub, Route, Vehicle, VehicleStatus, RouteAssignment, RouteStatus, VehicleRiskSnapshot
from sqlalchemy import select

async def seed_data():
    async with async_session() as session:
        # Create 5 hubs
        hubs_data = [
            {"name": "Södertälje Hub", "city": "Södertälje", "latitude": 59.1955, "longitude": 17.6256},
            {"name": "Jönköping Hub", "city": "Jönköping", "latitude": 57.7815, "longitude": 14.1562},
            {"name": "Malmö Hub", "city": "Malmö", "latitude": 55.6050, "longitude": 13.0038},
            {"name": "Gothenburg Hub", "city": "Gothenburg", "latitude": 57.7089, "longitude": 11.9746},
            {"name": "Stockholm Hub", "city": "Stockholm", "latitude": 59.3293, "longitude": 18.0686},
        ]
        
        hubs = []
        for h in hubs_data:
            result = await session.execute(select(Hub).filter_by(name=h["name"]))
            existing_hub = result.scalars().first()
            if existing_hub:
                hubs.append(existing_hub)
                continue
            hub = Hub(
                id=str(uuid.uuid4()),
                name=h["name"],
                city=h["city"],
                latitude=h["latitude"],
                longitude=h["longitude"]
            )
            hubs.append(hub)
            session.add(hub)
            
        await session.flush()
        
        # Create 8 routes between them
        routes_data = [
            (hubs[0], hubs[1], 330.0, 3.5), # Sodertalje to Jonkoping
            (hubs[1], hubs[2], 290.0, 3.0), # Jonkoping to Malmo
            (hubs[0], hubs[3], 470.0, 5.0), # Sodertalje to Gothenburg
            (hubs[3], hubs[2], 270.0, 3.0), # Gothenburg to Malmo
            (hubs[4], hubs[0], 35.0, 0.5),  # Stockholm to Sodertalje
            (hubs[4], hubs[1], 350.0, 3.8), # Stockholm to Jonkoping
            (hubs[3], hubs[0], 470.0, 5.0), # Gothenburg to Sodertalje
            (hubs[1], hubs[0], 330.0, 3.5), # Jonkoping to Sodertalje
        ]
        
        routes = []
        for src, dst, dist, hrs in routes_data:
            result = await session.execute(select(Route).filter_by(hub_from_id=src.id, hub_to_id=dst.id))
            existing_route = result.scalars().first()
            if existing_route:
                routes.append(existing_route)
                continue
            route = Route(
                id=str(uuid.uuid4()),
                hub_from_id=src.id,
                hub_to_id=dst.id,
                distance_km=dist,
                estimated_hours=hrs
            )
            routes.append(route)
            session.add(route)
            
        await session.flush()
        
        vehicles = []
        specs = ["Cat" + str(i) for i in range(29)]
        
        for i in range(1, 31):
            vehicle_code = f"T{i:02d}"
            result = await session.execute(select(Vehicle).filter_by(vehicle_code=vehicle_code))
            existing_vehicle = result.scalars().first()
            if existing_vehicle:
                vehicles.append(existing_vehicle)
                continue

            route = random.choice(routes)
            vehicle = Vehicle(
                id=str(uuid.uuid4()),
                vehicle_code=vehicle_code,
                spec_category=random.choice(specs),
                current_route_id=route.id,
                status=random.choice(list(VehicleStatus)),
                fuel_level_pct=random.uniform(0.1, 1.0),
                odometer_km=random.randint(10000, 500000),
                last_maintenance_at=datetime.now(timezone.utc) - timedelta(days=random.randint(1, 100))
            )
            vehicles.append(vehicle)
            session.add(vehicle)
            
        await session.flush()
        
        # [NEW] Create an initial Risk Snapshot for each vehicle based on maintenance history
        for v in vehicles:
            # Check if snapshot already exists for today
            now = datetime.now(timezone.utc)
            start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
            result = await session.execute(
                select(VehicleRiskSnapshot).filter(
                    VehicleRiskSnapshot.vehicle_id == v.id,
                    VehicleRiskSnapshot.timestamp >= start_of_day
                )
            )
            if result.scalars().first():
                continue

            # Calculate days since maintenance
            days_since = (now - v.last_maintenance_at).days
            
            # Create an exponential degradation curve (older = exponentially higher risk)
            # 100 days = ~1.0 risk. 50 days = ~0.25 risk.
            base_risk = (days_since / 100.0) ** 2 
            
            # Add a tiny bit of random noise so it looks like real model output
            risk_score = min(0.99, max(0.01, base_risk + random.uniform(-0.05, 0.05)))
            
            # Map the score to the official Component X classes
            if risk_score > 0.80:
                risk_class = 4  # 0-6 time steps to failure
            elif risk_score > 0.60:
                risk_class = 3  # 6-12 time steps
            elif risk_score > 0.40:
                risk_class = 2  # 12-24 time steps
            elif risk_score > 0.20:
                risk_class = 1  # 24-48 time steps
            else:
                risk_class = 0  # >48 time steps (Safe)
                
            # Create fake SHAP/feature importance using real column names from the paper
            snapshot = VehicleRiskSnapshot(
                id=str(uuid.uuid4()),
                vehicle_id=v.id,
                risk_score=risk_score,
                risk_class=risk_class,
                top_contributing_features={"167_9": 0.45, "666_0": 0.22, "171_0": 0.15}, 
                model_version="v0.0-heuristic-seed" # Marks this as fake data
            )
            session.add(snapshot)
            
        await session.flush()

        # Create initial route assignments for vehicles in transit or scheduled
        for v in vehicles:
            # Check if assignment already exists
            result = await session.execute(select(RouteAssignment).filter_by(vehicle_id=v.id))
            if result.scalars().first():
                continue

            if v.status in [VehicleStatus.in_transit, VehicleStatus.idle]:
                now = datetime.now(timezone.utc)
                route = next(r for r in routes if r.id == v.current_route_id)
                departure = now - timedelta(hours=random.uniform(0, route.estimated_hours)) if v.status == VehicleStatus.in_transit else now + timedelta(hours=random.uniform(1, 48))
                eta = departure + timedelta(hours=route.estimated_hours)
                
                assignment = RouteAssignment(
                    id=str(uuid.uuid4()),
                    vehicle_id=v.id,
                    route_id=route.id,
                    departure_time=departure,
                    eta=eta,
                    status=RouteStatus.in_progress if v.status == VehicleStatus.in_transit else RouteStatus.scheduled
                )
                session.add(assignment)
                
        await session.commit()
        print("Database seeded successfully with hubs, routes, vehicles, and initial risk snapshots.")

if __name__ == "__main__":
    asyncio.run(seed_data())
