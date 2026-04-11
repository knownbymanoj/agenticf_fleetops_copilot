import asyncio
import uuid
import random
from datetime import datetime, timezone, timedelta
from apps.api.db.engine import async_session
from apps.api.db.models import Hub, Route, Vehicle, VehicleStatus, RouteAssignment, RouteStatus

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
        
        # Create 30 vehicles
        vehicles = []
        specs = ["Cat" + str(i) for i in range(29)]
        
        for i in range(1, 31):
            route = random.choice(routes)
            vehicle = Vehicle(
                id=str(uuid.uuid4()),
                vehicle_code=f"T{i:02d}",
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
        
        # Create initial route assignments for vehicles in transit or scheduled
        for v in vehicles:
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
        print("Database seeded successfully with 5 hubs, 8 routes, 30 dummy vehicles.")

if __name__ == "__main__":
    asyncio.run(seed_data())
