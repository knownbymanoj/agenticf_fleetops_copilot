from sqlalchemy import Column, String, Float, Integer, ForeignKey, Enum, DateTime, JSON
from sqlalchemy.orm import DeclarativeBase
from datetime import datetime, timezone
import enum

class Base(DeclarativeBase):
    pass

class VehicleStatus(str, enum.Enum):
    idle = "idle"
    in_transit = "in_transit"
    maintenance = "maintenance"
    breakdown = "breakdown"

class MaintenanceType(str, enum.Enum):
    scheduled = "scheduled"
    unscheduled = "unscheduled"
    breakdown = "breakdown"

class RouteStatus(str, enum.Enum):
    scheduled = "scheduled"
    in_progress = "in_progress"
    completed = "completed"
    delayed = "delayed"
    cancelled = "cancelled"

class Hub(Base):
    __tablename__ = "hubs"
    
    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    city = Column(String, nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)

class Route(Base):
    __tablename__ = "routes"
    
    id = Column(String, primary_key=True)
    hub_from_id = Column(String, ForeignKey("hubs.id"), nullable=False)
    hub_to_id = Column(String, ForeignKey("hubs.id"), nullable=False)
    distance_km = Column(Float, nullable=False)
    estimated_hours = Column(Float, nullable=False)

class Vehicle(Base):
    __tablename__ = "vehicles"
    
    id = Column(String, primary_key=True)
    vehicle_code = Column(String, nullable=False, unique=True)
    spec_category = Column(String, nullable=False)
    current_route_id = Column(String, ForeignKey("routes.id"), nullable=True)
    status = Column(Enum(VehicleStatus), nullable=False, default=VehicleStatus.idle)
    fuel_level_pct = Column(Float, nullable=False)
    odometer_km = Column(Integer, nullable=False)
    last_maintenance_at = Column(DateTime(timezone=True), nullable=True)
    component_x_vehicle_id = Column(String, nullable=True)
    component_x_time_step = Column(Integer, nullable=True)

class VehicleRiskSnapshot(Base):
    __tablename__ = "vehicle_risk_snapshots"
    
    id = Column(String, primary_key=True)
    vehicle_id = Column(String, ForeignKey("vehicles.id"), nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    risk_score = Column(Float, nullable=False)
    risk_class = Column(Integer, nullable=False)
    top_contributing_features = Column(JSON, nullable=True)
    model_version = Column(String, nullable=False)

class MaintenanceEvent(Base):
    __tablename__ = "maintenance_events"
    
    id = Column(String, primary_key=True)
    vehicle_id = Column(String, ForeignKey("vehicles.id"), nullable=False)
    event_type = Column(Enum(MaintenanceType), nullable=False)
    scheduled_at = Column(DateTime(timezone=True), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    cost_estimate = Column(Float, nullable=True)
    notes = Column(String, nullable=True)

class RouteAssignment(Base):
    __tablename__ = "route_assignments"
    
    id = Column(String, primary_key=True)
    vehicle_id = Column(String, ForeignKey("vehicles.id"), nullable=False)
    route_id = Column(String, ForeignKey("routes.id"), nullable=False)
    departure_time = Column(DateTime(timezone=True), nullable=False)
    eta = Column(DateTime(timezone=True), nullable=False)
    actual_arrival_time = Column(DateTime(timezone=True), nullable=True)
    status = Column(Enum(RouteStatus), nullable=False, default=RouteStatus.scheduled)
