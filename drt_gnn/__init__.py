"""DRT GNN package

Exposes core classes and utilities for the real-time demand-responsive transport
demo with a lightweight GNN-based assignment model.
"""

from .constants import (
    VEHICLE_CAPACITY,
    AVERAGE_SPEED,
    GRID_SIZE,
    MAX_PARTY_SIZE,
    NUM_VEHICLES,
    ASSIGNMENT_TIME_LIMIT,
)
from .entities import Vehicle, Passenger
from .models import RealTimeDRT_GNN
from .features import FeatureExtractor
from .simulator import RealTimeSimulator
from .system import RealTimeDRTSystem

__all__ = [
    "VEHICLE_CAPACITY",
    "AVERAGE_SPEED",
    "GRID_SIZE",
    "MAX_PARTY_SIZE",
    "NUM_VEHICLES",
    "ASSIGNMENT_TIME_LIMIT",
    "Vehicle",
    "Passenger",
    "RealTimeDRT_GNN",
    "FeatureExtractor",
    "RealTimeSimulator",
    "RealTimeDRTSystem",
]
