from dataclasses import dataclass
from typing import Optional, Tuple

from .constants import VEHICLE_CAPACITY


@dataclass
class Vehicle:
    id: int
    position: Tuple[int, int]
    capacity: int = VEHICLE_CAPACITY
    current_passengers: int = 0
    available_capacity: int = VEHICLE_CAPACITY
    destination: Optional[Tuple[int, int]] = None
    time_to_destination: float = 0.0
    last_assignment_time: float = 0.0
    battery_level: float = 1.0

    def __post_init__(self):
        self.available_capacity = self.capacity - self.current_passengers


@dataclass
class Passenger:
    id: int
    pickup: Tuple[int, int]
    destination: Tuple[int, int]
    party_size: int
    latest_arrival: float
    priority: int = 0
    request_time: float = 0.0
