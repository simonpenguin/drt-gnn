from __future__ import annotations

import random
import time
from typing import List, Optional, Tuple

from .constants import (
    AVERAGE_SPEED,
    GRID_SIZE,
    MAX_PARTY_SIZE,
    NUM_VEHICLES,
    VEHICLE_CAPACITY,
)
from .entities import Passenger, Vehicle
from .features import FeatureExtractor


class RealTimeSimulator:
    def __init__(self, grid_size: int = GRID_SIZE, num_vehicles: int = NUM_VEHICLES):
        self.grid_size = grid_size
        self.num_vehicles = num_vehicles
        self.feature_extractor = FeatureExtractor()

    def initialize_fleet(self) -> List[Vehicle]:
        vehicles: List[Vehicle] = []
        for i in range(self.num_vehicles):
            vehicle = Vehicle(
                id=i,
                position=(random.randint(0, self.grid_size - 1), random.randint(0, self.grid_size - 1)),
                current_passengers=random.randint(0, VEHICLE_CAPACITY),
                battery_level=random.uniform(0.5, 1.0),
                last_assignment_time=random.uniform(0, 60),
            )
            if vehicle.current_passengers > 0:
                vehicle.destination = (
                    random.randint(0, self.grid_size - 1),
                    random.randint(0, self.grid_size - 1),
                )
                vehicle.time_to_destination = random.uniform(1, 10)
            vehicles.append(vehicle)
        return vehicles

    def generate_random_passenger(self) -> Passenger:
        pickup = (random.randint(0, self.grid_size - 1), random.randint(0, self.grid_size - 1))
        destination = (random.randint(0, self.grid_size - 1), random.randint(0, self.grid_size - 1))
        while destination == pickup:
            destination = (
                random.randint(0, self.grid_size - 1),
                random.randint(0, self.grid_size - 1),
            )
        passenger = Passenger(
            id=random.randint(1000, 9999),
            pickup=pickup,
            destination=destination,
            party_size=random.randint(1, MAX_PARTY_SIZE),
            latest_arrival=random.uniform(5, 30),
            priority=random.choice([0, 0, 0, 1]),
            request_time=time.time(),
        )
        return passenger

    def compute_optimal_assignment(self, passenger: Passenger, vehicles: List[Vehicle]) -> Optional[Vehicle]:
        best_score = float("inf")
        best_vehicle = None
        for vehicle in vehicles:
            if vehicle.available_capacity < passenger.party_size:
                continue
            distance = abs(vehicle.position[0] - passenger.pickup[0]) + abs(
                vehicle.position[1] - passenger.pickup[1]
            )
            travel_time = distance / AVERAGE_SPEED
            if travel_time > passenger.latest_arrival:
                continue
            time_penalty = max(0, travel_time - passenger.latest_arrival / 2) * 2
            detour_penalty = vehicle.current_passengers * 0.5
            score = distance + time_penalty + detour_penalty
            if score < best_score:
                best_score = score
                best_vehicle = vehicle
        return best_vehicle

    def generate_training_scenario(self) -> Tuple[Passenger, List[Vehicle], Optional[Vehicle]]:
        vehicles = self.initialize_fleet()
        passenger = self.generate_random_passenger()
        optimal_vehicle = self.compute_optimal_assignment(passenger, vehicles)
        return passenger, vehicles, optimal_vehicle
