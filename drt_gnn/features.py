from __future__ import annotations

import torch

from .constants import GRID_SIZE, MAX_PARTY_SIZE, VEHICLE_CAPACITY, AVERAGE_SPEED
from .entities import Passenger, Vehicle


class FeatureExtractor:
    @staticmethod
    def extract_passenger_features(passenger: Passenger) -> torch.Tensor:
        features = [
            passenger.pickup[0] / GRID_SIZE,
            passenger.pickup[1] / GRID_SIZE,
            passenger.destination[0] / GRID_SIZE,
            passenger.destination[1] / GRID_SIZE,
            passenger.party_size / MAX_PARTY_SIZE,
            float(passenger.priority),
        ]
        return torch.tensor(features, dtype=torch.float32)

    @staticmethod
    def extract_vehicle_features(vehicle: Vehicle) -> torch.Tensor:
        features = [
            vehicle.position[0] / GRID_SIZE,
            vehicle.position[1] / GRID_SIZE,
            vehicle.available_capacity / VEHICLE_CAPACITY,
            vehicle.current_passengers / VEHICLE_CAPACITY,
            float(vehicle.time_to_destination),
            float(vehicle.battery_level),
        ]
        return torch.tensor(features, dtype=torch.float32)

    @staticmethod
    def extract_edge_features(passenger: Passenger, vehicle: Vehicle) -> torch.Tensor:
        manhattan_dist = abs(vehicle.position[0] - passenger.pickup[0]) + abs(
            vehicle.position[1] - passenger.pickup[1]
        )
        travel_time = manhattan_dist / AVERAGE_SPEED
        capacity_compatible = float(vehicle.available_capacity >= passenger.party_size)
        time_feasible = float(travel_time <= passenger.latest_arrival)

        detour_cost = 0.0
        if vehicle.current_passengers > 0 and vehicle.destination:
            detour_cost = abs(vehicle.destination[0] - passenger.pickup[0]) + abs(
                vehicle.destination[1] - passenger.pickup[1]
            )

        features = [
            manhattan_dist / (GRID_SIZE * 2),
            travel_time / 30,
            capacity_compatible,
            time_feasible,
            detour_cost / (GRID_SIZE * 2),
        ]
        return torch.tensor(features, dtype=torch.float32)
