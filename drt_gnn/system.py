from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from .constants import AVERAGE_SPEED
from .entities import Passenger, Vehicle
from .features import FeatureExtractor


class RealTimeDRTSystem:
    def __init__(self, model, grid_size: int = 20):
        self.model = model
        self.model.eval()
        self.grid_size = grid_size
        self.feature_extractor = FeatureExtractor()
        self.assignment_history = []

    def apply_hard_constraints(self, scores: torch.Tensor, vehicles: List[Vehicle], passenger: Passenger) -> torch.Tensor:
        constrained_scores = scores.clone()
        for i, vehicle in enumerate(vehicles):
            if vehicle.available_capacity < passenger.party_size:
                constrained_scores[i] = 0
                continue
            distance = abs(vehicle.position[0] - passenger.pickup[0]) + abs(
                vehicle.position[1] - passenger.pickup[1]
            )
            travel_time = distance / AVERAGE_SPEED
            if travel_time > passenger.latest_arrival:
                constrained_scores[i] = 0
        return constrained_scores

    def assign_passenger(self, passenger: Passenger, vehicles: List[Vehicle]):
        import time

        start_time = time.time()
        if not vehicles:
            return None, time.time() - start_time, {"error": "No vehicles available"}
        passenger_features = self.feature_extractor.extract_passenger_features(passenger)
        vehicle_features = []
        edge_features = []
        for vehicle in vehicles:
            vehicle_feat = self.feature_extractor.extract_vehicle_features(vehicle)
            edge_feat = self.feature_extractor.extract_edge_features(passenger, vehicle)
            vehicle_features.append(vehicle_feat)
            edge_features.append(edge_feat)
        with torch.no_grad():
            scores = self.model(
                passenger_features.unsqueeze(0),
                torch.stack(vehicle_features),
                torch.stack(edge_features),
            )
        constrained_scores = self.apply_hard_constraints(scores.squeeze(), vehicles, passenger)
        if torch.max(constrained_scores) == 0:
            return None, time.time() - start_time, {"error": "No feasible assignment"}
        best_vehicle_idx = int(torch.argmax(constrained_scores))
        best_vehicle = vehicles[best_vehicle_idx]
        assignment_time = time.time() - start_time
        assignment_info = {
            "passenger_id": passenger.id,
            "vehicle_id": best_vehicle.id,
            "assignment_time": assignment_time,
            "score": float(constrained_scores[best_vehicle_idx]),
            "distance": abs(best_vehicle.position[0] - passenger.pickup[0])
            + abs(best_vehicle.position[1] - passenger.pickup[1]),
        }
        self.assignment_history.append(assignment_info)
        return best_vehicle, assignment_time, assignment_info
