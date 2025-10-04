from __future__ import annotations

from typing import Dict

import numpy as np

from .constants import ASSIGNMENT_TIME_LIMIT
from .simulator import RealTimeSimulator
from .system import RealTimeDRTSystem


def evaluate_system(system: RealTimeDRTSystem, simulator: RealTimeSimulator, num_tests: int = 100) -> Dict:
    assignment_times = []
    assignment_qualities = []
    success_rate = 0
    for _ in range(num_tests):
        passenger, vehicles, optimal_vehicle = simulator.generate_training_scenario()
        if optimal_vehicle is None:
            continue
        assigned_vehicle, assignment_time, info = system.assign_passenger(passenger, vehicles)
        assignment_times.append(assignment_time)
        if assigned_vehicle is not None:
            success_rate += 1
            optimal_distance = abs(optimal_vehicle.position[0] - passenger.pickup[0]) + abs(
                optimal_vehicle.position[1] - passenger.pickup[1]
            )
            assigned_distance = abs(assigned_vehicle.position[0] - passenger.pickup[0]) + abs(
                assigned_vehicle.position[1] - passenger.pickup[1]
            )
            quality = optimal_distance / max(assigned_distance, 0.1)
            assignment_qualities.append(min(quality, 2.0))
    avg_assignment_time = float(np.mean(assignment_times)) if assignment_times else 0.0
    max_assignment_time = float(np.max(assignment_times)) if assignment_times else 0.0
    success_rate = success_rate / max(num_tests, 1)
    avg_quality = float(np.mean(assignment_qualities)) if assignment_qualities else 0.0
    return {
        "avg_assignment_time": avg_assignment_time,
        "max_assignment_time": max_assignment_time,
        "success_rate": success_rate,
        "avg_quality": avg_quality,
        "assignment_times": assignment_times,
        "assignment_qualities": assignment_qualities,
        "speed_target_met": max_assignment_time <= ASSIGNMENT_TIME_LIMIT,
    }
