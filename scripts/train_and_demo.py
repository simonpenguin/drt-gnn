import random

import numpy as np
import torch

from drt_gnn import (
    ASSIGNMENT_TIME_LIMIT,
    GRID_SIZE,
    RealTimeDRTSystem,
    RealTimeSimulator,
    RealTimeDRT_GNN,
)
from drt_gnn.evaluation import evaluate_system
from drt_gnn.training import generate_training_data, train_model
from drt_gnn.visualization import plot_results


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    simulator = RealTimeSimulator()
    model = RealTimeDRT_GNN()

    print("Model summary:")
    print(f"- Passenger features: 6")
    print(f"- Vehicle features: 6")
    print(f"- Edge features: 5")
    print(f"- Hidden dimension: 32")
    print(f"- Total parameters: {sum(p.numel() for p in model.parameters())}")

    print("\nGenerating training data (this may take a minute)...")
    training_data = generate_training_data(simulator, num_scenarios=1000)
    print(f"Generated {len(training_data)} training scenarios")

    print("\nTraining model...")
    losses, accuracies = train_model(model, training_data, num_epochs=30)
    print("Training complete.")

    system = RealTimeDRTSystem(model)

    print("\nEvaluating system...")
    eval_results = evaluate_system(system, simulator, num_tests=100)
    print("Evaluation complete.")

    print("\nPlotting results...")
    plot_results(losses, accuracies, eval_results)

    # Quick demo assignment for illustration
    passenger, vehicles, optimal_vehicle = simulator.generate_training_scenario()
    assigned_vehicle, assignment_time, info = system.assign_passenger(passenger, vehicles)
    print("\nDemo assignment:")
    if assigned_vehicle:
        print(
            f"Assigned vehicle {assigned_vehicle.id} in {assignment_time:.3f}s, score={info['score']:.3f}, distance={info['distance']}"
        )
    else:
        print(f"No feasible assignment. Reason: {info.get('error')}")


if __name__ == "__main__":
    main()
