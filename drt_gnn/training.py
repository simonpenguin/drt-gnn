from __future__ import annotations

import random
from typing import List, Tuple

import torch
import torch.nn as nn

from .simulator import RealTimeSimulator


def generate_training_data(simulator: RealTimeSimulator, num_scenarios: int = 1000):
    training_data = []
    for i in range(num_scenarios):
        passenger, vehicles, optimal_vehicle = simulator.generate_training_scenario()
        if optimal_vehicle is None:
            continue
        passenger_features = simulator.feature_extractor.extract_passenger_features(passenger)
        vehicle_features = []
        edge_features = []
        labels = []
        for vehicle in vehicles:
            vehicle_feat = simulator.feature_extractor.extract_vehicle_features(vehicle)
            edge_feat = simulator.feature_extractor.extract_edge_features(passenger, vehicle)
            label = 1.0 if vehicle.id == optimal_vehicle.id else 0.0
            vehicle_features.append(vehicle_feat)
            edge_features.append(edge_feat)
            labels.append(label)
        if len(vehicle_features) > 0:
            training_data.append(
                {
                    "passenger_features": passenger_features,
                    "vehicle_features": torch.stack(vehicle_features),
                    "edge_features": torch.stack(edge_features),
                    "labels": torch.tensor(labels, dtype=torch.float32),
                }
            )
    return training_data


def train_model(model, training_data, num_epochs: int = 50, batch_size: int = 32, lr: float = 0.001):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    losses: List[float] = []
    accuracies: List[float] = []

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_accuracy = 0.0
        num_batches = 0
        random.shuffle(training_data)
        for i in range(0, len(training_data), batch_size):
            batch = training_data[i : i + batch_size]
            batch_loss = 0.0
            batch_accuracy = 0.0
            for scenario in batch:
                optimizer.zero_grad()
                scores = model(
                    scenario["passenger_features"].unsqueeze(0),
                    scenario["vehicle_features"],
                    scenario["edge_features"],
                )
                loss = criterion(scores.squeeze(), scenario["labels"])
                loss.backward()
                optimizer.step()
                batch_loss += loss.item()
                predicted_vehicle = torch.argmax(scores)
                actual_vehicle = torch.argmax(scenario["labels"])
                batch_accuracy += float(predicted_vehicle == actual_vehicle)
            epoch_loss += batch_loss / max(len(batch), 1)
            epoch_accuracy += batch_accuracy / max(len(batch), 1)
            num_batches += 1
        avg_loss = epoch_loss / max(num_batches, 1)
        avg_accuracy = epoch_accuracy / max(num_batches, 1)
        losses.append(avg_loss)
        accuracies.append(avg_accuracy)
    return losses, accuracies
