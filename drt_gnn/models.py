from __future__ import annotations

import torch
import torch.nn as nn


class RealTimeDRT_GNN(nn.Module):
    def __init__(self, passenger_dim: int = 6, vehicle_dim: int = 6, edge_dim: int = 5, hidden_dim: int = 32):
        super().__init__()

        self.passenger_encoder = nn.Sequential(
            nn.Linear(passenger_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.vehicle_encoder = nn.Sequential(
            nn.Linear(vehicle_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.edge_processor = nn.Linear(edge_dim, hidden_dim)

        self.assignment_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, passenger_features: torch.Tensor, vehicle_features: torch.Tensor, edge_features: torch.Tensor) -> torch.Tensor:
        passenger_embed = self.passenger_encoder(passenger_features)
        vehicle_embeds = self.vehicle_encoder(vehicle_features)
        edge_embeds = self.edge_processor(edge_features)

        # Handle batch dimension - squeeze if batch size is 1
        if passenger_embed.dim() == 2 and passenger_embed.size(0) == 1:
            passenger_embed = passenger_embed.squeeze(0)

        scores = []
        for i, vehicle_embed in enumerate(vehicle_embeds):
            combined = torch.cat([passenger_embed, vehicle_embed, edge_embeds[i]])
            score = self.assignment_scorer(combined)
            scores.append(score)

        return torch.stack(scores)
