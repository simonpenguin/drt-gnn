from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .constants import ASSIGNMENT_TIME_LIMIT, GRID_SIZE


def plot_results(losses, accuracies, eval_results):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes[0, 0].plot(losses)
    axes[0, 0].set_title("Training Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].grid(True)

    axes[0, 1].plot(accuracies)
    axes[0, 1].set_title("Training Accuracy")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].grid(True)

    axes[1, 0].hist(eval_results["assignment_times"], bins=20)
    axes[1, 0].axvline(x=ASSIGNMENT_TIME_LIMIT, color="r", linestyle="--", label=f"{ASSIGNMENT_TIME_LIMIT}s limit")
    axes[1, 0].set_title("Assignment Time Distribution")
    axes[1, 0].set_xlabel("Time (seconds)")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    if eval_results["assignment_qualities"]:
        axes[1, 1].hist(eval_results["assignment_qualities"], bins=20)
        axes[1, 1].axvline(x=1.0, color="g", linestyle="--", label="Optimal")
        axes[1, 1].set_title("Assignment Quality Distribution")
        axes[1, 1].set_xlabel("Quality Score (1.0 = optimal)")
        axes[1, 1].set_ylabel("Frequency")
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    plt.tight_layout()
    plt.show()


def draw_grid(ax):
    for x in range(GRID_SIZE + 1):
        ax.axvline(x, color="lightgray", linewidth=0.5)
    for y in range(GRID_SIZE + 1):
        ax.axhline(y, color="lightgray", linewidth=0.5)
