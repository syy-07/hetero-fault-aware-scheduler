"""Visualization helpers for scheduler comparisons."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(metrics: pd.DataFrame, output_dir: str = "outputs") -> None:
    """Create bar charts for core evaluation metrics."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    selected = ["makespan", "deadline_miss_rate", "expected_retry_cost", "cluster_utilization", "estimated_energy"]
    for metric in selected:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(metrics["scheduler"], metrics[metric])
        ax.set_title(metric.replace("_", " ").title())
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=15)
        fig.tight_layout()
        fig.savefig(out / f"{metric}.png", dpi=150)
        plt.close(fig)


def plot_node_timeline(schedule: pd.DataFrame, output_path: str) -> None:
    """Plot a simple Gantt-style node timeline for one schedule."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for row in schedule.itertuples(index=False):
        ax.barh(int(row.node_id), float(row.duration), left=float(row.start_time), height=0.55)
    ax.set_xlabel("time")
    ax.set_ylabel("node_id")
    ax.set_title(f"Task placement timeline: {schedule['scheduler'].iloc[0]}")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
