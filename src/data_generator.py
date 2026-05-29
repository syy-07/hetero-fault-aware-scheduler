"""Synthetic workload and cluster generator for heterogeneous DAG scheduling.

The generator creates small task graphs with realistic features for research
experiments: precedence constraints, communication volume, heterogeneous node
speeds, node failure risk, and dynamic topology degradation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticConfig:
    """Configuration for reproducible scheduling scenarios."""

    n_jobs: int = 45
    min_tasks: int = 12
    max_tasks: int = 24
    n_nodes: int = 8
    edge_probability: float = 0.18
    seed: int = 7


def _make_dag_edges(n_tasks: int, edge_probability: float, rng: np.random.Generator) -> List[Tuple[int, int]]:
    """Create a directed acyclic graph by only allowing edges from low to high task id."""
    edges: List[Tuple[int, int]] = []
    for src in range(n_tasks):
        for dst in range(src + 1, n_tasks):
            distance_factor = np.exp(-(dst - src) / max(2.0, n_tasks / 4.0))
            if rng.random() < edge_probability * (0.5 + distance_factor):
                edges.append((src, dst))

    # Ensure every non-root task has at least one possible predecessor often enough
    # to create meaningful dependencies without making the graph too dense.
    for dst in range(1, n_tasks):
        if not any(e_dst == dst for _, e_dst in edges) and rng.random() < 0.65:
            src = int(rng.integers(0, dst))
            edges.append((src, dst))
    return sorted(set(edges))


def generate_cluster(config: SyntheticConfig) -> pd.DataFrame:
    """Generate heterogeneous worker nodes with speeds, memory, and risk parameters."""
    rng = np.random.default_rng(config.seed + 101)
    node_types = rng.choice(["cpu-small", "cpu-large", "memory", "gpu-lite"], size=config.n_nodes)
    type_speed = {"cpu-small": 0.85, "cpu-large": 1.35, "memory": 1.05, "gpu-lite": 1.70}
    type_mem = {"cpu-small": 16, "cpu-large": 32, "memory": 64, "gpu-lite": 24}

    rows = []
    for node_id, node_type in enumerate(node_types):
        speed = max(0.45, rng.normal(type_speed[node_type], 0.12))
        memory = int(max(8, rng.normal(type_mem[node_type], 4)))
        base_failure = float(np.clip(rng.beta(2.0, 35.0), 0.005, 0.18))
        energy_rate = float(np.clip(1.8 * speed + rng.normal(0, 0.25), 0.8, 4.5))
        rows.append(
            {
                "node_id": node_id,
                "node_type": node_type,
                "speed": round(speed, 3),
                "memory_gb": memory,
                "base_failure_rate": round(base_failure, 4),
                "energy_rate": round(energy_rate, 3),
            }
        )
    return pd.DataFrame(rows)


def generate_workloads(config: SyntheticConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate jobs, tasks, and precedence edges.

    Returns:
        jobs: one row per job with arrival time and deadline.
        tasks: one row per task with compute and memory requirements.
        edges: one row per dependency with communication volume.
    """
    rng = np.random.default_rng(config.seed)
    jobs, tasks, edges = [], [], []
    current_arrival = 0.0

    for job_id in range(config.n_jobs):
        n_tasks = int(rng.integers(config.min_tasks, config.max_tasks + 1))
        arrival_gap = rng.gamma(shape=1.4, scale=1.8)
        current_arrival += arrival_gap
        job_edges = _make_dag_edges(n_tasks, config.edge_probability, rng)

        workload_scale = rng.choice([0.75, 1.0, 1.35, 1.7], p=[0.25, 0.4, 0.25, 0.1])
        task_compute = rng.lognormal(mean=2.0, sigma=0.55, size=n_tasks) * workload_scale
        task_memory = rng.choice([2, 4, 8, 12, 16, 24], size=n_tasks, p=[0.14, 0.28, 0.28, 0.16, 0.1, 0.04])
        priority = int(rng.choice([1, 2, 3], p=[0.55, 0.32, 0.13]))

        # Deadline is loose enough for feasible schedules but tight enough to reveal differences.
        deadline = current_arrival + float(np.sum(task_compute) / 2.2 + n_tasks * rng.uniform(1.2, 2.8))
        jobs.append({"job_id": job_id, "arrival_time": round(current_arrival, 3), "deadline": round(deadline, 3), "priority": priority})

        for task_id in range(n_tasks):
            tasks.append(
                {
                    "job_id": job_id,
                    "task_id": task_id,
                    "task_key": f"j{job_id}_t{task_id}",
                    "compute_units": round(float(task_compute[task_id]), 3),
                    "memory_gb": int(task_memory[task_id]),
                }
            )

        for src, dst in job_edges:
            edges.append(
                {
                    "job_id": job_id,
                    "src_task": src,
                    "dst_task": dst,
                    "data_mb": round(float(rng.lognormal(mean=4.0, sigma=0.55)), 3),
                }
            )

    return pd.DataFrame(jobs), pd.DataFrame(tasks), pd.DataFrame(edges)


def save_synthetic_data(output_dir: str = "data", config: SyntheticConfig | None = None) -> None:
    """Generate and save synthetic data as CSV files."""
    from pathlib import Path

    cfg = config or SyntheticConfig()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs, tasks, edges = generate_workloads(cfg)
    cluster = generate_cluster(cfg)
    jobs.to_csv(out / "jobs.csv", index=False)
    tasks.to_csv(out / "tasks.csv", index=False)
    edges.to_csv(out / "edges.csv", index=False)
    cluster.to_csv(out / "cluster.csv", index=False)


if __name__ == "__main__":
    save_synthetic_data()
