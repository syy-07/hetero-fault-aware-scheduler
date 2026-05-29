"""Preprocessing utilities for DAG scheduling experiments."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


def build_graphs(tasks: pd.DataFrame, edges: pd.DataFrame) -> Dict[int, dict]:
    """Build per-job graph dictionaries used by the schedulers."""
    graphs: Dict[int, dict] = {}
    for job_id, job_tasks in tasks.groupby("job_id"):
        job_edges = edges[edges["job_id"] == job_id]
        task_ids = sorted(job_tasks["task_id"].tolist())
        pred = {t: [] for t in task_ids}
        succ = {t: [] for t in task_ids}
        data = {}
        for row in job_edges.itertuples(index=False):
            pred[int(row.dst_task)].append(int(row.src_task))
            succ[int(row.src_task)].append(int(row.dst_task))
            data[(int(row.src_task), int(row.dst_task))] = float(row.data_mb)
        graphs[int(job_id)] = {
            "tasks": job_tasks.set_index("task_id").to_dict("index"),
            "pred": pred,
            "succ": succ,
            "data_mb": data,
        }
    return graphs


def topological_order(task_ids: Iterable[int], pred: Dict[int, List[int]]) -> List[int]:
    """Return a topological order for a DAG."""
    indeg = {t: len(pred[t]) for t in task_ids}
    q = deque([t for t, degree in indeg.items() if degree == 0])
    order = []
    while q:
        t = q.popleft()
        order.append(t)
        for child, parents in pred.items():
            if t in parents:
                indeg[child] -= 1
                if indeg[child] == 0:
                    q.append(child)
    if len(order) != len(indeg):
        raise ValueError("Graph contains a cycle or disconnected metadata inconsistency.")
    return order


def upward_ranks(graph: dict, avg_speed: float = 1.0, avg_bandwidth: float = 150.0) -> Dict[int, float]:
    """Compute HEFT-style upward ranks for priority ordering."""
    task_ids = sorted(graph["tasks"].keys())
    order = topological_order(task_ids, graph["pred"])
    ranks = {t: 0.0 for t in task_ids}
    for t in reversed(order):
        compute = graph["tasks"][t]["compute_units"] / avg_speed
        if graph["succ"][t]:
            child_values = []
            for child in graph["succ"][t]:
                comm = graph["data_mb"].get((t, child), 0.0) / avg_bandwidth
                child_values.append(comm + ranks[child])
            ranks[t] = compute + max(child_values)
        else:
            ranks[t] = compute
    return ranks


def estimate_network_bandwidth(src_node: int, dst_node: int, time_value: float) -> float:
    """Dynamic bandwidth model with mild time-varying degradation.

    Same-node communication is treated as local transfer. Cross-node transfer has
    a sinusoidal congestion pattern and deterministic node-pair variation.
    """
    if src_node == dst_node:
        return 10_000.0
    pair_factor = 1.0 - 0.08 * ((src_node * 17 + dst_node * 11) % 5)
    congestion = 0.78 + 0.22 * np.sin(time_value / 18.0 + (src_node + dst_node) / 3.0)
    return float(max(45.0, 190.0 * pair_factor * congestion))


def node_failure_probability(base_failure_rate: float, start_time: float, duration: float) -> float:
    """Estimate probability that a node fails during a task window."""
    load_wave = 1.0 + 0.35 * np.sin(start_time / 20.0)
    hazard = max(0.0001, base_failure_rate * load_wave)
    return float(1.0 - np.exp(-hazard * max(duration, 0.01) / 20.0))
