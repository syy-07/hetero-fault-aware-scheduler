"""Improved scheduler: fault-aware topology-attention scheduling.

This module implements a lightweight graph-inspired scheduler without requiring
heavy deep learning frameworks. It borrows the main idea of graph attention:
a task-node score is computed from dependency criticality, node reliability,
communication delay, memory fit, and current load. The algorithm remains
interpretable and fast enough for laptop-scale reproducible experiments.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

try:
    from .preprocessing import estimate_network_bandwidth, node_failure_probability, upward_ranks
except ImportError:  # pragma: no cover
    from preprocessing import estimate_network_bandwidth, node_failure_probability, upward_ranks


def _ready_time(task_id: int, graph: dict, assignments: dict, candidate_node: int, arrival: float, node_available: float) -> float:
    ready = max(arrival, node_available)
    for parent in graph["pred"][task_id]:
        parent_info = assignments[parent]
        data_mb = graph["data_mb"].get((parent, task_id), 0.0)
        bandwidth = estimate_network_bandwidth(parent_info["node_id"], candidate_node, parent_info["finish_time"])
        ready = max(ready, parent_info["finish_time"] + data_mb / bandwidth)
    return ready


def _task_attention_priority(task_id: int, graph: dict, ranks: dict) -> float:
    """Compute a graph-aware priority for a task.

    The score combines critical path rank, fan-out pressure, fan-in waiting risk,
    and communication intensity. This is a static approximation of attention over
    neighboring tasks.
    """
    succ = graph["succ"][task_id]
    pred = graph["pred"][task_id]
    rank = ranks[task_id]
    outgoing = sum(graph["data_mb"].get((task_id, child), 0.0) for child in succ)
    incoming = sum(graph["data_mb"].get((parent, task_id), 0.0) for parent in pred)
    neighborhood_pressure = 0.18 * len(succ) + 0.08 * len(pred) + 0.002 * outgoing + 0.001 * incoming
    return float(rank * (1.0 + neighborhood_pressure))


def schedule_fault_aware_attention(jobs: pd.DataFrame, cluster: pd.DataFrame, graphs: Dict[int, dict]) -> pd.DataFrame:
    """Schedule tasks with a fault-aware topology-attention heuristic.

    Compared with HEFT, this algorithm adds three practical research ideas:
    1. dependency-aware task priority approximating graph attention;
    2. node score that penalizes expected failure exposure and poor memory fit;
    3. dynamic communication penalty based on topology congestion.
    """
    node_available = {int(row.node_id): 0.0 for row in cluster.itertuples(index=False)}
    node_rows = cluster.set_index("node_id").to_dict("index")
    records: List[dict] = []

    for job in jobs.sort_values("arrival_time").itertuples(index=False):
        graph = graphs[int(job.job_id)]
        ranks = upward_ranks(graph, avg_speed=float(cluster["speed"].mean()))
        remaining = set(graph["tasks"].keys())
        assignments = {}

        while remaining:
            ready_tasks = [t for t in remaining if all(parent in assignments for parent in graph["pred"][t])]
            if not ready_tasks:
                raise RuntimeError(f"No ready task found for job {job.job_id}; check DAG validity")
            task_id = sorted(ready_tasks, key=lambda t: (-_task_attention_priority(t, graph, ranks), t))[0]
            remaining.remove(task_id)
            task = graph["tasks"][task_id]
            best = None
            candidate_details = None
            for node_id, node in node_rows.items():
                if node["memory_gb"] < task["memory_gb"]:
                    continue
                start = _ready_time(task_id, graph, assignments, node_id, float(job.arrival_time), node_available[node_id])
                duration = task["compute_units"] / node["speed"]
                finish = start + duration
                fail_prob = node_failure_probability(node["base_failure_rate"], start, duration)
                memory_slack = (node["memory_gb"] - task["memory_gb"]) / max(node["memory_gb"], 1)
                load_pressure = node_available[node_id] / max(1.0, np.mean(list(node_available.values())) + 1.0)
                deadline_slack = max(0.0, float(job.deadline) - finish)

                # Interpretable composite score: lower is better.
                placement_retry_cost = fail_prob * duration * (1.0 + 0.25 * int(job.priority))
                expected_retry_cost = fail_prob * duration
                risk_penalty = 0.85 * placement_retry_cost
                memory_penalty = 0.08 * (1.0 - memory_slack)
                load_penalty = 0.05 * load_pressure
                deadline_bonus = min(0.8, deadline_slack / max(1.0, float(job.deadline) - float(job.arrival_time)))
                score = finish + risk_penalty + memory_penalty + load_penalty - deadline_bonus

                candidate = (score, finish, start, duration, node_id, fail_prob)
                if best is None or candidate < best:
                    best = candidate
                    candidate_details = {
                        "score": score,
                        "expected_retry_cost": expected_retry_cost,
                        "failure_probability": fail_prob,
                    }
            if best is None:
                raise RuntimeError(f"No feasible node for job {job.job_id}, task {task_id}")
            score, finish, start, duration, node_id, fail_prob = best
            node_available[node_id] = finish
            assignments[task_id] = {"node_id": node_id, "start_time": start, "finish_time": finish, "duration": duration}
            records.append(
                {
                    "scheduler": "fault_aware_attention",
                    "job_id": int(job.job_id),
                    "task_id": int(task_id),
                    "node_id": int(node_id),
                    "start_time": round(start, 4),
                    "finish_time": round(finish, 4),
                    "duration": round(duration, 4),
                    "deadline": float(job.deadline),
                    "priority": int(job.priority),
                    "failure_probability": round(float(fail_prob), 6),
                    "placement_score": round(float(score), 4),
                    "expected_retry_cost": round(float(candidate_details["expected_retry_cost"]), 6),
                }
            )
    return pd.DataFrame(records)
