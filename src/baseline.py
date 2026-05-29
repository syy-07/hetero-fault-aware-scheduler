"""Baseline scheduler: HEFT-style earliest finish time scheduling."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

try:
    from .preprocessing import estimate_network_bandwidth, upward_ranks
except ImportError:  # pragma: no cover
    from preprocessing import estimate_network_bandwidth, upward_ranks


def _communication_ready_time(task_id: int, graph: dict, assignments: dict, candidate_node: int) -> float:
    ready = 0.0
    for parent in graph["pred"][task_id]:
        parent_info = assignments[parent]
        data_mb = graph["data_mb"].get((parent, task_id), 0.0)
        bandwidth = estimate_network_bandwidth(parent_info["node_id"], candidate_node, parent_info["finish_time"])
        ready = max(ready, parent_info["finish_time"] + data_mb / bandwidth)
    return ready


def schedule_heft(jobs: pd.DataFrame, cluster: pd.DataFrame, graphs: Dict[int, dict]) -> pd.DataFrame:
    """Schedule tasks with a deterministic HEFT-like baseline.

    Tasks are ordered by upward rank. Each task is placed on the feasible node
    producing the earliest finish time.
    """
    node_available = {int(row.node_id): 0.0 for row in cluster.itertuples(index=False)}
    node_rows = cluster.set_index("node_id").to_dict("index")
    records: List[dict] = []

    for job in jobs.sort_values("arrival_time").itertuples(index=False):
        graph = graphs[int(job.job_id)]
        avg_speed = float(cluster["speed"].mean())
        ranks = upward_ranks(graph, avg_speed=avg_speed)
        remaining = set(graph["tasks"].keys())
        assignments = {}

        while remaining:
            ready_tasks = [t for t in remaining if all(parent in assignments for parent in graph["pred"][t])]
            if not ready_tasks:
                raise RuntimeError(f"No ready task found for job {job.job_id}; check DAG validity")
            task_id = sorted(ready_tasks, key=lambda t: (-ranks[t], t))[0]
            remaining.remove(task_id)
            task = graph["tasks"][task_id]
            best = None
            for node_id, node in node_rows.items():
                if node["memory_gb"] < task["memory_gb"]:
                    continue
                ready = max(float(job.arrival_time), node_available[node_id], _communication_ready_time(task_id, graph, assignments, node_id))
                duration = task["compute_units"] / node["speed"]
                finish = ready + duration
                candidate = (finish, ready, duration, node_id)
                if best is None or candidate < best:
                    best = candidate
            if best is None:
                raise RuntimeError(f"No feasible node for job {job.job_id}, task {task_id}")
            finish, start, duration, node_id = best
            node_available[node_id] = finish
            assignments[task_id] = {"node_id": node_id, "start_time": start, "finish_time": finish, "duration": duration}
            records.append(
                {
                    "scheduler": "heft_baseline",
                    "job_id": int(job.job_id),
                    "task_id": int(task_id),
                    "node_id": int(node_id),
                    "start_time": round(start, 4),
                    "finish_time": round(finish, 4),
                    "duration": round(duration, 4),
                    "deadline": float(job.deadline),
                    "priority": int(job.priority),
                }
            )
    return pd.DataFrame(records)
