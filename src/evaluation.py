"""Evaluation metrics for scheduling experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from .preprocessing import node_failure_probability
except ImportError:  # pragma: no cover
    from preprocessing import node_failure_probability


def attach_failure_estimates(schedule: pd.DataFrame, cluster: pd.DataFrame) -> pd.DataFrame:
    """Ensure schedules have task-level failure probability and expected retry cost."""
    out = schedule.copy()
    node_risk = cluster.set_index("node_id")["base_failure_rate"].to_dict()
    if "failure_probability" not in out.columns:
        out["failure_probability"] = [
            node_failure_probability(node_risk[int(r.node_id)], float(r.start_time), float(r.duration))
            for r in out.itertuples(index=False)
        ]
    if "expected_retry_cost" not in out.columns:
        out["expected_retry_cost"] = out["failure_probability"] * out["duration"]
    return out


def evaluate_schedule(schedule: pd.DataFrame, cluster: pd.DataFrame) -> dict:
    """Compute makespan, deadline, reliability, utilization, and energy metrics."""
    sch = attach_failure_estimates(schedule, cluster)
    job_finish = sch.groupby("job_id")["finish_time"].max()
    job_deadline = sch.groupby("job_id")["deadline"].first()
    weighted_lateness = np.maximum(0.0, job_finish - job_deadline)

    makespan = float(sch["finish_time"].max() - sch["start_time"].min())
    busy = sch.groupby("node_id")["duration"].sum()
    utilization = float(busy.sum() / (cluster["node_id"].nunique() * max(makespan, 1e-9)))
    fairness = float((busy.sum() ** 2) / (len(busy) * (busy.pow(2).sum() + 1e-9)))

    energy_map = cluster.set_index("node_id")["energy_rate"].to_dict()
    energy = float(sum(row.duration * energy_map[int(row.node_id)] for row in sch.itertuples(index=False)))

    return {
        "scheduler": str(sch["scheduler"].iloc[0]),
        "tasks_scheduled": int(len(sch)),
        "makespan": round(makespan, 4),
        "mean_job_completion_time": round(float(job_finish.mean()), 4),
        "deadline_miss_rate": round(float((job_finish > job_deadline).mean()), 4),
        "mean_lateness": round(float(weighted_lateness.mean()), 4),
        "expected_retry_cost": round(float(sch["expected_retry_cost"].sum()), 4),
        "mean_task_failure_probability": round(float(sch["failure_probability"].mean()), 6),
        "cluster_utilization": round(utilization, 4),
        "load_balance_fairness": round(fairness, 4),
        "estimated_energy": round(energy, 4),
    }


def compare_schedules(schedules: list[pd.DataFrame], cluster: pd.DataFrame) -> pd.DataFrame:
    """Return a compact comparison table for multiple schedulers."""
    return pd.DataFrame([evaluate_schedule(s, cluster) for s in schedules])
