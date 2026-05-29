"""Run the reproducible scheduling experiment.

Usage:
    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import schedule_heft
from src.data_generator import SyntheticConfig, generate_cluster, generate_workloads
from src.evaluation import compare_schedules
from src.model import schedule_fault_aware_attention
from src.preprocessing import build_graphs
from src.visualization import plot_metric_comparison, plot_node_timeline


def main() -> None:
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    config = SyntheticConfig(n_jobs=45, min_tasks=12, max_tasks=24, n_nodes=8, seed=42)
    jobs, tasks, edges = generate_workloads(config)
    cluster = generate_cluster(config)
    graphs = build_graphs(tasks, edges)

    jobs.to_csv(output_dir / "jobs.csv", index=False)
    tasks.to_csv(output_dir / "tasks.csv", index=False)
    edges.to_csv(output_dir / "edges.csv", index=False)
    cluster.to_csv(output_dir / "cluster.csv", index=False)

    baseline_schedule = schedule_heft(jobs, cluster, graphs)
    improved_schedule = schedule_fault_aware_attention(jobs, cluster, graphs)

    baseline_schedule.to_csv(output_dir / "schedule_heft_baseline.csv", index=False)
    improved_schedule.to_csv(output_dir / "schedule_fault_aware_attention.csv", index=False)

    metrics = compare_schedules([baseline_schedule, improved_schedule], cluster)
    metrics.to_csv(output_dir / "metrics.csv", index=False)

    plot_metric_comparison(metrics, output_dir=str(output_dir))
    plot_node_timeline(baseline_schedule, str(output_dir / "timeline_heft_baseline.png"))
    plot_node_timeline(improved_schedule, str(output_dir / "timeline_fault_aware_attention.png"))

    print("\n=== Scheduler comparison ===")
    print(metrics.to_string(index=False))
    print(f"\nOutputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
