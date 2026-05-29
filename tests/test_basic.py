"""Basic smoke tests for the scheduling prototype."""

from src.baseline import schedule_heft
from src.data_generator import SyntheticConfig, generate_cluster, generate_workloads
from src.evaluation import compare_schedules
from src.model import schedule_fault_aware_attention
from src.preprocessing import build_graphs


def test_schedulers_produce_complete_task_assignments():
    config = SyntheticConfig(n_jobs=4, min_tasks=5, max_tasks=7, n_nodes=4, seed=3)
    jobs, tasks, edges = generate_workloads(config)
    cluster = generate_cluster(config)
    graphs = build_graphs(tasks, edges)

    baseline = schedule_heft(jobs, cluster, graphs)
    improved = schedule_fault_aware_attention(jobs, cluster, graphs)

    assert len(baseline) == len(tasks)
    assert len(improved) == len(tasks)
    assert baseline["finish_time"].ge(baseline["start_time"]).all()
    assert improved["finish_time"].ge(improved["start_time"]).all()


def test_metrics_have_expected_columns():
    config = SyntheticConfig(n_jobs=3, min_tasks=4, max_tasks=6, n_nodes=3, seed=11)
    jobs, tasks, edges = generate_workloads(config)
    cluster = generate_cluster(config)
    graphs = build_graphs(tasks, edges)

    baseline = schedule_heft(jobs, cluster, graphs)
    improved = schedule_fault_aware_attention(jobs, cluster, graphs)
    metrics = compare_schedules([baseline, improved], cluster)

    assert {"makespan", "deadline_miss_rate", "expected_retry_cost", "cluster_utilization"}.issubset(metrics.columns)
    assert len(metrics) == 2
