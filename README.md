# Hetero Fault-Aware Scheduler

## Project Overview

This repository implements a focused research prototype for **fault-aware task scheduling in heterogeneous distributed computing systems**. It studies how a lightweight graph-inspired scheduling algorithm can improve task placement decisions when jobs are represented as directed acyclic graphs (DAGs), worker nodes have different compute speeds and memory capacities, and nodes have non-uniform failure risk.

The project compares two methods:

1. **Baseline method:** a HEFT-style earliest-finish-time scheduler.
2. **Improved method:** a fault-aware topology-attention scheduler that uses dependency structure, dynamic communication delay, node reliability, memory fit, and load pressure to place tasks.

The implementation uses synthetic but structured data so the experiment is fully reproducible and can run on a normal laptop within a few minutes.

This is a research prototype, not a production scheduler.

## Research Problem

Distributed jobs often consist of dependent tasks rather than isolated operations. In heterogeneous clusters, task scheduling becomes difficult because the scheduler must balance several competing objectives:

- minimize total job completion time;
- respect task dependencies;
- reduce cross-node communication delay;
- avoid unreliable nodes for critical tasks;
- improve resource utilization;
- maintain performance under dynamic topology and failure-risk conditions.

The narrow research question explored here is:

> Can a lightweight fault-aware topology-attention heuristic improve DAG task scheduling outcomes compared with a standard HEFT-style baseline in a heterogeneous cluster with dynamic communication and node failure risk?

## Why the Topic Matters

Modern cloud and distributed computing systems increasingly run complex DAG workloads, including data pipelines, serverless workflows, analytics jobs, and distributed model-serving tasks. A scheduler that only optimizes earliest finish time may place critical tasks on fast but unreliable nodes or generate excessive communication across congested network paths. This can increase retry cost, latency, energy use, and deadline misses.

This prototype focuses on a small but meaningful scheduling problem where graph structure and infrastructure reliability both matter.

## Repository Structure

```text
hetero-fault-aware-scheduler/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    __init__.py
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows PowerShell
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Optional test dependency:

```bash
pip install pytest
```

## Quick Start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py
```

The script will:

1. generate synthetic DAG jobs;
2. generate a heterogeneous cluster;
3. run the HEFT-style baseline scheduler;
4. run the fault-aware topology-attention scheduler;
5. evaluate both methods;
6. save CSV outputs and plots to the `outputs/` folder.

Run smoke tests:

```bash
pytest tests
```

## Methodology Summary

### Synthetic Data

The prototype generates:

- DAG jobs with task dependencies;
- task compute requirements;
- task memory requirements;
- communication volume between dependent tasks;
- heterogeneous worker nodes with different speeds, memory capacities, energy rates, and base failure rates.

### Baseline: HEFT-Style Scheduler

The baseline computes an upward rank for each task and places each task on the feasible node with the earliest finish time. It accounts for compute speed and communication delay but does not explicitly optimize reliability or topology-risk tradeoffs.

### Improved Method: Fault-Aware Topology-Attention Scheduler

The improved scheduler uses a lightweight, interpretable scoring function inspired by graph attention. It does not require a heavy deep learning framework. For each task-node candidate, it considers:

- critical-path rank;
- fan-in and fan-out dependency pressure;
- communication volume to neighboring tasks;
- dynamic network bandwidth;
- node failure probability during the task window;
- expected retry cost;
- memory fit;
- current load pressure;
- deadline slack.

The scheduler selects the candidate placement with the lowest composite score.

## Example Output

A typical run prints a comparison table similar to:

```text
=== Scheduler comparison ===
              scheduler  tasks_scheduled  makespan  mean_job_completion_time  deadline_miss_rate  mean_lateness  expected_retry_cost  mean_task_failure_probability  cluster_utilization  load_balance_fairness  estimated_energy
          heft_baseline              ...       ...                       ...                 ...            ...                  ...                         ...                 ...                   ...              ...
fault_aware_attention              ...       ...                       ...                 ...            ...                  ...                         ...                 ...                   ...              ...
```

Generated files include:

```text
outputs/metrics.csv
outputs/schedule_heft_baseline.csv
outputs/schedule_fault_aware_attention.csv
outputs/makespan.png
outputs/deadline_miss_rate.png
outputs/expected_retry_cost.png
outputs/cluster_utilization.png
outputs/estimated_energy.png
outputs/timeline_heft_baseline.png
outputs/timeline_fault_aware_attention.png
```

## Limitations

- The workload is synthetic and intended for reproducible experimentation.
- The improved method is a heuristic, not a trained GNN model.
- Failure probability is simulated using a simplified hazard model.
- Network topology is represented through dynamic pairwise bandwidth rather than a full physical network simulator.
- The experiment focuses on scheduling quality, not integration with a real cluster manager.

See `docs/limitations.md` for more detail.

## Future Work

Future extensions could include:

- replacing the heuristic attention score with a trained graph neural network;
- adding reinforcement learning for online rescheduling;
- introducing real workflow traces from public cluster datasets;
- modeling node recovery and task checkpointing;
- integrating the scheduler with a lightweight simulator for autoscaling decisions;
- adding uncertainty-aware deadline guarantees.

## Disclaimer

This repository is a research prototype. It is designed to demonstrate a reproducible technical approach to a focused scheduling problem. It is not a production-ready distributed systems scheduler and should not be used for operational decision-making without further validation.
