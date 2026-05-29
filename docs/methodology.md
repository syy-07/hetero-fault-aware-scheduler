# Methodology

## 1. Problem Definition

This prototype studies task scheduling for DAG-shaped jobs in a heterogeneous distributed computing environment. Each job contains multiple dependent tasks. Each task has compute and memory requirements. Each dependency edge has a communication volume. Each worker node has a speed, memory capacity, energy rate, and baseline failure risk.

The scheduling objective is not limited to minimizing finish time. The experiment also evaluates reliability-related and resource-efficiency metrics.

## 2. Data Generation

The synthetic generator creates a controlled but non-trivial experiment environment:

- Jobs arrive over time.
- Each job is represented as a DAG.
- DAG edges only point from lower task IDs to higher task IDs to ensure acyclicity.
- Task compute demand follows a log-normal distribution.
- Task memory demand is sampled from common memory buckets.
- Communication volume is sampled for each dependency edge.
- Worker nodes are heterogeneous, with node type influencing speed and memory.
- Failure rates vary across nodes.

The goal of synthetic data is not to claim real deployment performance. It provides a repeatable setting where algorithmic behavior can be inspected.

## 3. Baseline Method

The baseline follows a HEFT-style scheduling approach:

1. Compute an upward rank for each task based on compute cost and downstream dependencies.
2. Sort tasks by decreasing rank.
3. For each task, evaluate feasible nodes.
4. Select the node that gives the earliest finish time.

This baseline is appropriate because HEFT is a widely used classical reference point for heterogeneous DAG scheduling. The implementation here is intentionally compact and adapted to the synthetic experiment.

## 4. Improved Method

The improved method is a **fault-aware topology-attention scheduler**. It is graph-inspired but does not use a heavy deep learning framework. The method uses a scoring function that approximates attention over the task's graph neighborhood and the current cluster state.

The task priority score includes:

- upward rank;
- number of predecessor tasks;
- number of successor tasks;
- incoming communication volume;
- outgoing communication volume.

The node placement score includes:

- expected finish time;
- estimated failure probability during the task window;
- expected retry cost;
- memory slack;
- current node load pressure;
- deadline slack.

A lower placement score is preferred. This produces an interpretable scheduler that can be inspected and modified.

## 5. Dynamic Topology Approximation

The experiment models dynamic topology using a deterministic time-varying bandwidth function. Cross-node communication depends on:

- source node;
- destination node;
- finish time of the parent task;
- a sinusoidal congestion pattern.

Same-node communication is treated as local transfer with very high effective bandwidth.

## 6. Failure Risk Model

Node failure probability is estimated using a simplified hazard-style function:

- each node has a base failure rate;
- risk changes mildly over time through a load-wave term;
- longer task duration increases exposure.

This model is simple but useful for comparing a reliability-aware scheduler against a time-only baseline.

## 7. Evaluation Metrics

The experiment reports:

- tasks scheduled;
- makespan;
- mean job completion time;
- deadline miss rate;
- mean lateness;
- expected retry cost;
- mean task failure probability;
- cluster utilization;
- load-balance fairness;
- estimated energy.

These metrics jointly evaluate latency, reliability, resource use, and operational efficiency.

## 8. Reproducibility

The main experiment uses a fixed random seed in `experiments/run_experiment.py`. Running the same command should produce the same data, schedules, metrics, and plots.
