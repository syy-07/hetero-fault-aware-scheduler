# Limitations

This repository is intentionally scoped as a laptop-scale research prototype. Its limitations are important for interpreting the results.

## Synthetic Workloads

The workloads are synthetic. They are designed to resemble DAG scheduling conditions, but they are not a substitute for production traces or real cluster telemetry.

## Heuristic Instead of Trained GNN

The improved scheduler is graph-inspired and attention-like, but it is not a trained graph neural network. This choice keeps the prototype lightweight and reproducible with standard Python libraries. A future version could use a trained GNN policy or learned ranking model.

## Simplified Failure Model

Node failure probability is estimated using a simplified hazard function. Real failure behavior may depend on hardware age, maintenance events, thermal conditions, utilization, network incidents, and software faults.

## Simplified Network Model

The dynamic bandwidth function approximates topology change and congestion. It does not simulate packet-level behavior, queueing, routing, or detailed network topology.

## No Online Rescheduling

The current scheduler makes placement decisions during a single scheduling pass. It does not perform task migration, checkpoint recovery, or online rescheduling after a node failure.

## No Autoscaling Loop

The project focuses on task scheduling, not cluster capacity expansion or contraction. It could be extended with a reinforcement-learning autoscaling component.

## Not Production Ready

The implementation is intended for research demonstration, methodology discussion, and reproducible experimentation. It does not include production features such as authentication, distributed execution, Kubernetes integration, monitoring, or safety controls.
