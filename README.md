# ServeSim

A discrete-event simulator for LLM inference-server scheduling.

**Question:** which scheduling policy (static batching, continuous batching, chunked prefill,
shortest-job-first, prefix-cache-aware) wins under which workload, and why?

Plan:
- replay request traces (synthetic + real length distributions)
- paged KV cache with prefix sharing and preemption
- a step-latency model calibrated on a real model and validated on held-out measurements
- load and workload sweeps, a policy-by-workload winner map

Status: work in progress.
