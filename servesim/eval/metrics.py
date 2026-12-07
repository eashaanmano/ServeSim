"""Metrics computed from a SimResult."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from ..engine.sim import SimResult


@dataclass
class SLO:
    ttft: float   # seconds
    tpot: float   # seconds per output token after the first


def _pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def _time_weighted_mean(t: np.ndarray, v: np.ndarray) -> float:
    if len(t) < 2:
        return float(v.mean()) if len(v) else 0.0
    dt = np.diff(t, prepend=t[0])
    return float((v * dt).sum() / max(dt.sum(), 1e-12))


def summarize(res: SimResult, slo: SLO) -> Dict[str, float]:
    R = res.requests
    if not R:
        return {"completed": 0}
    arr = np.array([r.arrival for r in R])
    ttft = np.array([r.first_token_time - r.arrival for r in R])
    e2e = np.array([r.finish_time - r.arrival for r in R])
    tpot = np.array([(r.finish_time - r.first_token_time) / (r.generated - 1) for r in R if r.generated > 1])
    itl = np.concatenate([np.diff(r.token_times) for r in R if len(r.token_times) > 1] or [np.zeros(0)])
    tpot_full = np.array([(r.finish_time - r.first_token_time) / max(r.generated - 1, 1) for r in R])
    ok = (ttft <= slo.ttft) & (tpot_full <= slo.tpot)
    span = max(r.finish_time for r in R) - arr.min()
    out_tokens = sum(r.generated for r in R)
    tl = res.timeline
    t = tl[:, 0]
    used, reserved = tl[:, 1], tl[:, 2]
    prompt_tokens = sum(r.prompt_len for r in R)
    return {
        "completed": len(R),
        "dropped": len(res.dropped),
        "throughput_tok_s": out_tokens / span,
        "throughput_req_s": len(R) / span,
        "goodput_req_s": ok.sum() / span,
        "slo_attainment": float(ok.mean()),
        "ttft_p50": _pct(ttft, 50), "ttft_p99": _pct(ttft, 99), "ttft_mean": float(ttft.mean()),
        "tpot_p50": _pct(tpot, 50), "tpot_p99": _pct(tpot, 99),
        "itl_p99": _pct(itl, 99), "itl_max": float(itl.max()) if len(itl) else float("nan"),
        "e2e_p50": _pct(e2e, 50), "e2e_p99": _pct(e2e, 99),
        "kv_util_mean": _time_weighted_mean(t, used / res.kv_capacity),
        "kv_reserved_mean": _time_weighted_mean(t, reserved / res.kv_capacity),
        "kv_fragmentation": 1.0 - _time_weighted_mean(t, used) / max(_time_weighted_mean(t, reserved), 1e-12),
        "preemptions": res.preemptions,
        "prefix_hit_rate": sum(r.prefix_hit_tokens for r in R) / max(prompt_tokens, 1),
        "mean_running": _time_weighted_mean(t, tl[:, 3]),
        "steps": res.steps,
        "makespan_s": span,
    }
