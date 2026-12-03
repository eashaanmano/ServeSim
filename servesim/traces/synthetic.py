"""Synthetic workload generators.

Knobs: arrival rate, burstiness, length distributions, prefix-sharing rate,
and the noise of the output-length predictor that SJF uses.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Optional

import numpy as np

from ..request import Request


@dataclass
class WorkloadSpec:
    name: str = "poisson"
    n_requests: int = 400
    rate: float = 2.0                 # mean requests / second
    arrival: str = "poisson"          # "poisson" | "bursty" (gamma, CV>1) | "onoff"
    burstiness_cv: float = 3.0        # coefficient of variation of inter-arrivals for "bursty"
    prompt_median: float = 256
    prompt_sigma: float = 0.8         # lognormal sigma
    output_median: float = 128
    output_sigma: float = 0.8
    max_prompt: int = 2048
    max_output: int = 1024
    prefix_share_rate: float = 0.0    # fraction of requests that start with a shared prefix
    n_prefixes: int = 4               # distinct shared prefixes (e.g. system prompts)
    prefix_len: int = 512
    predictor_sigma: float = 0.5      # lognormal noise of SJF's output-length prediction
    seed: int = 0

    def to_dict(self):
        return asdict(self)


def _interarrivals(spec: WorkloadSpec, rng: np.random.Generator) -> np.ndarray:
    n, mean = spec.n_requests, 1.0 / spec.rate
    if spec.arrival == "poisson":
        return rng.exponential(mean, n)
    if spec.arrival == "bursty":
        # Gamma with shape k = 1/CV^2 keeps the mean rate but clusters arrivals.
        k = 1.0 / spec.burstiness_cv ** 2
        return rng.gamma(k, mean / k, n)
    if spec.arrival == "onoff":
        # Alternating 10 s bursts at 4x rate and 30 s silences: same mean rate.
        out, t, on = [], 0.0, True
        while len(out) < n:
            if on:
                end = t + 10.0
                while t < end and len(out) < n:
                    gap = rng.exponential(mean / 4.0)
                    out.append(gap)
                    t += gap
            else:
                if out:
                    out[-1] += 30.0
                t += 30.0
            on = not on
        return np.asarray(out[:n])
    raise ValueError(f"unknown arrival process {spec.arrival}")


def _lognormal_int(rng, median, sigma, n, lo, hi):
    x = rng.lognormal(np.log(median), sigma, n)
    return np.clip(np.round(x), lo, hi).astype(int)


def generate(spec: WorkloadSpec) -> List[Request]:
    rng = np.random.default_rng(spec.seed)
    arrivals = np.cumsum(_interarrivals(spec, rng))
    prompts = _lognormal_int(rng, spec.prompt_median, spec.prompt_sigma, spec.n_requests, 4, spec.max_prompt)
    outputs = _lognormal_int(rng, spec.output_median, spec.output_sigma, spec.n_requests, 1, spec.max_output)
    shares = rng.random(spec.n_requests) < spec.prefix_share_rate
    prefix_ids = rng.integers(0, spec.n_prefixes, spec.n_requests)
    noise = rng.lognormal(0.0, spec.predictor_sigma, spec.n_requests)

    reqs = []
    for i in range(spec.n_requests):
        p, pid, plen = int(prompts[i]), None, 0
        if shares[i]:
            pid, plen = int(prefix_ids[i]), spec.prefix_len
            p = min(plen + p, spec.max_prompt + plen)   # shared prefix + user-specific suffix
        reqs.append(Request(rid=i, arrival=float(arrivals[i]), prompt_len=p,
                            output_len=int(outputs[i]), prefix_id=pid, prefix_len=plen,
                            predicted_output_len=float(outputs[i] * noise[i])))
    return reqs


# Named workloads used by the experiment sweeps -------------------------------
def preset(name: str, rate: float, n: int = 400, seed: int = 0, **overrides) -> WorkloadSpec:
    base = dict(n_requests=n, rate=rate, seed=seed)
    presets = {
        "chat":        dict(arrival="poisson", prompt_median=256, output_median=192),
        "bursty":      dict(arrival="bursty", burstiness_cv=4.0, prompt_median=256, output_median=192),
        "long_prompt": dict(arrival="poisson", prompt_median=1200, prompt_sigma=0.5, output_median=64,
                            max_prompt=3072),
        "shared_prefix": dict(arrival="poisson", prompt_median=128, output_median=128,
                              prefix_share_rate=0.9, n_prefixes=3, prefix_len=768),
        "heavy_tail":  dict(arrival="poisson", prompt_median=192, output_median=96, output_sigma=1.4,
                            max_output=2048),
    }
    if name not in presets:
        raise KeyError(f"unknown preset {name}; choose from {sorted(presets)}")
    cfg = {**base, **presets[name], **overrides}
    return WorkloadSpec(name=name, **cfg)


PRESETS = ["chat", "bursty", "long_prompt", "shared_prefix", "heavy_tail"]
