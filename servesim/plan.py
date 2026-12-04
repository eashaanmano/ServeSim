"""What one engine iteration does: a list of (request, tokens-to-feed) items.

Both the cost model and the real executor consume this, so the simulator and the
measured server run exactly the same batches.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from .request import Request


@dataclass
class StepItem:
    req: Request
    n_tokens: int     # useful tokens fed this step (1 for a decode, >1 for a prefill / chunk)
    ctx_before: int   # tokens already in this request's KV cache
    pad: int = 0      # wasted tokens computed anyway (static batching padding / finished rows)

    @property
    def work(self) -> int:
        return self.n_tokens + self.pad

    @property
    def is_decode(self) -> bool:
        return self.work == 1 and self.ctx_before > 0


@dataclass
class StepPlan:
    items: List[StepItem] = field(default_factory=list)
    swap_tokens: int = 0  # KV tokens moved between host and device this step

    def __bool__(self):
        return bool(self.items)

    @property
    def num_tokens(self) -> int:
        return sum(i.work for i in self.items)


FEATURES = ["intercept", "n_seqs", "prefill_tokens", "decode_tokens", "prefill_attn", "decode_kv_read"]


def features(plan: StepPlan) -> np.ndarray:
    """Physically motivated step features.

    prefill_tokens / decode_tokens : GEMM work in the linear layers (weights x tokens)
    prefill_attn                   : sum_i n_i * (ctx_i + (n_i+1)/2)  - causal attention FLOPs
    decode_kv_read                 : sum of context lengths of decoding sequences - KV bytes read
    intercept                      : per-step fixed cost (weight read, launch / Python overhead)
    """
    pt = dt = pa = kv = 0.0
    for it in plan.items:
        if it.is_decode:
            dt += 1
            kv += it.ctx_before + 1
        else:
            pt += it.work
            pa += it.work * (it.ctx_before + (it.work + 1) / 2.0)
    return np.array([1.0, len(plan.items), pt, dt, pa, kv])
