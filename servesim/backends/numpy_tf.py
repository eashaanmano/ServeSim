"""A real (tiny) decoder-only transformer in NumPy with a per-request KV cache.

It executes the exact StepPlan the scheduler produces - mixed prefill chunks and
decodes in one batch - and returns the measured wall-clock time. That makes it the
ground truth for calibration and for the simulated-vs-measured validation, with no
GPU, model download or C++ toolchain needed.

Linear layers run on all tokens of the step at once (one GEMM per weight matrix);
attention runs per sequence against that sequence's own cache, like a paged-attention
kernel does. Weights are random: we time compute, we don't care what it says.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict

import numpy as np

from ..plan import StepPlan


@dataclass
class TinyConfig:
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6
    ffn_mult: int = 4
    vocab: int = 4096
    max_ctx: int = 4096
    seed: int = 0

    @property
    def n_params(self) -> int:
        d = self.d_model
        return self.n_layers * (4 * d * d + 2 * self.ffn_mult * d * d) + self.vocab * d


class _KV:
    __slots__ = ("k", "v", "n")

    def __init__(self, cfg: TinyConfig, cap: int = 256):
        h, dh = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.k = [np.empty((h, cap, dh), np.float32) for _ in range(cfg.n_layers)]
        self.v = [np.empty((h, cap, dh), np.float32) for _ in range(cfg.n_layers)]
        self.n = 0

    def ensure(self, need: int):
        cap = self.k[0].shape[1]
        if need <= cap:
            return
        new = max(need, cap * 2)
        for arrs in (self.k, self.v):
            for i, a in enumerate(arrs):
                b = np.empty((a.shape[0], new, a.shape[2]), np.float32)
                b[:, : self.n] = a[:, : self.n]
                arrs[i] = b


class NumpyTransformer:
    def __init__(self, cfg: TinyConfig = TinyConfig()):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        d, f = cfg.d_model, cfg.ffn_mult * cfg.d_model
        s = 1.0 / np.sqrt(d)
        self.emb = (rng.standard_normal((cfg.vocab, d)) * 0.02).astype(np.float32)
        self.layers = [dict(
            wqkv=(rng.standard_normal((d, 3 * d)) * s).astype(np.float32),
            wo=(rng.standard_normal((d, d)) * s).astype(np.float32),
            w1=(rng.standard_normal((d, f)) * s).astype(np.float32),
            w2=(rng.standard_normal((f, d)) * (1 / np.sqrt(f))).astype(np.float32),
        ) for _ in range(cfg.n_layers)]
        self.caches: Dict[int, _KV] = {}
        self._rng = np.random.default_rng(cfg.seed + 1)

    # ---- cache management (driven by the engine) ---------------------------
    def release(self, rid: int):
        self.caches.pop(rid, None)

    def _cache(self, rid: int, ctx_before: int) -> _KV:
        c = self.caches.get(rid)
        if c is None or ctx_before == 0:        # new request or recompute after preemption
            c = self.caches[rid] = _KV(self.cfg)
        if c.n != ctx_before:                   # prefix-cache hit or calibration probe:
            c.ensure(ctx_before)                # materialise a context of the right length
            for arrs in (c.k, c.v):
                for a in arrs:
                    a[:, c.n:ctx_before] = 0.01
            c.n = ctx_before
        return c

    @staticmethod
    def _rms(x):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)

    # ---- one engine iteration ---------------------------------------------
    def prepare(self, plan: StepPlan):
        """Cache bookkeeping kept outside the timed region."""
        return [self._cache(it.req.rid, it.ctx_before) for it in plan.items]

    def forward(self, plan: StepPlan, caches=None) -> np.ndarray:
        cfg = self.cfg
        h, dh = cfg.n_heads, cfg.d_model // cfg.n_heads
        items = plan.items
        if caches is None:
            caches = self.prepare(plan)
        lens = [it.work for it in items]
        offs = np.concatenate([[0], np.cumsum(lens)])
        T = int(offs[-1])
        ids = self._rng.integers(0, cfg.vocab, T)
        x = self.emb[ids]
        for c, n in zip(caches, lens):
            c.ensure(c.n + n)
        for li, L in enumerate(self.layers):
            qkv = self._rms(x) @ L["wqkv"]                      # (T, 3d) - one GEMM for the batch
            q, k, v = np.split(qkv.reshape(T, 3, h, dh), 3, axis=1)
            q, k, v = (a[:, 0].transpose(1, 0, 2) for a in (q, k, v))  # (h, T, dh)
            att = np.empty((h, T, dh), np.float32)
            for i, (c, n) in enumerate(zip(caches, lens)):
                a, b, p = offs[i], offs[i + 1], c.n
                c.k[li][:, p:p + n] = k[:, a:b]
                c.v[li][:, p:p + n] = v[:, a:b]
                K, V = c.k[li][:, : p + n], c.v[li][:, : p + n]
                sc = (q[:, a:b] @ K.transpose(0, 2, 1)) * (1.0 / np.sqrt(dh))   # (h, n, p+n)
                if n > 1:  # causal mask inside the new chunk
                    r, cidx = np.triu_indices(n, 1)
                    sc[:, r, p + cidx] = -1e9
                sc -= sc.max(-1, keepdims=True)
                np.exp(sc, out=sc)
                sc /= sc.sum(-1, keepdims=True)
                att[:, a:b] = sc @ V
            x = x + att.transpose(1, 0, 2).reshape(T, -1) @ L["wo"]
            x = x + np.maximum(self._rms(x) @ L["w1"], 0) @ L["w2"]
        for c, n in zip(caches, lens):
            c.n += n
        last = offs[1:] - 1
        return self._rms(x[last]) @ self.emb.T                  # logits for each sequence

    def run(self, plan: StepPlan) -> float:
        caches = self.prepare(plan)
        t0 = time.perf_counter()
        self.forward(plan, caches)
        return time.perf_counter() - t0


class MeasuredExecutor:
    """Executor that really runs the model and reports measured seconds."""

    def __init__(self, model: NumpyTransformer, swap_seconds_per_token: float = 0.0):
        self.model = model
        self.swap_seconds_per_token = swap_seconds_per_token

    def __call__(self, plan: StepPlan) -> float:
        return self.model.run(plan) + plan.swap_tokens * self.swap_seconds_per_token

    def release(self, rid: int):
        self.model.release(rid)
