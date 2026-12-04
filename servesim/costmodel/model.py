"""Step-latency models.

LinearCostModel   - regression on measured step times (the calibrated model).
RooflineCostModel - analytic first-principles model of a GPU (FLOPs vs bandwidth).
                    Uncalibrated: use it for "what-if" shape studies, never for accuracy claims.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import nnls

from ..plan import FEATURES, StepPlan, features


class CostModel:
    swap_seconds_per_token: float = 0.0

    def step_time(self, plan: StepPlan) -> float:
        raise NotImplementedError

    def __call__(self, plan: StepPlan) -> float:
        return self.step_time(plan) + plan.swap_tokens * self.swap_seconds_per_token


@dataclass
class LinearCostModel(CostModel):
    coef: np.ndarray
    swap_seconds_per_token: float = 0.0
    meta: Dict = None

    def step_time(self, plan: StepPlan) -> float:
        return float(features(plan) @ self.coef)

    def predict_features(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef

    # -- fitting -----------------------------------------------------------
    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, relative: bool = True, **kw) -> "LinearCostModel":
        """Non-negative least squares. With `relative=True` rows are scaled by 1/y so
        the fit minimises relative (percentage) error - a 2 ms decode step matters as
        much as a 400 ms prefill."""
        X, y = np.asarray(X, float), np.asarray(y, float)
        w = 1.0 / y if relative else np.ones_like(y)
        scale = np.maximum(np.abs(X).max(axis=0), 1e-12)  # condition the problem
        coef, _ = nnls(X / scale * w[:, None], y * w)
        return cls(coef=coef / scale, **kw)

    # -- io ----------------------------------------------------------------
    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"features": FEATURES, "coef": self.coef.tolist(),
                       "swap_seconds_per_token": self.swap_seconds_per_token,
                       "meta": self.meta or {}}, f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "LinearCostModel":
        with open(path) as f:
            d = json.load(f)
        assert d["features"] == FEATURES, "feature set changed since calibration; re-run calibrate"
        return cls(np.asarray(d["coef"]), d.get("swap_seconds_per_token", 0.0), d.get("meta"))

    def describe(self) -> str:
        return ", ".join(f"{n}={c:.3g}" for n, c in zip(FEATURES, self.coef))


@dataclass
class RooflineCostModel(CostModel):
    """max(compute time, memory time) + fixed overhead. Defaults: a 7B fp16 model on an
    A100-80GB-class GPU at realistic efficiencies. All numbers are assumptions."""
    n_params: float = 7e9
    n_layers: int = 32
    d_model: int = 4096
    bytes_per_param: float = 2.0
    peak_flops: float = 312e12
    mfu: float = 0.5
    hbm_bw: float = 2.0e12
    bw_eff: float = 0.75
    overhead_s: float = 4e-3
    pcie_bw: float = 25e9

    @property
    def kv_bytes_per_token(self) -> float:
        return 2 * self.n_layers * self.d_model * self.bytes_per_param  # K and V

    @property
    def swap_seconds_per_token(self) -> float:  # type: ignore[override]
        return self.kv_bytes_per_token / self.pcie_bw

    def step_time(self, plan: StepPlan) -> float:
        f = dict(zip(FEATURES, features(plan)))
        tokens = f["prefill_tokens"] + f["decode_tokens"]
        flops = 2 * self.n_params * tokens + 4 * self.n_layers * self.d_model * (f["prefill_attn"] + f["decode_kv_read"])
        mem = self.n_params * self.bytes_per_param + self.kv_bytes_per_token * (f["decode_kv_read"] + f["prefill_tokens"])
        return self.overhead_s + max(flops / (self.peak_flops * self.mfu), mem / (self.hbm_bw * self.bw_eff))


def mape(pred: Sequence[float], true: Sequence[float]) -> float:
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(np.mean(np.abs(pred - true) / true) * 100)
