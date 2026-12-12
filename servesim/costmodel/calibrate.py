"""Calibration: time a real model on a grid of step shapes, fit on one grid, test on another.

The fit grid and the held-out grid share NO configuration. The held-out grid has two
parts, reported separately:
  * interpolation - shapes between fitted points
  * extrapolation - larger batches / longer contexts than anything fitted
Fitting and validating on the same measurements would make the error meaningless.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np

from ..plan import StepItem, StepPlan, features
from ..request import Request
from .model import LinearCostModel, mape

_rid = itertools.count(10_000_000)


def _req(prompt_len=1):
    return Request(next(_rid), 0.0, prompt_len, 1)


def prefill_plan(batch: int, prompt: int) -> StepPlan:
    return StepPlan([StepItem(_req(prompt), prompt, 0) for _ in range(batch)])


def decode_plan(batch: int, ctx: int) -> StepPlan:
    return StepPlan([StepItem(_req(), 1, ctx) for _ in range(batch)])


def chunk_plan(chunk: int, ctx: int) -> StepPlan:
    return StepPlan([StepItem(_req(), chunk, ctx)])


def mixed_plan(dec_batch: int, dec_ctx: int, chunk: int, chunk_ctx: int) -> StepPlan:
    return StepPlan(decode_plan(dec_batch, dec_ctx).items + chunk_plan(chunk, chunk_ctx).items)


@dataclass
class Grid:
    prefill: List[Tuple[int, int]]
    decode: List[Tuple[int, int]]
    chunk: List[Tuple[int, int]]
    mixed: List[Tuple[int, int, int, int]]

    def plans(self) -> List[Tuple[str, Tuple, StepPlan]]:
        out = [("prefill", c, prefill_plan(*c)) for c in self.prefill]
        out += [("decode", c, decode_plan(*c)) for c in self.decode]
        out += [("chunk", c, chunk_plan(*c)) for c in self.chunk]
        out += [("mixed", c, mixed_plan(*c)) for c in self.mixed]
        return out


FIT_GRID = Grid(
    prefill=[(b, p) for b in (1, 2, 4) for p in (32, 128, 512)],
    decode=[(b, c) for b in (1, 4, 16, 32) for c in (64, 256, 1024)],
    chunk=[(n, c) for n in (64, 256) for c in (256, 1024)],
    mixed=[(8, 256, 128, 0), (16, 512, 256, 256)],
)
INTERP_GRID = Grid(
    prefill=[(3, 64), (3, 256), (2, 384)],
    decode=[(b, c) for b in (2, 8, 24) for c in (128, 512)],
    chunk=[(128, 512), (192, 128)],
    mixed=[(12, 384, 192, 128), (4, 128, 64, 512)],
)
EXTRAP_GRID = Grid(
    prefill=[(1, 1024), (6, 256)],
    decode=[(48, 512), (32, 2048), (64, 1024)],
    chunk=[(512, 1024)],
    mixed=[(32, 1024, 512, 0)],
)


def measure(executor: Callable[[StepPlan], float], grid: Grid, repeats: int = 5,
            release: Callable[[int], None] = None, log=print) -> List[Dict]:
    rows = []
    for kind, cfg, plan in grid.plans():
        ts = []
        for r in range(repeats + 1):          # first run is a warm-up and is discarded
            for it in plan.items:
                it.req.rid = next(_rid)          # fresh caches each repeat
            t = executor(plan)
            if release:
                for it in plan.items:
                    release(it.req.rid)
            if r:
                ts.append(t)
        rows.append(dict(kind=kind, cfg=list(cfg), features=features(plan).tolist(),
                         seconds=float(np.median(ts)), spread=float(np.std(ts) / np.median(ts))))
        log(f"  {kind:8s} {str(cfg):24s} {rows[-1]['seconds']*1e3:9.2f} ms  (cv {rows[-1]['spread']:.1%})")
    return rows


def fit_and_score(fit_rows, holdout: Dict[str, List[Dict]], **kw):
    X = np.array([r["features"] for r in fit_rows])
    y = np.array([r["seconds"] for r in fit_rows])
    model = LinearCostModel.fit(X, y, **kw)
    report = {"fit_mape": mape(model.predict_features(X), y)}
    for name, rows in holdout.items():
        Xh = np.array([r["features"] for r in rows])
        yh = np.array([r["seconds"] for r in rows])
        pred = model.predict_features(Xh)
        report[f"{name}_mape"] = mape(pred, yh)
        report[f"{name}_by_kind"] = {
            k: mape(pred[[r["kind"] == k for r in rows]], yh[[r["kind"] == k for r in rows]])
            for k in sorted({r["kind"] for r in rows})}
        worst = int(np.argmax(np.abs(pred - yh) / yh))
        report[f"{name}_worst"] = dict(kind=rows[worst]["kind"], cfg=rows[worst]["cfg"],
                                       measured_ms=yh[worst] * 1e3, predicted_ms=pred[worst] * 1e3)
    model.meta = dict(report)
    return model, report


def save_rows(path, rows):
    with open(path, "w") as f:
        json.dump(rows, f, indent=1)
