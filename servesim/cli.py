"""Command line entry point.

  python -m servesim.cli calibrate   # time the real model, fit + held-out error -> results/costmodel.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .costmodel.calibrate import EXTRAP_GRID, FIT_GRID, INTERP_GRID, fit_and_score, measure, save_rows
from .costmodel.model import LinearCostModel, RooflineCostModel
from .eval.metrics import SLO


def _numpy_backend(args):
    from .backends.numpy_tf import MeasuredExecutor, NumpyTransformer, TinyConfig
    cfg = TinyConfig(d_model=args.d_model, n_layers=args.n_layers)
    model = NumpyTransformer(cfg)
    kv_bytes = 2 * cfg.n_layers * cfg.d_model * 4
    swap = kv_bytes / 10e9              # host memcpy at ~10 GB/s (assumption, not measured)
    return MeasuredExecutor(model, swap), model.release, {"backend": "numpy", "params": cfg.n_params,
                                                          "d_model": cfg.d_model, "n_layers": cfg.n_layers}, swap


def _executor(args):
    if args.backend == "numpy":
        return _numpy_backend(args)
    from .backends.hf import HFExecutor
    ex = HFExecutor(args.hf_model, device=args.device)
    return ex, ex.release, {"backend": "hf", "model": args.hf_model}, 0.0


def cmd_calibrate(args):
    os.makedirs(args.out, exist_ok=True)
    ex, release, meta, swap = _executor(args)
    print(f"calibrating on {meta}")
    rows = {}
    for name, grid in (("fit", FIT_GRID), ("interp", INTERP_GRID), ("extrap", EXTRAP_GRID)):
        print(f"[{name} grid]")
        rows[name] = measure(ex, grid, repeats=args.repeats, release=release)
    save_rows(os.path.join(args.out, "calibration_measurements.json"), rows)
    model, report = fit_and_score(rows["fit"], {"interp": rows["interp"], "extrap": rows["extrap"]})
    model.swap_seconds_per_token = swap
    model.meta = {**report, **meta}
    model.to_json(os.path.join(args.out, "costmodel.json"))
    print("coefficients:", model.describe())
    print(f"MAPE  fit {report['fit_mape']:.1f}%   held-out interp {report['interp_mape']:.1f}%   "
          f"held-out extrap {report['extrap_mape']:.1f}%")

    from .viz.plots import parity
    held = rows["interp"] + rows["extrap"]
    X = np.array([r["features"] for r in held]); y = np.array([r["seconds"] for r in held])
    parity(y, model.predict_features(X), [r["kind"] for r in held], os.path.join(args.out, "calibration_parity.png"),
           "Cost model on held-out step shapes",
           f"interp MAPE {report['interp_mape']:.1f}% · extrap MAPE {report['extrap_mape']:.1f}% · never fitted on")
    return model










def main(argv=None):
    p = argparse.ArgumentParser(prog="servesim")
    p.add_argument("command", choices=["calibrate"])
    p.add_argument("--out", default="results")
    p.add_argument("--backend", choices=["numpy", "hf"], default="numpy")
    p.add_argument("--hf-model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--device", default="cpu")
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--cost", choices=["calibrated", "roofline"], default="calibrated")
    p.add_argument("--val-requests", type=int, default=60)
    p.add_argument("--n-requests", type=int, default=300)
    p.add_argument("--kv-tokens", type=int, default=None)
    p.add_argument("--max-batch", type=int, default=None)
    p.add_argument("--only", default=None, help="comma list of experiment names")
    p.add_argument("--policy", default="fcfs")
    p.add_argument("--workload", default="chat")
    p.add_argument("--rate", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kv", choices=["paged", "contiguous"], default="paged")
    p.add_argument("--sharegpt", default=None)
    p.add_argument("--azure", default=None)
    p.add_argument("--time-scale", type=float, default=1.0)
    p.add_argument("--slo-ttft", type=float, default=2.0)
    p.add_argument("--slo-tpot", type=float, default=0.15)
    args = p.parse_args(argv)
    {"calibrate": cmd_calibrate}[args.command](args)


if __name__ == "__main__":
    main()
