"""Static plots for the README (matplotlib, PNG).

Colour: fixed categorical order from a validated palette (never cycled); every series
also gets its own marker shape and a direct end-of-line label, so identity is never
carried by colour alone. Heatmaps use one blue ramp, light -> dark.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list(
    "seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

# colour follows the entity, not the rank: a policy keeps its colour in every chart
POLICY_ORDER = ["static", "fcfs", "chunked", "sjf", "prefix", "sjf+chunked", "prefix+chunked"]


def color_for(name: str, order: Sequence[str] = POLICY_ORDER) -> str:
    return SERIES[order.index(name) % len(SERIES)] if name in order else SERIES[-1]


def marker_for(name: str, order: Sequence[str] = POLICY_ORDER) -> str:
    return MARKERS[order.index(name) % len(MARKERS)] if name in order else "o"


def _style(ax, title, xlabel, ylabel, subtitle=None):
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=18 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=8.5)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5)


def line_panels(x: Sequence[float], series: Dict[str, Dict[str, List[float]]], panels: List[tuple],
                path: str, xlabel: str, suptitle: str, order: Sequence[str] = POLICY_ORDER):
    """series[name][metric] -> values aligned with x. panels: (metric, title, ylabel, log)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.9 * len(panels), 4.0))
    axes = np.atleast_1d(axes)
    for ax, (metric, title, ylabel, logy) in zip(axes, panels):
        ends = []   # (y_end, [names]) - identical series share one label
        for name, vals in series.items():
            y = np.asarray(vals[metric], float)
            ax.plot(x, y, color=color_for(name, order), lw=2, marker=marker_for(name, order), ms=6,
                    mec="white", mew=1.2, label=name)
            for e in ends:
                if np.allclose(e[2], y, rtol=1e-9, equal_nan=True):
                    e[1].append(name)
                    break
            else:
                ends.append([y[np.isfinite(y)][-1], [name], y])
        if logy:
            ax.set_yscale("log")
        _style(ax, title, xlabel, ylabel)
        # direct end labels, pushed apart vertically so they never overlap
        ax.autoscale_view()
        to_frac = ax.transData + ax.transAxes.inverted()      # data -> axes fraction (layout-proof)
        pts = sorted([(to_frac.transform((x[-1], e[0]))[1], " = ".join(e[1])) for e in ends])
        placed = []
        for fy, label in pts:
            fy = max(fy, placed[-1] + 0.065) if placed else fy
            placed.append(fy)
            ax.text(1.02, fy, label, transform=ax.transAxes, color=INK2, fontsize=8, va="center")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    fig.suptitle(suptitle, x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def winner_heatmap(rows: List[str], cols: List[str], values: np.ndarray, path: str, title: str,
                   subtitle: str, fmt: str = "{:.2f}", higher_is_better: bool = True):
    """values[i, j] = metric of policy cols[j] on workload rows[i]. Each row is normalised
    to the best policy (1.0 = winner) so workloads with different scales share a colour ramp."""
    v = np.asarray(values, float)
    best = np.nanmax(v, axis=1, keepdims=True) if higher_is_better else np.nanmin(v, axis=1, keepdims=True)
    rel = v / best if higher_is_better else best / v
    fig, ax = plt.subplots(figsize=(1.35 * len(cols) + 2.2, 0.62 * len(rows) + 1.8))
    ax.imshow(rel, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(len(rows)):
        w = int(np.nanargmax(rel[i]))
        for j in range(len(cols)):
            txt = fmt.format(v[i, j]) + (" ★" if j == w else "")
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                    color="white" if rel[i, j] > 0.55 else INK, fontweight="bold" if j == w else None)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=18)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def kv_timeline(results: Dict[str, "object"], path: str, title: str, order=("contiguous", "paged")):
    fig, axes = plt.subplots(len(results), 1, figsize=(9, 2.3 * len(results)), sharex=True)
    for ax, (name, res) in zip(np.atleast_1d(axes), results.items()):
        tl = res.timeline
        cap = res.kv_capacity
        c = SERIES[list(order).index(name)] if name in order else SERIES[0]
        ax.fill_between(tl[:, 0], tl[:, 2] / cap * 100, step="post", color=c, alpha=0.25, lw=0,
                        label="reserved")
        ax.step(tl[:, 0], tl[:, 1] / cap * 100, where="post", color=c, lw=1.6, label="holding real KV")
        ax.set_ylim(0, 105)
        _style(ax, name, "", "% of KV memory")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper right")
    np.atleast_1d(axes)[-1].set_xlabel("simulated time (s)", color=INK2, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def parity(measured: np.ndarray, predicted: np.ndarray, kinds: List[str], path: str, title: str, subtitle: str):
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    korder = ["prefill", "decode", "chunk", "mixed"]
    for k in korder:
        m = np.array([kk == k for kk in kinds])
        if m.any():
            ax.scatter(measured[m] * 1e3, predicted[m] * 1e3, s=46, color=SERIES[korder.index(k)],
                       marker=MARKERS[korder.index(k)], edgecolor="white", linewidth=1.2, label=k, zorder=3)
    lo, hi = min(measured.min(), predicted.min()) * 800, max(measured.max(), predicted.max()) * 1250
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1, zorder=1)
    ax.fill_between([lo, hi], [lo * 0.8, hi * 0.8], [lo * 1.2, hi * 1.2], color=GRID, alpha=0.6, zorder=0,
                    label="±20%")
    ax.set_xscale("log"); ax.set_yscale("log")
    _style(ax, title, "measured step time (ms)", "predicted step time (ms)", subtitle)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def grouped_bars(labels: List[str], groups: Dict[str, List[float]], path: str, title: str, subtitle: str,
                 ylabel: str, order: Sequence[str]):
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    n = len(groups)
    w = 0.8 / n
    x = np.arange(len(labels))
    for k, (name, vals) in enumerate(groups.items()):
        bars = ax.bar(x + (k - (n - 1) / 2) * w, vals, width=w * 0.92, color=color_for(name, order),
                      label=name, edgecolor="white", linewidth=2)
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, color=INK2, padding=2)
    ax.set_xticks(x, labels)
    _style(ax, title, "", ylabel, subtitle)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
