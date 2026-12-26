"""Plots and derived diagnostics from the actual saved iterates."""

from pathlib import Path
import csv
import sys
import json
import numpy as np
from scipy.special import ndtr
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from particles.scalar.model import Model  # noqa: E402

dest = root / "docs/figures"
dest.mkdir(parents=True, exist_ok=True)
from particles.records.palette import (  # noqa: E402
    INK as ink,
    BLUE as primary,
    GREEN as green,
    ORANGE as orange,
    GOLD as gold,
    PURPLE as plum,
    MUTED as muted,
    GRID as grid,
    PAPER as paper,
)

palette = [green, primary, orange, plum, gold]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.titlecolor": ink,
        "text.color": ink,
        "axes.facecolor": paper,
        "figure.facecolor": paper,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "grid.color": grid,
        "grid.linewidth": 0.65,
    }
)


def save(fig, name):
    fig.savefig(dest / (name + ".png"), dpi=230, facecolor=paper)
    plt.close(fig)


def load(j):
    return json.loads((root / f"runs/precision/k0.{j}0-n360/trace.json").read_text())[
        "history"
    ]


def full(r):
    a = np.array(r["sites"])
    w = np.array(r["weights"])
    if a[0] == 0:
        w[0] *= 2
        return np.r_[-a[:0:-1], a], np.r_[w[:0:-1], w]
    return np.r_[-a[::-1], a], np.r_[w[::-1], w]


def metrics(j, h):
    model = Model(j / 10)
    rows = []
    last = h[0]
    for i, r in enumerate(h):
        w, x = model.moments(r["cuts"])
        s = np.array(r["sites"])
        move = model.K * (model.sigma**2 + 2 * (w * s - 2 * x) @ s)
        old = np.array(last["sites"])
        # Integrate the squared distance between the two one-dimensional quantile maps.
        edges = np.union1d(np.r_[0.0, r["cuts"]], last["cuts"])
        idx = np.searchsorted(r["cuts"], edges, side="right")
        prev = np.searchsorted(last["cuts"], edges, side="right")
        weights = -np.diff(ndtr(-np.r_[edges, np.inf] / model.sigma))
        step = np.sqrt(2 * weights @ ((s[idx] - old[prev]) ** 2))
        a, p = full(r)
        rows.append(
            dict(
                k=j / 10,
                step=i,
                operation=r["operation"],
                count=r["count"],
                clusters=1 + int(np.sum(np.diff(a) > 1)),
                cost=r["cost"],
                movement=move,
                mmse=r["cost"] - move,
                w2_step=step,
                entropy_nats=-p @ np.log(p),
            )
        )
        last = r
    return rows


def title(ax, t):
    ax.set_title(t, loc="left", pad=9)
    ax.grid(axis="y")


def sequence(h):
    fig, axes = plt.subplots(3, 2, figsize=(10, 7.32))
    fig.subplots_adjust(
        left=0.065, right=0.98, bottom=0.092, top=0.895, hspace=0.68, wspace=0.22
    )
    for idx, (i, label) in enumerate(
        [
            (0, "Crowded start"),
            (5, "After five merges"),
            (20, "After moving the sites"),
            (81, "After extending the tails"),
            (110, "After local splitting"),
            (362, "Final distribution"),
        ]
    ):
        ax = axes.flat[idx]
        r = h[i]
        s, w = full(r)
        # Common scale. Plot the mass in width-0.5 bins to reveal groups at all sizes.
        edges = np.arange(-17.25, 17.5, 0.5)
        pm = np.histogram(s, edges, weights=w)[0]
        smooth = np.diff(ndtr(edges[:, None] - s), axis=0) @ w
        ax.bar(
            (edges[:-1] + edges[1:]) / 2,
            pm,
            0.38,
            color=primary,
            label="Alice’s signal S",
        )
        ax.plot(
            (edges[:-1] + edges[1:]) / 2,
            smooth,
            color=orange,
            lw=2,
            label="Bob’s observation Y",
        )
        ax.set_yticks([0, 0.2, 0.4, 0.6])
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_ylim(0, 0.72)
        ax.set_xlim(-17, 17)
        ax.set_xticks([-15, -10, -5, 0, 5, 10, 15])
        title(ax, f"{i:03d}    {label}")
        ax.text(
            0.99,
            0.95,
            f"{r['count']} levels",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color=green,
        )
        if idx >= 4:
            ax.set_xlabel("Signal or observation")
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        frameon=False,
        title="Probability in each bin of width 0.5",
    )
    save(fig, "signal-law")
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.52))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.23, top=0.825, wspace=0.245)
    for k, (i, label) in enumerate(
        [(110, "17 levels"), (224, "83 levels"), (362, "719 levels")]
    ):
        r = h[i]
        x = np.linspace(0, 3.27, 800)
        y = np.array(r["sites"])[np.searchsorted(r["cuts"], x)]
        ax[0].step(
            x, y, where="post", label=label, color=[orange, green, primary][k], lw=1.7
        )
        s, p = full(r)
        mask = abs(s) < 0.16
        ax[1].vlines(
            s[mask],
            0,
            p[mask],
            color=[orange, green, primary][k],
            lw=[3, 2, 1][k],
            alpha=0.87,
        )
    title(ax[0], "Alice’s map inside the central group")
    title(ax[1], "Individual masses near zero")
    ax[0].set_xlabel("Input x")
    ax[0].set_ylabel("Signal")
    ax[0].legend(loc="upper left", fontsize=8, frameon=False)
    ax[1].set_xlabel("Signal s")
    ax[1].yaxis.set_major_formatter(PercentFormatter(1, 0))
    save(fig, "central")


def trajectories(series):
    data = series[1]
    fig, axs = plt.subplots(2, 2, figsize=(10, 5.55))
    fig.subplots_adjust(
        left=0.072, right=0.98, bottom=0.108, top=0.93, hspace=0.47, wspace=0.24
    )
    ax, b, c, d = axs.flat

    def vals(key):
        return np.array([a[key] for a in data])

    for target, name in zip(
        [ax, b, c, d],
        [
            "Total cost above the reported optimum",
            "Where the cost goes, first 30 updates",
            "Number of distinct signals",
            "Distance moved by the signal law",
        ],
    ):
        title(target, name)
    x = vals("step")
    ax.semilogy(x, vals("cost") - 0.16692231009554065, color=primary, lw=2.1)
    ax.set_yticks([1, 1e-2, 1e-4, 1e-6])
    for key, col, lab in [
        ("movement", green, "Movement"),
        ("mmse", orange, "Estimation"),
        ("cost", ink, "Total"),
    ]:
        b.plot(x[:31], vals(key)[:31], color=col, lw=2, label=lab)
    b.legend(frameon=False, fontsize=9)
    c.step(x, vals("count"), color=primary, lw=2, where="post")
    c.set_xlabel("Accepted step")
    d.semilogy(x[1:], np.maximum(vals("w2_step")[1:], 1e-13), color=green, lw=1.1)
    for op, col, shape in [
        ("merge", orange, "s"),
        ("tail", plum, "^"),
        ("split", primary, "o"),
        ("rebalance", gold, "D"),
    ]:
        mask = vals("operation") == op
        d.scatter(
            x[mask],
            vals("w2_step")[mask],
            s=22,
            c=col,
            marker=shape,
            label=op,
            zorder=4,
        )
    d.legend(fontsize=8, ncol=2, framealpha=0.94, edgecolor="none")
    d.set_xlabel("Accepted step")
    d.set_yticks([1.0, 1e-4, 1e-8, 1e-12])
    save(fig, "trajectory")
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.95))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.21, top=0.84, wspace=0.25)
    for j, rows in enumerate(series):
        x = [r["step"] for r in rows]
        ax[0].plot(
            x,
            [r["cost"] for r in rows],
            lw=1.8,
            color=palette[j],
            label=f"k={(j + 1) / 10:.1f}",
        )
        ax[1].semilogy(x, [r["count"] for r in rows], color=palette[j], lw=1.7)
    title(ax[0], "Atomic cost across all settings")
    title(ax[1], "Level count, logarithmic scale")
    ax[0].legend(
        ncol=5,
        loc="upper right",
        frameon=False,
        fontsize=8,
        columnspacing=0.65,
        handlelength=1,
    )
    ax[0].set_ylim(0.0, 1.23)
    for a in ax:
        a.set_xlabel("Accepted step")
    save(fig, "settings")


def comparison():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.25))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.225, top=0.84, wspace=0.29)
    s = json.loads((root / "runs/precision/scale.json").read_text())
    n = np.array([r["count"] for r in s])
    g = np.array([r["cost"] - 0.16692231009554065 for r in s])
    ax[0].loglog(n, g, "o", ms=7, color=primary, label="Computed")
    ax[0].loglog(n, 0.0947 / n**2, lw=1.6, color=ink, ls="--", label="0.0947 / N²")
    ax[0].set_xlabel("Total levels N")
    ax[0].legend(frameon=False, fontsize=9)
    title(ax[0], "Excess cost of flat signals")
    for mode, color, label in [
        ("compact-flat", green, "Flat"),
        ("refined-affine", orange, "One slope"),
    ]:

        def row(n):
            return json.loads(
                (
                    root / f"runs/precision/k0.20-from35999-n{n}/compression.json"
                ).read_text()
            )

        ns = [72, 80, 128, 360]
        if mode == "compact-flat":
            gaps = [row(n)["cost"] - 0.16692231009554065 for n in ns]
        else:
            gaps = [
                json.loads(
                    (
                        root / f"runs/precision/scores/{mode}-k0.20-from35999-n{n}.json"
                    ).read_text()
                )["result"]["cost"]
                - 0.16692231009554065
                for n in ns
            ]
        ax[1].semilogy(
            np.arange(4),
            np.maximum(gaps, 1e-13),
            "o-",
            lw=1.6,
            color=color,
            label=label,
        )
    ax[1].set_xticks(np.arange(4), ["143", "159", "255", "719"])
    ax[1].axhline(1e-13, lw=0.9, ls="--", color=muted)
    ax[1].set_yticks([1.0e-5, 1.0e-8, 1.0e-11, 1.0e-13])
    ax[1].set_xlabel("Pieces after merging")
    ax[1].legend(frameon=False, loc="center right", fontsize=9)
    title(ax[1], "Estimated excess cost after compression")
    save(fig, "scale")


if __name__ == "__main__":
    series = [metrics(j, load(j)) for j in range(1, 6)]
    with (root / "runs/precision/trajectory.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(series[0][0]))
        writer.writeheader()
        for rows in series:
            writer.writerows(rows)
    sequence(load(2))
    trajectories(series)
    comparison()
