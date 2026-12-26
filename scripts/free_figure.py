"""Rebuild the free-particle comparison from its archived runs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from particles.records.palette import BLUE, GREEN, GRID, INK, ORANGE, PAPER, PURPLE


def draw(folder):
    with (folder / "summary.csv").open() as f:
        data = list(csv.DictReader(f))
    with (folder / "trace.jsonl").open() as f:
        paths = [json.loads(line) for line in f]
    rows = [
        r
        for r in data
        if r["k"] == "0.2" and r["samples"] == "0" and r["step"] == "0.005"
    ]
    small = paths[int(rows[1]["run"])]
    budgets = [int(r["budget"]) for r in rows]
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 10,
            "axes.titlecolor": INK,
        }
    )
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.5, 4.6), facecolor=PAPER)
    fig.subplots_adjust(left=0.057, right=0.98, bottom=0.21, top=0.76, wspace=0.32)
    fig.text(
        0.027, 0.91, "Free particles at k = 0.2 and σ = 5", fontsize=18, weight="bold"
    )
    captions = [
        "Each mark is one signal",
        "Same cap, extra optimization",
        "Six fits per training size",
    ]
    for ax, title, caption in zip(
        (a, b, c),
        (
            "1   Reallocate 14 signals",
            "2   Measure the saving",
            "3   Freeze Bob at deployment",
        ),
        captions,
    ):
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=13)
        ax.set_facecolor(PAPER)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5)
        fig.text(
            ax.get_position().x0,
            0.046,
            caption,
            fontsize=10,
            color=PURPLE,
            weight="bold",
        )
    for j, (sites, label, color) in enumerate(
        (
            (small["initial"]["sites"], "Start", BLUE),
            (small["alice"]["sites"], "Final", GREEN),
        )
    ):
        # A vertical stack reveals signals closer than one noise standard deviation.
        groups = np.split(sites, np.flatnonzero(np.diff(sites) > 1) + 1)
        for g in groups:
            a.scatter(g, 1 - j + np.arange(len(g)) * 0.12, color=color, s=49)
    a.set(
        xlabel="Signal location",
        yticks=[0, 1],
        yticklabels=["Final", "Start"],
        ylim=(-0.25, 1.68),
    )
    gain = np.array([float(r["original"]) - float(r["population"]) for r in rows])
    b.semilogy(range(len(rows)), gain, "o-", color=GREEN, lw=2)
    b.set(
        xticks=range(len(rows)),
        xticklabels=budgets,
        xlabel="Particle cap",
        ylabel="Cost saved, log scale",
        ylim=(4e-8, 0.007),
    )
    sizes = [256, 1024, 4096, 16384]
    for key, title, style, color in [
        ("population", "True cost", "o-", GREEN),
        ("training", "Training", "s--", ORANGE),
    ]:
        means = [
            np.mean([float(r[key]) for r in data if int(r["samples"]) == n])
            for n in sizes
        ]
        c.plot(range(len(sizes)), means, style, color=color, lw=2, label=title)
    c.set(
        xticks=range(len(sizes)),
        xticklabels=["256", "1,024", "4,096", "16,384"],
        xlabel="Training draws, 28 particles",
        ylabel="Mean cost",
        ylim=(0.159, 0.169),
    )
    c.legend(loc="lower right", frameon=False)
    fig.savefig(folder / "objective.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path("runs/free"))
