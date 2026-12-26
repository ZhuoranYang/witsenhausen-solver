"""Rebuild the free-particle comparison from its archived runs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from particles.records.palette import BLUE, GREEN, ORANGE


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
    from scripts.growth_figures import canvas

    fig, (a, b) = canvas(
        "Where should Alice put her signals?",
        "Classical Gaussian source   ·   k = 0.2   ·   both controllers know the source law",
        ["Reallocate 14 signals", "Measure the saving at the same cap"],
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
    fig.savefig(folder / "objective.png", dpi=160)
    plt.close(fig)
    fig, (d, c) = canvas(
        "A separate experiment with historical data",
        "The designer estimates the input law offline   ·   28 signals   ·   costs averaged over six fits per training size",
        [
            "Input distributions, one training sample",
            "Fixed controller, two scoring distributions",
        ],
    )
    from scipy.special import ndtr

    sample = np.sort(np.random.default_rng(0).normal(0, 5, 256))
    x = np.linspace(-15, 15, 1200)
    d.step(
        x,
        np.searchsorted(sample, x, side="right") / 256,
        where="post",
        color=ORANGE,
        label=r"$\widehat{P}$   256 past inputs",
    )
    d.plot(x, ndtr(x / 5), color=BLUE, lw=2, label=r"$P$   actual Gaussian law")
    d.set(xlabel="Input x", ylabel="Probability of input ≤ x")
    d.legend(loc="upper left", frameon=False, fontsize=10)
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
    fig.savefig(folder / "learning.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path("runs/free"))
