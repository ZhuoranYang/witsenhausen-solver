"""Illustrate the known-law experiment, separately from fitting with samples."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from particles.records.palette import (
    PAPER,
    INK,
    MUTED,
    GRID,
    BLUE,
    ORANGE,
    GREEN,
    PURPLE,
    SERIES,
)
from particles.scalar.response import Bob, response
from particles.scalar.transport import Source, partition


def canvas(title, subtitle, labels):
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 11,
            "axes.titlecolor": INK,
        }
    )
    fig, axes = plt.subplots(1, len(labels), figsize=(14, 5), facecolor=PAPER)
    fig.subplots_adjust(left=0.068, right=0.98, bottom=0.17, top=0.70, wspace=0.31)
    fig.text(0.03, 0.91, title, fontsize=19, weight="bold")
    fig.text(0.03, 0.835, subtitle, fontsize=12, color=MUTED)
    for ax, label in zip(axes, labels):
        ax.set_title(label, loc="left", fontsize=13, weight="bold", pad=14)
        ax.set_facecolor(PAPER)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=4)
    return fig, axes


def compression(free):
    with (free / "trace.jsonl").open() as stream:
        run = next(case for case in map(json.loads, stream) if case["run"] == 7)
    initial = run["initial"]
    change = run["rounds"][0]
    p = Source()
    current = partition(p, 0.2**2, initial["sites"], initial["cuts"])
    fine = response(p, 0.2**2, Bob(current), 0.005)
    fig, (a, b, c) = canvas(
        "What happened in the first round?",
        "Known Gaussian source   ·   k = 0.2   ·   28 signals allowed   ·   only the central branch is magnified at left",
        [
            "1   Compress Alice’s response",
            "2   Compare refitted pairs",
            "3   Follow later rounds",
        ],
    )
    x = np.linspace(-3, 3, 1800)
    a.plot(x, fine.cells.send(x), color=BLUE, lw=1.6, label="Fine mesh response")
    q = change["cells"]
    first = partition(p, 0.2**2, q["sites"], q["cuts"])
    a.plot(x, first.send(x), color=ORANGE, lw=2, label="Compressed and polished")
    a.set(xlabel="Alice’s input", ylabel="Signal", ylim=(-0.15, 0.17))
    a.legend(frameon=False, loc="upper left", fontsize=9)
    outcomes = sorted(change["proposals"], key=lambda m: m["refitted"], reverse=True)
    for i, o in enumerate(outcomes):
        value = (change["before"] - o["refitted"]) * 1e6
        color = GREEN if o["name"] == change["action"] else BLUE
        b.barh(i, max(0, value), height=0.47, color=color)
        b.text(
            max(value, 0) + 1,
            i,
            f"{value:.2f}" if value > 0.005 else "≈ 0",
            va="center",
            color=color,
            weight="bold",
        )
    b.set(
        xlim=(0, 68),
        yticks=range(len(outcomes)),
        yticklabels=[o["name"].title() for o in outcomes],
        xlabel="Cost saved   (× 10⁻⁶)",
    )
    b.grid(False, axis="y")
    b.grid(True, axis="x", color=GRID)
    rounds = run["rounds"]
    y = np.array([r["after"] for r in rounds])
    c.plot(
        range(1, len(y) + 1), (y - y[-1]) * 1e6, color=PURPLE, lw=2, marker="o", ms=8
    )
    for i, r in enumerate(rounds):
        c.text(
            i + 1,
            (y[i] - y[-1]) * 1e6 + 0.06,
            r["action"],
            ha="center",
            color=PURPLE,
            fontsize=10,
        )
    c.set(
        xticks=range(1, len(y) + 1),
        xlim=(0.4, 4.6),
        ylim=(-0.07, 1.02),
        xlabel="Completed round",
        ylabel="Cost above round 4   (× 10⁻⁶)",
    )
    fig.savefig(free / "rounds.png", dpi=160)
    plt.close(fig)


def caps(growth, free):
    fig, (a, b) = canvas(
        "When does the particle count stop growing?",
        "Known Gaussian source   ·   σ = 5   ·   each line stops at the first numerical Alice gap ≤ 10⁻⁵ or at the cap",
        [
            "Unilateral improvement with Bob frozen",
            "Classical case against an external optimum bound",
        ],
    )
    ticks = set()
    for i, d in enumerate(sorted(growth.glob("k0.*"))):
        with (d / "stages.csv").open() as f:
            rows = list(csv.DictReader(f))
        x = [int(r["cap"]) for r in rows]
        ticks.update(x)
        a.plot(
            x,
            [float(r["gap_high"]) for r in rows],
            marker="os^D+"[i],
            color=SERIES[i],
            lw=2,
            label=f"k = {rows[0]['k']}",
        )
    a.axhline(1e-5, ls="--", color=MUTED, lw=1.3)
    a.set(
        xscale="log",
        yscale="log",
        xlabel="Particle cap",
        ylabel="Estimated upper endpoint",
    )
    a.set_xticks(sorted(ticks), sorted(ticks))
    a.minorticks_off()
    a.legend(frameon=False, fontsize=9, ncol=2)
    with (free / "intervals.csv").open() as f:
        audited = [
            r
            for r in csv.DictReader(f)
            if r["id"] in {"5", "6", "7", "8", "k0.20/cap-112"}
        ]
    n = np.array([int(r["cap"]) for r in audited])
    y = np.array([float(r["gap_upper_v14"]) for r in audited])
    b.loglog(n, y, "o-", color=GREEN, lw=2, ms=8, label="Cost gap at k = 0.2")
    b.loglog(n, 0.1 / n**2, "--", color=ORANGE, lw=2, label="0.1 / N² for scale")
    b.set_xticks(n, n)
    b.minorticks_off()
    b.set(xlabel="Particle cap", ylabel="Total cost minus reference")
    b.legend(frameon=False, fontsize=10)
    fig.savefig(growth / "progress.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    compression(Path("runs/free"))
    caps(Path("runs/growth"), Path("runs/free"))
