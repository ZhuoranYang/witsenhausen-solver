"""Plot the frozen-receiver reversal and the classical continuous export."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from particles.experiments.precision import FILE
from particles.scalar.quadrature import ScalarPair

ROOT = Path("runs/lift")
A, B, INK = "#a14d21", "#176b71", "#263550"


def figure():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    fig.subplots_adjust(left=0.08, right=0.975, top=0.81, bottom=0.19, wspace=0.30)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#aeaba4")
        ax.grid(axis="y", color="#e7e4df")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors=INK)
    return fig, axes


def reversal():
    with (ROOT / "witness.csv").open() as f:
        old, frozen, new, _ = [float(r["upper"]) for r in csv.DictReader(f)]
    alpha = 1 - np.sqrt((old - new) / (frozen - new))
    fig, (ax, z) = figure()
    fig.suptitle(
        "Why Alice and Bob sometimes need to move together",
        weight="bold",
        color=INK,
        size=15,
    )
    for panel, left in [(ax, 0), (z, 0.98)]:
        x = np.linspace(left, 1, 301)
        y = new + (1 - x) ** 2 * (frozen - new)
        offset = old if left else 0
        scale = 1e6 if left else 1
        panel.plot(x, (y - offset) * scale, color=B, lw=2.6, label="New Alice")
        panel.axhline(
            (old - offset) * scale, color=A, ls="--", lw=1.7, label="Original pair"
        )
        panel.set_xlim(left, 1)
        panel.set_xticks(np.linspace(left, 1, 5))
        panel.xaxis.set_major_formatter(PercentFormatter(1, decimals=1 if left else 0))
        panel.set_xlabel("Weight on the new receiver")
    ax.set_title("Full adjustment", loc="left", weight="bold", color=INK)
    ax.set_ylabel("Cost")
    ax.legend(frameon=False, loc="upper right")
    z.set_title("Final two percent", loc="left", weight="bold", color=INK)
    z.set_ylabel("Cost change  ×  10⁶")
    z.axvspan(alpha, 1, color=B, alpha=0.08)
    z.scatter([alpha], [0], s=34, c=INK, zorder=3)
    z.annotate(
        f"Break-even at {alpha:.3%}",
        (alpha, 0),
        (0.985, 90),
        arrowprops=dict(arrowstyle="->", color=INK),
        color=INK,
    )
    z.text(0.999, -32, "New pair wins", ha="right", color=B, size=9)
    fig.savefig(ROOT / "reversal.png", dpi=175)
    plt.close(fig)


def controller():
    folder = ROOT / "k0.20_s5"
    path = json.loads((folder / "particles.json").read_text())
    s, c = map(np.array, (path[-1]["sites"], path[-1]["cuts"]))
    spec = json.loads((folder / FILE).read_text())["controller"]
    pair = ScalarPair(spec, 5)
    fig, axes = figure()
    fig.suptitle(
        "From 110 signals to local affine fits",
        weight="bold",
        color=INK,
        size=15,
    )
    for ax, limit, label in zip(
        axes, [14, 3], ["Classical controller", "Inside the center branch"]
    ):
        x = np.linspace(-limit, limit, 8001)
        y = pair.send(x)
        y[np.flatnonzero(np.abs(np.diff(y)) > 1)] = np.nan
        ax.step(
            x,
            s[np.searchsorted(c, x)],
            where="post",
            color=A,
            lw=1.8,
            label="Particles",
        )
        ax.plot(
            x, y, color=B, lw=1.7, ls="--" if limit > 3 else "-", label="Affine export"
        )
        ax.set(xlim=(-limit, limit), xlabel="State  x", ylabel="Signal  S")
        ax.set_title(label, loc="left", weight="bold", color=INK)
        ax.legend(frameon=False, loc="upper left")
    fig.savefig(ROOT / "classical.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    reversal()
    controller()
