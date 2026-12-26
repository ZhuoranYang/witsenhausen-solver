"""Plot saved training choices and evaluations. No fitted constants in the plot."""

from pathlib import Path
from particles.records.palette import (
    INK as ink,
    BLUE as primary,
    ORANGE as orange,
    PAPER as paper,
)
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

root = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((root / f"runs/law/{name}.json").read_text())


sand = "#bacddd"
plt.rcParams.update(
    {
        "axes.facecolor": paper,
        "figure.facecolor": paper,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#ded9d0",
        "axes.titlecolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "font.size": 10,
    }
)


def main():
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.5, 5),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.35, 0.75, 1.1]},
    )
    a, b, c = axes
    raw = read("books")["stages"]
    chosen = read("orbits")
    runs = chosen["stages"]
    labels = [
        "Sampled",
        "Movement",
        "Movement + overlap",
        "64 learned shifts",
        "32 binary shifts",
    ]
    a.set_title("01    What training buys", loc="left", pad=15)
    for i, (label, key) in enumerate(
        zip(labels, ["seed", "movement", "channel", "double", "reference"])
    ):
        row = raw[key]
        x = row["mean"][2]
        a.plot([0.09, x], [i, i], lw=2, color=sand)
        a.errorbar(
            x,
            i,
            xerr=row["se"],
            fmt="o",
            ms=7,
            capsize=4,
            color=ink if key == "reference" else primary,
        )
        a.text(x + 0.001, i, f"{x:.5f}", va="center", fontsize=9)
    a.set(
        yticks=np.arange(len(labels)),
        yticklabels=labels,
        xlim=(0.089, 0.113),
        ylim=(4.5, -0.5),
        xlabel="16D cost per coordinate  ·  bars show ±1 SE",
    )
    a.grid(axis="x", alpha=0.2)
    b.set_title("02    The 32 shifts", loc="left", pad=15)
    bits = 2 * np.asarray(runs["n32"]["policy"]["shifts"])
    b.imshow(
        bits,
        aspect="auto",
        cmap=ListedColormap(["#e3e8ed", primary]),
        interpolation="nearest",
    )
    b.set(
        xticks=[0, 7, 15],
        xticklabels=[1, 8, 16],
        xlabel="Input coordinate",
        yticks=[0, 7, 15, 23, 31],
        yticklabels=[1, 8, 16, 24, 32],
        ylabel="Order added",
    )
    from matplotlib.patches import Patch

    b.legend(
        handles=[Patch(color="#e3e8ed", label="0"), Patch(color=primary, label="½")],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=2,
        frameon=False,
    )
    c.set_title("03    Expanding the alphabet", loc="left", pad=15)
    for j, key in enumerate(["n8", "n16", "n32", "n64"]):
        row = runs[key]
        m, e, total = row["mean"]
        c.bar(j, m, width=0.63, color=primary, label="Movement" if j == 0 else None)
        c.bar(
            j,
            e,
            width=0.63,
            bottom=m,
            color=orange,
            yerr=row["se"],
            capsize=3,
            label="Estimation" if j == 0 else None,
        )
        c.text(j, total + 0.003, f"{total:.4f}", ha="center", fontsize=9)
    c.set(
        xticks=np.arange(4),
        xticklabels=[8, 16, 32, 64],
        ylim=(0, 1.32 * max(runs[k]["mean"][2] for k in ["n8", "n16", "n32", "n64"])),
        xlabel="Binary shifts at fixed lattice spacing",
        ylabel="Cost per coordinate",
    )
    c.legend(ncol=2, loc="upper center", frameon=False, fontsize=9)
    fig.suptitle(
        "Learning a 16D codebook     /     each shift represents a whole checkerboard",
        x=0.01,
        ha="left",
        weight="bold",
        fontsize=15,
    )
    fig.savefig(root / "docs/figures/learning.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
