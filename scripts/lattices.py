"""Render the planar controls, dimension study and paired resolution errors."""

import json
from pathlib import Path
from particles.records.palette import (
    INK as ink,
    BLUE as primary,
    ORANGE as orange,
    PURPLE as purple,
    PAPER as paper,
    CELLS,
)
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy.spatial.distance import cdist

root = Path(__file__).resolve().parents[1]
out = root / "docs/figures"


def read(key):
    return json.loads((root / f"runs/structured/{key}.json").read_text())


sand = "#d49454"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": "#cccac5",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": paper,
        "figure.facecolor": paper,
        "axes.titleweight": "bold",
    }
)


def planar():
    data = read("planar")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), layout="constrained")
    y, x = np.mgrid[-18:18:450j, -18:18:450j]
    colors = ListedColormap(CELLS)
    for ax, key, title in zip(
        axes,
        ["grid9", "staggered9", "grid25", "staggered25"],
        [
            "Square start · 9",
            "Staggered start · 9",
            "Square start · 25",
            "Staggered start · 25",
        ],
    ):
        a = data[key]
        s = np.array(a["sites"])
        ids = np.argmin(
            cdist(np.c_[x.ravel(), y.ravel()], s, "sqeuclidean") + a["offsets"], axis=1
        ).reshape(x.shape)
        ax.imshow(ids % 6, cmap=colors, extent=(-18, 18, -18, 18), origin="lower")
        for i in range(len(s)):
            ax.contour(x, y, ids == i, levels=[0.5], colors=paper, linewidths=0.9)
        ax.scatter(*s.T, c=ink, s=17)
        ax.set(
            xticks=[], yticks=[], xlabel=f"Cost per coordinate    {a['mean'][2]:.5f}"
        )
        ax.set_title(title, loc="left")
    fig.suptitle(
        "Equal budgets, different starts     ·     Shaded regions are input cells. Dots mark the signals sent.",
        x=0.01,
        ha="left",
        weight="bold",
    )
    fig.savefig(out / "lattice-starts.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


def summary():
    dim = [1, 2, 3, 4, 5, 8]
    data = [read(f"d{d}")["stages"] for d in dim]
    audit = read("audit")[-2:]
    rm = read("cosets")
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.5, 4.7),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.1, 1, 1.12]},
    )
    a, b, c = axes
    for ax in axes:
        ax.grid(axis="y", color="#e3e1da", linewidth=0.8)
        ax.set_axisbelow(True)
    for key, color, label, marker in [
        ("hard", sand, "Flat lattice", "s"),
        ("affine", primary, "Local slope", "o"),
    ]:
        a.plot(
            dim,
            [r[key]["mean"][2] for r in data],
            color=color,
            marker=marker,
            lw=2,
            label=label,
        )
    a.axhline(0.1669223100955411, ls="--", color=ink, lw=1, label="Scalar reference")
    a.set(
        xticks=dim,
        xlabel="Dimension",
        ylabel="Cost per coordinate",
        ylim=(0.104, 0.178),
    )
    a.legend(frameon=False, loc="lower left")
    a.set_title("01    Lattice policies", loc="left")
    for n, color, label in [
        ("three", sand, "3 levels"),
        ("nine", purple, "9 levels"),
        ("dense", primary, "27 levels"),
    ]:
        gap = [
            np.subtract(r[n]["heldout"], r["affine"]["heldout"])[:, 2] * 1e6
            for r in data
        ]
        b.errorbar(
            dim,
            np.mean(gap, axis=1),
            yerr=np.std(gap, axis=1, ddof=1) / np.sqrt(12),
            color=color,
            marker="o",
            capsize=3,
            label=label,
        )
    b.set(
        xticks=dim,
        yscale="log",
        xlabel="Dimension",
        ylabel="Excess over local slope × 1,000,000",
        ylim=(4, 1200),
        yticks=[5, 10, 25, 50, 100, 250, 500, 1000],
        yticklabels=["5", "10", "25", "50", "100", "250", "500", "1,000"],
    )
    b.legend(
        frameon=False,
        ncol=3,
        fontsize=8.5,
        columnspacing=0.8,
        handlelength=1,
        loc="center",
        bbox_to_anchor=(0.5, 0.70),
    )
    b.set_title("02    Local particle resolution", loc="left")
    for i, (k, label, col) in enumerate(
        [
            ("pairs", "2D blocks", sand),
            ("full", "Full checkerboard", purple),
            ("octets", "8D blocks", primary),
            ("cosets", "16D blocks", ink),
        ]
    ):
        for j, d in enumerate([16, 32]):
            row = rm[f"d{d}"] if k == "cosets" else audit[j]["stages"][k]
            c.bar(
                j + 0.195 * (i - 1.5),
                row["mean"][2],
                0.175,
                yerr=row["se"],
                color=col,
                label=label if j == 0 else None,
                error_kw=dict(ecolor=orange, capsize=2),
            )
    c.set(
        xticks=[0, 1],
        xticklabels=["16", "32"],
        xlabel="Dimension",
        ylabel="Cost per coordinate",
        ylim=(0, 0.202),
    )
    c.legend(
        frameon=False,
        ncol=2,
        fontsize=8.5,
        loc="upper center",
        columnspacing=0.9,
        handlelength=1.1,
    )
    c.set_title("03    How many inputs to couple?", loc="left")
    fig.suptitle(
        "Witsenhausen control     /     k = 0.2, σ = 5     /     held-out means over 12 scrambles",
        weight="bold",
        x=0.01,
        ha="left",
        fontsize=14,
    )
    fig.savefig(out / "dimension-sweep.png", dpi=175, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    planar()
    summary()
