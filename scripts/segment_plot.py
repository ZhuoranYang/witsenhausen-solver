"""Visualize matched greedy and DP comparisons on the 25-case grid."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def main():
    folder = Path("runs/segmentation")
    methods = {}
    with (folder / "scores.csv").open() as f:
        for r in csv.DictReader(f):
            key = float(r["k"]), int(r["cap"])
            methods.setdefault(key, {})[r["method"]] = float(r["polished"])
    first = {k: a["fine-greedy"] - a["fine-dp"] for k, a in methods.items()}
    with (folder / "control.csv").open() as f:
        later = {
            (float(r["k"]), int(r["cap"])): float(r["difference"])
            for r in csv.DictReader(f)
        }
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.23, top=0.77, wspace=0.24)
    colors = ["#23665c", "#efeae3", "#a64728"]
    for ax, data, label in zip(
        axes, [first, later], ["First proposal", "After greedy updates"]
    ):
        for i, k in enumerate([0.1, 0.2, 0.3, 0.4, 0.5]):
            for j, n in enumerate([7, 14, 28, 56, 110]):
                d = data[k, n]
                ix = 0 if d > 1e-10 else 2 if d < -1e-10 else 1
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.5, i - 0.5), 1, 1, fc=colors[ix], ec="white", lw=2
                    )
                )
                text = "≈" if ix == 1 else f"{d:+.1e}".replace("e-0", "e-")
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    color="#403f40" if ix == 1 else "white",
                    size=10,
                )
        ax.set(
            xlim=(-0.5, 4.5), ylim=(4.5, -0.5), xlabel="Site budget", ylabel="Price k"
        )
        ax.set_xticks(range(5), [7, 14, 28, 56, 110])
        ax.set_yticks(range(5), [0.1, 0.2, 0.3, 0.4, 0.5])
        ax.set_title(label, loc="left", weight="bold", pad=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle(
        "Cost saved by choosing DP over greedy on the same input",
        weight="bold",
        size=15,
        y=0.96,
    )
    handles = [
        Patch(facecolor=c, label=t)
        for c, t in zip(colors, ["DP lower", "Within 1e−10", "Greedy lower"])
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.savefig(folder / "comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
