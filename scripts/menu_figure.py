"""Plot the saved scalar menu study. Run with python -m scripts.menu_figure."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from particles.experiments.menu import problem
from particles.records.palette import PAPER, INK, GRID, BLUE, ORANGE, GREEN, PURPLE


def draw(folder):
    with (folder / "paths.csv").open() as f:
        path = [
            r
            for r in csv.DictReader(f)
            if (r["n"], r["seed"], r["sites"]) == ("256", "7", "7")
        ]
    with (folder / "selection.csv").open() as f:
        selections = list(csv.DictReader(f))
    sizes = sorted({int(r["n"]) for r in selections})
    groups = [[r for r in selections if int(r["n"]) == n] for n in sizes]

    def means(key):
        return [np.mean([float(r[key]) for r in rows]) for rows in groups]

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
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.5), facecolor=PAPER)
    fig.subplots_adjust(left=0.056, right=0.98, bottom=0.22, top=0.77, wspace=0.27)
    fig.text(
        0.026,
        0.92,
        "When is it worth adding two more signals?",
        fontsize=18,
        weight="bold",
    )
    for ax, title in zip(
        (a, b, c),
        ("1   Search on seven sites", "2   Change the menu", "3   Learn from samples"),
    ):
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=13)
        ax.set_facecolor(PAPER)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5)
    widths = np.arange(len(path))
    hi = [float(r["training"]) for r in path]
    lo = [float(r["lower"]) for r in path]
    a.fill_between(widths, lo, hi, color=BLUE, alpha=0.1)
    a.plot(widths, hi, "o-", color=BLUE, label="Best feasible cost", lw=2)
    a.plot(widths, lo, "s--", color=ORANGE, label="Lower bound", lw=2)
    a.legend(frameon=False)
    a.set(
        xticks=widths,
        xlabel="Earlier sites remembered",
        ylabel="Training cost",
        ylim=(0, 0.74),
    )
    menu, ref, p = problem()
    for sites, color, marker, label in [
        (7, BLUE, "o", "Seven sites"),
        (9, ORANGE, "x", "Nine sites"),
    ]:
        model = menu if sites == 7 else ref
        labels = list(model.search(p))[-1].best.labels
        b.scatter(
            model.x,
            model.s[labels],
            marker=marker,
            color=color,
            s=58,
            linewidths=2,
            label=label,
        )
    b.legend(frameon=False, loc="upper left")
    b.set(
        xlabel="Input x", ylabel="Signal sent", yticks=[-8, -6, 0, 6, 8], ylim=(-10, 11)
    )
    for key, color, marker, label in [
        ("original", BLUE, "o", "Seven"),
        ("expanded", ORANGE, "x", "Nine"),
        ("selected", GREEN, "s", "Guarded"),
    ]:
        c.plot(
            range(len(groups)),
            means(key),
            marker=marker,
            color=color,
            label=label,
            ms=9 if key == "selected" else 6,
            mfc="none",
            lw=1.8,
            ls="--" if key == "selected" else "-",
        )
    c.set(
        xticks=range(len(groups)),
        xticklabels=[str(n) if n < 1000 else f"{n // 1024}k" for n in sizes],
        xlabel="Training draws  (1k = 1,024)",
        ylabel="Mean deployment cost",
        ylim=(0.16, 0.235),
    )
    c.legend(frameon=False, loc="upper right")
    for ax, caption in zip(
        (a, b, c),
        (
            "One fit at 256 draws, seed 7",
            "Both optima use just three signals",
            "32 fits per size, lower is better",
        ),
    ):
        fig.text(
            ax.get_position().x0,
            0.043,
            caption,
            fontsize=10,
            color=PURPLE,
            weight="bold",
        )
    fig.savefig(folder / "objective.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("runs/menu"))
    draw(parser.parse_args().folder)
