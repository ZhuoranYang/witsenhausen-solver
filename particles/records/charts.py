"""Objective charts for the run browser. Each panel has just one data source."""

import csv
import json
from collections import defaultdict

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .palette import INK, PAPER, BLUE, ORANGE, PURPLE, SERIES, GRID, MUTED


def read(folder):
    groups = defaultdict(list)
    with (folder / "steps.csv").open() as file:
        for row in csv.DictReader(file):
            groups[row["series"]].append(row)
    return groups


def values(rows):
    return np.array([float(r["objective"]) for r in rows])


def panel(ax, title, xlabel):
    ax.set_title(title, loc="left", size=12, weight="bold", pad=10)
    ax.set_xlabel(xlabel, size=10)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(length=0, pad=5)
    ax.spines["bottom"].set_color("#c6c9c7")


def lines(ax, groups, keys, *, cumulative=False, markers=True):
    for i, name in enumerate(keys):
        y = values(groups[name])
        if cumulative:
            y = np.cumsum(y) / np.arange(1, len(y) + 1)
        ax.plot(
            y,
            marker="os^DvPX*"[i % 8] if markers and len(y) < 45 else None,
            ls=["-", "--", "-.", ":"][i % 4],
            ms=4,
            lw=1.85,
            color=SERIES[i % len(SERIES)],
            label=name.removeprefix("test/"),
        )
    ax.legend(
        fontsize=9, ncol=2 if len(keys) > 3 else 1, framealpha=0.94, edgecolor="none"
    )


def descent(left, right, groups):
    panel(left, "Objective  J", "Accepted step")
    panel(
        right,
        "Distance above each path’s minimum",
        "Accepted step   ·   log scale   ·   floor 10⁻¹⁵",
    )
    lines(left, groups, list(groups), markers=False)
    for i, rows in enumerate(groups.values()):
        y = values(rows)
        gap = np.maximum(y - y.min(), 1e-15)
        right.semilogy(gap, color=SERIES[i], ls="--" if i else "-", lw=1.6)
        for action, marker in [("merge", "s"), ("split", "^"), ("tail", "o")]:
            at = [j for j, r in enumerate(rows) if r["action"] == action]
            if not at:
                continue
            right.scatter(
                at,
                gap[at],
                marker=marker,
                s=20,
                color=SERIES[i],
                edgecolors=PAPER,
                linewidths=0.4,
                zorder=3,
                label=action
                if action not in right.get_legend_handles_labels()[1]
                else None,
            )
    if right.get_legend_handles_labels()[1]:
        right.legend(fontsize=9, loc="upper right", ncol=3, edgecolor="none")


def comparison(left, right, groups):
    if "branches" in groups:
        panel(left, "Stationarity residual", "Solver evaluation")
        residual = [
            json.loads(row["details"])["residual"] for row in groups["branches"]
        ]
        left.semilogy(residual, color=BLUE, lw=1.6)
        panel(right, "Estimated cost above best export", "Solver evaluation")
        best = min(values(groups["export"]))
        right.plot(values(groups["branches"]) - best, color=ORANGE, label="branch fit")
        right.axhline(0, color=INK, lw=1, ls="--", label="best export")
        right.legend(edgecolor="none")
        return
    if "center" in groups:
        panel(left, "Atomic objective", "Accepted update")
        lines(left, groups, ["center", "jump"])
    elif "search" in groups:
        panel(left, "Lattice training objective", "Trial index")
        costs = values(groups["search"])
        left.scatter(range(len(costs)), costs, s=22, color=BLUE, label="trial")
        left.step(
            range(len(costs)),
            np.minimum.accumulate(costs),
            where="post",
            color=ORANGE,
            label="best so far",
        )
        left.legend(edgecolor="none")
    else:
        panel(left, "Initial policy on repeated blocks", "Test batch index")
        lines(left, groups, ["test/seed"])
    if "merge" in groups:
        panel(right, "Merge proposals", "Evaluation index")
        rows = groups["merge"]
        y = values(rows)
        right.plot(y, lw=0.7, color="#c2b7aa")
        for key, color, marker in [
            ("start", PURPLE, "s"),
            ("half", ORANGE, "^"),
            ("full", BLUE, "o"),
            ("finish", INK, "D"),
        ]:
            at = [j for j, row in enumerate(rows) if row["action"] == key]
            if not at:
                continue
            right.scatter(
                at,
                y[at],
                label={
                    "half": "partial",
                    "full": "full",
                    "start": "start",
                    "finish": "selected",
                }[key],
                c=color,
                marker=marker,
                s=32,
                zorder=3,
            )
        right.legend(ncol=2, fontsize=9, edgecolor="none")
    else:
        panel(right, "Final policy on repeated blocks", "Test batch index")
        if len(groups["test/final"]) == 1:
            right.axhline(
                values(groups["test/final"])[0], label="population cost", color=BLUE
            )
            right.legend(edgecolor="none")
        else:
            lines(right, groups, ["test/final"])


def plot(
    folder,
    title,
    caption,
    *,
    kind="search",
    keys=(),
    metric="Training objective  J",
    reference=None,
):
    groups = read(folder)
    with mpl.rc_context(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "ytick.color": INK,
            "xtick.color": INK,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.formatter.useoffset": False,
            "axes.facecolor": PAPER,
        }
    ):
        fig = Figure(figsize=(10.4, 4.15), facecolor=PAPER)
        fig.subplots_adjust(left=0.10, right=0.974, bottom=0.19, top=0.72, wspace=0.36)
        fig.text(0.038, 0.897, title, fontsize=16, weight="bold")
        fig.text(0.038, 0.82, caption, fontsize=10, color=MUTED)
        left, right = fig.subplots(1, 2)
        if kind == "blind":
            comparison(left, right, groups)
        elif kind == "descent":
            descent(left, right, groups)
        elif kind == "blocks":
            for ax, heading, names in [
                (left, "Estimated cost  J", ["mixed", "baseline"]),
                (right, "Reduction from adding the atomic option", ["reduction"]),
            ]:
                panel(ax, heading, "Dimension")
                for name, color in zip(names, [BLUE, ORANGE]):
                    y = values(groups[name])
                    ax.plot(
                        np.arange(2, len(y) + 2), y, label=name, color=color, lw=1.5
                    )
                if len(names) > 1:
                    ax.legend(edgecolor="none")
        else:
            held = [s for s in groups if s.startswith("test/")]
            if kind == "evaluation":
                panel(left, "Cost per batch", "Independent batch index")
                lines(left, groups, held)
            else:
                panel(
                    left,
                    metric,
                    "Evaluation index" if kind != "pilot" else "Accepted step",
                )
                if keys == ("search",):
                    costs = values(groups["search"])
                    left.step(
                        np.arange(len(costs)),
                        np.minimum.accumulate(costs),
                        where="post",
                        color=ORANGE,
                        lw=1.85,
                        label="best so far",
                    )
                    left.scatter(
                        np.arange(len(costs)),
                        costs,
                        s=22,
                        color=BLUE,
                        zorder=3,
                        label="trial",
                    )
                    left.legend(edgecolor="none")
                else:
                    lines(left, groups, keys)
            panel(right, "Running mean on held-out data", "Independent batch index")
            if reference is not None:
                right.axhline(
                    reference, color=PURPLE, ls="--", lw=1.4, label="linear choice"
                )
            lines(right, groups, held, cumulative=True)
        fig.savefig(folder / "objective.png", dpi=128)
