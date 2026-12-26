"""Make the scalar operation cartoons and GIF from actual saved iterates.

Use --latex to typeset the equation panels with TeX Live and dvipng.
"""

import argparse
import json
from pathlib import Path
from particles.records.palette import PAPER, INK, MUTED, BLUE as PRIMARY, ORANGE, PURPLE

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
from PIL import Image

from particles.scalar.model import posterior

OUT = Path("docs/figures")
STEPS = [
    (
        [0],
        "Start with many letters",
        "Close signals are easy for Bob to confuse.",
        r"$Y=S+Z,\qquad h(y)=\mathrm{E}[S\mid Y=y]$",
    ),
    (
        [1, 2, 3, 4, 5],
        "Merge crowded groups",
        "Several source intervals now send the same letter.",
        r"$\{s_i,\ldots,s_j\}\ \longrightarrow\ \bar s$",
    ),
    (
        [6, 7, 8, 10, 13, 16, 20],
        "Move sites and cuts",
        "Adjust the signal levels and who uses each one.",
        r"$g_i=2k^2(s_i-m_i)+R'(s_i)$",
    ),
    (
        [21, 50, 74, 81],
        "Extend the tails",
        "Give rare, distant inputs their own letters.",
        r"$s_{\mathrm{new}}=s_{\mathrm{last}}+g$",
    ),
    (
        [82, 100, 110, 111, 138, 162],
        "Split inside a group",
        "Small changes in the signal save Alice movement.",
        r"$s_i\ \longrightarrow\ s_i^{-},\,s_i^{+}$",
    ),
    (
        [184, 225, 248, 275, 293, 311, 331, 350, 362],
        "Refine the allocation",
        "Recompute Bob and the total cost after each trial.",
        r"$J=k^2\mathrm{E}(S-X)^2+\mathrm{E}(S-h(Y))^2$",
    ),
]


def style(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, labelsize=11, colors=MUTED, pad=6)
    ax.grid(color="#e6e7df")
    ax.set_axisbelow(True)


def diagram(ax, kind, history):
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(0, 1))

    def values(step, first, stop, digits=3):
        return [
            f"{v:.{digits}f}".rstrip("0").rstrip(".")
            for v in history[step]["sites"][first:stop]
        ]

    left, right, connections = {
        "merge": (values(0, 0, 4, 2), values(1, 0, 1), [(i, 0) for i in range(4)]),
        "split": (values(81, 1, 2), values(82, 2, 4), [(0, 0), (0, 1)]),
        "move": (values(5, 1, 3), values(20, 1, 3), [(0, 0), (1, 1)]),
        "tail": (values(20, 2, 3), values(21, 2, 4), [(0, 0)]),
    }[kind]

    def levels(n):
        return np.linspace(0.19, 0.81, n)[::-1] if n > 1 else [0.5]

    a, b = levels(len(left)), levels(len(right))
    for i, j in connections:
        ax.add_patch(
            FancyArrowPatch(
                (0.32, a[i]),
                (0.68, b[j]),
                connectionstyle="arc3,rad=0.04",
                arrowstyle="-|>",
                mutation_scale=13,
                linewidth=1.9,
                color="#92a6a0",
            )
        )
    for xx, ys, values, col, anchor in [
        (0.28, a, left, PURPLE, "right"),
        (0.72, b, right, ORANGE, "left"),
    ]:
        for yy, value in zip(ys, values):
            ax.plot(xx, yy, "o", ms=12, color=col)
            ax.text(
                xx + (-0.055 if anchor == "right" else 0.055),
                yy,
                value,
                va="center",
                ha=anchor,
                fontsize=12,
                color=INK,
            )
    ax.text(0.28, 0.98, "BEFORE", size=10, weight="bold", ha="center", color=PURPLE)
    ax.text(0.72, 0.98, "AFTER", size=10, weight="bold", ha="center", color=ORANGE)


def cartoons(history):
    fig = plt.figure(figsize=(11.2, 3.9), facecolor=PAPER)
    for j, (kind, heading, note) in enumerate(
        [
            (
                "merge",
                "Merge   ·   step 1",
                "The origin stays fixed while its cell grows.",
            ),
            (
                "split",
                "Split   ·   step 82",
                "One outer cell gives two nearby signals.",
            ),
        ]
    ):
        x = 0.03 + 0.50 * j
        fig.text(x, 0.87, heading, size=19, weight="bold", color=INK)
        fig.text(x, 0.77, note, size=12, color=MUTED)
        diagram(fig.add_axes([x, 0.12, 0.44, 0.52]), kind, history)
    fig.text(
        0.03,
        0.042,
        "Labels are signal levels in the stored half of the 1D run. The negative side mirrors these changes.",
        size=11,
        color=MUTED,
    )
    fig.savefig(OUT / "merge-split.png", dpi=170)
    plt.close(fig)


def frame(history, index, stage, latex):
    r = history[index]
    _, title, note, formula = STEPS[stage]
    fig = plt.figure(figsize=(10.8, 5.9), dpi=100, facecolor=PAPER)
    fig.text(
        0.042,
        0.93,
        f"CLASSICAL  1D     /     {stage + 1}  OF  6",
        weight="bold",
        color=PRIMARY,
        size=11,
    )
    fig.text(0.042, 0.847, title, color=INK, weight="bold", size=23)
    fig.text(0.042, 0.782, note, color=MUTED, size=13)
    fig.text(
        0.957,
        0.903,
        f"Step {index}    ·    {r['count']} sites",
        color=MUTED,
        ha="right",
        size=14,
    )
    fig.text(
        0.957,
        0.813,
        f"J = {r['cost']:.9f}",
        color=ORANGE,
        size=21,
        ha="right",
        weight="bold",
    )
    s = np.array(r["sites"])
    c = np.array(r["cuts"])
    mass = np.array(r["weights"])
    a = fig.add_axes([0.068, 0.195, 0.448, 0.492])
    style(a)
    a.set(
        xlim=(-15, 15),
        ylim=(-16, 16),
        xticks=[-12, -6, 0, 6, 12],
        yticks=[-12, -6, 0, 6, 12],
    )
    a.set_xlabel("Input x or observation y", color=MUTED, size=11)
    a.plot([-15, 15], [-15, 15], ls="--", lw=1, color="#8593a2")
    y = np.linspace(-15, 15, 600)
    a.plot(y, posterior(y, s, mass), lw=2.5, color=ORANGE)
    edges = np.clip(np.r_[-16.0, -c[::-1], c, 16.0], -15, 15)
    a.hlines(np.r_[-s[:0:-1], s], edges[:-1], edges[1:], color=PRIMARY, lw=3.2)
    fig.text(0.068, 0.711, "━  Alice sends S", color=PRIMARY, weight="bold", size=12)
    fig.text(0.273, 0.711, "━  Bob estimates S", color=ORANGE, weight="bold", size=12)
    if stage in (1, 2, 3, 4):
        diagram(
            fig.add_axes([0.558, 0.32, 0.41, 0.315]),
            ["", "merge", "move", "tail", "split"][stage],
            history,
        )
        fig.text(
            0.765,
            0.696,
            [
                "",
                "First merge · step 1",
                "Two sites · steps 5 to 20",
                "First new tail · step 21",
                "One split · step 82",
            ][stage],
            color=INK,
            size=13,
            weight="bold",
            ha="center",
        )
    else:
        b = fig.add_axes([0.618, 0.33, 0.323, 0.29])
        style(b)
        b.set(xlim=(0, 362), ylim=(0, 1), xticks=[0, 180, 362], yticks=[0, 0.5, 1])
        b.plot(
            range(index + 1),
            [v["cost"] for v in history[: index + 1]],
            color=PRIMARY,
            lw=2,
        )
        b.scatter(index, r["cost"], s=55, color=ORANGE, clip_on=False, zorder=5)
        fig.text(
            0.62, 0.678, "Cost by accepted step", size=13, weight="bold", color=INK
        )
    fig.text(0.766, 0.193, formula, usetex=latex, ha="center", color=INK, size=19)
    for j, name in enumerate(["Start", "Merge", "Move", "Tails", "Split", "Refine"]):
        x = 0.043 + j * 0.156
        color = PRIMARY if stage == j else "#d4dce5"
        fig.add_artist(
            plt.Line2D(
                [x, x + 0.143], [0.08, 0.08], lw=5, solid_capstyle="round", color=color
            )
        )
        fig.text(
            x,
            0.026,
            name,
            weight="bold",
            color=PRIMARY if j == stage else MUTED,
            size=11,
        )
    fig.canvas.draw()
    img = Image.fromarray(
        np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    ).quantize(colors=160)
    plt.close(fig)
    return img


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latex", action="store_true")
    args = parser.parse_args()
    history = json.loads(Path("runs/precision/k0.20-n360/trace.json").read_text())[
        "history"
    ]
    cartoons(history)
    frames, durations = [], []
    for stage, (indices, title, _, _) in enumerate(STEPS):
        print(f"  {stage + 1}/6   {title}   steps {indices}")
        for i in indices:
            frames.append(frame(history, i, stage, args.latex))
            durations.append(
                2600
                if i in (0, 362)
                else 1450
                if i in (indices[0], indices[-1])
                else 320
            )
    frames[0].save(
        OUT / "particle-flow.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=2,
    )
