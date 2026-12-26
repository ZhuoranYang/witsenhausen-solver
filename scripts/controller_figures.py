"""Plot measured policies, accepted particle states and the separate lattice search."""

import json
from pathlib import Path
from particles.records.palette import (
    INK,
    MUTED as FADE,
    PAPER,
    BLUE,
    ORANGE,
    FIELD as SIGNAL_COLORS,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import LineCollection
import numpy as np

from particles.vector.benchmark import make_policy
from particles.vector.free import assign

OUT = Path("docs/figures")
FIELD = LinearSegmentedColormap.from_list("signal", SIGNAL_COLORS)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.facecolor": "#fffefa",
        "figure.facecolor": PAPER,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": FADE,
        "ytick.color": FADE,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "font.size": 11,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def read(path):
    return json.loads((Path("runs") / path).read_text())


def heading(fig, title, subtitle):
    fig.text(0.035, 0.946, title, weight="bold", size=20)
    fig.text(0.035, 0.898, subtitle, color=FADE, size=12)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=175)
    plt.close(fig)


def plane(d, n=351, z=2):
    t = np.linspace(-12, 12, n)
    values = np.stack(np.meshgrid(t, t), -1).reshape(-1, 2)
    if d == 3:
        values = np.column_stack((values, np.full(len(values), z)))
    return values


def field(ax, values):
    n = round(np.sqrt(len(values)))
    im = ax.imshow(
        values.reshape(n, n),
        origin="lower",
        extent=(-12, 12, -12, 12),
        cmap=FIELD,
        vmin=-15,
        vmax=15,
        interpolation="nearest",
    )
    ax.set(xticks=[-10, 0, 10], yticks=[-10, 0, 10])
    return im


def staircase(ax, edges, intercepts, slopes, limit=12):
    points = np.clip(np.r_[-limit, edges, limit], -limit, limit)
    xy = np.column_stack((points[:-1], points[1:]))
    lines = np.stack(
        (xy, np.asarray(intercepts)[:, None] + xy * np.asarray(slopes)[:, None]), axis=2
    )
    ax.add_collection(
        LineCollection(
            lines[xy[:, 1] > xy[:, 0]], colors=BLUE, linewidths=2.4, capstyle="round"
        )
    )


def controllers():
    from particles.scalar.quadrature import ScalarPair

    f = ScalarPair(
        read("precision/k0.20-from35999-n72/refined-affine.json")["controller"], 5.0
    )
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.6))
    fig.subplots_adjust(
        left=0.09, right=0.97, top=0.81, bottom=0.132, hspace=0.3, wspace=0.22
    )
    heading(
        fig,
        "What Alice sends and what Bob estimates",
        "Classical case    ·    k = 0.2, σ = 5    ·    Each panel shows the first output coordinate.",
    )
    for j, name in enumerate(
        [
            "1D   /   143 affine pieces",
            "2D   /   Triangular lattice",
            "3D   /   Checkerboard slice",
        ]
    ):
        axes[0, j].set_title(name, pad=13, fontsize=12)
    for i, (label, letter) in enumerate(
        [("Alice sends S₁", "x"), ("Bob estimates S₁", "y")]
    ):
        ax = axes[i, 0]
        ax.set_box_aspect(1)
        ax.set(
            xlim=(-12, 12),
            ylim=(-15, 15),
            xticks=[-10, 0, 10],
            yticks=[-12, -6, 0, 6, 12],
        )
        ax.set_ylabel(label, labelpad=8, weight="bold")
        ax.grid(color="#e8e7de")
        ax.plot([-12, 12], [-12, 12], ls="--", color="#74889a", lw=1.3)
        if i == 0:
            staircase(
                ax,
                np.r_[-f.cuts[::-1], 0, f.cuts],
                np.r_[-f.a[::-1], f.a],
                np.r_[f.b[::-1], f.b],
            )
        else:
            y = np.linspace(-12, 12, 1801)
            ax.plot(y, f.decode(y), color=ORANGE, lw=2.5)
        ax.set_xlabel("State x" if not i else "Observation y", labelpad=2)
        for d in [2, 3]:
            fit = read(f"regimes/d{d}/01/result.json")
            assert fit["choice"] == "raw"
            p = make_policy(fit["policy"])
            data = plane(d)
            ax = axes[i, d - 1]
            signal = p.send(data) if not i else p.decode(data)
            im = field(ax, signal[:, 0])
            ax.set(xlabel=letter + "₁", ylabel=letter + "₂")
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.487, 0.035, 0.42, 0.017]),
        orientation="horizontal",
        ticks=[-15, -10, -5, 0, 5, 10, 15],
    )
    bar.outline.set_visible(False)
    fig.text(
        0.054,
        0.042,
        "3D slices fix x₃ or y₃ at 2. The dashed line is identity.",
        fontsize=10,
        color=FADE,
    )
    save(fig, "controllers")


def map_key(fig, image, bottom):
    bar = fig.colorbar(
        image,
        cax=fig.add_axes([0.12, bottom, 0.25, 0.013]),
        orientation="horizontal",
        ticks=[-15, 0, 15],
    )
    bar.ax.tick_params(labelsize=9, pad=2)
    bar.outline.set_visible(False)
    fig.text(0.045, bottom + 0.002, "Output S₁", size=10, weight="bold")


def progression():
    fig, axes = plt.subplots(3, 4, figsize=(12.6, 10))
    fig.subplots_adjust(
        left=0.092, right=0.965, top=0.813, bottom=0.126, wspace=0.24, hspace=0.51
    )
    heading(
        fig,
        "How the particles move",
        "Successive accepted states of three finite alphabets. The curves at right include every accepted update.",
    )
    for j, label in enumerate(
        ["Initial map", "After adjustment", "Final map", "Training cost"]
    ):
        fig.text(axes[0, j].get_position().x0, 0.848, label, weight="bold", size=13)
    for d, indices in [(1, [0, 5, 362]), (2, [0, 1, 10]), (3, [0, 1, 15])]:
        hist = read(
            "precision/k0.20-n360/trace.json" if d == 1 else f"vector/path{d}.json"
        )["history"]
        assert indices[-1] == len(hist) - 1
        for j, t in enumerate(indices):
            a = axes[d - 1, j]
            row = hist[t]
            count = row.get("count", len(row["sites"]))
            if d == 1:
                s = np.array(row["sites"])
                cuts = np.array(row["cuts"])
                assert s[0] == 0
                levels = np.r_[-s[:0:-1], s]
                staircase(a, np.r_[-cuts[::-1], cuts], levels, np.zeros(len(levels)))
                a.plot([-12, 12], [-12, 12], ls="--", lw=1, color="#b0bcb5")
                a.set(
                    xlim=(-12, 12),
                    ylim=(-15, 15),
                    xticks=[-10, 0, 10],
                    yticks=[-10, 0, 10],
                )
                a.set_box_aspect(1)
            else:
                x = plane(d, 251, z=0)
                sites = np.array(row["sites"])
                ids = assign(x, sites, row["offsets"])
                image = field(a, sites[ids, 0])
                # Mark cell boundaries by differences of labels, even for nearly equal outputs.
                ids = ids.reshape(251, 251)
                boundary = np.zeros_like(ids)
                boundary[:, 1:] |= ids[:, 1:] != ids[:, :-1]
                boundary[1:] |= ids[1:] != ids[:-1]
                v, u = np.where(boundary)
                a.scatter(
                    u * 24 / 250 - 12, v * 24 / 250 - 12, s=1, c=INK, alpha=0.5, lw=0
                )
                if j == 2:
                    a.add_patch(
                        plt.Circle(
                            (0, 0), 0.9, edgecolor=ORANGE, facecolor="none", lw=1.9
                        )
                    )
            if j == 0:
                a.set_ylabel(
                    ["1D   /   S against x", "2D   /   x₂", "3D   /   x₂"][d - 1],
                    weight="bold",
                )
            a.set_xlabel(f"Step {t}   ·   {count} sites", size=10)
        a = axes[d - 1, 3]
        costs = np.array([r["cost"] for r in hist])
        x = np.arange(len(costs))
        a.plot(x, costs, color=BLUE, lw=2.2)
        a.scatter(indices, costs[indices], color=ORANGE, s=36, zorder=4)
        if d == 1:
            a.set_xscale("symlog", linthresh=5)
            a.set_xticks([0, 5, 40, 362], labels=["0", "5", "40", "362"])
        else:
            a.set_xticks([0, 5, 10] if d == 2 else [0, 5, 10, 15])
        a.grid(axis="y", color="#e1e6df")
        a.set_ylim(costs[-1] - 0.1 * np.ptp(costs), costs[0] + 0.1 * np.ptp(costs))
        a.text(
            0.94,
            0.82,
            f"{costs[-1]:.6f}",
            ha="right",
            color=ORANGE,
            transform=a.transAxes,
            weight="bold",
            size=12,
        )
        a.text(
            0.94,
            0.71,
            "final cost",
            ha="right",
            color=FADE,
            transform=a.transAxes,
            size=10,
        )
        a.set_xlabel("Accepted step", size=10)
    map_key(fig, image, 0.032)
    fig.text(
        0.405,
        0.031,
        "Dots mark the displayed steps. Rings mark split cells. In 3D, x₃ = 0.\nThe dashed line shows identity. The 1D time axis compresses after step 5.",
        color=FADE,
        fontsize=10.5,
    )
    save(fig, "particle-paths")


def structured():
    fig, axes = plt.subplots(2, 4, figsize=(12.6, 7.2))
    fig.subplots_adjust(
        left=0.085, right=0.97, top=0.775, bottom=0.171, wspace=0.26, hspace=0.38
    )
    heading(
        fig,
        "Which lattice spacing works best?",
        "The first seven trials vary spacing. The last eight probe the gain and local slope around the best candidate.",
    )
    for j, label in enumerate(
        ["Trial 1", "Trial 2", "Trial 4   ·   selected", "Training cost"]
    ):
        fig.text(axes[0, j].get_position().x0, 0.817, label, weight="bold", size=13)
    for i, d in enumerate([2, 3]):
        fit = read(f"regimes/d{d}/01/result.json")
        rows = np.array(fit["search"])
        assert np.argmin(rows[:, -1]) == 3
        for j, t in enumerate([0, 1, 3]):
            a = axes[i, j]
            spacing, gain, slope, _ = rows[t]
            p = make_policy(
                dict(fit["policy"], spacing=spacing, gain=gain, slope=slope)
            )
            image = field(a, p.send(plane(d, 251))[:, 0])
            if j == 0:
                a.set_ylabel(f"{d}D   /   x₂", weight="bold")
            a.set_xlabel(f"Spacing {spacing:.3f}")
        costs = rows[:, -1]
        a = axes[i, 3]
        x = np.arange(1, len(costs) + 1)
        a.axvspan(7.5, 15.5, color="#e5eef5")
        a.plot(x, costs, "o", color="#607a93", markersize=5)
        a.step(x, np.minimum.accumulate(costs), where="post", lw=2, color=BLUE)
        a.scatter([4], [costs[3]], color=ORANGE, marker="D", s=45, zorder=4)
        a.set(xticks=[1, 4, 7, 11, 15], xlabel="Trial")
        a.set_ylim(costs.min() - 0.01, 0.25)
        a.grid(axis="y", color="#dfe3de")
    map_key(fig, image, 0.048)
    fig.text(
        0.404,
        0.046,
        "Dots mark trials and the diamond marks the winner. The step line tracks\nthe best cost. Shading marks local tuning. In 3D, x₃ = 2.",
        fontsize=10.5,
        color=FADE,
    )
    save(fig, "lattice-paths")


if __name__ == "__main__":
    controllers()
    progression()
    structured()
