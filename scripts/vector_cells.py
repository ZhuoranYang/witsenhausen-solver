"""Plot the actual two-dimensional power cells from the saved policies."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy.spatial.distance import cdist

root = Path(__file__).resolve().parents[1]
stages = json.loads((root / "runs/vector/d2.json").read_text())["stages"]
ink = "#344d4c"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "font.size": 10,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": "#b9c1b9",
    }
)
palette = ListedColormap(
    ["#dfc6bb", "#aec3b6", "#c5c7d7", "#e1d6b8", "#c1d3db", "#d2bfc6"]
)
fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
g = np.linspace(-16, 16, 600)
x, y = np.meshgrid(g, g)
for ax, key, title in zip(
    axes,
    ["seed", "free", "split"],
    ["Triangular seed", "Joint site and offset moves", "One local split"],
):
    a = stages[key]
    sites = np.asarray(a["sites"])
    v = cdist(np.c_[x.ravel(), y.ravel()], sites, "sqeuclidean") + a["offsets"]
    ids = v.argmin(1).reshape(x.shape)
    colors = np.arange(len(sites)) % palette.N
    if key == "split":
        colors[:-2] = (
            np.argmin(cdist(sites[:-2], stages["free"]["sites"]), axis=1) % palette.N
        )
        colors[-2:] = [0, 1]
    ax.imshow(
        colors[ids],
        extent=(-16, 16, -16, 16),
        origin="lower",
        cmap=palette,
        vmin=0,
        vmax=palette.N - 1,
    )
    for i in range(len(sites)):
        ax.contour(x, y, ids == i, levels=[0.5], colors="white", linewidths=0.8)
    ax.scatter(*sites.T, s=19, color=ink, zorder=4)
    if key == "split":
        ax.scatter(*sites[-2:].T, s=24, color="#a44f35", zorder=5)
        inset = ax.inset_axes([0.705, 0.705, 0.27, 0.27])
        inset.scatter(*sites[-2:].T, color="#a44f35", s=18)
        inset.set(xticks=[], yticks=[], xlim=(-0.12, 0.12), ylim=(-0.12, 0.12))
        inset.text(
            0.5, 0.85, "detail", ha="center", transform=inset.transAxes, fontsize=8
        )
        ax.add_patch(
            plt.Circle(sites[-2:].mean(0), 1.6, fill=False, ec="#a44f35", lw=1.4)
        )
    ax.set_title(title, loc="left", weight="bold", color=ink)
    ax.set_xlabel(f"{len(sites)} sites     /     held-out cost {a['mean'][2]:.6f}")
    ax.set(xticks=[-10, 0, 10], yticks=[-10, 0, 10])
fig.suptitle(
    "Alice’s input cells in two dimensions    /    dots mark the signals she sends",
    fontsize=14,
    color=ink,
    weight="bold",
)
fig.savefig(
    root / "docs/figures/vector-cells.png",
    dpi=165,
    bbox_inches="tight",
    facecolor="#fcfaf6",
)
