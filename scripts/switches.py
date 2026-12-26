"""Illustrate analytically derived indifference sets for two competing actions."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parents[1] / "docs" / "figures"
ink, left, right, accent = "#304644", "#c3d2c9", "#eed9c6", "#95593d"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "font.size": 11})
fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), layout="constrained")
a = axes[0]
a.plot([-2, 0], [0, 0], c="#759486", lw=12)
a.plot([0, 2], [0, 0], c="#d2a17c", lw=12)
a.scatter([0], [0], color=ink, s=66, zorder=3)
a.text(0, 0.27, r"$b=0$", ha="center")
a.text(-1.1, -0.55, "send A", ha="center")
a.text(1.1, -0.55, "send B", ha="center")
a.set_title("1D   /   One threshold", loc="left", weight="bold", color=ink)
a.set_xlabel(r"$x$")
y = np.linspace(-2.2, 2.2, 401)
for ax, curve, title in [
    (axes[1], 0 * y, "2D   /   Two fixed sites"),
    (axes[2], y**2 / 8, "2D   /   Two smooth branches"),
]:
    ax.fill_betweenx(y, -2.2, curve, color=left)
    ax.fill_betweenx(y, curve, 2.2, color=right)
    ax.plot(curve, y, color=ink, linewidth=2.3)
    ax.plot(curve + 0.42, y, color=accent, linewidth=2, ls="--")
    ax.text(-1.1, 0, "A", weight="bold")
    ax.text(1.1, 0, "B", weight="bold")
    ax.set_title(title, loc="left", weight="bold", color=ink)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
for ax in axes:
    ax.set(xlim=(-2.2, 2.2), ylim=(-2.2, 2.2), xticks=[], yticks=[], aspect="equal")
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.suptitle(
    "Where would Alice switch?    /    The dashed curve raises the cost of B.",
    fontsize=14,
    weight="bold",
    color=ink,
)
fig.savefig(out / "switches.png", dpi=165, facecolor="#fcfaf6", bbox_inches="tight")
