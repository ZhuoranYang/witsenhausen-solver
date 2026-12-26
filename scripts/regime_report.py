"""Tabulate the direct evaluations and plot the two main comparisons from disk."""

import csv
import json
from pathlib import Path
from particles.records.palette import INK, BLUE, ORANGE, PAPER

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

BASE = Path("runs/regimes")
FIG = Path("docs/figures")
DIMS = [1, 2, 3, 4, 5, 8, 16, 32, 64]


def records():
    for d in DIMS:
        folder = BASE / ("scalar" if d == 1 else f"d{d}")
        for file in sorted(folder.glob("*/result.json")):
            r = json.loads(file.read_text())
            method, lin = r["choice"], r["linear"]
            row = dict(
                index=int(file.parent.name),
                d=d,
                k=r["k"],
                sigma=r["sigma"],
                critical=r["critical"],
                linear_region=r["linear_region"],
                gain=lin["a"],
                alternating_gain=r["alternating"]["a"],
                linear=lin["cost"],
                choice=method,
            )
            if d == 1:
                stages = r["stages"]
                best = min(stages.values(), key=lambda a: a["score"]["cost"])["score"]
                risk = lin["cost"] if method == "linear" else best["cost"]
                row.update(
                    cost=risk,
                    scalar_error=best["error_estimate"],
                    test_se=None,
                    raw=stages["atomic"]["score"]["cost"],
                    tangent=stages["tangent"]["score"]["cost"],
                    refit=stages["compressed"]["score"]["cost"],
                    raw_rmse=stages["atomic"]["rmse"],
                    refit_rmse=stages["compressed"]["rmse"],
                    paired_se=None,
                    family="scalar",
                    blocks=1,
                )
            else:
                t = r["test"]
                row.update(
                    cost=t["cost"],
                    scalar_error=None,
                    test_se=t["se"],
                    raw=t["raw"]["mean"][2],
                    tangent=None,
                    refit=t["refit"]["mean"][2],
                    raw_rmse=t["sender_rmse"],
                    refit_rmse=t["sender_rmse"],
                    paired_se=t["paired_se"],
                    family=r["policy"]["family"],
                    blocks=t["blocks"],
                )
            yield dict(
                **row,
                saving=lin["cost"] - row["cost"],
                source=file.relative_to(BASE).as_posix(),
            )


def header(fig, title, subtitle):
    fig.text(0.045, 0.92, title, fontsize=20, fontweight="bold")
    fig.text(0.045, 0.852, subtitle, fontsize=12, color="#526468")


def benchmark(rows):
    fig, ax = plt.subplots(figsize=(12, 5.3))
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.19, top=0.74)
    data = np.array([[r["cost"] for r in rows if r["index"] == i] for i in range(5)])
    cmap = LinearSegmentedColormap.from_list("gain", ["#f1f4f7", "#a8cde4", "#19496e"])
    gains = 100 * (1 - data / data[:, 0, None])
    image = ax.imshow(gains, cmap=cmap, vmin=0, vmax=45, aspect="auto")
    for (i, j), z in np.ndenumerate(data):
        ax.text(
            j,
            i,
            f"{z:.5f}",
            ha="center",
            va="center",
            fontsize=11,
            color="white" if gains[i, j] > 33 else INK,
        )
    ax.set_xticks(range(9), ["1", "2", "3", "4", "5", "8", "16", "32*", "64*"])
    ax.set_yticks(range(5), [f"k = {k / 10:.1f}" for k in range(1, 6)])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    for j in range(1, 9):
        ax.axvline(j - 0.5, color=PAPER, lw=4 if j in (1, 7) else 1.5)
    for i in range(1, 5):
        ax.axhline(i - 0.5, color=PAPER, lw=2)
    header(
        fig,
        "How much does joint control save?",
        "Cost per coordinate by dimension at σ = 5. Darker cells show a larger reduction from the scalar cost in that row.",
    )
    fig.text(
        0.045,
        0.09,
        "* 32D and 64D repeat the same 16D policy. Small changes reflect integration noise.",
        fontsize=11,
    )
    fig.text(
        0.045,
        0.038,
        "The scalar column uses the fixed search budget. Larger scalar exports are evaluated separately.",
        fontsize=10,
    )
    bar = fig.colorbar(
        image,
        cax=fig.add_axes([0.747, 0.094, 0.21, 0.023]),
        orientation="horizontal",
        ticks=[0, 15, 30, 45],
    )
    bar.ax.set_xticklabels(["0%", "15%", "30%", "45%"])
    bar.ax.tick_params(length=0, labelsize=9)
    bar.outline.set_visible(False)
    bar.ax.set_title("Saving relative to 1D", size=10, pad=4)
    fig.savefig(FIG / "benchmark.png", dpi=175)
    plt.close(fig)


def recovery(rows):
    fig, ax = plt.subplots(figsize=(12, 6.4))
    fig.subplots_adjust(left=0.18, right=0.94, bottom=0.19, top=0.75)
    items = sorted(
        [r for r in rows if r["linear_region"] and r["d"] == 1],
        key=lambda r: (r["sigma"], r["k"]),
    )
    labels = []
    for j, r in enumerate(items):
        k = "k*" if r["k"] == r["critical"] else f"{r['k']:g}"
        labels.append(f"σ = {r['sigma']:g}     k = {k}")
        a, b = r["raw_rmse"], r["refit_rmse"]
        ax.plot([a, b], [j, j], lw=2, color="#bcc7c3")
        ax.scatter(
            [a],
            [j],
            s=58,
            color=ORANGE,
            marker="D",
            zorder=3,
            label="Atomic" if j == 0 else None,
        )
        ax.scatter(
            [b],
            [j],
            s=58,
            color=BLUE,
            zorder=3,
            label="Compressed affine" if j == 0 else None,
        )
    ax.set_xscale("log")
    ax.set_yticks(range(len(items)), labels)
    ax.invert_yaxis()
    ax.tick_params(length=0, pad=9)
    ax.grid(axis="x", color="#e4e2dc")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0, 1.13))
    header(
        fig,
        "How close is Alice to linear before selection?",
        "Scalar root mean square error relative to the optimal linear map. Moving left means closer agreement.",
    )
    fig.text(
        0.045,
        0.048,
        "Each row is one setting. k* denotes the critical price for that σ. Choosing the explicit linear map gives zero error.",
        fontsize=11,
    )
    fig.savefig(FIG / "recovery.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    rows = list(records())
    with (BASE / "results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update(
        {
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.facecolor": PAPER,
            "figure.facecolor": PAPER,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
        }
    )
    FIG.mkdir(exist_ok=True, parents=True)
    benchmark(rows)
    recovery(rows)
