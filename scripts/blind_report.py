"""Compare frozen fits with the analytic reference. No solver reads this report."""

import csv
import json
from collections import Counter

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from particles.experiments.blind import OUT, settings
from particles.records.charts import plot, read
from particles.records.palette import BLUE, ORANGE, INK, PAPER
from matplotlib.patches import Rectangle
from particles.regimes import regime
from particles.scalar.quadrature import ScalarPair
from particles.vector.compose import partition

DIMS = [1, 2, 3, 4, 5, 8, 16, 32, 64]


def assess(delta):
    return "lower" if delta < -1e-12 else "higher" if delta > 1e-12 else "match"


def compare(i, k, sigma, charts):
    records = {}
    prices = {}
    for d in DIMS:
        folder = OUT / f"d{d}" / f"{i:02d}"
        r = json.loads((folder / "result.json").read_text())
        assert (k, sigma, d) == (r["k"], r["sigma"], r["d"])
        records[d] = r
        if d <= 16:
            final = read(folder)["merge"][-1]
            prices[d] = (
                float(final["objective"]) + json.loads(final["details"])["allowance"]
            )
    # Use only stored validation or integration criteria to assign block widths.
    blocks = {d: sorted(partition(prices, d)) for d in DIMS}
    ref = regime(k, sigma)
    best = ref["linear"]
    for d, r in records.items():
        t = r["test"]
        single = r["mix"]["weight"] == 0
        model = (
            "one cell"
            if single
            else "partial"
            if r["mix"]["weight"] < 1
            else r["seed_policy"]
        )
        scalar = d == 1
        pre = (
            r["scores"][r["seed_policy"]]["cost"]
            if scalar
            else r["seed_test"]["mean"][2]
        )
        delta = t["cost"] - best["cost"]
        samples = np.zeros(8)
        for width, count in Counter(blocks[d]).items():
            trial = records[width]["test"]
            batch = (
                np.array(trial["samples"])[:, 2]
                if "samples" in trial
                else trial["cost"]
            )
            samples += width * count * batch / d
        row = dict(
            index=i,
            k=k,
            sigma=sigma,
            d=d,
            critical=ref["critical"],
            linear_optimal=ref["linear_region"],
            linear=best["cost"],
            pre_merge=pre,
            method=model,
            cost=t["cost"],
            delta=delta,
            integration_se=t.get("se"),
            grid_difference=t.get("mesh_difference"),
            comparison=assess(delta),
            blocks="+".join(map(str, blocks[d])),
            block_cost=float(samples.mean()),
            block_se=float(samples.std(ddof=1) / np.sqrt(8)),
            block_comparison=assess(samples.mean() - best["cost"]),
            linear_gain=best["a"],
            learned_gain=r["mix"]["alice"] if single else None,
            local_cost=r["scores"]["local"]["cost"] if scalar else None,
            local_rmse=ScalarPair(r["proposals"]["local"], sigma).distance(best["a"])
            if scalar
            else None,
            source=f"d{d}/{i:02d}",
        )
        if charts:
            title = f"{d}D   /   k = {k:.9g}   ·   σ = {sigma:g}"
            label = (
                "linear optimal"
                if ref["linear_region"]
                else "nonlinear improvement known"
            )
            caption = f"{label}    ·    {model}    ·    J = {t['cost']:.10f}    ·    linear = {best['cost']:.10f}"
            plot(OUT / row["source"], title, caption, kind="blind")
        yield row


def overview(rows):
    fig = Figure(figsize=(11, 9.7), facecolor=PAPER)
    fig.text(
        0.045,
        0.946,
        "How does the fit compare with linear control?",
        color=INK,
        size=20,
        weight="bold",
    )
    key_items = [
        (BLUE, "white", "↓", "Lower cost"),
        ("#e3e8ed", "#526479", "=", "Match within 10⁻¹²"),
        (ORANGE, "white", "↑", "Higher cost"),
    ]
    for x, (color, fg, symbol, label) in zip((0.045, 0.32, 0.67), key_items):
        fig.add_artist(
            Rectangle(
                (x, 0.884), 0.038, 0.031, transform=fig.transFigure, facecolor=color
            )
        )
        fig.text(
            x + 0.019,
            0.9,
            symbol,
            size=14,
            ha="center",
            va="center",
            weight="bold",
            color=fg,
        )
        fig.text(x + 0.049, 0.9, label, size=12, va="center", color=INK)
    lookup = {(r["index"], r["d"]): r for r in rows}
    order = sorted(
        range(len(settings())),
        key=lambda i: (
            not lookup[i, 1]["linear_optimal"],
            lookup[i, 1]["sigma"],
            lookup[i, 1]["k"],
        ),
    )
    labels = [f"{lookup[i, 1]['k']:.6g}   /   {lookup[i, 1]['sigma']:g}" for i in order]
    for left, key, title in [
        (0.22, "comparison", "Direct fit"),
        (0.62, "block_comparison", "With block selection"),
    ]:
        ax = fig.add_axes([left, 0.09, 0.35, 0.725])
        m = np.array(
            [
                [{"lower": 0, "match": 1, "higher": 2}[lookup[i, d][key]] for d in DIMS]
                for i in order
            ]
        )
        ax.imshow(
            m,
            cmap=ListedColormap([item[0] for item in key_items]),
            vmin=0,
            vmax=2,
            aspect="auto",
        )
        for (i, j), v in np.ndenumerate(m):
            _, fg, symbol, _ = key_items[v]
            ax.text(
                j, i, symbol, ha="center", va="center", weight="bold", size=11, color=fg
            )
        ax.set_xticks(range(len(DIMS)), DIMS)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(order)), labels if left < 0.5 else [])
        ax.tick_params(labelsize=10, length=0, colors=INK, pad=6)
        ax.set_title(title + " by dimension", pad=13, color=INK, weight="bold", size=12)
        boundary = sum(lookup[i, 1]["linear_optimal"] for i in order) - 1
        for j in range(len(order) - 1):
            ax.axhline(
                j + 0.5,
                lw=3 if j == boundary else 0.8,
                color=INK if j == boundary else PAPER,
            )
        for j in range(len(DIMS) - 1):
            ax.axvline(j + 0.5, lw=0.8, color=PAPER)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(0.164, 0.842, "k  /  σ", ha="right", size=11, weight="bold", color=INK)
    fig.text(
        0.038,
        0.652,
        "Linear optimal",
        rotation=90,
        ha="center",
        va="center",
        color=INK,
        weight="bold",
        size=12,
    )
    fig.text(
        0.038,
        0.296,
        "Nonlinear improvement known",
        rotation=90,
        ha="center",
        va="center",
        color=INK,
        weight="bold",
        size=12,
    )
    fig.text(
        0.045,
        0.032,
        "Costs per coordinate. The tables give integration uncertainty. Direct fits in 32D and 64D reuse 16D blocks.",
        size=10,
        color=INK,
    )
    fig.savefig(OUT / "comparison.png", dpi=135)


def report(charts=True):
    rows = [
        row
        for i, (k, sigma) in enumerate(settings())
        for row in compare(i, k, sigma, charts)
    ]
    with (OUT / "results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    overview(rows)
    lines = [
        "# Learning without the linear solution",
        "",
        "[Method and interpretation](../../docs/blind.md) · [Full numerical results](results.csv) · [Run archive](../README.md)",
        "",
        "Each row compares per-coordinate costs. **Yes** means linear is globally optimal. **No** means a strictly better nonlinear policy exists. The theorem label and optimal gain enter only after fitting.",
        "",
        " · ".join(f"[{d}D](#{d}d)" for d in DIMS),
        "",
        "![Cost comparisons for every setting](comparison.png)",
        "",
        "The direct columns use the indicated dimension, with repeated 16D controllers at 32D and 64D. The block column permits smaller fitted policies. SE describes integration uncertainty for the direct estimate. A dash denotes quadrature or an analytic evaluation. The CSV adds block widths and SE, scalar grid checks, the pre-merge cost and local-fit errors. Displayed digits identify the numerical output. Differences below the integration uncertainty are unresolved.",
        "",
    ]
    for d in DIMS:
        lines += [
            f"## {d}D",
            "",
            "| k | σ | Linear optimal? | Linear J | Direct J | SE | Fit | Block J | Run |",
            "|---:|---:|:---:|---:|---:|---:|---|---:|---|",
        ]
        for r in rows:
            if r["d"] != d:
                continue
            folder = r["source"]
            se = f"{r['integration_se']:.2e}" if r["integration_se"] else "—"
            price = (
                f"{r['k']:.8g}"
                if r["index"] not in (10, 17)
                else f"{r['k']:.10g} (critical)"
            )
            links = f"[data]({folder}/result.json) [log]({folder}/steps.csv) [plot]({folder}/objective.png)"
            lines.append(
                f"| {price} | {r['sigma']:g} | {'Yes' if r['linear_optimal'] else 'No'} | {r['linear']:.15f} | {r['cost']:.15f} | {se} | {r['method']} | {r['block_cost']:.15f} | {links} |"
            )
        lines.append("")
    (OUT / "README.md").write_text("\n".join(lines))
    print(
        Counter(
            (r["linear_optimal"], r["comparison"], r["block_comparison"]) for r in rows
        )
    )


if __name__ == "__main__":
    report()
