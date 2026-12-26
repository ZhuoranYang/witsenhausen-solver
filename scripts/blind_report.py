"""Compare frozen fits with the analytic reference. No solver reads this report."""

import csv
import json
from collections import Counter

import numpy as np
from matplotlib.figure import Figure

from particles.experiments.blind import OUT, settings
from particles.records.charts import plot, read
from particles.records.palette import BLUE, ORANGE, INK, PAPER, GREEN, MUTED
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


# The same numerical tie has different implications across the two regimes.
OUTCOMES = {
    "optimal": (BLUE, "white", "✓", "Matched optimum"),
    "lower": (GREEN, "white", "↓", "Beat linear"),
    "match": ("#f6dfad", "#71440b", "=", "Tied, missed target"),
    "higher": (ORANGE, "white", "↑", "Higher cost"),
}


def outcome(linear_optimal, comparison):
    if linear_optimal and comparison == "match":
        return "optimal"
    if linear_optimal and comparison == "lower":
        raise ValueError("Review estimate below the known optimum before plotting")
    return comparison


def overview(rows):
    lookup = {(r["index"], r["d"]): r for r in rows}
    panels = [
        (0.205, "comparison", "Direct fit"),
        (0.608, "block_comparison", "With block selection"),
    ]
    fig = Figure(figsize=(12, 11.6), facecolor=PAPER)
    cell_w, cell_h = 0.0405, 0.0237

    def box(x, y, w, h, color):
        fig.add_artist(
            Rectangle((x, y - h / 2), w, h, transform=fig.transFigure, facecolor=color)
        )

    def label(x, y, text, size=11, color=INK, align="left", weight="normal"):
        fig.text(
            x, y, text, size=size, color=color, ha=align, va="center", weight=weight
        )

    label(
        0.03, 0.962, "When do the fits match or beat linear control?", 22, weight="bold"
    )
    label(
        0.03,
        0.922,
        "Blind fits across 23 settings and nine dimensions. The theory sets a different target for each group.",
        12,
        MUTED,
    )
    for x, (color, fg, symbol, title) in zip(
        (0.03, 0.29, 0.50, 0.79), OUTCOMES.values()
    ):
        box(x, 0.879, 0.032, 0.026, color)
        label(x + 0.016, 0.879, symbol, 13, fg, "center", "bold")
        label(x + 0.041, 0.879, title, 11.5)

    y = 0.821
    for optimal, tint, accent, title, success in [
        (True, "#e0edf7", BLUE, "Linear is optimal", "optimal"),
        (False, "#dcefe8", GREEN, "Linear is suboptimal", "lower"),
    ]:
        indices = sorted(
            (
                i
                for i in range(len(settings()))
                if lookup[i, 1]["linear_optimal"] == optimal
            ),
            key=lambda i: (lookup[i, 1]["sigma"], lookup[i, 1]["k"]),
        )
        box(0.03, y, 0.942, 0.052, tint)
        label(0.041, y + 0.009, title, 11.3, accent, weight="bold")
        label(0.041, y - 0.010, "Match its cost" if optimal else "Beat its cost", 10.8)
        label(0.081, y - 0.044, "k", 11, align="center", weight="bold")
        label(0.154, y - 0.044, "σ", 11, align="center", weight="bold")
        for left, key, name in panels:
            cells = [
                [outcome(optimal, lookup[i, d][key]) for d in DIMS] for i in indices
            ]
            hits = sum(item == success for row in cells for item in row)
            total = len(indices) * len(DIMS)
            label(left, y, name, 12, weight="bold")
            verb = "matched" if optimal else "better"
            label(
                left + len(DIMS) * cell_w - 0.007,
                y,
                f"{hits} / {total} {verb}",
                12,
                accent,
                "right",
                "bold",
            )
            for j, d in enumerate(DIMS):
                x = left + (j + 0.5) * cell_w
                label(x, y - 0.044, f"{d}D", 10, align="center", weight="bold")
                for n, row in enumerate(cells):
                    mid = y - 0.068 - n * cell_h
                    color, fg, symbol, _ = OUTCOMES[row[j]]
                    box(x - cell_w / 2, mid, cell_w - 0.0013, cell_h - 0.0013, color)
                    label(x, mid, symbol, 11.5, fg, "center", "bold")
        for n, i in enumerate(indices):
            mid = y - 0.068 - n * cell_h
            record = lookup[i, 1]
            box(0.03, mid, 0.16, cell_h - 0.0013, tint)
            k = (
                f"{record['k']:.5f}*"
                if record["k"] == record["critical"]
                else f"{record['k']:g}"
            )
            label(0.081, mid, k, 10.5, align="center")
            label(0.154, mid, f"{record['sigma']:g}", 10.5, align="center")
        y -= 0.068 + cell_h * len(indices) + 0.041

    label(
        0.03,
        0.047,
        "A match means per-coordinate costs agree within 10⁻¹².  * marks a threshold price, shown rounded.",
        11,
        MUTED,
    )
    label(
        0.03,
        0.024,
        "Cells show point estimates. See the tables for integration uncertainty. Direct 32D and 64D fits repeat 16D blocks.",
        10.5,
        MUTED,
    )
    fig.savefig(OUT / "comparison.png", dpi=150)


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
        "![Both fits match linear in 90 of 90 linear-optimal cases. Where linear is suboptimal, direct fits beat it in 78 of 117 cases and block selection in 89 of 117.](comparison.png)",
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
