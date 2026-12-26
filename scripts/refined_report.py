"""Render the independent scalar export checks from the saved precision runs."""

import json

from particles.experiments.precision import FILE, OUT
from particles.records.charts import plot


def report():
    lines = [
        "# High-precision scalar exports",
        "",
        "[How the refinement works](../../docs/blind.md#refining-the-five-scalar-controllers) · [Run archive](../README.md) · [Reference verification](verification.json)",
        "",
        "All five settings use σ = 5 and admit a strict improvement over linear control. Costs here use the local fine grid. The verification file stores the separate reference scores and tie decisions.",
        "",
        "| k | Pieces | Local J | Grid difference | Controller | History | Objective |",
        "|---:|---:|---:|---:|---|---|---|",
    ]
    for f in sorted(OUT.glob("k*/result.json")):
        r = json.loads(f.read_text())
        key = f.parent.name
        data = json.loads((f.parent / FILE).read_text())
        k = data["setting"]["k"]
        pieces = 2 * r["budget"] - int(data["controller"]["intercepts"][0] == 0)
        c = r["score"]["cost"]
        plot(
            f.parent,
            f"Scalar refinement   /   k = {k:g}   ·   σ = 5",
            f"{r['branches']} positive-side branches    ·    {pieces:,} pieces    ·    fine-grid J = {c:.15f}",
            kind="blind",
        )
        lines.append(
            f"| {k:g} | {pieces:,} | {c:.15f} | {r['score']['grid_difference']:.2e} | [JSON]({key}/{FILE}) | [Steps]({key}/steps.csv) | [Plot]({key}/objective.png) |"
        )
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report()
