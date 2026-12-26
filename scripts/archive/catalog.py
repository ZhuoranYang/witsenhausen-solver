"""Turn experiment outputs into linked tables, one row per path."""

import json
import os
from pathlib import Path

from particles.records.charts import plot
from particles.records.history import History


def load(file):
    return json.loads(file.read_text())


class Page:
    def __init__(self, folder, title, intro):
        self.folder = folder
        self.lines = [
            f"# {title}",
            "",
            "[Run archive](../README.md) · [Solver guide](../../docs/algorithm.md)",
            "",
            intro,
        ]
        self.count = 0

    def section(self, label, description):
        self.lines.extend(
            [
                "",
                f"## {label}",
                "",
                description,
                "",
                "| Run | Record | History | Objective |",
                "|---|---|---|---|",
            ]
        )

    def add(self, label, source, folder):
        data = os.path.relpath(source, self.folder)
        local = os.path.relpath(folder, self.folder)
        self.lines.append(
            f"| {label} | [Data]({data}) | [Steps]({local}/steps.csv) | [Plot]({local}/objective.png) |"
        )
        self.count += 1

    def write(self):
        (self.folder / "README.md").write_text("\n".join(self.lines) + "\n")
        print(self.folder, self.count, flush=True)


def scalar_chart(folder, title, caption):
    plot(folder, title, caption, kind="descent")


def precision():
    base = Path("runs/precision")
    page = Page(
        base,
        "Scalar precision",
        "Every search uses σ = 5. Each CSV includes every accepted change, even when the console skips moves. The right panel measures progress relative to the best value on that same path. It is **not a bound on suboptimality**.",
    )
    page.section(
        "Adaptive search",
        "The budget counts nonnegative sites. Each folder contains the atomic and tangent controllers and their shared search. The 360-site folders also include full snapshots of the selected start.",
    )
    for f in sorted(
        base.glob("k*/summary.json"), key=lambda f: (load(f)["k"], load(f)["half"])
    ):
        r = load(f)
        name = f"k = {r['k']:g} · budget {r['half']:,}"
        scalar_chart(
            f.parent,
            "Scalar search   /   " + name,
            f"Selected {'center' if r['center'] else 'jump'}    ·    {r['count']:,} sites    ·    direct atomic J = {r['cost']:.15f}",
        )
        page.add(name, f, f.parent)
    page.section(
        "Compression",
        "The path starts after the initial compression. It follows the flat controller through accepted resplits, redistribution and relaxation. Affine exports use a separate least-squares proxy. Their coefficients share the same folder. See the [rescored exports](reproduction.json).",
    )
    for f in sorted(base.glob("k*/compression.json")):
        r = load(f)
        name = f"{f.parent.name.split('-')[0]} · {r['source']:,} → {r['count']:,} sites"
        scalar_chart(
            f.parent,
            "Flat compression   /   " + name,
            f"Direct flat J = {r['cost']:.15f}    ·    separate affine fit excluded",
        )
        page.add(name, f, f.parent)
    page.section(
        "Ablations and scale",
        "The index is the zero-based position in the linked data. The scaling run grows one path to over one million sites.",
    )
    for group, source in [
        ("ablation", "ablation"),
        ("control", "controls"),
        ("scale", "scale"),
    ]:
        f = base / (source + ".json")
        rows = load(f)
        for i, r in enumerate(rows):
            if group == "scale" and i != len(rows) - 1:
                continue
            key = f"{group}-{i}" if group != "scale" else group
            description = ", ".join(
                k.replace("_", " ") + " " + ("on" if v else "off")
                for k, v in r.items()
                if isinstance(v, bool)
            )
            scalar_chart(
                base / key,
                "Scalar experiment   /   " + key,
                description or f"Final size {r['count']:,} sites",
            )
            page.add(f"{key} · {description or 'increasing budget'}", f, base / key)
    page.write()


def vector_chart(folder, r):
    log = History()
    d = r["test"]["d"]
    reused = d != r["d"]
    if not reused:
        for a, g, b, cost in r["search"]:
            log.add("search", "trial", cost, spacing=a, gain=g, slope=b)
    for phase in ["test"] if reused else ["validation", "test"]:
        for decoder in ("raw", "refit"):
            for move, mse, cost in r[phase][decoder]["samples"]:
                log.add(
                    f"{phase}/{decoder}",
                    "scramble",
                    cost,
                    movement=move,
                    estimation=mse,
                )
    log.write(folder)
    selected = r["choice"]
    note = "Repeated 16D blocks" if reused else "Independent test"
    plot(
        folder,
        f"{d}D   /   k = {r['k']:g}   ·   σ = {r['sigma']:g}",
        f"{note}    ·    selected {selected}    ·    J = {r['test']['cost']:.9f}    ·    integration SE = {r['test']['se']:.2g}",
        kind="evaluation" if reused else "search",
        keys=("search",),
        reference=r["linear"]["cost"] if selected == "linear" else None,
    )


def sweep():
    base = Path("runs/regimes")
    page = Page(
        base,
        "Direct evaluations",
        "[All 207 estimates](results.csv) · [Block compositions](composition/README.md)\n\nSelect a dimension, then a setting. The raw data record includes the final choice, the linear comparator and the inputs to the comparison.\n\n"
        + " · ".join(f"[{d}D](#{d}d)" for d in [1, 2, 3, 4, 5, 8, 16, 32, 64]),
    )
    for d in [1, 2, 3, 4, 5, 8, 16, 32, 64]:
        description = "Training trials and independent test batches. The CSV also includes every validation batch."
        if d == 1:
            description = "Both atomic starts, followed by a separate comparison of exports with the linear rule in the data file."
        if d > 16:
            description = "The 16D search supplies the policy. Both panels show independent evaluation in the larger dimension."
        page.section(f"{d}D", description)
        for f in sorted(
            (base / ("scalar" if d == 1 else f"d{d}")).glob("*/result.json")
        ):
            r = load(f)
            name = f"{f.parent.name} · k = {r['k']:g}, σ = {r['sigma']:g}"
            if d == 1:
                choice = r["choice"]
                cost = (
                    r["linear"]["cost"]
                    if choice == "linear"
                    else r["stages"][choice]["score"]["cost"]
                )
                scalar_chart(
                    f.parent,
                    "Atomic search   /   " + name,
                    f"After rescoring    ·    selected {choice}    ·    J = {cost:.12f}",
                )
            else:
                vector_chart(f.parent, r)
                cost = r["test"]["cost"]
            page.add(f"{name} · {r['choice']} {cost:.8f}", f, f.parent)
    page.write()
