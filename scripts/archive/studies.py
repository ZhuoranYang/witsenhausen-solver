"""Read the recorded design studies. Preserve their different objective functions."""

from collections import defaultdict
from pathlib import Path

from particles.records.charts import plot
from particles.records.history import History

from .catalog import Page, load


def heldout(log, stages):
    for name, row in stages.items():
        for move, mse, cost, *_ in row["heldout"]:
            log.add("test/" + name, "batch", cost, movement=move, estimation=mse)


def grid(log, record):
    for spacing, cost in record.get("grid", []):
        log.add("search", "spacing", cost, spacing=spacing)
    for gain, slope, cost in record.get("tuning", []):
        log.add("search", "tune", cost, gain=gain, slope=slope)


def pilots():
    base = Path("runs/vector")
    page = Page(
        base,
        "Free particles and independent checks",
        "The 2D and 3D free-site pilots compare moving cell walls with holding them fixed. The Gaussian checks evaluate different controllers from the structured sweep.",
    )
    page.section(
        "Free sites",
        "The data link opens the snapshots. The step log also includes the spacing grid, fixed-wall control and all independent batches.",
    )
    for d in (2, 3):
        f = base / f"path{d}.json"
        folder = base / f"d{d}"
        r = load(base / f"d{d}.json")
        log = History()
        grid(log, r)
        log.add("fixed walls", "seed", r["stages"]["seed"]["train"])
        for cost in r["plain_moves"]:
            log.add("fixed walls", "move", cost)
        for row in load(f)["history"]:
            log.add(
                "free walls",
                row["operation"],
                row["cost"],
                movement=row["movement"],
                estimation=row["estimation"],
                sites=len(row["sites"]),
            )
        heldout(log, r["stages"])
        log.write(folder)
        plot(
            folder,
            f"{d}D free particles",
            "Shared seed    ·    training paths on the left    ·    eight held-out batches per policy",
            kind="pilot",
            keys=("free walls", "fixed walls"),
        )
        page.add(f"[{d}D policies](d{d}.json)", f, folder)
    page.section(
        "Independent checks",
        "Each policy is frozen. The two samplers use different batch counts.",
    )
    f = base / "gaussian-check.json"
    for r in load(f):
        folder = base / f"check-d{r['d']}-k{r['k']:g}"
        log = History()
        for name, trial in [("Gaussian", r), ("Sobol", r["fresh_sobol"])]:
            for val in trial["samples"]:
                log.add("test/" + name, "batch", val)
        log.write(folder)
        title = f"{r['d']}D · k = {r['k']:g}"
        plot(
            folder,
            "Independent check   /   " + title,
            "Frozen structured controller    ·    fresh Gaussian and Sobol batches",
            kind="evaluation",
        )
        page.add(title, f, folder)
    page.write()


def structured():
    base = Path("runs/structured")
    page = Page(
        base,
        "Lattices and planar experiments",
        "Spacing and local parameter trials are distinct from the independent evaluation of the fitted policies. The CSV includes both.",
    )
    page.section(
        "Lattice fits",
        "The local tuning rows record the tested gain and slope. The last three designs compare different ways to use blocks.",
    )
    f = base / "cosets.json"
    c = load(f)
    jobs = [(p, p.stem, load(p)) for p in sorted(base.glob("d*.json"))]
    jobs.append(
        (f, "cosets", dict(c, stages={k: c[k] for k in ["d16", "d32", "tilted"]}))
    )
    audit = base / "audit.json"
    jobs.extend((audit, f"audit-d{r['d']}", r) for r in load(audit))
    for source, key, r in jobs:
        log = History()
        grid(log, r)
        heldout(log, r["stages"])
        folder = base / key
        log.write(folder)
        fit = bool(r["grid"])
        plot(
            folder,
            "Structured policies   /   " + key,
            "Spacing and gain–slope trials    ·    fresh batches per policy"
            if fit
            else "Frozen affine policy    ·    independent batches",
            kind="search" if fit else "evaluation",
            keys=("search",),
        )
        page.add(key, source, folder)
    page.section(
        "Planar initializations",
        "Each curve begins with its own constellation and moves sites and walls together.",
    )
    source = base / "planar.json"
    for key, r in load(source).items():
        if key == "zhu_product":
            continue
        log = History()
        log.add(key, "seed", r["train_start"])
        for value in r["moves"]:
            log.add(key, "move", value)
        heldout(log, {key: r})
        folder = base / key
        log.write(folder)
        plot(
            folder,
            "Planar pilot   /   " + key,
            "Free sites and offsets    ·    eight held-out batches",
            kind="pilot",
            keys=(key,),
        )
        page.add(key, source, folder)
    page.write()


def learning():
    base = Path("runs/law")
    page = Page(
        base,
        "Learned policies",
        "The training traces include optimizer evaluations, including line searches. Codebook objectives are surrogates. Only the held-out panels report the corresponding estimated control cost.",
    )
    page.section(
        "Transport, codebooks and hierarchy",
        "The path log separates each fit and its evaluation batches. The hierarchy comparison evaluates frozen policies.",
    )
    for f in sorted(base.glob("*.json")):
        r = load(f)
        log = History()
        keys = []
        grid(log, r)
        for degree, trials in r.get("trials", {}).items():
            name = "degree " + degree
            keys.append(name)
            for *coeffs, cost in trials:
                log.add(name, "trial", cost, coefficients=coeffs)
        for name, train in r.get("training", {"orbit": r.get("optimizer")}).items():
            if train:
                keys.append(name)
                for val in train["values"]:
                    log.add(name, "surrogate", val)
        for name, score in r.get("validation", {}).items():
            log.add("validation", name, score)
        for name, stage in r["stages"].items():
            if "train" in stage:
                move, mse, cost = stage["train"]
                log.add("fitted", name, cost, movement=move, estimation=mse)
        heldout(log, r["stages"])
        folder = f.with_suffix("")
        log.write(folder)
        surrogate = f.stem in ("books", "orbits")
        plot(
            folder,
            "Policy learning   /   " + f.stem,
            "Training evaluations    ·    independent batches per fitted policy"
            if keys
            else "Hierarchical decoding    ·    independent batches per policy",
            kind="search" if keys else "evaluation",
            keys=keys,
            metric="Surrogate loss" if surrogate else "Training objective  J",
        )
        page.add(f.stem, f, folder)
    page.write()


def compositions():
    base = Path("runs/regimes")
    f = base / "composition.json"
    cases = defaultdict(list)
    for row in load(f):
        cases[row["index"]].append(row)
    page = Page(
        base / "composition",
        "Mixed blocks",
        "Each point combines already fitted blocks. The horizontal axis is dimension. These are derived estimates, not independent retraining runs.",
    )
    page.lines[2] = (
        "[Run archive](../../README.md) · [Direct evaluations](../README.md)"
    )
    page.section(
        "Block selection",
        "The baseline excludes atomic scalar blocks. A negative reduction means a higher cost on the test data.",
    )
    for index, rows in cases.items():
        log = History()
        for r in rows:
            for label, record in [("mixed", r), ("baseline", r["without_atomic"])]:
                log.add(
                    label,
                    "compose",
                    record["cost"],
                    d=r["d"],
                    blocks=record["blocks"],
                    se=record["se"],
                )
            log.add(
                "reduction",
                "difference",
                r["without_atomic"]["cost"] - r["cost"],
                d=r["d"],
            )
        folder = page.folder / f"{index:02d}"
        log.write(folder)
        name = f"{index:02d} · k = {r['k']:g}, σ = {r['sigma']:g}"
        plot(
            folder,
            "Block composition   /   " + name,
            "Validation selects blocks    ·    cost per coordinate for dimensions 2 through 64",
            kind="blocks",
        )
        page.add(name, f, folder)
    f = base / "check_composition.json"
    r = load(f)
    log = History()
    for a, b, gain in r["samples"]:
        log.add("test/baseline", "batch", a)
        log.add("test/mixed", "batch", b)
        log.add("difference", "paired", gain)
    folder = page.folder / "check"
    log.write(folder)
    plot(
        folder,
        "Independent block check",
        "Paired batches    ·    with and without the atomic scalar option",
        kind="evaluation",
    )
    page.add("Independent check", f, folder)
    page.write()
