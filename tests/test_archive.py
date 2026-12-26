"""Check the objective paths against the independently stored policy records."""

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from particles.records.history import History
from particles.scalar.adapt import solve
from particles.scalar.model import Model


def read(file):
    return json.loads(file.read_text())


def paths(folder):
    groups = {}
    with (folder / "steps.csv").open() as file:
        for row in csv.DictReader(file):
            series = groups.setdefault(row["series"], [])
            assert len(series) == int(row["step"])
            value = float(row["objective"])
            assert np.isfinite(value)
            if row["movement"]:
                assert (
                    abs(float(row["movement"]) + float(row["estimation"]) - value)
                    < 1e-12
                )
            if row["details"]:
                json.loads(row["details"])
            series.append(value)
    return groups


def test_catalog_coverage():
    indexed = set()
    for page in [Path("particles/README.md"), *Path("runs").rglob("README.md")]:
        if "local" in page.parts:
            continue
        for name in re.findall(r"\]\(([^)#]+)", page.read_text()):
            target = page.parent / name
            assert target.exists(), target
            if target.name == "steps.csv":
                indexed.add(target.resolve())
    files = {
        p.resolve() for p in Path("runs").rglob("steps.csv") if "local" not in p.parts
    }
    assert indexed == files
    for f in files:
        assert f.with_name("objective.png").read_bytes().startswith(b"\x89PNG")
        assert paths(f.parent)


def test_history_does_not_require_site_snapshots(tmp_path):
    log = History()
    _, _, trace = solve(Model(), 36, True)
    _, _, empty = solve(Model(), 36, True, trace=False, observe=log.scalar)
    log.write(tmp_path)
    assert empty == []
    assert paths(tmp_path)["center"] == [r["cost"] for r in trace]
    assert [r["action"] for r in log.rows] == [r["operation"] for r in trace]


def test_precision_paths():
    base = Path("runs/precision")
    replicas = read(base / "reproduction.json")["replicas"]
    assert len(replicas) == 92
    for name, checksum in replicas.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == checksum
    for f in base.glob("k*/summary.json"):
        r = read(f)
        groups = paths(f.parent)
        assert [groups[key][-1] for key in ("center", "jump")] == r["alternatives"]
        trace = f.with_name("trace.json")
        if trace.exists():
            assert groups["center" if r["center"] else "jump"] == [
                row["cost"] for row in read(trace)["history"]
            ]
    for f in base.glob("k*/compression.json"):
        (path,) = paths(f.parent).values()
        assert path[-1] == read(f)["history"][-1]["cost"]
    for label, src in [("control", "controls"), ("ablation", "ablation")]:
        for i, r in enumerate(read(base / (src + ".json"))):
            path = paths(base / f"{label}-{i}")["center"]
            assert len(path) == sum(r["operations"].values())
            assert abs(path[-1] - r["cost"]) < 1e-11
    assert paths(base / "scale")["center"][-1] == read(base / "scale.json")[-1]["cost"]


def test_sweep_separates_training_and_integration():
    results = list(Path("runs/regimes").glob("*/*/result.json"))
    assert len(results) == 207
    for f in results:
        r = read(f)
        groups = paths(f.parent)
        if "test" not in r:
            assert set(groups) == {"center", "jump"}
            assert (
                abs(
                    min(v[-1] for v in groups.values())
                    - r["stages"]["atomic"]["score"]["cost"]
                )
                < 1e-10
            )
            continue
        if r["test"]["d"] > 16:
            assert set(groups) == {"test/raw", "test/refit"}
        else:
            assert groups["search"] == [t[-1] for t in r["search"]]
            for key in ("raw", "refit"):
                assert groups["validation/" + key] == [
                    t[-1] for t in r["validation"][key]["samples"]
                ]
        for key in ("raw", "refit"):
            assert groups["test/" + key] == [t[-1] for t in r["test"][key]["samples"]]
