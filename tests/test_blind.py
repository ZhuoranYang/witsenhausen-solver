"""Checks for independent fits, analytic comparisons, and the precision exports."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from particles import regimes
from particles.experiments import blind
from particles.merge import Mix, one_cell, project
from particles.records.history import History
from particles.scalar.branches import Branches, export
from particles.scalar.polish import LocalLines
from particles.scalar.quadrature import ScalarPair
from particles.vector import benchmark


def read(path):
    return json.loads(Path(path).read_text())


def test_free_cell_gradient():
    spec = dict(
        type="odd_piecewise_affine",
        intercepts=[0.05, 2.0],
        slopes=[0.2, 0.3],
        breakpoints=[1.3],
    )
    fit = LocalLines(spec, 0.4, 1.0)
    value, grad = fit.loss(fit.start)
    assert value == pytest.approx(
        ScalarPair(spec, 1.0, 10).score(0.4, 0.125)["cost"], abs=1e-13
    )
    for j in range(len(grad)):
        step = np.eye(len(grad))[j] * 1e-6
        diff = fit.loss(fit.start + step)[0] - fit.loss(fit.start - step)[0]
        assert grad[j] == pytest.approx(diff / 2e-6, abs=1e-8)


def test_training_without_regime_or_gain(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Training called a benchmark helper")

    for name in ["threshold", "best_linear", "alternating", "regime"]:
        monkeypatch.setattr(regimes, name, blocked)
    for name in ["regime", "alternating"]:
        monkeypatch.setattr(benchmark, name, blocked)
    assert len(blind.settings()) == 23
    _, fit = blind.fit_block(2, 2.0, 5.0, 56, History())
    assert fit["mix"]["weight"] == 0
    result = blind.scalar(0.2, 0.25, History())
    assert result["mix"]["weight"] == 0


def test_projection_is_one_step_not_optimal_gain():
    pair = project(0.2, 2.0, 5.3)
    assert one_cell(0.2, 2.0, pair).cost > regimes.best_linear(0.2, 2.0)["cost"] + 0.1
    with pytest.raises(ValueError):
        one_cell(1.0, 1.0, Mix())


def test_frozen_results_and_labels():
    with (blind.OUT / "results.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 207
    assert len({(r["index"], r["d"]) for r in rows}) == 207
    count = 0
    for row in rows:
        result = read(blind.OUT / row["source"] / "result.json")
        k, sigma = blind.settings()[int(row["index"])]
        assert (k, sigma) == (result["k"], result["sigma"])
        assert not {"linear", "critical", "alternating", "linear_region"}.intersection(
            result
        )
        assert result["test"]["cost"] == float(row["cost"])
        assert sum(map(int, row["blocks"].split("+"))) == int(row["d"])
        linear = regimes.best_linear(k, sigma)
        assert float(row["linear"]) == linear["cost"]
        known = k >= regimes.threshold(sigma)
        assert (row["linear_optimal"] == "True") == known
        if known:
            count += 1
            assert result["mix"]["weight"] == 0
            assert abs(result["mix"]["alice"] - linear["a"]) < 2e-14
            if row["d"] == "1":
                spec = result["proposals"]["local"]
                assert ScalarPair(spec, sigma).distance(linear["a"]) < 1.1e-9
        if row["d"] in ("32", "64"):
            source = read(
                blind.OUT / "d16" / f"{int(row['index']):02d}" / "result.json"
            )
            assert (
                result["policy"] == source["policy"] and result["mix"] == source["mix"]
            )
    assert count == 90
    assert sum(r["comparison"] == "higher" for r in rows) == 3
    assert sum(r["block_comparison"] == "lower" for r in rows) == 89


def test_refined_exports_match_evaluator_inputs():
    v = read("runs/refined/verification.json")
    assert len(v["items"]) == 5
    for item in v["items"]:
        path = Path(item["file"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
        spec = read(path)["controller"]
        assert all(np.diff(spec["breakpoints"]) > 0)
        assert (
            2 * len(spec["slopes"]) - int(spec["intercepts"][0] == 0) == item["pieces"]
        )
        assert item["rank"] == 1 and item["tied"]
        assert abs(item["cost"] - item["reference"]) < item["margin"]
        assert (
            abs(item["cost"] - read(path.parent / "result.json")["score"]["cost"])
            < 2e-15
        )


def test_refine_classical_branches():
    spec = read("runs/precision/k0.20-from35999-n72/refined-affine.json")["controller"]
    log = History()
    curves, cost = Branches(spec, 0.2).refine(log)
    assert len(curves) == 6
    assert abs(cost - 0.166922310095541) < 2e-14
    assert len(export(curves, 72)["slopes"]) == 72
    assert json.loads(log.rows[-1]["details"])["residual"] < 1e-9
    with pytest.raises(ValueError):
        export(curves, 2)


def test_chart_targets_depend_on_optimality():
    pytest.importorskip("matplotlib")
    from collections import Counter
    from scripts.blind_report import outcome

    with (blind.OUT / "results.csv").open() as file:
        rows = list(csv.DictReader(file))
    for key, expected in [
        ("comparison", dict(optimal=90, lower=78, match=36, higher=3)),
        ("block_comparison", dict(optimal=90, lower=89, match=28)),
    ]:
        assert (
            Counter(outcome(r["linear_optimal"] == "True", r[key]) for r in rows)
            == expected
        )
    with pytest.raises(ValueError, match="known optimum"):
        outcome(True, "lower")
