import csv
import json
from collections import Counter

import numpy as np
import pytest

from particles.vector.benchmark import OUT, evaluate, fit_vector
from particles.vector.compose import Team, archived, partition, scalar_record
from particles.scalar.model import Model, posterior
from particles.regimes import best_linear, cases, linear_pair, threshold


def test_global_linear_search():
    r = best_linear(0.2, 5)
    assert r["cost"] == pytest.approx(0.96)
    low, middle, high = r["stationary"]
    assert low < middle < high
    assert linear_pair(0.2, 5, low)["cost"] == pytest.approx(
        linear_pair(0.2, 5, high)["cost"]
    )
    assert linear_pair(0.2, 5, middle)["cost"] > 0.96
    with pytest.raises(ValueError):
        best_linear(0, 1)


def test_threshold_and_vector_margin():
    assert threshold(0.5) == 0
    assert threshold(5) == pytest.approx(1.98019239497577)
    for k, sigma in cases():
        b = best_linear(k, sigma)["bob"]
        margin = k * k + (1 - b) ** 2 - (1 + np.sqrt(b)) ** 2
        if k == threshold(sigma):
            assert abs(margin) < 1e-13
        else:
            assert (margin > 0) == (k > threshold(sigma))


def test_direct_grid_and_selection():
    with (OUT / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 207
    assert Counter(int(r["d"]) for r in rows) == {
        d: 23 for d in (1, 2, 3, 4, 5, 8, 16, 32, 64)
    }
    for r in rows:
        fit = json.loads((OUT / r["source"]).read_text())
        assert (fit["k"], fit["sigma"]) == cases()[int(r["index"])]
        assert fit["choice"] == r["choice"]
        if fit["linear_region"]:
            assert fit["choice"] == "linear"
            assert abs(fit["alternating"]["a"] - fit["linear"]["a"]) < 1e-12
        if "test" in fit:
            assert fit["test"]["d"] == int(r["d"])
            assert fit["test"]["cost"] == float(r["cost"])
    assert sum(float(r["saving"]) > 0 for r in rows) == 78
    assert sum(r["linear_region"] == "True" for r in rows) == 90


def test_refit_replay_and_repeated_blocks():
    old = archived(1)[2]
    fitted = fit_vector(2, 0.2, 5, old["seed"])
    assert fitted["choice"] == old["choice"]
    actual = evaluate(fitted, 2)
    assert actual["cost"] == pytest.approx(old["test"]["cost"], abs=1e-10)
    repeated = json.loads((OUT / "d32/01/result.json").read_text())
    assert repeated["policy"] == archived(1)[16]["policy"]
    assert repeated["test"]["blocks"] == 2
    assert (
        repeated["test"]["raw"]["samples"] != archived(1)[16]["test"]["raw"]["samples"]
    )


def test_partition_and_unseen_test_scores():
    assert sorted(partition({1: 1.0, 2: 0.2, 3: 0.15}, 4)) == [2, 2]
    records = archived(19)
    for fit in records.values():
        del fit["test"]
    assert Team(16, 0.2, 2, records).blocks == [2, 4, 5, 5]
    team = Team(16, 0.2, 2, records, scalar_record(19))
    assert team.blocks == [1, 5, 5, 5]
    x = np.random.default_rng(2).normal(size=(128, 16))
    assert np.allclose(team.send(-x), -team.send(x))
    assert np.allclose(team.decode(-x), -team.decode(x))
    with pytest.raises(ValueError):
        team.send(x[:, :5])
    with pytest.raises(ValueError):
        Team(16, 0.2, 2, records, scalar_record(1))


def test_atomic_decoder_matches_direct_sums_and_handles_extreme_inputs():
    t = Team(7, 0.2, 1, archived(16), scalar_record(16))
    assert t.blocks == [1] * 7
    q = t.single.law
    w, _ = Model(0.2, 1).moments(q.cuts)
    y = np.linspace(-6, 6, 7000)
    assert np.allclose(t.decode(y.reshape(-1, 7)).ravel(), posterior(y, q.s, w))
    assert np.isfinite(t.decode(np.full((10, 7), 1e5))).all()


def test_composed_archive():
    runs = json.loads((OUT / "composition.json").read_text())
    assert len(runs) == 23 * 63
    assert all(sum(r["blocks"]) == r["d"] for r in runs)
    assert sum(r["cost"] < r["without_atomic"]["cost"] - 1e-12 for r in runs) == 172
    linear = Team(11, 2, 5, archived(11), scalar_record(11))
    x = np.ones((2, 11))
    np.testing.assert_allclose(linear.send(x), linear.linear["a"] * x)
    np.testing.assert_allclose(linear.decode(x), linear.linear["bob"] * x)
