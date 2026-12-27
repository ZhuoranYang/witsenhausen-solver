"""Check continuum identities with independent formulas and replay the free-site runs."""

import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.integrate import quad

from particles.scalar.bounds import (
    binary_floor,
    bounded_radius,
    gaussian_floor,
    transfer,
)
from particles.scalar.free import Source, fit
from particles.scalar.model import phi
from particles.scalar.response import Bob, response
from particles.scalar.transport import partition, power


def test_power_cells_skip_and_handle_ties():
    x = np.array([-4.0, 0, 0, 3])
    source = Source(samples=x)
    sites = np.array([-2.0, 0, 2])
    cells, prices = power(source, 1.0, sites, np.array([0.0, 100.0, 0.0]))
    np.testing.assert_array_equal(cells.send(x), [-2, -2, -2, 2])
    np.testing.assert_allclose(cells.mass, [0.75, 0.25])
    assert cells.movement + cells.mass @ prices == pytest.approx(
        np.mean((x - cells.send(x)) ** 2)
    )
    assert Source(samples=[0]).gaussian_distance(3.0) == pytest.approx(3.0)
    assert Source(samples=[-1, 1]).gaussian_distance(1.0) ** 2 == pytest.approx(
        2 - 2 * np.sqrt(2 / np.pi)
    )


def test_frozen_bracket_for_known_continuous_response():
    # Constant Bob, exact minimizer s=Kx/(1+K).
    for p in (Source(), Source(samples=[-1, -0.6, 0.0, 2.0, 2.0])):
        bob = Bob(partition(p, 0.04, [0.0], []))
        exact = 0.04 / 1.04 * p.second
        fine = response(p, 0.04, bob, 0.01)
        assert fine.lower <= exact + 1e-10 and fine.upper >= exact - 1e-10
        assert fine.upper - exact <= 1.04 * 0.01**2 / 4 + 1e-10


def test_binary_cost_and_floor():
    d, k = 3.0, 0.2
    lower = binary_floor(k, d)
    p = Source(samples=[-d / 2, d / 2])
    for t in [0.02, 1, 4, 7]:
        a = partition(p, k * k, [-t / 2, t / 2], [0])
        integral = quad(lambda z: phi(z) / np.cosh(t * z / 2), -11, 11, epsabs=1e-13)[0]
        exact = (k * k * (t - d) ** 2 + t * t * np.exp(-t * t / 8) * integral) / 4
        assert Bob(a).score(a) == pytest.approx(exact, abs=1e-10)
        assert lower <= exact
    assert 0.09 < gaussian_floor(0.2, 5) < 0.10
    z = np.linspace(-9, 9, 501)
    for d in (1, 3, 6):
        used = (np.minimum(phi(z), phi(z - d)) + np.minimum(phi(z), phi(z + d))) / (
            1 + np.exp(-(d**2))
        )
        assert np.all(used <= phi(z) + 1e-13)
        assert 4 * ndtr(-d / 2) / (1 + np.exp(-(d**2))) <= 1


def test_off_grid_deployment_and_learning():
    x = np.random.default_rng(9).normal(-1, 2, 200)
    q = Source(samples=x)
    result = fit(q, budget=7, rounds=2, step=0.01)
    alice, train = result.deploy(q)
    assert len(alice.sites) <= 7
    assert np.max(abs(alice.sites / 0.01 - np.round(alice.sites / 0.01))) > 0.001
    assert train <= result.rounds[-1].after + 1e-10
    for sigma in (1.0, 2.0, 5.0):
        deployed, cost = result.deploy(Source(sigma))
        assert cost == pytest.approx(result.bob.score(deployed), abs=1e-10)
        assert cost <= transfer(train, 0.2, q.gaussian_distance(sigma)) + 1e-10
    assert bounded_radius(10000, 3) < bounded_radius(100, 3)
    with pytest.raises(ValueError):
        fit(q, budget=0)
    with pytest.raises(ValueError):
        Source(samples=[])


def test_replay_free_study():
    folder = Path("runs/free")
    with (folder / "summary.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 52
    with (folder / "trace.jsonl").open() as file:
        for row, line in zip(rows, file, strict=True):
            path = json.loads(line)
            assert int(row["run"]) == path["run"]
            K = float(row["k"]) ** 2
            p = Source()
            for r in path["rounds"]:
                assert r["after"] <= r["before"]
                assert r["refit_gain"] >= -1e-10
                assert r["before"] - r["after"] == pytest.approx(
                    r["frozen_gain"] + r["refit_gain"], abs=1e-11
                )
                assert r["response_lower"] <= r["response_upper"] + 1e-10
                assert (
                    r["after"] <= r["response_lower"] + r["compression_excess"] + 1e-9
                )
                assert (
                    r["compression_excess"]
                    <= r["merge_loss"]
                    + r["response_upper"]
                    - r["response_lower"]
                    + 1e-9
                )
            alice = partition(p, K, **path["alice"])
            assert len(alice.sites) <= int(row["budget"])
            # Evaluate the saved decoder on a finer observation grid.
            y = np.arange(alice.sites[0] - 12, alice.sites[-1] + 12, 0.02)
            s = np.array(path["bob"]["sites"])
            joint = phi(y[:, None] - s) * path["bob"]["mass"]
            h = (joint @ s) / joint.sum(1)
            scores = 0.02 * np.sum(
                phi(y[:, None] - alice.sites) * (h[:, None] - alice.sites) ** 2, axis=0
            )
            assert alice.movement + alice.mass @ scores == pytest.approx(
                float(row["population"]), abs=1e-10
            )
            assert (
                float(row["global_floor"])
                <= float(row["population"])
                <= float(row["ceiling"]) + 1e-10
            )


def test_walkthrough():
    blocks = re.findall(
        r"```python\n(.*?)\n```", Path("docs/free.md").read_text(), re.S
    )
    assert len(blocks) >= 2
    namespace = {}
    for block in blocks:
        exec(block, namespace)


def test_one_site_empirical_optimum():
    p = Source(samples=[1.0, 2.0, 3.0])
    result = fit(p, budget=1, rounds=1, step=0.02)
    a, j = result.deploy(p)
    assert j == pytest.approx(0.04 * 2 / 3, abs=1e-13)
    assert a.sites[0] == pytest.approx(2.0)
