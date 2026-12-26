import json
from pathlib import Path
import numpy as np
import pytest
from scipy.optimize import check_grad

from particles.vector.structured import Policy
from particles.vector.law import (
    Cloud,
    baseline,
    certificate,
    coefficients,
    decode,
    fit_sender,
    radial_limit,
    send,
)
from particles.vector.codebooks import Book, periodic, policy, objective

ROOT = Path(__file__).resolve().parents[1]


def test_likelihood_and_gradient():
    p = baseline(3)
    cloud = Cloud.sample(p, 10, 49)
    a = np.array([0.001, 0.002, -0.001, 0.0002])
    b = cloud.fit_bob(a)
    fun = cloud.objective(b)
    value, grad = fun(a)
    assert value == pytest.approx(cloud.score(a, b)[2])
    for j in range(4):
        v = np.eye(4)[j] * 1e-6
        assert grad[j] == pytest.approx(
            (fun(a + v)[0] - fun(a - v)[0]) / 2e-6, abs=1e-8
        )
    s = send(p, cloud.q + cloud.u, a)
    y = cloud.h + cloud.e + cloud.z
    ratio = np.exp(0.5 * np.sum(cloud.z**2 - (y - s) ** 2, 1))
    loss = cloud.w * ratio * np.mean((s - decode(p, y, b)) ** 2, axis=1)
    assert loss.mean() == pytest.approx(cloud.score(a, b)[1])
    assert value <= cloud.score(a, np.zeros(5))[2] + 1e-12
    learned = fit_sender(cloud, 5, np.zeros(5))
    assert min(certificate(p, learned)) >= 0
    assert (
        cloud.score(learned, np.zeros(5))[2] <= cloud.score(np.zeros(4), np.zeros(5))[2]
    )


def test_periodic_and_proxy_gradient():
    p = baseline(4)
    rng = np.random.default_rng(321)
    x = rng.normal(0, 5, (100, 4))
    offsets = rng.normal(0, 2, (6, 4))
    unit = p.spacing / np.sqrt(2)
    q = policy(p, offsets).centers(x)
    residual, _ = periodic(x, offsets, unit)
    np.testing.assert_allclose(q - x, residual, atol=1e-13)

    def f(a):
        v, g = objective(x, a.reshape(offsets.shape), unit, 0.35)
        return v, g.ravel()

    err = check_grad(
        lambda z: f(z)[0], lambda z: f(z)[1], offsets.ravel(), epsilon=1e-7
    )
    assert err < 1e-6


@pytest.mark.parametrize("d", [2, 3, 4, 5, 8, 16])
def test_certified_maps(d):
    log = json.loads((ROOT / f"runs/law/d{d}.json").read_text())
    p = Policy(**log["policy"])
    rng = np.random.default_rng(78)
    x = rng.normal(0, 5, (400, d))
    t = np.mean((x - p.centers(x)) ** 2, axis=1) / p.variance
    assert t.max() <= radial_limit(p)
    for key, row in log["stages"].items():
        a = row["delta"]
        bound = certificate(p, a)
        assert min(bound) > 0
        np.testing.assert_allclose(row["certificate"], bound)
        c, poly = coefficients(p, a)
        slope = np.polynomial.polynomial.polyval(t, poly)
        assert np.all((slope >= 0) & (slope <= c))
        if key == "baseline":
            np.testing.assert_allclose(p.send(x), send(p, x, a))
        if key.startswith("both"):
            assert (
                row["train"][2] <= log["stages"]["alice" + key[-1]]["train"][2] + 1e-12
            )


def test_codebook_exports():
    log = json.loads((ROOT / "runs/law/books.json").read_text())
    from particles.vector.cosets import tilted
    from particles.vector.sweep import score

    for name, row in log["stages"].items():
        p = Book(**row["policy"])
        assert len(p.shifts) == (64 if name == "double" else 32)
        np.testing.assert_allclose(row["heldout"][0], score(p, tilted(12, 44000)))


def test_binary_expansion_and_merge():
    from particles.vector.orbits import expand, merge

    shifts, gaps = expand(16, 64)
    assert gaps[1] == 16 and min(gaps[2:32]) == 8 and max(gaps[32:]) == 6
    kept, groups = merge(shifts, 8)
    np.testing.assert_array_equal(kept, shifts[:32])
    assert set(map(tuple, kept)) == set(map(tuple, baseline(16).geometry[1]))
    assert np.all(np.count_nonzero(kept[groups] != shifts, axis=1) < 8)
    log = json.loads((ROOT / "runs/law/orbits.json").read_text())
    assert log["selected"] == min(log["validation"], key=log["validation"].get)
    for stage in log["stages"].values():
        np.testing.assert_allclose(np.mean(stage["heldout"], 0), stage["mean"])
