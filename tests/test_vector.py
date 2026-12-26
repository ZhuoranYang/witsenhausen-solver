from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest

from particles.scalar.model import Model
from particles.vector.free import (
    assign,
    children,
    decode,
    evaluate,
    noise,
    normal,
    relax,
    risks,
    validate,
)


def test_gradient_at_fixed_mass():
    # Tensor Gauss-Hermite provides a check independent of the training rule.
    points, weights = np.polynomial.hermite_e.hermegauss(48)
    z = np.array(list(product(points, repeat=2)))
    rule = z, np.outer(weights, weights).ravel() / (2 * np.pi)
    mass = np.array([0.3, 0.45, 0.25])
    s = np.array([[-0.7, 0.1], [0.4, 0.7], [0.2, -0.3]])
    _, grad = risks(s, mass, rule)
    for i, j in np.ndindex(s.shape):
        delta = np.zeros_like(s)
        delta[i, j] = 1e-5
        diff = mass @ (
            risks(s + delta, mass, rule)[0] - risks(s - delta, mass, rule)[0]
        )
        assert diff / 2e-5 == pytest.approx(mass[i] * grad[i, j], abs=1e-8)


def test_bisector_offsets_and_posterior():
    a = np.array([[-1.0, 0.0], [1.0, 0.0]])
    x = np.array([[0.4, 1], [0.6, -3]])
    t = np.array([0.0, 2.0])
    np.testing.assert_array_equal(assign(x, a, t), [0, 1])
    np.testing.assert_array_equal(assign(x, a, t + 10), [0, 1])
    np.testing.assert_allclose(
        decode(np.zeros((1, 2)), a, np.array([0.25, 0.75])), [[0.5, 0]]
    )
    model = Model()
    inputs = 5 * normal(2, 9, 17)
    rule = noise(2, 6, 18)
    state = evaluate(model, inputs, rule, a, t)
    u = np.array([0.6, 0.8])
    s, offsets = children(state, 0, u, 0.1)
    pair = np.sum((s - state.means[0]) ** 2, axis=1) + offsets
    assert pair[-2] == pytest.approx(
        pair[-1]
    )  # children are appended after surviving sites
    assert evaluate(model, inputs, rule, s * 0, offsets) is None
    result, path = relax(model, inputs, rule, state, steps=4)
    assert np.all(np.diff([state.cost] + path) < 0)
    assert validate(model, inputs, rule, result)[2] == pytest.approx(result.cost)


@pytest.mark.parametrize("d", [2, 3])
def test_saved_vector_policy(d):
    data = json.loads(
        (Path(__file__).parents[1] / f"runs/vector/d{d}.json").read_text()
    )
    stages = data["stages"]
    assert stages["split"]["count"] == stages["free"]["count"] + 1
    for stage in stages.values():
        np.testing.assert_allclose(np.sum(stage["priors"]), 1.0)
        a = np.array(stage["heldout"])
        assert a.shape == (8, 3)
        np.testing.assert_allclose(a[:, 0] + a[:, 1], a[:, 2])
        np.testing.assert_allclose(a.mean(0), stage["mean"])
        assert stage["se"] == pytest.approx(a[:, 2].std(ddof=1) / np.sqrt(8))
    assert np.all(
        np.diff([stages["seed"]["train"]] + data["moves"] + [stages["split"]["train"]])
        < 0
    )
    assert np.allclose(stages["voronoi"]["offsets"], 0)
    assert np.ptp(stages["free"]["offsets"]) > 0


def test_scalar_controls():
    rows = json.loads(
        (Path(__file__).parents[1] / "runs/precision/controls.json").read_text()
    )
    keys = {(r["adaptive"], r["rebalance"], r["grow_tail"]) for r in rows}
    assert len(keys) == len(rows) == 8
    for r in rows:
        assert r["final"] == 719
        assert r["cost"] == pytest.approx(r["movement"] + r["mse"])
        assert bool(r["operations"].get("tail")) == r["grow_tail"]
