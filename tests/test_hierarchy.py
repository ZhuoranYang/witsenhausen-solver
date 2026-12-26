import json
from pathlib import Path

import numpy as np
import pytest

from particles.vector.hierarchy import HierarchicalPolicy, SLOPES, centers, decode
from particles.vector.law import baseline


def test_shift_factorization():
    p = baseline(16)
    recovered = {
        tuple(np.r_[s ^ a, s ^ b] * 0.5) for s in SLOPES for a in (0, 1) for b in (0, 1)
    }
    assert len(recovered) == 32
    assert recovered == set(map(tuple, p.geometry[1]))


@pytest.mark.parametrize("seed", [267, 301, 607])
def test_two_half_inference(seed):
    p = baseline(16)
    h = HierarchicalPolicy(**p.spec())
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(128, 16)) * np.geomspace(0.2, 30, 128)[:, None]
    np.testing.assert_allclose(h.centers(x), p.centers(x), atol=1e-12)
    np.testing.assert_allclose(h.send(x), p.send(x), atol=1e-12)
    y = p.send(x) + rng.normal(size=x.shape)
    for radius in (1, 3, 5):
        np.testing.assert_allclose(
            h.decode(y, radius), p.decode(y, radius), atol=2e-12, rtol=1e-13
        )
    previous = np.inf
    for b in (1, 2, 4, 8):
        dist = np.sum((x - centers(p, x, b)) ** 2, axis=1)
        assert np.all(dist <= previous + 1e-11)
        previous = dist


def test_boundaries_and_restrictions():
    p = baseline(16)
    units, shifts, _ = p.geometry
    x = units * shifts * 0.5
    # Ties may choose a different minimizer on an exact face.
    np.testing.assert_allclose(
        np.linalg.norm(x - centers(p, x), axis=1),
        np.linalg.norm(x - p.centers(x), axis=1),
    )
    with pytest.raises(ValueError):
        centers(p, x, beam=0)
    with pytest.raises(ValueError):
        decode(baseline(8), x[:, :8])


def test_saved_results():
    log = json.loads(
        (Path(__file__).parents[1] / "runs/law/hierarchy.json").read_text()
    )
    assert max(log["max_error"].values()) < 1e-10
    for row in log["stages"].values():
        data = np.asarray(row["heldout"])
        np.testing.assert_allclose(row["mean"], data.mean(0))
        np.testing.assert_allclose(data[:, 0] + data[:, 1], data[:, 2])
    assert log["stages"]["8"]["mean"][3] == 1
