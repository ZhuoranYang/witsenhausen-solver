from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest

from particles.vector.structured import Policy, posterior, quantize, merge
from particles.experiments.planar import product_reference
from particles.vector.blocks import repeated, standard

ROOT = Path(__file__).resolve().parents[1] / "runs" / "structured"


@pytest.mark.parametrize(
    "d,family", [(1, "Z"), (2, "A2"), (3, "D"), (4, "D"), (5, "D"), (8, "E8")]
)
def test_lattice_vs_enumeration(d, family):
    p = Policy(d, family, 7.0, 0.995, 0.035, 3.0)
    unit, shifts, check = p.geometry
    radius = 1 if d == 8 else 2
    x = np.random.default_rng(921).normal(0, 6, (3, d))
    delta = np.array(list(product(range(-radius, radius + 1), repeat=d)))
    for y in x:
        candidates = []
        for offset in shifts:
            pts = delta + np.rint(y / unit - offset)
            if check:
                pts = pts[pts.sum(1) % 2 == 0]
            candidates.extend((pts + offset) * unit)
        candidates = np.array(candidates)
        dist = ((candidates - y) ** 2).sum(1)
        np.testing.assert_allclose(p.centers(y[None])[0], candidates[np.argmin(dist)])
        mean = np.average(candidates, axis=0, weights=np.exp(-0.5 * dist))
        np.testing.assert_allclose(
            posterior(y[None], 1.0, *p.geometry, radius=radius)[0], mean, atol=1e-12
        )
    np.testing.assert_allclose(p.decode(-x), -p.decode(x), atol=1e-12)


def test_ward_and_refit():
    x = np.random.default_rng(4).normal(size=(4096, 4))
    dense = quantize(x, 27)
    merged = merge(x, dense, 9)
    refit = quantize(x, 9, initial=merged)

    def error(lv):
        assert np.all(np.diff(lv) > 0)
        np.testing.assert_allclose(lv, -lv[::-1])
        return np.mean(np.min((x[..., None] - lv) ** 2, axis=2))

    assert len(refit) == len(merged) == 9
    assert error(dense) < error(refit) <= error(merged)


def test_planar_reference():
    assert product_reference()[2] == pytest.approx(0.21243324566762087, abs=1e-12)


def test_block_average():
    p = Policy(2, "A2", 7.0, 0.995, 0.035, 3.0)
    x, z, w = standard(6, 9, 4)
    avg = np.mean(
        [repeated(p, (x[:, i : i + 2], z[:, i : i + 2], w)) for i in range(0, 6, 2)], 0
    )
    np.testing.assert_allclose(avg, repeated(p, (x, z, w)))
    with pytest.raises(ValueError):
        repeated(p, standard(3, 9, 4))


@pytest.mark.parametrize("d", [1, 2, 3, 4, 5, 8])
def test_replay_policy(d):
    data = json.loads((ROOT / f"d{d}.json").read_text())
    from particles.vector.sweep import score, draws

    stage = data["stages"]["affine"]
    p = Policy(**stage["policy"])
    assert data["grid"][0][0] < p.spacing < data["grid"][-1][0]
    np.testing.assert_allclose(
        stage["heldout"][0],
        score(p, draws(d, data["power"], 5000 + 100 * d)),
        atol=1e-12,
    )
    for stage in data["stages"].values():
        v = np.array(stage["heldout"])
        np.testing.assert_allclose(v.mean(0), stage["mean"])
        np.testing.assert_allclose(v[:, 0] + v[:, 1], v[:, 2])
        assert stage["se"] == pytest.approx(v[:, 2].std(ddof=1) / np.sqrt(len(v)))


def test_rm16_shifts_and_symmetry():
    p = Policy(16, "RM16", 9.6, 0.995, 0.035, 2.25)
    unit, shifts, _ = p.geometry
    assert len(np.unique(shifts, axis=0)) == 32
    assert np.count_nonzero(np.sum(shifts, axis=1) == 4) == 30
    x = np.random.default_rng(828).normal(0, 5, (32, 16))
    np.testing.assert_allclose(p.centers(shifts * unit), shifts * unit)
    np.testing.assert_allclose(p.decode(-x), -p.decode(x), atol=1e-12)
    np.testing.assert_allclose(p.decode(x), p.decode(x, radius=6), atol=1e-12)
    offset = shifts[3] * unit
    np.testing.assert_allclose(p.centers(x + offset), p.centers(x) + offset, atol=1e-12)


def test_saved_block_evaluations():
    for key in ["audit", "cosets"]:
        data = json.loads((ROOT / f"{key}.json").read_text())
        rows = (
            [s for d in data for s in d["stages"].values()]
            if key == "audit"
            else [data[k] for k in ("d16", "d32", "tilted")]
        )
        for row in rows:
            a = np.asarray(row["heldout"])
            assert a.shape == (12, 3)
            np.testing.assert_allclose(row["mean"], a.mean(0))
            assert row["se"] == pytest.approx(a[:, 2].std(ddof=1) / np.sqrt(12))
        if key == "cosets":
            p = Policy(**data["policy"])
            np.testing.assert_allclose(
                data["d16"]["heldout"][0],
                repeated(p, standard(16, 14, 10600)),
                atol=1e-12,
            )
