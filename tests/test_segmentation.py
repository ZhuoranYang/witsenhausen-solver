"""Independent checks of frozen DP, the refitted gradient and the receiver prior."""

from itertools import combinations

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from particles.scalar.joint import _metric, joint_polish
from particles.scalar.response import Bob, Mesh, compress
from particles.scalar.segmentation import allocate, segment
from particles.scalar.transport import Source, partition, power


@pytest.mark.parametrize("seed", range(12))
def test_exhaustive_partitions(seed):
    rng = np.random.default_rng(seed)
    p = Source()
    K = 0.09
    sites = np.sort(rng.uniform(-8, 8, 13))
    # Include inactive rows and occasionally an exactly tied menu.
    risk = rng.random(len(sites)) if seed else 10 - K * sites**2
    mesh = Mesh(*power(p, K, sites, risk), CubicSpline(sites, risk))
    mass, first = p.moments(np.sort(rng.uniform(-10, 10, 7)))
    rows = mass[:, None] * (K * sites**2 + risk) - 2 * K * first[:, None] * sites
    for n in [1, 2, 3, 5, 8, 10]:
        raw, _, loss = segment(mesh, K, n, moments=(mass, first))
        expected = min(
            sum(group.sum(0).min() for group in np.split(rows, cuts))
            for cuts in combinations(range(1, len(rows)), min(n, len(rows)) - 1)
        )
        assert len(raw) <= n
        assert loss == pytest.approx(expected - rows.min(1).sum(), abs=1e-12)
        greedy = compress(mesh, K, n, moments=(mass, first))
        assert loss <= greedy[2] + 1e-12


def test_empirical_mesh_with_empty_cells():
    p = Source(samples=[-8, -8, 1, 2, 4])
    sites = np.arange(-12, 13, dtype=float)
    risk = np.zeros_like(sites)
    mesh = Mesh(*power(p, 1, sites, risk), CubicSpline(sites, risk))
    raw, _, loss = segment(mesh, 1, 2)
    assert np.array_equal(raw, [-8, 2])
    assert loss == pytest.approx(1.0)


def test_full_line_derivatives():
    p = Source()
    z = np.array([-10.0, -6.1, -2.4, 1.2, 5.3, 6.0, 7.1])
    K = 0.04

    def cost(z):
        a = partition(p, K, z[::2], z[1::2])
        return Bob(a).score(a)

    a = partition(p, K, z[::2], z[1::2])
    value, grad, _, _ = _metric(p, K, a)
    assert value == pytest.approx(cost(z), abs=1e-11)
    expected = [(cost(z + d) - cost(z - d)) / 2e-5 for d in 1e-5 * np.eye(len(z))]
    assert np.allclose(grad, expected, rtol=1e-6, atol=1e-9)
    polished = joint_polish(p, K, a)
    assert Bob(polished).score(polished) < value


@pytest.mark.parametrize("method", ["dp", "greedy"])
def test_incumbent_is_eligible(method):
    p = Source()
    a = partition(p, 0.04, [-5, 0, 5], [-3, 3])
    b = allocate(p, 0.2, 7, a, method=method)
    assert len(b.sites) <= 7
    assert Bob(b).score(b) <= Bob(a).score(a)


def test_prior_choice():
    pytest.importorskip("flint")
    from particles.scalar.verify import gaussian_cost, gaussian_refitted_cost

    a = dict(sites=[-2.0, 2.0], cuts=[0.0])
    refit = gaussian_refitted_cost(a, 0.2)
    equal = dict(sites=a["sites"], mass=[0.5, 0.5])
    skew = dict(sites=a["sites"], mass=[0.1, 0.9])
    assert refit.overlaps(gaussian_cost(dict(alice=a, bob=equal), 0.2, bits=192))
    assert refit < gaussian_cost(dict(alice=a, bob=skew), 0.2)


def test_saved_comparisons():
    import csv
    import json
    from pathlib import Path

    root = Path("runs/segmentation")
    with (root / "scores.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 7 * 28
    results = {}
    for row, line in zip(
        rows, (root / "pairs.jsonl").read_text().splitlines(), strict=True
    ):
        policy = json.loads(line)
        k, n, method = policy["k"], policy["cap"], policy["method"]
        assert (k, n, method) == (float(row["k"]), int(row["cap"]), row["method"])
        a = partition(Source(), k * k, policy["sites"], policy["cuts"])
        assert len(a.sites) <= n
        assert Bob(a).score(a) == pytest.approx(float(row["polished"]), abs=1e-12)
        results.setdefault((k, n), {})[method] = row
    for table in results.values():
        for prefix in ("", "fine-"):
            assert (
                float(table[prefix + "dp"]["grouping_loss"])
                <= float(table[prefix + "greedy"]["grouping_loss"]) + 1e-12
            )
    with (root / "audit.csv").open() as fp:
        audit = list(csv.DictReader(fp))
    for row in audit:
        if row["method"] == "start":
            last = float(row["cost"])
        else:
            assert float(row["cost"]) <= last + 1e-13
            last = float(row["cost"])
    assert sum(a["method"] == "dp" for a in audit) == 28


def test_audit_paths_and_intervals():
    import csv
    import json
    from pathlib import Path

    folder = Path("runs/segmentation")
    with (folder / "audit.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["method"] != "start"]
    costs = {}
    for r, line in zip(
        rows, (folder / "audit.jsonl").read_text().splitlines(), strict=True
    ):
        a = json.loads(line)
        k, n, step = a["k"], a["cap"], a["step"]
        assert (k, n, step) == (float(r["k"]), int(r["cap"]), int(r["step"]))
        assert a["method"] == r["method"]
        policy = partition(Source(), k * k, a["sites"], a["cuts"])
        assert len(policy.sites) <= n
        cost = Bob(policy).score(policy)
        assert cost == pytest.approx(float(r["cost"]), abs=1e-12)
        costs[k, n, step] = cost
    with (folder / "audit_intervals.csv").open() as f:
        checks = list(csv.DictReader(f))
    assert len(checks) == 11
    for r in checks:
        key = float(r["k"]), int(r["cap"]), int(r["step"])
        assert float(r["lower"]) - 1e-12 <= costs[key] <= float(r["upper"]) + 1e-12
