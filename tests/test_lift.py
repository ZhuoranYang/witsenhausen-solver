import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from particles.scalar.branches import Branches
from particles.scalar.lift import branch_seeds
from particles.scalar.model import Law

ROOT = Path("runs/lift")


def test_both_topologies():
    sites = np.array([-12.0, -6.1, -5.95, 0.0, 6.05, 12.0])
    native, other = branch_seeds(sites, extent=0)
    assert native.center and not other.center
    assert native.valid() and other.valid()
    assert len(native.s) == 3 and len(other.s) == 2
    extended = branch_seeds(sites)[0]
    assert len(extended.s) > len(native.s)
    assert np.array_equal(extended.s[:3], native.s)
    with pytest.raises(ValueError):
        branch_seeds([1.0, 2.0, 3.0])


def test_tail_underflow_in_short_menu():
    law = Law(np.array([0.0, 6.0, 12.0]), np.array([3.0, 9.0]), True)
    solver = Branches(law.spec(), 0.2)
    with np.errstate(divide="raise", invalid="raise"):
        step, cost, hess = solver.update(solver.initial)
    assert np.isfinite(np.r_[step, cost, hess.ravel()]).all()


def test_archive_accuracy_and_provenance():
    original = json.loads(Path("runs/refined/verification.json").read_text())
    new = json.loads((ROOT / "verification.json").read_text())
    assert new["feed_sha256"] == original["feed_sha256"]
    assert new["evaluator"] == original["evaluator"]
    assert len(new["items"]) == 5
    for a, b in zip(original["items"], new["items"], strict=True):
        assert a["k"] == b["k"] and a["pieces"] == b["pieces"]
        assert abs(a["cost"] - b["cost"]) <= a["error"] + b["error"]
        assert b["rank"] == 1 and b["tied"]
        path = Path(b["file"])
        assert path.parent.parent == ROOT
        assert hashlib.sha256(path.read_bytes()).hexdigest() == b["sha256"]
        data = json.loads((path.parent / "result.json").read_text())
        assert abs(data["score"]["cost"] - b["cost"]) <= b["error"]
        assert len(data["candidates"]) == 2
        assert (
            data["winner"]
            == min(data["candidates"], key=lambda r: r["pilot"]["cost"])["topology"]
        )
        trace = json.loads((path.parent / "particles.json").read_text())
        assert trace[-1]["method"] == "dp" and len(trace[-1]["sites"]) == 110
        assert b["cost"] < trace[-1]["cost"]
        for seed, r in zip(
            branch_seeds(trace[-1]["sites"]), data["candidates"], strict=True
        ):
            assert r["seed"] == seed.spec()


def test_receiver_reversal():
    with (ROOT / "witness.csv").open() as f:
        rows = list(csv.DictReader(f))
    old, cross, new, _ = [(Decimal(r["lower"]), Decimal(r["upper"])) for r in rows]
    assert new[1] < old[0] < cross[0]
    # At 98.97% the switch still loses. At 98.971% it wins.
    assert new[0] + Decimal(".0103") ** 2 * (cross[0] - new[1]) > old[1]
    assert new[1] + Decimal(".01029") ** 2 * (cross[1] - new[0]) < old[0]
    with (ROOT / "transfer.csv").open() as f:
        for r in csv.DictReader(f):
            assert float(r["refit_gain"]) >= 0
            assert float(r["identity_error"]) < 1e-12
            assert float(r["sender_gain"]) + float(r["refit_gain"]) == pytest.approx(
                float(r["total_gain"]), abs=1e-12
            )


def test_cross_with_distinct_support_sizes():
    pytest.importorskip("flint")
    from particles.scalar.verify import gaussian_cross_cost

    alice = dict(sites=[-1.0, 1.0], cuts=[0.0])
    other = dict(sites=[4.0], cuts=[])
    expected = 0.04 * (26 - 10 * np.sqrt(2 / np.pi)) + 17
    assert float(gaussian_cross_cost(alice, other, 0.2)) == pytest.approx(
        expected, abs=1e-13
    )


def test_observation_enclosures():
    pytest.importorskip("flint")
    from particles.scalar.receiver_bounds import compare, observation_bounds
    from particles.scalar.verify import gaussian_refitted_cost

    a = dict(sites=[-2.0, 2.0], cuts=[0.25])
    true = gaussian_refitted_cost(a, 0.2)
    previous = float("inf")
    for low, high in observation_bounds(a, 0.2, [1, 8, 32, 128]):
        assert low < true < high
        assert float(high - low) < previous
        previous = float(high - low)
    assert compare(a, a, 0.2, max_bins=20) == (None, 20)
    policies = {}
    for line in Path("runs/segmentation/pairs.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["k"] == 0.5 and r["cap"] == 28:
            policies[r["method"]] = r
    assert compare(policies["fine-greedy"], policies["fine-dp"], 0.5) == (1, 1024)
