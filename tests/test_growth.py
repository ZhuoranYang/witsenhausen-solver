"""Replay adaptive decisions, independent scores and the interval checker."""

import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np
import pytest

from particles.scalar.growth import grow
from particles.scalar.transport import Source, partition
from particles.scalar.model import phi


def test_target_and_limit():
    with pytest.raises(ValueError):
        list(grow(Source(), tolerance=0))
    ready = list(grow(Source(), tolerance=10, limit=8, rounds=1, step=0.02))
    assert len(ready) == 1 and ready[0].status == "target"
    forced = list(grow(Source(), tolerance=1e-9, limit=8, rounds=1, step=0.02))
    assert [r.cap for r in forced] == [7, 8]
    assert forced[-1].status == "limit"
    assert forced[-1].cost <= forced[0].cost
    assert forced[-1].costs["keep"] == forced[0].cost


def test_archived_decisions():
    count = 0
    for folder in Path("runs/growth").glob("k*"):
        with (folder / "stages.csv").open() as f:
            stages = list(csv.DictReader(f))
        prev = None
        for r in stages:
            count += 1
            n = int(r["cap"])
            stage = json.loads((folder / f"cap-{n}.json").read_text())
            cost = stage["cost"]
            assert stage["used"] == len(stage["alice"]["sites"]) <= n
            assert stage["previous"] == prev
            assert cost == min(
                v
                for v in (prev, stage["restart"], stage["continuation"])
                if v is not None
            )
            assert 0 <= stage["gap_low"] <= stage["gap_high"]
            assert (stage["status"] == "target") == (
                stage["gap_high"] <= stage["tolerance"]
            )
            prev = cost
            alice = partition(Source(), stage["k"] ** 2, **stage["alice"])
            # Reintegrate the saved decoder on a finer grid, with its own prior.
            bob = stage["bob"]
            s = np.array(bob["sites"])
            y = np.arange(alice.sites[0] - 11, alice.sites[-1] + 11, 0.02)
            value = alice.movement
            for start in range(0, len(y), 256):
                block = y[start : start + 256, None]
                weights = phi(block - s) * bob["mass"]
                h = (weights @ s) / weights.sum(1)
                value += 0.02 * np.sum(
                    phi(block - alice.sites)
                    * (h[:, None] - alice.sites) ** 2
                    * alice.mass
                )
            assert value == pytest.approx(cost, abs=1e-10)
        assert stages[-1]["status"] == "target"
    assert count == 29


def test_competition_transcript():
    with Path("runs/free/trace.jsonl").open() as f:
        for line in f:
            run = json.loads(line)
            for r in run["rounds"]:
                scored = {
                    p["name"]: p["refitted"]
                    for p in r["proposals"]
                    if p["refitted"] is not None
                }
                assert r["after"] == min(scored.values()) == scored[r["action"]]
                assert r["merges"] >= 0
                assert (
                    min(r["raw_cost"], r["polished_cost"])
                    == r["proposals"][1]["frozen"]
                )


def test_interval_procedure():
    pytest.importorskip("flint")
    from particles.scalar.verify import gaussian_cost, endpoints

    constant = dict(alice=dict(sites=[0.0], cuts=[]), bob=dict(sites=[0.0], mass=[1.0]))
    low, high = endpoints(gaussian_cost(constant, 0.2))
    assert low <= 1 <= high
    # Use a mismatched prior so a hidden refit would fail this comparison.
    binary = dict(
        alice=dict(sites=[-2.0, 2.0], cuts=[0.0]),
        bob=dict(sites=[-2.0, 2.0], mass=[0.9, 0.1]),
    )
    v = gaussian_cost(binary, 0.2)
    assert v.overlaps(gaussian_cost(binary, 0.2, bits=208))
    from scipy.integrate import quad

    def squared(y):
        h = 2 * np.tanh(2 * y - np.log(3))
        return 0.5 * (phi(y + 2) * (h + 2) ** 2 + phi(y - 2) * (h - 2) ** 2)

    expected = (
        0.04 * (25 + 4 - 20 * np.sqrt(2 / np.pi))
        + quad(squared, -16, 16, epsabs=1e-13, epsrel=1e-13)[0]
    )
    assert abs(float(v) - expected) < 1e-12
    with Path("runs/free/trace.jsonl").open() as f:
        row = json.loads(f.readlines()[7])
    with Path("runs/free/intervals.csv").open() as f:
        checks = list(csv.DictReader(f))
    assert len(checks) == 53
    lo, hi = endpoints(gaussian_cost(row, 0.2, bits=192))
    assert (lo, hi) == tuple(
        Decimal(checks[7][k]) for k in ("cost_lower", "cost_upper")
    )
    assert Decimal(checks[27]["cost_upper"]) < lo
