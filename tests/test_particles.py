import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from particles.scalar.model import Law, Model, initial
from particles.scalar.adapt import solve, merges, split
from particles.scalar.energy import check, dense, evaluate, fast
from particles.scalar.move import metric, direction
from particles.scalar.export import tangent


@pytest.mark.parametrize("center", [True, False])
def test_site_and_cut_derivatives(center):
    model = Model()
    state = Law(
        np.array([0.0 if center else 0.72, 2.1, 6.0, 11.0]),
        np.array([1.1, 4.3, 9.0]),
        center,
    )
    e = evaluate(model, state)
    v, d, b = metric(model, state, e)
    step = direction(v, d, b, [])
    assert step @ v < 0
    for i in range(int(center), len(v)):
        delta = 1e-5
        x = np.zeros_like(v)
        x[i] = delta

        def cost(t):
            return evaluate(
                model, Law(state.s + t * x[::2], state.cuts + t * x[1::2], center)
            ).cost

        assert (cost(1) - cost(-1)) / (2 * delta) == pytest.approx(2 * v[i], abs=1e-8)


@pytest.mark.parametrize("center", [True, False])
def test_merge_and_split(center):
    model = Model()
    state = initial(model, center, True)
    e = evaluate(model, state)
    trial, op = list(merges(state, e))[1]
    start = op["start"]
    end = start + op["left"] + op["right"]
    assert op["right"] == op["left"] == 2
    assert trial.valid()
    after = evaluate(model, trial)
    assert after.mass[start] == pytest.approx(e.mass[start:end].sum())
    assert trial.s[start] * after.mass[start] == pytest.approx(
        e.mass[start:end] @ state.s[start:end]
    )
    single = initial(model, center)
    subdivided = split(model, single, evaluate(model, single), 1)
    assert subdivided.valid() and subdivided.count == single.count + 2
    assert evaluate(model, subdivided).mass.sum() == pytest.approx(0.5)


def test_kernel_grid():
    s = np.r_[
        0.0, np.linspace(0.03, 0.19, 50), np.linspace(6.1, 6.3, 20), 12.0, 22.0, 30.0
    ]
    w = np.exp(-s * s / 50)
    w /= 2 * w.sum()
    np.testing.assert_allclose(fast(s, w), dense(s, w, 0.04), atol=1e-11, rtol=1e-11)


def test_solver_no_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = Model()
    s, e, h = solve(m, half=64)
    assert s.valid() and s.count == 127
    assert e.cost < 0.16694
    assert check(m, s)["cost"] == pytest.approx(e.cost, abs=1e-12)
    assert set(["merge", "move", "split", "tail"]) <= {r["operation"] for r in h}
    assert max(np.diff([r["cost"] for r in h])) <= 0
    assert not any(s.spec()["slopes"])
    assert min(tangent(m, s, e)["slopes"]) > 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("center", [True, False])
def test_small_budget(center):
    st, en, h = solve(Model(), 1, center)
    assert len(st.s) == 1 and np.isfinite(en.cost)


def test_saved_scores():
    files = list(Path("runs/precision/scores").glob("*.json"))
    assert files
    for path in files:
        d = json.loads(path.read_text())
        table = Path("runs/precision", Path(d["file"]).stem, d["mode"] + ".json")
        assert hashlib.sha256(table.read_bytes()).hexdigest() == d["sha256"]
        if d["mode"] == "atomic":
            direct = json.loads((table.parent / "summary.json").read_text())["cost"]
            assert abs(direct - d["result"]["cost"]) < 1e-12


def test_saved_traces():
    for file in Path("runs/precision").glob("k*/trace.json"):
        data = json.loads(file.read_text())
        hist = data["history"]
        assert max(np.diff([r["cost"] for r in hist])) <= 0.0
        for r in hist:
            state = Law(np.array(r["sites"]), np.array(r["cuts"]), data["center"])
            assert state.valid() and r["count"] == state.count
            assert sum(r["weights"]) == pytest.approx(0.5)
        assert abs(data["cost"] - hist[-1]["cost"]) < 1e-12


@pytest.mark.parametrize("center", [True, False])
def test_compression(center):
    from particles.scalar.compress import agglomerate, refine

    model = Model()
    st, e, _ = solve(model, 64, center)
    small = agglomerate(model, st, 20)
    assert len(small.s) == 20 and small.valid()
    assert set(small.cuts).issubset(st.cuts)
    assert evaluate(model, small).mass.sum() == pytest.approx(0.5)
    out, final, trace = refine(model, small)
    assert out.valid() and out.count == small.count
    assert all(row["count"] == out.count for row in trace)
    assert final.cost <= evaluate(model, small).cost
    spec = agglomerate(model, st, 20, True, sweeps=3)
    assert len(spec["slopes"]) == 20 and min(spec["slopes"]) > 0
    assert np.min(np.diff(spec["breakpoints"])) > 0
    if center:
        assert spec["intercepts"][0] == 0


def test_classical_budget():
    row = json.loads(
        Path("runs/precision/k0.20-from35999-n360/compression.json").read_text()
    )
    assert row["count"] == 719
    assert any(r["operation"] == "merge and resplit" for r in row["history"])
    assert max(np.diff([r["cost"] for r in row["history"]])) < 0
    assert abs(row["cost"] - 0.16692249390767) < 1e-11
