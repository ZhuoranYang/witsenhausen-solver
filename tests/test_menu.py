"""Independent checks for ordered exploration, deployment and probability bounds."""

from itertools import product
from pathlib import Path
import re

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.stats import binom

from particles.experiments.menu import problem
from particles.scalar.menu import Menu, gaussian_bins
from particles.scalar.menu_bounds import build_guard, compare, probability_box


@pytest.mark.parametrize("seed", range(6))
def test_global_against_all_senders(seed):
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(5), size=4)
    model = Menu([-3, -1, 2, 7], [-4, -2, 0, 6], w, k=0.35)
    p = rng.dirichlet(np.ones(4))

    # Independent variance formula, including non-monotone and skipping senders.
    def cost(row):
        joint = p[:, None] * w[row]
        first = model.s[row] @ joint
        return (
            0.35**2 * p @ (model.x - model.s[row]) ** 2
            + p @ model.s[row] ** 2
            - np.sum(first**2 / joint.sum(0))
        )

    exact = min(cost(list(row)) for row in product(range(4), repeat=4))
    path = list(model.search(p))
    assert all(t.lower <= exact + 1e-12 <= t.upper + 2e-12 for t in path)
    assert all(t.upper == pytest.approx(t.best.cost(p)) for t in path)
    assert (np.diff([t.lower for t in path]) >= -1e-12).all()
    assert (np.diff([t.upper for t in path]) <= 0).all()
    assert path[-1].gap < 1e-10
    assert model._window(p, 3)[0] == pytest.approx(exact)


def test_unseen_and_frozen():
    menu, _, p = problem()
    q = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1]) / 7
    raw = menu.fit(q, [6, 6, 0, 3, 3, 6, 6, 6, 6])
    extended = menu.complete(q, raw)
    np.testing.assert_array_equal(extended.bob, raw.bob)
    assert extended.cost(q) == raw.cost(q)
    assert extended.cost(p) < raw.cost(p)
    assert menu.fit(p, extended.labels).cost(p) < extended.cost(p)


def test_empty_bins_single_site_and_stopping():
    single = Menu([-1, 2], [1], [[0, 1]])
    (step,) = single.search([1, 0])
    assert step.gap == 0
    np.testing.assert_allclose(step.best.bob, 1)
    assert step.best.cost([0, 1]) == pytest.approx(0.04)
    menu, _, p = problem()
    assert len(list(menu.search(p, max_width=1))) == 2
    assert len(list(menu.search(p, tolerance=0.05))) == 3
    assert list(menu.search(p))[-1].upper == pytest.approx(0.193040122462)
    assert gaussian_bins([0], [9, 10])[0, 1] > 0


def test_confidence_box_covers_and_paired_bound():
    # Sum coverage exactly for a two-letter alphabet.
    law = np.array([0.2, 0.8])
    model = Menu([-2, 1], [-1, 2], [[0.8, 0.2], [0.2, 0.8]])
    exact = model.oracle(law).cost(law)
    coverage = 0.0
    for i in range(31):
        counts = np.array([i, 30 - i])
        guard = build_guard(model, counts)
        if np.all(guard.low <= law) and np.all(guard.high >= law):
            coverage += binom.pmf(i, 30, 0.2)
            for row in product(range(2), repeat=2):
                pol = model.fit(counts / 30, row)
                assert pol.cost(law) - exact <= guard.regret(pol) + 1e-12
    assert coverage >= 0.95
    menu, ref, _ = problem()
    counts = np.arange(9) * 300
    q = counts / counts.sum()
    guard = build_guard(ref, counts, max_width=1)
    a, b = [list(m.search(q, max_width=2))[-1].best for m in (menu, ref)]
    result = linprog(
        a.loss - b.loss,
        A_eq=np.ones((1, 9)),
        b_eq=[1.0],
        bounds=list(zip(guard.low, guard.high)),
    )
    assert result.success
    assert guard.change(a, b) == pytest.approx(-result.fun)


def test_validation():
    with pytest.raises(ValueError):
        Menu([0, 0], [1], [[1]])
    with pytest.raises(ValueError):
        Menu([0], [1], [[0]])
    with pytest.raises(ValueError):
        probability_box([0, 0], 0.05)
    menu, _, p = problem()
    with pytest.raises(ValueError):
        list(menu.search(p, max_width=-1))
    with pytest.raises(ValueError):
        list(menu.search(p * 0.5))


def test_compare_checks_menu_and_can_stop_early():
    small = Menu([-1, 1], [0], [[0.5, 0.5]])
    large = Menu([-1, 1], [-1, 0, 1], [[1, 0], [0.5, 0.5], [0, 1]])
    with pytest.raises(ValueError):
        compare(large, small, [10, 10])
    with pytest.raises(ValueError):
        compare(Menu([-1, 1], [0], [[0.3, 0.7]]), large, [10, 10])
    fit = compare(small, large, [10, 10], max_width=1)
    assert fit.selected is fit.expanded[-1].best


def test_menu_walkthrough():
    text = Path("docs/menu.md").read_text()
    blocks = re.findall(r"```python\n(.*?)\n```", text, re.S)
    assert len(blocks) >= 2
    namespace = {}
    for block in blocks:
        exec(block, namespace)


def test_archive():
    import csv

    with Path("runs/menu/selection.csv").open() as f:
        runs = {(int(r["n"]), int(r["seed"])): r for r in csv.DictReader(f)}
    assert len(runs) == 6 * 32
    models = dict(zip((7, 9), problem()[:2]))
    last = {}
    with Path("runs/menu/paths.csv").open() as f:
        for row in csv.DictReader(f):
            n, seed, sites = (int(row[k]) for k in ("n", "seed", "sites"))
            run = runs[n, seed]
            q = np.fromstring(run["counts"], sep=" ") / n
            labels = np.fromstring(row["labels"], sep=" ", dtype=int)
            pol = models[sites].fit(q, labels)
            assert pol.cost(q) == pytest.approx(float(row["training"]))
            assert pol.loss.mean() == pytest.approx(float(row["population"]))
            assert pol.loss.mean() - 0.168335316360 == pytest.approx(
                sum(
                    float(row[k])
                    for k in ("representation", "optimization", "learning")
                ),
                abs=1e-10,
            )
            last[n, seed, sites] = row
    for (n, seed), run in runs.items():
        for sites, name in ((7, "original"), (9, "expanded")):
            assert float(last[n, seed, sites]["gap"]) <= 1e-10
            assert last[n, seed, sites]["population"] == run[name]
        assert (
            run["selected"]
            == run["expanded" if float(run["worst_change"]) < 0 else "original"]
        )
