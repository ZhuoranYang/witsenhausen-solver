"""Controller and trace export. The solver never reads comparison costs."""

from pathlib import Path

import numpy as np

from particles.records.history import History
from particles.records.storage import save
from particles.scalar.adapt import solve
from particles.scalar.energy import check


def tangent(model, state, e):
    """Optional first-order reconstruction. No change to any site or cut."""
    spec = state.spec()
    denom = 2 * model.K + e.curvature
    slope = 2 * model.K / np.maximum(denom, 2 * model.K)
    intercept = state.s - slope * e.mean
    if state.center:
        intercept[0] = 0.0
    spec.update(intercepts=intercept.tolist(), slopes=slope.tolist())
    return spec


def controller(model, state, e, linear=False):
    mode = "tangent" if linear else "atomic"
    return dict(
        schema="witsenhausen-controller/v1",
        name=f"Adaptive transport particles ({mode}, {state.count})",
        authors=["Witsenhausen solver project"],
        date="2026-12-26",
        setting=dict(k=model.k, sigma=model.sigma),
        method="Adaptive W2 site descent, boundary descent, whole-cluster merging and particle splitting."
        + (" Analytic first-order reconstruction inside each cell." if linear else ""),
        ai_assistance="OpenAI Codex implemented and tested the method.",
        controller=tangent(model, state, e) if linear else state.spec(),
    )


def run_key(k, half):
    price = f"{k:.2f}"
    if float(price) != k:
        price = str(k)
    return f"k{price}-n{half}"


def run(model, half, trace=False, folder=Path("runs/precision"), *, progress=None):
    path = History()
    candidates = []
    for center in [True, False]:
        s, e, h = solve(
            model, half, center, trace=trace, progress=progress, observe=path.scalar
        )
        candidates.append((s, e, h))
    st, en, hist = min(candidates, key=lambda row: row[1].cost)
    key = run_key(model.k, half)
    direct = check(model, st)
    if abs(direct["cost"] - en.cost) > 1e-11:
        raise ArithmeticError("Independent quadrature discrepancy")
    result = dict(
        k=model.k,
        sigma=model.sigma,
        half=half,
        count=st.count,
        center=st.center,
        alternatives=[e.cost for _, e, _ in candidates],
        optimization_cost=en.cost,
        **direct,
    )
    for linear in [False, True]:
        name = "tangent" if linear else "atomic"
        save(folder / key / f"{name}.json", controller(model, st, en, linear))
    if trace:
        save(folder / key / "trace.json", dict(**result, history=hist))
    save(folder / key / "summary.json", result)
    path.write(folder / key)
    if progress:
        progress.section(
            f"SELECT   {key}   {st.count} sites   central site={st.center}"
        )
        progress.line(
            f"  Direct quadrature J={direct['cost']:.15f}   movement={direct['movement']:.11f}   estimation={direct['mse']:.11f}"
        )
        progress.line(
            f"  Saved {folder}/{key}/atomic.json and {folder}/{key}/tangent.json"
        )
    else:
        print(key, st.count, st.center, direct["cost"], flush=True)
    return result
