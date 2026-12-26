"""Controller and trace export. The solver never reads comparison costs."""

import json
from pathlib import Path
import numpy as np
from .adapt import solve
from .energy import check


def save(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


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


def run(model, half, trace=False, folder=Path("runs"), *, progress=None):
    candidates = []
    for center in [True, False]:
        s, e, h = solve(model, half, center, trace=trace, progress=progress)
        candidates.append((s, e, h))
    st, en, hist = min(candidates, key=lambda row: row[1].cost)
    key = f"k{model.k:.2f}-n{half}"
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
        save(folder / name / (key + ".json"), controller(model, st, en, linear))
    if trace:
        save(folder / "trace" / (key + ".json"), dict(**result, history=hist))
    save(folder / "summary" / (key + ".json"), result)
    if progress:
        progress.section(
            f"SELECT   {key}   {st.count} sites   central site={st.center}"
        )
        progress.line(
            f"  Direct quadrature J={direct['cost']:.15f}   movement={direct['movement']:.11f}   estimation={direct['mse']:.11f}"
        )
        progress.line(
            f"  Saved {folder}/atomic/{key}.json and {folder}/tangent/{key}.json"
        )
    else:
        print(key, st.count, st.center, direct["cost"], flush=True)
    return result
