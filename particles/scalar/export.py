"""Controller and trace export. The solver never reads comparison costs."""

from pathlib import Path

import numpy as np

from particles.records.history import History
from particles.records.storage import save
from particles.scalar.adapt import starts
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
    candidates = list(
        starts(model, half=half, trace=trace, progress=progress, observe=path.scalar)
    )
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


def free_record(result, alice):
    """Keep Bob's actual prior since the final assignment can change masses."""
    from dataclasses import asdict

    return dict(
        initial=asdict(result.initial),
        rounds=[asdict(r) for r in result.rounds],
        alice=dict(sites=alice.sites, cuts=alice.cuts),
        bob=dict(sites=result.bob.s, mass=np.exp(result.bob.logp)),
    )


def round_log(r):
    """Use the same proposal transcript for the CLI and the experiment archive."""
    yield (
        f"COMPRESS  {r.fine_groups} occupied mesh cells | {r.merges} merges | "
        f"raw J={r.raw_cost:.12f} | polished J={r.polished_cost:.12f} (Bob frozen)"
    )
    for p in r.proposals:
        result = (
            "guard rejected" if p.refitted is None else f"refit J={p.refitted:.12f}"
        )
        flag = " <- selected" if p.name == r.action else ""
        yield (
            f"COMPETE   {p.name:<9} {p.sites:3} sites | frozen J={p.frozen:.12f} | "
            f"{result}{flag}"
        )


def run_free(folder, k, budget, source):
    """Command-line run with separate deployment rules for Alice and Bob."""
    import json
    from .free import fit

    folder.mkdir(exist_ok=True, parents=True)
    fit_result = fit(source, k, budget)
    alice, cost = fit_result.deploy(source)
    with (folder / "run.log").open("w") as log:

        def report(text):
            print(text)
            print(text, file=log)

        report(f"======== two adaptive starts | k={k:g} | total budget={budget}")
        for i, r in enumerate(fit_result.rounds, 1):
            report(f"======== round {i} | {r.action} | {len(r.cells.sites)} sites")
            for line in round_log(r):
                report(line)
            report(
                f"J {r.before:.12f} -> {r.after:.12f} | Alice gain {r.frozen_gain:+.6g} | Bob gain {r.refit_gain:+.6g}"
            )
            report(
                f"Frozen response [{r.response_lower:.12f}, {r.response_upper:.12f}] | compression excess <= {r.compression_excess:.6g} (numerical)"
            )
        report(f"======== deployment | J={cost:.12f} on training law")
    data = dict(k=k, budget=budget, training=cost, **free_record(fit_result, alice))
    (folder / "fit.json").write_text(
        json.dumps(data, default=lambda x: x.tolist(), allow_nan=False) + "\n"
    )
