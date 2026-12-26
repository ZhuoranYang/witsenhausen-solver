"""Fit policies from (k, sigma) only. No optimum, threshold or prior scores."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np

from particles.merge import Measurement, Mix, merge, one_cell
from particles.records.history import History
from particles.records.storage import save
from particles.scalar.adapt import solve
from particles.scalar.compress import agglomerate
from particles.scalar.export import tangent
from particles.scalar.model import Model
from particles.scalar.polish import polish
from particles.scalar.quadrature import evaluate
from particles.vector.benchmark import (
    GEOMETRY,
    proposal_scale,
    refit,
    sample,
    score,
    search,
    signals,
    stats,
)
from particles.vector.free import normal

OUT = Path("runs/blind")


def settings():
    with (OUT / "settings.csv").open() as f:
        return [(float(r["k"]), float(r["sigma"])) for r in csv.DictReader(f)]


def scalar_mix(spec, pair):
    if pair.weight == 0:
        return dict(
            type="odd_piecewise_affine",
            intercepts=[0.0],
            slopes=[pair.alice],
            breakpoints=[],
        )
    return dict(
        spec,
        intercepts=[pair.weight * x for x in spec["intercepts"]],
        slopes=[pair.weight * x + pair.alice for x in spec["slopes"]],
    )


def scalar(k, sigma, log):
    model = Model(k, sigma)
    state, e, _ = min(
        (
            solve(model, 96, center, trace=False, tail_budget=6, observe=log.scalar)
            for center in (True, False)
        ),
        key=lambda r: r[1].cost,
    )
    small = agglomerate(model, state, min(32, len(state.s)), affine=True, sweeps=6)
    local, status = polish(small, k, sigma, log)
    proposals = dict(
        atomic=state.spec(),
        tangent=tangent(model, state, e),
        compressed=small,
        local=local,
    )
    scores = {name: evaluate(spec, k, sigma)[0] for name, spec in proposals.items()}
    for name, row in scores.items():
        log.add(
            "exports", name, row["cost"], movement=row["stage1"], estimation=row["mmse"]
        )
    chosen = min(scores, key=lambda name: scores[name]["cost"])

    def measure(pair):
        row = evaluate(scalar_mix(proposals[chosen], pair), k, sigma)[0]
        return Measurement(row["cost"], row["second_moment"], row["error_estimate"])

    pair, _ = merge(k, sigma, measure, log)
    sender = scalar_mix(proposals[chosen], pair)
    test = evaluate(sender, k, sigma)[0]
    return dict(
        k=k,
        sigma=sigma,
        d=1,
        proposals=proposals,
        scores=scores,
        local_status=status,
        seed_policy=chosen,
        mix=asdict(pair),
        sender=sender,
        test=test,
    )


def mixed_values(p, data, pair, weights):
    x, z, w = data
    s = pair.weight * p.send(x) + pair.alice * x
    y = s + z
    h = (
        pair.weight * weights[0] * p.decode(y)
        + (pair.weight * weights[1] + pair.bob) * y
    )
    return x, s, y, h, w


def fit_block(d, k, sigma, seed, log):
    p, trials = search(d, k, sigma, sample(d, sigma, k, 12, seed))
    for spacing, gain, slope, c in trials:
        log.add("search", "trial", c, spacing=spacing, gain=gain, slope=slope)
    calibration = signals(p, sample(d, sigma, k, 13, seed + 1))
    bob = refit(calibration).tolist()
    validation = [sample(d, sigma, k, 12, seed + 2 + j) for j in range(4)]
    raw = [signals(p, data) for data in validation]

    def assess(values, weights, label):
        rows = [score(k, v, weights) for v in values]
        for m, err, cost in rows:
            log.add("validation/" + label, "scramble", cost, movement=m, estimation=err)
        result = stats(rows)
        power = np.mean([np.mean(v[1] ** 2) for v in values])
        return Measurement(result["mean"][2], float(power), 2 * result["se"])

    options = dict(raw=[1.0, 0.0], refit=bob)
    measures = {key: assess(raw, w, key) for key, w in options.items()}
    name = min(measures, key=lambda key: measures[key].cost)
    weights = options[name]

    def measure(pair):
        if pair == Mix():
            return measures[name]
        values = [mixed_values(p, data, pair, weights) for data in validation]
        return assess(values, [1.0, 0.0], "partial")

    pair, _ = merge(k, sigma, measure, log)
    return p, dict(
        k=k,
        sigma=sigma,
        seed=seed,
        policy=p.spec(),
        calibration=bob,
        seed_policy=name,
        weights=weights,
        mix=asdict(pair),
    )


def test_block(p, fit, d, log):
    """New joint scrambles for each deployment. Use only the fitted block."""
    pair = Mix(**fit["mix"])
    k = fit["k"]
    scale = proposal_scale(p.d, fit["sigma"], k)
    rows = []
    base = []
    for j in range(8):
        size = 13 - int(np.log2(d // p.d))
        a = normal(2 * d, size, fit["seed"] + 10 + j + 100000 * d)
        x = fit["sigma"] * a[:, :d].reshape(-1, p.d)
        z = scale * a[:, d:].reshape(-1, p.d)
        w = scale**p.d * np.exp(-0.5 * (1 - scale**-2) * np.sum(z * z, 1))
        data = x, z, w
        raw = score(k, signals(p, data), fit["weights"])
        base.append(raw)
        if pair == Mix():
            rows.append(raw)
        elif pair.weight:
            rows.append(score(k, mixed_values(p, data, pair, fit["weights"])))
        log.add("test/seed", "scramble", raw[2], movement=raw[0], estimation=raw[1])
    if pair.weight:
        for move, mse, cost in rows:
            log.add("test/final", "scramble", cost, movement=move, estimation=mse)
        test = stats(rows)
        test["cost"] = test["mean"][2]
    else:
        cost = one_cell(k, fit["sigma"], pair).cost
        test = dict(cost=cost, se=0.0)
        log.add("test/final", "population", cost)
    return dict(**fit, d=d, seed_test=stats(base), test=test)


def run(d, folder=OUT):
    for index, (k, sigma) in enumerate(settings()):
        log = History()
        if d == 1:
            results = [(scalar(k, sigma, log), log)]
        else:
            p, fit = fit_block(d, k, sigma, 1000000 + 10000 * index + 100 * d, log)
            results = []
            for width in [16, 32, 64] if d == 16 else [d]:
                current = log if width == d else History()
                results.append((test_block(p, fit, width, current), current))
        for r, history in results:
            case = folder / f"d{r['d']}" / f"{index:02d}"
            history.write(case)
            save(case / "result.json", r)
            print(
                f"{case}   k={k:g}  sigma={sigma:g}   residual={r['mix']['weight']:g}   J={r['test']['cost']:.15f}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dims", type=int, nargs="+", choices=[1, *GEOMETRY], default=[1, *GEOMETRY]
    )
    for d in parser.parse_args().dims:
        run(d)
