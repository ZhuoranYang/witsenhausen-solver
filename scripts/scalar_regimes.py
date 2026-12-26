"""Reoptimize scalar laws and score each export with the pinned external evaluator."""

import argparse
from pathlib import Path
import sys
import numpy as np


from particles.regimes import cases, regime, alternating
from particles.adapt import solve
from particles.compress import agglomerate
from particles.report import save, tangent
from particles.model import Model


def run(k, sigma, half=96):
    from witsenhausen.controllers import controller_from_spec
    from witsenhausen.evaluator import evaluate, _piece_moments, _second_moment

    model = Model(k, sigma)
    info = regime(k, sigma)
    state, e, _ = min(
        (
            solve(model, half, center, trace=False, tail_budget=6)
            for center in (True, False)
        ),
        key=lambda row: row[1].cost,
    )
    specs = dict(
        atomic=state.spec(),
        tangent=tangent(model, state, e),
        compressed=agglomerate(
            model, state, min(32, len(state.s)), affine=True, sweeps=6
        ),
    )
    rows = {}
    for name, spec in specs.items():
        f = controller_from_spec(spec)
        res = evaluate(f, k, sigma)
        prob, m, v = _piece_moments(f, sigma)
        diff = _second_moment(prob, m, v, f.intercepts, f.slopes - info["linear"]["a"])
        rows[name] = dict(
            score=res.to_dict(), rmse=float(np.sqrt(max(diff, 0))), sender=spec
        )
    alt = alternating(k, sigma, rows["compressed"]["score"]["second_moment"])
    linear = info["linear"]["cost"]
    winner = min(rows, key=lambda key: rows[key]["score"]["cost"])
    best = rows[winner]["score"]
    choice = winner if best["cost"] + best["error_estimate"] < linear else "linear"
    return dict(**info, half=half, stages=rows, alternating=alt, choice=choice)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluator", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.evaluator.resolve()))
    for index, (k, sigma) in enumerate(cases()):
        row = run(k, sigma)
        print(
            index,
            k,
            sigma,
            row["choice"],
            row["stages"]["compressed"]["rmse"],
            flush=True,
        )
        save(f"runs/regimes/scalar/{index:02d}.json", row)
