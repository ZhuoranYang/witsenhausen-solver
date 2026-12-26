"""Large purely atomic extrapolation experiment. Never a leaderboard submission."""

import numpy as np

from .adapt import solve, redistribute
from .energy import fast, check
from .model import Model
from .move import relax
from .report import save


def run():
    model = Model()
    state, e, _ = solve(model, 2048, center=True, trace=False)
    rows = []
    for n in [2048, 8192, 32768, 131072, 524288]:
        if n > len(state.s):
            trial = redistribute(model, state, e, n)
            if not trial.valid():
                raise ArithmeticError("Failed to split into ordered sites")
            trial, new = relax(model, trial, 10)
            if new.cost >= e.cost:
                raise ArithmeticError("No improvement")
            state, e = trial, new
        w, t = model.moments(state.cuts)
        s = state.s
        R, *_ = fast(s, w, rate=21)
        # Alternate movement formula by summing the exact Gaussian interval moments.
        ends = np.r_[0.0, state.cuts, 0.0]
        second = model.sigma**2 * (w - np.diff(ends * model.density(ends)))
        alternative = 2 * (model.K * np.sum(second + s * (s * w - 2 * t)) + w @ R)
        row = dict(
            count=state.count,
            cost=e.cost,
            alternate=float(alternative),
            clusters=np.diff(state.groups()).tolist(),
        )
        if n in (2048, 524288):
            row["direct"] = check(model, state, mesh=0.07, batch=256)["cost"]
        rows.append(row)
        print(row, flush=True)
        save("runs/scale.json", rows)


if __name__ == "__main__":
    run()
