"""Large purely atomic extrapolation experiment. Never a leaderboard submission."""

import numpy as np

from particles.records.history import History
from particles.records.storage import save
from particles.scalar.adapt import redistribute, solve
from particles.scalar.energy import check, evaluate, fast
from particles.scalar.model import Model
from particles.scalar.move import relax


def run():
    model = Model()
    path = History()
    state, e, _ = solve(model, 2048, center=True, trace=False, observe=path.scalar)
    rows = []
    for n in [2048, 8192, 32768, 131072, 524288]:
        if n > len(state.s):
            trial = redistribute(model, state, e, n)
            if not trial.valid():
                raise ArithmeticError("Failed to split into ordered sites")
            path.scalar(trial, evaluate(model, trial), "redistribute")
            trial, new = relax(model, trial, 10, path.scalar)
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
        save("runs/precision/scale.json", rows)
    path.write("runs/precision/scale")


if __name__ == "__main__":
    run()
