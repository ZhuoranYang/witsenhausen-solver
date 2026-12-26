"""Independent standard-noise audit and direct high-dimensional block experiments."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from particles.records.storage import save
from particles.vector.free import normal
from particles.vector.structured import Policy
from particles.vector.sweep import score, tune


def standard(d, power, seed):
    points = normal(2 * d, power, seed)
    return 5 * points[:, :d], points[:, d:], np.ones(len(points))


def repeated(p, data):
    x, z, w = data
    if x.shape[1] % p.d:
        raise ValueError("Need complete blocks")
    return score(
        p, (x.reshape(-1, p.d), z.reshape(-1, p.d), np.repeat(w, x.shape[1] // p.d))
    )


def fit_full(d, trials=None):
    data = standard(d, 14, 8800 + d)
    grid = []
    for a in np.arange(6.5, 8.91, 0.15):
        p = Policy(d, "D", float(a), 0.996, 0.033, 3.0)
        q = p.centers(data[0])
        p = replace(p, variance=float(np.mean((data[0] - q) ** 2)))
        grid.append((score(p, data, q)[2], p))
    _, p = min(grid, key=lambda row: row[0])
    return tune(p, data, p.centers(data[0]), trials), [
        [trial.spacing, c] for c, trial in grid
    ]


def audit(d):
    trials = []

    def read(n):
        obj = json.loads(Path(f"runs/structured/d{n}.json").read_text())
        return Policy(**obj["stages"]["affine"]["policy"])

    if d <= 8:
        policies = {"affine": read(d)}
        grid = []
        power = 16
    else:
        full, grid = fit_full(d, trials)
        policies = {"full": full, "pairs": read(2), "octets": read(8)}
        power = 14
    results = {name: [] for name in policies}
    for j in range(12):
        data = standard(d, power, 9000 + 100 * d + j)
        for key, p in policies.items():
            results[key].append(repeated(p, data).tolist())
    output = dict(d=d, grid=grid, tuning=trials, power=power, stages={})
    for key, p in policies.items():
        rows = np.asarray(results[key])
        output["stages"][key] = dict(
            policy=p.spec(),
            heldout=results[key],
            mean=rows.mean(0).tolist(),
            se=rows[:, 2].std(ddof=1) / np.sqrt(len(rows)),
        )
        print(d, key, p.spacing, rows.mean(0), output["stages"][key]["se"], flush=True)
    return output


if __name__ == "__main__":
    save("runs/structured/audit.json", [audit(d) for d in [1, 2, 3, 4, 5, 8, 16, 32]])
