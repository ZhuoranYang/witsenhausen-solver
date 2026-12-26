"""A 16-dimensional alphabet made of 32 shifted checkerboards."""

from dataclasses import replace

import numpy as np

from particles.records.storage import save
from particles.vector.blocks import repeated, standard
from particles.vector.structured import Policy
from particles.vector.sweep import score, tune


def tilted(power, seed):
    x, z, _ = standard(16, power, seed)
    scale = 1.25
    z *= scale
    weights = scale**16 * np.exp(-0.5 * (1 - scale**-2) * np.sum(z * z, 1))
    return x, z, weights


def train():
    data = tilted(13, 24016)
    trials = []
    for a in np.arange(9.0, 10.51, 0.1):
        p = Policy(16, "RM16", round(float(a), 1), 0.995, 0.035, 2.5)
        q = p.centers(data[0])
        p = replace(p, variance=float(np.mean((data[0] - q) ** 2)))
        trials.append((score(p, data, q)[2], p))
    _, p = min(trials, key=lambda pair: pair[0])
    tuning = []
    p = tune(p, data, p.centers(data[0]), tuning)
    return p, [[v.spacing, c] for c, v in trials], tuning


def run():
    p, grid, tuning = train()
    print(p, flush=True)
    out = dict(policy=p.spec(), grid=grid, tuning=tuning)
    for d in [16, 32]:
        rows = np.array(
            [repeated(p, standard(d, 14, 9000 + 100 * d + j)) for j in range(12)]
        )
        out[f"d{d}"] = dict(
            heldout=rows.tolist(),
            mean=rows.mean(0).tolist(),
            se=rows[:, 2].std(ddof=1) / np.sqrt(len(rows)),
        )
        print(d, out[f"d{d}"]["mean"], out[f"d{d}"]["se"], flush=True)
    rows = np.array([score(p, tilted(14, 25000 + j)) for j in range(12)])
    out["tilted"] = dict(
        heldout=rows.tolist(),
        mean=rows.mean(0).tolist(),
        se=rows[:, 2].std(ddof=1) / np.sqrt(len(rows)),
    )
    print("tilted", out["tilted"]["mean"], out["tilted"]["se"], flush=True)
    save("runs/structured/cosets.json", out)


if __name__ == "__main__":
    run()
