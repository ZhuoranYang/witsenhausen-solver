"""Matched lattice, residual-particle and affine controllers at k=.2, sigma=5."""

import argparse
from dataclasses import replace

import numpy as np

from particles.records.storage import save
from particles.vector.free import normal
from particles.vector.structured import Policy, merge, quantize

DESIGNS = {
    1: ("Z", 6.70),
    2: ("A2", 7.0),
    3: ("D", 7.30),
    4: ("D", 7.50),
    5: ("D", 7.65),
    8: ("E8", 8.50),
}


def draws(d, power, seed):
    xz = normal(2 * d, power, seed)
    x = 5 * xz[:, :d]
    scale = 1.55 if d <= 5 else 1.35
    z = scale * xz[:, d:]
    w = scale**d * np.exp(-0.5 * (1 - scale**-2) * np.sum(z * z, 1))
    return x, z, w


def score(p, data, q=None, radius=3):
    x, z, w = data
    s = p.send(x, q)
    err = s - p.decode(s + z, radius=radius)
    move = 0.04 * np.mean((x - s) ** 2)
    estimate = w @ np.sum(err * err, 1) / err.size
    return np.array([move, estimate, move + estimate])


def tune(p, data, q, trials=None):
    """Joint quadratic interpolation on two small local gain/slope stencils."""

    def objective(policy):
        value = score(policy, data, q)[2]
        if trials is not None:
            trials.append([policy.gain, policy.slope, value])
        return value

    start = p
    for width in [0.008, 0.003]:
        points = []
        for i, j in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)]:
            curr = replace(p, gain=p.gain + i * width, slope=p.slope + j * width)
            points.append(([1, i, j, 0.5 * i * i, i * j, 0.5 * j * j], objective(curr)))
        A, b = zip(*points)
        _, g, h, a, c, e = np.linalg.lstsq(A, b, rcond=None)[0]
        mat = np.array([[a, c], [c, e]])
        if min(np.linalg.eigvalsh(mat)) <= 0:
            break
        step = np.clip(-np.linalg.solve(mat, [g, h]), -1.0, 1.0) * width
        candidate = replace(p, gain=p.gain + step[0], slope=p.slope + step[1])
        if objective(candidate) < b[0]:
            p = candidate
    return p if score(p, data, q)[2] <= score(start, data, q)[2] else start


def train(d, trials=None):
    family, base = DESIGNS[d]
    data = draws(d, 16, 303 + d)
    x = data[0]
    grid = []
    for a in np.round(base + np.arange(-6, 7) * 0.05, 3):
        policy = Policy(d, family, float(a), 0.996, 0.032, 3.0)
        q = policy.centers(x)
        policy = replace(policy, variance=float(np.mean((x - q) ** 2)))
        grid.append((a, score(policy, data, q)[2]))
    a = min(grid, key=lambda p: p[1])[0]
    p = Policy(d, family, float(a), 0.996, 0.032, 3.0)
    q = p.centers(x)
    u = x - q
    p = replace(p, variance=float(np.mean(u * u)))
    p = tune(p, data, q, trials)
    dense = quantize(u, 27)
    compact = merge(u, dense, 9)
    refit = quantize(u, 9, initial=compact)
    table = {"hard": replace(p, gain=1.0, slope=0.0)}
    for name, levels in [
        ("three", quantize(u, 3)),
        ("nine", quantize(u, 9)),
        ("dense", dense),
        ("merged", compact),
        ("refit", refit),
    ]:
        table[name] = replace(p, levels=tuple(levels))
    table["affine"] = p
    return grid, table


def run(d, replicates=12, power=17):
    trials = []
    grid, policies = train(d, trials)
    print(d, grid, policies["affine"], flush=True)
    results = {k: [] for k in policies}
    check = []
    for j in range(replicates):
        data = draws(d, power, 5000 + 100 * d + j)
        q = policies["affine"].centers(data[0])
        for name, p in policies.items():
            results[name].append(score(p, data, q).tolist())
        if j == 0:
            check = (
                score(policies["affine"], data, q, radius=6) - results["affine"][-1]
            ).tolist()
    out = dict(
        d=d,
        k=0.2,
        sigma=5.0,
        replicates=replicates,
        power=power,
        grid=grid,
        tuning=trials,
        radius_check=check,
        stages={},
    )
    for name, p in policies.items():
        v = np.asarray(results[name])
        se = v[:, 2].std(ddof=1) / np.sqrt(replicates)
        out["stages"][name] = dict(
            policy=p.spec(), heldout=results[name], mean=v.mean(0).tolist(), se=se
        )
        print(d, name, v.mean(0), se, flush=True)
    save(f"runs/structured/d{d}.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dims", nargs="+", type=int, choices=list(DESIGNS), default=list(DESIGNS)
    )
    for d in parser.parse_args().dims:
        run(d)
