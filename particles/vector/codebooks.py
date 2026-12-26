"""Learn a union of shifted checkerboards from source samples and channel overlap."""

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from scipy.optimize import minimize

from particles.records.storage import save
from particles.vector.cosets import tilted
from particles.vector.free import normal
from particles.vector.law import baseline
from particles.vector.structured import Policy, moments
from particles.vector.sweep import score


@dataclass(frozen=True)
class Book(Policy):
    shifts: tuple = ()

    @cached_property
    def geometry(self):
        return np.full(self.d, self.spacing / np.sqrt(2)), np.asarray(self.shifts), True


def periodic(samples, offsets, unit):
    # Per-sample quantization error and winning shift index.
    best = np.full(len(samples), np.inf)
    group = np.zeros(len(samples), int)
    error = np.empty_like(samples)
    row = np.arange(len(samples))
    for j, shift in enumerate(offsets):
        y = (samples - shift) / unit
        n = np.rint(y)
        r = y - n
        flip = np.argmax(abs(r), axis=1)
        r[row, flip] -= (n.sum(axis=1) % 2) * np.where(r[row, flip] >= 0, 1.0, -1.0)
        dist = np.sum(r * r, axis=1)
        mask = dist < best
        error[mask] = -unit * r[mask]
        best[mask] = dist[mask]
        group[mask] = j
    return error, group


def overlap(offsets, unit):
    # Ordered-pair sum of Bhattacharyya coefficients, excluding within-shift terms.
    m, d = offsets.shape
    i, j = np.triu_indices(m, 1)
    delta = offsets[i] - offsets[j]
    first, total = moments(delta, 0.25, np.full(d, unit), 0.0, True, 3)
    g = np.zeros_like(offsets)
    np.add.at(g, i, first)
    np.add.at(g, j, -first)
    return 2 * total.sum() / m, g / (2 * m)


def objective(x, offsets, unit, price):
    error, group = periodic(x, offsets, unit)
    gradient = np.zeros_like(offsets)
    np.add.at(gradient, group, error)
    move = 0.04 * np.mean(error**2)
    if price:
        confusion, dconf = overlap(offsets, unit)
    else:
        confusion, dconf = 0.0, 0.0
    return move + price * confusion, 0.08 * gradient / x.size + price * dconf


def learn(x, start, unit, price, steps):
    trace = []

    def fun(flat):
        value, g = objective(x, flat.reshape(start.shape), unit, price)
        trace.append(float(value))
        return value, g.ravel()

    res = minimize(
        fun,
        start.ravel(),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=steps, gtol=1e-9, ftol=1e-13, maxcor=10),
    )
    return res.x.reshape(start.shape), dict(
        values=trace, iterations=int(res.nit), status=str(res.message)
    )


def policy(p, centers):
    return Book(
        p.d,
        "learned",
        p.spacing,
        p.gain,
        p.slope,
        p.variance,
        shifts=tuple(map(tuple, centers / (p.spacing / np.sqrt(2)))),
    )


def train(p):
    unit = p.spacing / np.sqrt(2)
    # Training rows seed all shift vectors in physical units, modulo a checkerboard.
    start = 5 * normal(p.d, 5, 40351)
    x = 5 * normal(p.d, 12, 40352)
    books = {"seed": start}
    logs = {}
    for name, price in [("movement", 0.0), ("channel", 0.35)]:
        books[name], logs[name] = learn(x, start, unit, price, 90)
        print(name, logs[name]["iterations"], logs[name]["values"][-1], flush=True)
    books["reference"] = p.geometry[1] * unit
    return books, logs


def run():
    p = baseline(16)
    books, logs = train(p)
    x = 5 * normal(p.d, 12, 40352)
    large = replace(p, spacing=p.spacing * 2 ** (1 / p.d))
    books["double"], logs["double"] = learn(
        x, 5 * normal(p.d, 6, 40351), large.spacing / np.sqrt(2), 0.35, 90
    )
    data = [tilted(12, 44000 + j) for j in range(8)]
    output = dict(training=logs, stages={})
    for key, offsets in books.items():
        instance = policy(large if key == "double" else p, offsets)
        scores = np.array([score(instance, draw) for draw in data])
        output["stages"][key] = dict(
            policy=instance.spec(),
            heldout=scores.tolist(),
            mean=scores.mean(0).tolist(),
            se=scores[:, 2].std(ddof=1) / np.sqrt(len(scores)),
            overlap=overlap(offsets, instance.spacing / np.sqrt(2))[0],
        )
        print(key, scores.mean(0), output["stages"][key]["se"], flush=True)
    save("runs/law/books.json", output)


if __name__ == "__main__":
    run()
