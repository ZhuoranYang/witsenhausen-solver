"""Combine independently trained blocks by validation cost, then report held-out risk."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import softmax

from particles.records.storage import save
from particles.regimes import best_linear, cases
from particles.scalar.model import Law, Model
from particles.vector.benchmark import GEOMETRY, OUT, fit_vector, make_policy


def partition(prices, dimension):
    """Unbounded integer partition for additive per-coordinate block prices."""
    if dimension < 1 or 1 not in prices or min(prices) < 1:
        raise ValueError("Positive dimensions and a scalar option are required")
    cost = [0.0]
    previous = [0]
    for n in range(1, dimension + 1):
        val, width = min(
            (cost[n - m] + m * price, m) for m, price in prices.items() if m <= n
        )
        cost.append(val)
        previous.append(width)
    while dimension:
        yield previous[dimension]
        dimension -= previous[dimension]


def validation_prices(records, linear):
    prices = {1: linear["cost"]}
    for m, fit in records.items():
        key = fit["choice"]
        if key != "linear":
            val = fit["validation"][key]
            prices[m] = val["mean"][2] + 2 * val["se"]
    return prices


class Atomic:
    """Deploy the finite scalar law directly, including its exact channel posterior."""

    def __init__(self, sigma, spec):
        if spec["type"] != "odd_piecewise_affine" or any(spec["slopes"]):
            raise ValueError("Expected an odd atomic controller")
        s = np.array(spec["intercepts"])
        self.law = Law(s, np.array(spec["breakpoints"]), s[0] == 0)
        if not self.law.valid():
            raise ValueError("Invalid scalar law")
        weights, _ = Model(sigma=sigma).moments(self.law.cuts)
        self.s = np.r_[-s, s]
        with np.errstate(divide="ignore"):
            self.base = np.log(np.tile(weights, 2)) - self.s**2 / 2

    def send(self, x):
        return self.law.encode(x)

    def decode(self, y):
        flat = np.asarray(y, dtype=float).reshape(-1)
        out = np.empty_like(flat)
        for j in range(0, len(flat), 4096):
            sub = slice(j, j + 4096)
            out[sub] = softmax(self.base + flat[sub, None] * self.s, axis=1) @ self.s
        return out.reshape(np.shape(y))


class Team:
    """Controllers for independent Gaussian coordinates, including uneven block sizes."""

    def __init__(self, dimension, k, sigma, records, scalar=None):
        self.d = dimension
        self.linear = best_linear(k, sigma)
        prices = validation_prices(records, self.linear)
        self.single = None
        if scalar is not None:
            if (scalar["k"], scalar["sigma"]) != (k, sigma):
                raise ValueError("Inconsistent scalar settings")
            atom = scalar["stages"]["atomic"]
            value = atom["score"]["cost"] + atom["score"]["error_estimate"]
            if value < prices[1]:
                self.single = Atomic(sigma, atom["sender"])
                prices[1] = value
        self.blocks = list(partition(prices, dimension))
        self.groups = []
        for m, n in sorted(Counter(self.blocks).items()):
            if m == 1:
                self.groups.append((1, n, self.single, [1.0, 0.0]))
                continue
            fit = records[m]
            if fit["k"] != k or fit["sigma"] != sigma or fit["policy"]["d"] != m:
                raise ValueError("Inconsistent block settings")
            weights = fit["bob"] if fit["choice"] == "refit" else [1.0, 0.0]
            self.groups.append((m, n, make_policy(fit["policy"]), weights))
        self.blocks = sorted(self.blocks)

    def _map(self, values, decoder):
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.d:
            raise ValueError("Expected one vector per row")
        out = np.empty_like(values)
        start = 0
        for m, n, p, w in self.groups:
            stop = start + m * n
            v = values[:, start:stop].reshape(-1, m)
            if p is None:
                result = self.linear["bob" if decoder else "a"] * v
            elif decoder:
                result = w[0] * p.decode(v) + w[1] * v
            else:
                result = p.send(v)
            out[:, start:stop] = result.reshape(len(values), m * n)
            start = stop
        return out

    def send(self, x):
        return self._map(x, False)

    def decode(self, y):
        return self._map(y, True)


def train(d, k, sigma, seed=54100, scalar=None):
    """Fit all usable building blocks. An optional scalar sweep record adds an atomic choice."""
    if d < 2:
        raise ValueError("For nonlinear scalar control use the adaptive scalar solver")
    records = {m: fit_vector(m, k, sigma, seed + 100 * m) for m in GEOMETRY if m <= d}
    return Team(d, k, sigma, records, scalar)


def archived(index, folder=OUT):
    return {
        m: json.loads((Path(folder) / f"d{m}/{index:02d}/result.json").read_text())
        for m in GEOMETRY
    }


def scalar_record(index, folder=OUT):
    return json.loads((Path(folder) / f"scalar/{index:02d}/result.json").read_text())


def estimate(team, records, scalar):
    atomic = team.single is not None and 1 in team.blocks
    costs = np.zeros(8)
    for m, count in Counter(team.blocks).items():
        if m == 1:
            scores = (
                scalar["stages"]["atomic"]["score"]["cost"]
                if atomic
                else team.linear["cost"]
            )
        else:
            record = records[m]
            scores = np.array(record["test"][record["choice"]]["samples"])[:, 2]
        costs += m * count * scores / team.d
    return dict(
        blocks=team.blocks,
        atomic=atomic,
        cost=costs.mean(),
        se=costs.std(ddof=1) / np.sqrt(len(costs)),
    )


def report():
    result = []
    for i, (k, sigma) in enumerate(cases()):
        records = archived(i)
        scalar = scalar_record(i)
        for n in range(2, 65):
            team = Team(n, k, sigma, records, scalar)
            baseline = Team(n, k, sigma, records)
            result.append(
                dict(
                    index=i,
                    k=k,
                    sigma=sigma,
                    d=n,
                    **estimate(team, records, scalar),
                    without_atomic=estimate(baseline, records, scalar),
                )
            )
    save(OUT / "composition.json", result)


if __name__ == "__main__":
    report()
