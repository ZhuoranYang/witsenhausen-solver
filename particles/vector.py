"""Finite vector senders. Search by fixed quadrature, validate frozen policies independently."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtri, softmax
from scipy.stats import qmc

from .model import Model
from .report import save


def normal(d, power, seed):
    u = qmc.Sobol(d, scramble=True, seed=seed).random_base2(power)
    return ndtri(np.clip(u, 1e-15, 1 - 1e-15))


def lattice(d):
    """Finite triangular and FCC seeds of unit nearest-neighbor distance."""
    a = np.array(list(product(range(-4, 5), repeat=d)))
    if d == 2:
        p = a @ np.array([[1, 0], [0.5, np.sqrt(0.75)]])
    elif d == 3:
        p = a[a.sum(axis=1) % 2 == 0] / np.sqrt(2)
    else:
        raise ValueError("Provide a custom seed for other dimensions")
    return p[np.sum(p**2, axis=1) <= 5.01]


def assign(x, sites, offsets):
    return np.argmin(cdist(x, sites, "sqeuclidean") + offsets, axis=1)


def decode(y, sites, mass):
    logp = np.log(mass) - 0.5 * cdist(y, sites, "sqeuclidean")
    return softmax(logp, axis=1) @ sites


def noise(d, power, seed, scale=1.65):
    z = scale * normal(d, power, seed)
    z = np.vstack([z, -z])
    weights = scale**d * np.exp(-0.5 * (1 - scale**-2) * (z**2).sum(1))
    return z, weights / len(z)


def risks(s, mass, rule):
    z, w = rule
    y = s[:, None, :] + z
    e = s[:, None, :] - decode(y.reshape(-1, s.shape[1]), s, mass).reshape(y.shape)
    sq = (e**2).sum(axis=2)
    grad = np.einsum("ijd,j->id", 2 * e + sq[:, :, None] * z, w)
    return sq @ w, grad


@dataclass
class State:
    s: np.ndarray
    t: np.ndarray
    mass: np.ndarray
    means: np.ndarray
    risk: np.ndarray
    grad: np.ndarray
    cost: float


def evaluate(model, x, rule, s, t):
    ids = assign(x, s, t)
    n = np.bincount(ids, minlength=len(s))
    if min(n) == 0:
        return None
    means = np.zeros_like(s, dtype=float)
    np.add.at(means, ids, x)
    means /= n[:, None]
    mass = n / len(x)
    risk, grad = risks(s, mass, rule)
    movement = np.sum((x - s[ids]) ** 2) / len(x)
    cost = (model.K * movement + mass @ risk) / x.shape[1]
    return State(s, t, mass, means, risk, grad, float(cost))


def relax(model, x, rule, a, steps=14, *, offsets=True, path=None):
    history = []
    for _ in range(steps):
        ds = a.means - a.s - a.grad / (2 * model.K)
        dt = a.risk / model.K - a.t if offsets else np.zeros_like(a.t)
        for j in range(7):
            eta = 0.32 / 2**j
            trial = evaluate(model, x, rule, a.s + eta * ds, a.t + eta * dt)
            if trial and trial.cost < a.cost:
                a = trial
                history.append(a.cost)
                if path is not None:
                    path.append(a)
                break
        else:
            break
    return a, history


def children(a, i, u, delta):
    """Two parallel shifts with their bisector passing through the empirical cell mean."""
    v = delta * u
    shift = 2 * v @ (a.means[i] - a.s[i])
    s = np.vstack([np.delete(a.s, i, axis=0), a.s[i] - v, a.s[i] + v])
    t = np.r_[np.delete(a.t, i), a.t[i] - shift, a.t[i] + shift]
    return s, t


def split(model, x, rule, a):
    ids = assign(x, a.s, a.t)
    candidates = []
    for i in range(len(a.s)):
        centered = x[ids == i] - a.means[i]
        values, axes = np.linalg.eigh(centered.T @ centered)
        candidates.append((values[-1], i, axes[:, -1]))
    _, i, u = max(candidates, key=lambda row: row[0])
    best = a
    for delta in [0.25, 0.125, 0.0625, 0.03125, 0.015625]:
        trial = evaluate(model, x, rule, *children(a, i, u, delta))
        if trial and trial.cost < best.cost:
            best = trial
    return best


def validate(model, x, rule, a):
    """Freeze both the encoder and the decoder, including the training priors."""
    ids = assign(x, a.s, a.t)
    risk, _ = risks(a.s, a.mass, rule)
    move = model.K * np.mean((x - a.s[ids]) ** 2)
    error = risk[ids].mean() / x.shape[1]
    return [float(move), float(error), float(move + error)]


def pilot(d, *, path=None):
    model = Model()
    x = model.sigma * normal(d, 15, 11)
    rule = noise(d, 9, 12)
    s = 6 * lattice(d)
    seed = evaluate(model, x, rule, s, np.zeros(len(s)))
    if seed is None:
        raise ValueError("An initial cell is empty")
    trials = [(6.0, seed)]
    for distance in np.arange(6.25, 8.01, 0.25):
        trial = evaluate(model, x, rule, distance * lattice(d), seed.t)
        if trial:
            trials.append((distance, trial))
    spacing, tuned = min(trials, key=lambda a: a[1].cost)
    voronoi, plain_moves = relax(model, x, rule, seed, offsets=False)
    if path is not None:
        path.append(seed)
    free, moves = relax(model, x, rule, seed, path=path)
    extra = split(model, x, rule, free)
    if path is not None and extra is not free:
        path.append(extra)
    stages = {}
    for name, a in [
        ("seed", seed),
        ("spacing", tuned),
        ("voronoi", voronoi),
        ("free", free),
        ("split", extra),
    ]:
        scores = np.array(
            [
                validate(
                    model,
                    model.sigma * normal(d, 16, 100 + j),
                    noise(d, 10, 200 + j),
                    a,
                )
                for j in range(8)
            ]
        )
        stages[name] = dict(
            count=len(a.s),
            train=a.cost,
            sites=a.s.tolist(),
            offsets=a.t.tolist(),
            priors=a.mass.tolist(),
            heldout=scores.tolist(),
            mean=scores.mean(axis=0).tolist(),
            se=scores[:, 2].std(ddof=1) / np.sqrt(len(scores)),
        )
        print(d, name, len(a.s), a.cost, scores.mean(0), stages[name]["se"], flush=True)
    return dict(
        d=d,
        k=model.k,
        sigma=model.sigma,
        spacing=spacing,
        grid=[[v, a.cost] for v, a in trials],
        plain_moves=plain_moves,
        moves=moves,
        stages=stages,
    )


if __name__ == "__main__":
    for dimension in (2, 3):
        save(f"runs/vector/d{dimension}.json", pilot(dimension))
