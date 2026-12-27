"""Scalar particle energy, transport gradient, and curvature of the frozen risk."""

from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np

from particles.scalar.model import phi, posterior


@dataclass
class Energy:
    cost: float
    mass: np.ndarray
    mean: np.ndarray
    risk: np.ndarray
    slope: np.ndarray
    curvature: np.ndarray

    def gradient(self, model, state):
        """Return fixed-mass W2 gradient at sites and the scaled cut gradient."""
        site = 2 * model.K * (state.s - self.mean) + self.slope
        if state.center:
            site[0] = 0.0
        cut = (
            state.cuts
            - (state.s[1:] + state.s[:-1]) / 2
            - np.diff(self.risk) / (2 * model.K * np.diff(state.s))
        )
        return site, cut


def dense(s, w, mesh=0.1):
    y = np.arange(0, s[-1] + 12, mesh)
    h = posterior(y, s, w)
    parts = []
    for sign in [1, -1]:
        z = sign * y - s[:, None]
        e = s[:, None] - sign * h
        p = mesh * phi(z)
        p[:, 0] *= 0.5
        parts.append(
            np.stack(
                [
                    (p * e * e).sum(1),
                    (p * e * (2 + z * e)).sum(1),
                    (p * (2 + 4 * z * e + (z * z - 1) * e * e)).sum(1),
                ]
            )
        )
    return parts[0] + parts[1]


@lru_cache(None)
def kernels(rate):
    t = np.arange(-14 * rate, 14 * rate + 1) / rate
    g = phi(t)
    return g, t * g, (t * t - 1) * g, (t * t - 3) * t * g


def scatter(s, rate):
    # Local interpolation of translated Gaussian kernels only. The law stays atomic.
    z = s * rate
    j = np.floor(z).astype(int)
    x = z - j
    nodes = np.arange(-5, 7)
    diff = x[:, None] - nodes
    denom = np.array([(-1) ** n * comb(11, n) for n in range(12)])
    exact = x == 0
    diff[exact, 5] = 1.0
    coeff = denom / diff
    coeff[exact] = 0.0
    coeff[exact, 5] = 1.0
    coeff /= coeff.sum(1, keepdims=True)
    return j[:, None] + nodes, coeff


def fast(s, w, rate=16, *, reflect=True):
    """Gaussian sums on a uniform auxiliary grid, using real-space convolutions."""
    inds, basis = scatter(s, rate)
    width = np.abs(inds).max() + 14 * rate + 1
    inds += width
    cloud = np.bincount(
        inds.ravel(), weights=(basis * w[:, None]).ravel(), minlength=2 * width + 1
    )
    if reflect:  # Symmetric callers supply only the nonnegative half.
        cloud += cloud[::-1].copy()
    g, g1, g2, g3 = kernels(rate)

    def conv(a, b):
        return np.convolve(a, b, "same")

    # d(y)=h(y)-y. Positive conditional densities are checked independently by dense sums.
    den = conv(cloud, g)
    d = -conv(cloud, g1) / np.maximum(den, 1e-290)
    d = np.clip(d, -15, 15)
    q = d * d

    def sample(a):
        return np.einsum("ij,ij->i", basis, a[inds]) / rate

    return (
        1 + sample(conv(q, g) - 2 * conv(d, g1)),
        sample(2 * conv(d, g2) - conv(q, g1)),
        sample(conv(q, g2) - 2 * conv(d, g3)),
    )


def evaluate(model, state):
    w, m = model.moments(state.cuts)
    s = state.s
    R, D, H = dense(s, w) if len(s) < 48 else fast(s, w)
    cost = model.K * (model.sigma**2 + 2 * (w * s - 2 * m) @ s) + 2 * w @ R
    return Energy(float(cost), w, m / w, R, D, H)


def check(model, state, mesh=0.04, batch=128):
    """Independent direct integration, also for many particles. Memory O(batch * grid)."""
    s = state.s
    w, m = model.moments(state.cuts)
    y = np.arange(0.0, s[-1] + 12.0, mesh)
    den = np.zeros_like(y)
    num = np.zeros_like(y)
    for i in range(0, len(s), batch):
        t = s[i : i + batch, None]
        p = w[i : i + batch, None] * phi(y - t)
        q = w[i : i + batch, None] * phi(y + t)
        den += (p + q).sum(0)
        num += (t * (p - q)).sum(0)
    h = num / den
    mse = 0.0
    for i in range(0, len(s), batch):
        t = s[i : i + batch, None]
        loss = phi(y - t) * (t - h) ** 2 + phi(y + t) * (t + h) ** 2
        loss[:, 0] *= 0.5
        mse += 2 * mesh * (w[i : i + batch] @ loss.sum(1))
    move = model.K * (model.sigma**2 + 2 * (w * s - 2 * m) @ s)
    return dict(cost=float(move + mse), movement=float(move), mse=float(mse))
