"""A frozen receiver, its response envelope and adaptive compression."""

from dataclasses import dataclass
from heapq import heappush, heappop

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import fftconvolve

from .model import phi
from .transport import Cells, power


class Bob:
    """Posterior mean for continuous unit Gaussian noise."""

    def __init__(self, cells):
        live = cells.mass > 0
        self.s = cells.sites[live]
        self.logp = np.log(cells.mass[live])

    def __call__(self, y):
        y = np.asarray(y, float)
        out = np.empty(y.size)
        for start in range(0, y.size, 2048):
            obs = y.ravel()[start : start + 2048, None]
            scores = self.logp - 0.5 * (obs - self.s) ** 2
            w = np.exp(scores - scores.max(1, keepdims=True))
            out[start : start + len(obs)] = (w @ self.s) / w.sum(1)
        return out.reshape(y.shape)

    def risk(self, sites, step=0.04):
        """Direct integration independent of the convolution used for proposals."""
        y = np.arange(sites[0] - 11, sites[-1] + 11, step)
        h = self(y)
        result = np.empty(len(sites))
        for i in range(0, len(sites), 128):
            s = sites[i : i + 128, None]
            result[i : i + len(s)] = step * np.sum(phi(y - s) * (s - h) ** 2, axis=1)
        return result

    def score(self, cells):
        return float(cells.movement + cells.mass @ self.risk(cells.sites))


@dataclass(frozen=True)
class Mesh:
    cells: Cells
    prices: np.ndarray
    spline: CubicSpline

    def site(self, means):
        """Look up the best mesh action at each input mean."""
        ids = np.searchsorted(self.cells.cuts, means)
        return self.cells.sites[ids]


@dataclass(frozen=True)
class Response(Mesh):
    lower: float
    upper: float


def response(source, K, bob, step):
    """Numerical lower/upper estimates for Alice's unrestricted frozen cost."""
    r0 = bob.risk(np.array([0.0]))[0]
    radius = source.radius + np.sqrt(source.radius**2 + r0 / K)
    radius = max(radius, abs(bob.s).max()) + 1
    size = int(np.ceil(radius / step)) + 1
    pad = int(np.ceil(11 / step))
    s = step * np.arange(-size, size + 1)
    h = bob(step * np.arange(-size - pad, size + pad + 1))
    kernel = step * phi(step * np.arange(-pad, pad + 1))
    # Two convolutions evaluate E[(s - h(s+Z))^2] on a fine working mesh.
    r = (
        s**2
        - 2 * s * fftconvolve(h, kernel, "valid")
        + fftconvolve(h * h, kernel, "valid")
    )
    spline = CubicSpline(s, r)
    cells, prices = power(source, K, s, r)
    upper = cells.movement + cells.mass @ prices

    # Bound the error of linear interpolation in the action variable.
    # The fourth derivative bound uses the L2 norms of Gaussian Hermite scores.
    d = abs(s[-1]) + abs(bob.s).max()
    fourth = 12 * np.sqrt(2) + 8 * d * np.sqrt(6) + d * d * np.sqrt(24)
    second = 2 * K + np.diff(r, n=2) / step**2
    curvature = np.maximum.reduce(
        [second[:-2], second[1:-1], second[2:], np.zeros_like(second[1:-1])]
    )
    discount = step**2 / 8 * (curvature + 5 * step**2 * fourth / 24)
    relaxed, low = power(source, K, s[2:-2], r[2:-2] - discount)
    lower = relaxed.movement + relaxed.mass @ low - source.tail_cost(K, r0)
    return Response(cells, prices, spline, max(0.0, float(lower)), float(upper))


def polish(x, start, spline, K):
    """Continuous site descent for fixed means. Keep any better starting site."""
    s = np.asarray(start, float)
    for _ in range(4):
        curvature = 2 * K + spline(s, 2)
        grad = 2 * K * (s - x) + spline(s, 1)
        trial = s - grad / np.maximum(curvature, 2 * K)
        trial = np.clip(trial, spline.x[0], spline.x[-1])
        better = K * (trial - x) ** 2 + spline(trial) < K * (s - x) ** 2 + spline(s)
        s = np.where(better, trial, s)
    return s


def compress(frozen, K, budget, *, moments=None):
    """Greedily join neighboring groups by their actual mesh response loss."""
    cells = frozen.cells
    p, m = (cells.mass, cells.moment) if moments is None else moments
    active = p > 0
    p, m = p[active], m[active]
    n = len(p)

    # Omit the common input second moment from every group price.
    def optimum(weight, moment):
        j = np.searchsorted(cells.cuts, moment / weight)
        s = cells.sites[j]
        return (K * s * s + frozen.prices[j]) * weight - 2 * K * s * moment

    value = optimum(p, m)
    left, right = np.arange(n) - 1, np.arange(n) + 1
    version = np.zeros(n, int)
    heap = []

    def offer(i):
        if i < 0 or right[i] >= n:
            return
        j = right[i]
        loss = optimum(p[i] + p[j], m[i] + m[j]) - value[i] - value[j]
        heappush(heap, (loss, i, j, version[i], version[j]))

    for i in range(n):
        offer(i)
    total_loss = 0.0
    for _ in range(n - budget):
        while True:
            loss, i, j, vi, vj = heappop(heap)
            if version[i] == vi and version[j] == vj:
                break
        total_loss += loss
        version[i] += 1
        version[j] += 1
        p[i] += p[j]
        m[i] += m[j]
        p[j] = 0
        value[i] = optimum(p[i], m[i])
        right[i] = right[j]
        if right[i] < n:
            left[right[i]] = i
        offer(left[i])
        offer(i)
    means = m[p > 0] / p[p > 0]
    sites = polish(means, frozen.site(means), frozen.spline, K)
    return np.unique(frozen.site(means)), np.unique(sites), float(total_loss)
