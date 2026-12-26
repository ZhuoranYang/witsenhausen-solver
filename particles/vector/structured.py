"""Lattice outer alphabet with shared residual levels, for simultaneous vector control."""

from dataclasses import asdict, dataclass
from functools import cached_property

import numpy as np


def layout(d, family):
    """Coordinate units and shifts at unit minimum distance."""
    if family == "RM16" and d == 16:
        # All 32 affine binary functions evaluated at the sixteen 4-bit words.
        bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
        code = (bits @ bits.T) % 2
        return np.ones(16) / np.sqrt(2), np.vstack([code, 1 - code]) * 0.5
    if family == "Z":
        return np.ones(d), (0.0,)
    if family == "A2" and d == 2:
        return np.array([0.5, np.sqrt(0.75)]), (0.0,)
    if (family == "D" and d >= 2) or (family == "E8" and d == 8):
        return np.ones(d) / np.sqrt(2), (0.0, 0.5) if family == "E8" else (0.0,)
    raise ValueError("Invalid lattice and dimension")


def closest(x, unit, shifts, parity=True):
    """Round in each coset, repairing parity by the least extra squared distance."""
    best = None
    for shift in shifts:
        z = x / unit - shift
        n = np.rint(z)
        if parity:
            r = z - n
            flip = np.argmin(unit**2 * (1 - 2 * np.abs(r)), axis=1)
            row = np.arange(len(x))
            n[row, flip] += (n.sum(1) % 2) * np.where(r[row, flip] >= 0, 1.0, -1.0)
        q = (n + shift) * unit
        if best is None:
            best = q
        else:
            use = np.sum((x - q) ** 2, axis=1) < np.sum((x - best) ** 2, axis=1)
            best[use] = q[use]
    return best


def combine(a, b):
    return a[0] * b[0] + a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def moments(target, precision, unit, shift, parity, radius):
    # Positive prefix/suffix sums avoid cancelling nearly equal parity probabilities.
    z = target / unit - shift
    near = np.rint(z)
    r = z - near
    even = np.zeros_like(z)
    odd = np.zeros_like(z)
    me = np.zeros_like(z)
    mo = np.zeros_like(z)
    for j in range(-radius, radius + 1):
        delta = (j - r) * unit
        w = np.exp(-0.5 * precision * delta**2)
        if j % 2:
            odd += w
            mo += w * delta
        else:
            even += w
            me += w * delta
    if not parity:
        return (me + mo) / (even + odd), 1.0
    swap = near % 2 == 1
    a, b = np.where(swap, odd, even).T, np.where(swap, even, odd).T
    c, e = np.where(swap, mo, me).T, np.where(swap, me, mo).T
    prefix = [(1.0, 0.0)]
    for i in range(z.shape[1]):
        prefix.append(combine(prefix[-1], (a[i], b[i])))
    suffix = (1.0, 0.0)
    out = np.empty_like(z)
    for i in reversed(range(z.shape[1])):
        u, v = combine(prefix[i], suffix)
        out[:, i] = c[i] * u + e[i] * v
        suffix = combine(suffix, (a[i], b[i]))
    return out, prefix[-1][0][:, None]


def posterior(target, precision, unit, shifts, parity, radius=3):
    """Mean of the discrete Gaussian centered at target with scalar precision."""
    num, den = 0.0, 0.0
    for shift in shifts:
        m, w = moments(target, precision, unit, shift, parity, radius)
        num = num + m
        den = den + w
    return target + num / den


@dataclass(frozen=True)
class Policy:
    d: int
    family: str
    spacing: float
    gain: float
    slope: float
    variance: float
    levels: tuple = ()
    sigma: float = 5.0

    @cached_property
    def geometry(self):
        unit, shifts = layout(self.d, self.family)
        return unit * self.spacing, shifts, self.family != "Z"

    def centers(self, x):
        return closest(x, *self.geometry)

    def send(self, x, q=None):
        if q is None:
            q = self.centers(x)
        u = x - q
        if len(self.levels):
            nodes = np.asarray(self.levels)
            u = nodes[np.searchsorted((nodes[:-1] + nodes[1:]) / 2, u)]
        return self.gain * q + self.slope * u

    def decoder_parameters(self, y):
        # Moment-matched Gaussian approximation inside each cell.
        v = self.variance
        prior = self.sigma**2 + v
        gain = self.gain - self.slope * v / prior
        residual = self.slope**2 * v * self.sigma**2 / prior
        precision = 1 / prior + gain**2 / (1 + residual)
        target = gain * y / ((1 + residual) * precision)
        return target, precision, gain, residual

    def decode(self, y, radius=3):
        target, precision, gain, residual = self.decoder_parameters(y)
        mean = posterior(target, precision, *self.geometry, radius=radius)
        return (gain * mean + residual * y) / (1 + residual)

    def spec(self):
        return asdict(self)


def quantize(samples, count, initial=None, steps=30):
    """Symmetric scalar Lloyd fit on pooled within-cell coordinates using prefix sums."""
    data = np.sort(np.abs(samples.ravel()))
    if count < 3 or count % 2 != 1:
        raise ValueError("Odd level count >= 3 required")
    total = np.r_[0.0, np.cumsum(data)]
    nodes = (
        np.linspace(0, data[-1], 1 + count // 2)
        if initial is None
        else initial[count // 2 :].copy()
    )
    for _ in range(steps):
        cuts = np.r_[np.searchsorted(data, (nodes[1:] + nodes[:-1]) / 2), len(data)]
        if np.any(np.diff(cuts) == 0):
            raise ValueError("Empty residual level")
        nodes[1:] = np.diff(total[cuts]) / np.diff(cuts)
    return np.r_[-nodes[:0:-1], nodes]


def merge(samples, levels, budget):
    """Symmetric adjacent Ward merges with center held at zero."""
    if budget < 3 or budget % 2 == 0 or budget > len(levels):
        raise ValueError("Invalid residual merge budget")
    nodes = levels[len(levels) // 2 :].copy()
    w = np.bincount(
        np.searchsorted((nodes[1:] + nodes[:-1]) / 2, np.abs(samples.ravel())),
        minlength=len(nodes),
    ).astype(float)
    while len(nodes) > 1 + budget // 2:
        penalty = w[:-1] * w[1:] / (w[:-1] + w[1:]) * np.diff(nodes) ** 2
        penalty[0] = w[1] * nodes[1] ** 2
        j = np.argmin(penalty)
        if j:
            nodes[j] = (nodes[j] * w[j] + nodes[j + 1] * w[j + 1]) / (w[j] + w[j + 1])
        w[j] += w[j + 1]
        w = np.delete(w, j + 1)
        nodes = np.delete(nodes, j + 1)
    return np.r_[-nodes[:0:-1], nodes]
