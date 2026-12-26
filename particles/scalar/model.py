"""Odd transports of a scalar Gaussian. Store the positive source half only."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


def phi(x):
    return np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def posterior(y, s, w):
    p = w[:, None] * phi(y - s[:, None])
    q = w[:, None] * phi(y + s[:, None])
    return s @ (p - q) / (p + q).sum(0)


@dataclass(frozen=True)
class Model:
    k: float = 0.2
    sigma: float = 5.0

    def __post_init__(self):
        if self.k <= 0 or self.sigma <= 0:
            raise ValueError("Positive k and sigma required")

    @property
    def K(self):
        return self.k * self.k

    def density(self, x):
        return phi(x / self.sigma) / self.sigma

    def moments(self, cuts):
        z = np.r_[0.0, cuts, np.inf] / self.sigma
        return -np.diff(ndtr(-z)), -self.sigma * np.diff(phi(z))


@dataclass
class Law:
    s: np.ndarray
    cuts: np.ndarray
    center: bool

    def valid(self):
        return (
            len(self.s) == len(self.cuts) + 1
            and np.isfinite(self.s).all()
            and np.all(np.diff(self.s) > 1e-11)
            and np.all(np.diff(np.r_[0.0, self.cuts]) > 1e-10)
            and (self.s[0] == 0 if self.center else self.s[0] > 1e-11)
        )

    @property
    def count(self):
        return 2 * len(self.s) - int(self.center)

    def groups(self, gap=1.0):
        return np.r_[0, 1 + np.flatnonzero(np.diff(self.s) > gap), len(self.s)]

    def encode(self, x):
        x = np.asarray(x)
        return np.where(x < 0, -1, 1) * self.s[np.searchsorted(self.cuts, np.abs(x))]

    def spec(self):
        return dict(
            type="odd_piecewise_affine",
            breakpoints=self.cuts.tolist(),
            intercepts=self.s.tolist(),
            slopes=[0.0] * len(self.s),
        )


def initial(model, center=True, crowded=False):
    if not crowded:
        return Law(
            np.array([0.0 if center else model.sigma * np.sqrt(2 / np.pi)]),
            np.empty(0),
            center,
        )
    a = np.arange(0 if center else 1, 3 * model.sigma, 2.0)
    # Start with close pairs near a deliberately overpopulated regular grid.
    if not len(a):
        return initial(model, center, False)
    a = np.sort(np.r_[a - 0.08, a + 0.08])
    if center:
        a[0] = 0.0
    return Law(a, (a[:-1] + a[1:]) / 2, center)
