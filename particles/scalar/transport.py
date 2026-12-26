"""Scalar power cells for a Gaussian population or an empirical source."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri

from .model import phi


class Source:
    """Integrate movement exactly given cuts. No observation discretization."""

    def __init__(self, sigma=5.0, *, samples=None):
        self.x = None
        if samples is None:
            if not np.isfinite(sigma) or sigma <= 0:
                raise ValueError("Expected a positive source scale")
            self.second = float(sigma**2)
            self.radius = 8 * sigma
        else:
            x = np.asarray(samples, float)
            if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
                raise ValueError("Expected a nonempty vector of finite draws")
            self.x = np.sort(x)
            self.prefix = np.r_[0.0, self.x.cumsum()]
            self.second = float(np.mean(x**2))
            self.radius = float(max(abs(x)))
        self.sigma = sigma if samples is None else None

    def moments(self, cuts):
        """Cell masses and unnormalized first moments. Ties go left."""
        if self.x is not None:
            ends = np.r_[0, np.searchsorted(self.x, cuts, side="right"), len(self.x)]
            return np.diff(ends) / len(self.x), np.diff(self.prefix[ends]) / len(self.x)
        z = np.r_[-np.inf, cuts, np.inf] / self.sigma
        mass = np.where(z[:-1] >= 0, -np.diff(ndtr(-z)), np.diff(ndtr(z)))
        return mass, -self.sigma * np.diff(phi(z))

    def gaussian_distance(self, sigma):
        """W2 from this source to N(0,sigma^2), by monotone transport."""
        if sigma <= 0 or not np.isfinite(sigma):
            raise ValueError("Invalid Gaussian scale")
        if self.x is None:
            return abs(sigma - self.sigma)
        q = np.linspace(0.0, 1.0, len(self.x) + 1)
        cross = -sigma * self.x @ np.diff(phi(ndtri(q)))
        return float(np.sqrt(max(0.0, self.second + sigma**2 - 2 * cross)))

    def tail_cost(self, K, risk_zero):
        if self.x is not None:
            return 0.0
        z = self.radius / self.sigma
        return 2 * (K * self.second * (ndtr(-z) + z * phi(z)) + risk_zero * ndtr(-z))


@dataclass(frozen=True)
class Cells:
    sites: np.ndarray
    cuts: np.ndarray
    mass: np.ndarray
    moment: np.ndarray
    movement: float

    def send(self, x):
        return self.sites[np.searchsorted(self.cuts, x)]


def partition(source, K, sites, cuts):
    sites, cuts = np.asarray(sites, float), np.asarray(cuts, float)
    if (
        sites.ndim != 1
        or cuts.shape != (len(sites) - 1,)
        or not np.isfinite(np.r_[sites, cuts]).all()
        or np.any(np.diff(sites) <= 0)
        or np.any(np.diff(cuts) <= 0)
    ):
        raise ValueError("Expected increasing sites and one fewer increasing cuts")
    mass, moment = source.moments(cuts)
    movement = K * max(0.0, source.second + (mass * sites - 2 * moment) @ sites)
    return Cells(sites, cuts, mass, moment, float(movement))


def envelope(s, risk, K):
    """Active indices and boundaries of min_i K(x-s_i)^2 + risk_i."""
    active, cuts = [], []
    for i in range(len(s)):
        while active:
            j = active[-1]
            x = (s[j] + s[i]) / 2 + (risk[i] - risk[j]) / (2 * K * (s[i] - s[j]))
            if not cuts or x > cuts[-1]:
                cuts.append(x)
                break
            active.pop()
            cuts.pop()
        active.append(i)
    return np.asarray(active), np.asarray(cuts)


def power(source, K, sites, risk):
    ids, cuts = envelope(sites, risk, K)
    return partition(source, K, sites[ids], cuts), risk[ids]
