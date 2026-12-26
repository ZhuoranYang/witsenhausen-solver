"""Standalone checks for odd piecewise-affine scalar controllers.

Integrate over Gaussian source panels split at all sender cuts, then marginalize
the Gaussian observation channel. Truncation and mesh comparisons are numerical
diagnostics, not interval enclosures.
"""

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

from particles.scalar.model import phi


@lru_cache
def rule(order):
    return leggauss(order)


class ScalarPair:
    def __init__(self, spec, sigma, order=12):
        if spec["type"] != "odd_piecewise_affine" or sigma <= 0:
            raise ValueError("Expected an odd scalar table and positive sigma")
        self.cuts = np.asarray(spec["breakpoints"], dtype=float)
        self.a = np.asarray(spec["intercepts"], dtype=float)
        self.b = np.asarray(spec["slopes"], dtype=float)
        if (
            len(self.a) != len(self.cuts) + 1
            or self.a.shape != self.b.shape
            or not np.isfinite(np.r_[self.cuts, self.a, self.b, sigma]).all()
            or np.any(np.diff(np.r_[0.0, self.cuts]) <= 0)
        ):
            raise ValueError("Inconsistent scalar table")
        # Width at most one standard deviation in both input and signal space.
        edges = np.r_[0.0, self.cuts[self.cuts < 12 * sigma], 12 * sigma]
        widths = np.diff(edges)
        counts = np.maximum(
            1,
            np.ceil(
                widths * np.maximum(1 / sigma, np.abs(self.b[: len(widths)]))
            ).astype(int),
        )
        i = np.repeat(np.arange(len(widths)), counts)
        j = np.arange(len(i)) - np.repeat(np.cumsum(counts) - counts, counts)
        nodes, weights = rule(order)
        half = (widths / counts)[i, None] / 2
        x = edges[i, None] + half * (2 * j[:, None] + 1 + nodes)
        self.x = x.ravel()
        self.s = self.send(self.x)
        self.w = (half * weights * phi(x / sigma) / sigma).ravel()
        self.signals = np.r_[-self.s, self.s]
        self.masses = np.tile(self.w, 2)
        # Collapse identical values in flat cells.
        if not self.b.any():
            self.signals, labels = np.unique(self.signals, return_inverse=True)
            self.masses = np.bincount(labels, weights=self.masses)

    def send(self, x):
        x = np.asarray(x)
        idx = np.searchsorted(self.cuts, np.abs(x))
        return np.where(x < 0, -1, 1) * (self.a[idx] + self.b[idx] * np.abs(x))

    def _posterior(self, y):
        flat = np.asarray(y).reshape(-1)
        s = self.signals
        batch = max(1, 500000 // len(s))
        for start in range(0, len(flat), batch):
            obs = flat[start : start + batch, None]
            joint = phi(obs - s) * self.masses
            density = joint.sum(axis=1)
            good = density > 1e-280
            mean = np.empty(len(obs))
            np.divide(joint @ s, density, out=mean, where=good)
            if not np.all(good):
                logits = obs[~good] * s - s * s / 2 + np.log(self.masses)
                prob = np.exp(logits - logits.max(axis=1, keepdims=True))
                mean[~good] = (prob @ s) / prob.sum(axis=1)
            yield mean, joint

    def decode(self, y):
        if not np.size(y):
            return np.empty(np.shape(y))
        return np.concatenate([h for h, _ in self._posterior(y)]).reshape(np.shape(y))

    def score(self, k, dy):
        movement = float(2 * self.w @ ((self.x - self.s) ** 2))
        # The observation integrand is even. Center around Bob before squaring.
        grid = np.arange(0, np.max(np.abs(self.s)) + 12, dy)
        parts = [
            (joint * (self.signals - h[:, None]) ** 2).sum(axis=1)
            for h, joint in self._posterior(grid)
        ]
        residual = np.concatenate(parts)
        residual[0] *= 0.5
        mmse = float(2 * dy * residual.sum())
        return dict(
            cost=k * k * movement + mmse,
            stage1=k * k * movement,
            mmse=mmse,
            second_moment=float(2 * self.w @ (self.s**2)),
        )

    def distance(self, gain):
        return float(np.sqrt(2 * self.w @ ((self.s - gain * self.x) ** 2)))


def evaluate(spec, k, sigma, gain=0.0):
    coarse = ScalarPair(spec, sigma, 8).score(k, 0.125)
    pair = ScalarPair(spec, sigma, 12)
    fine = pair.score(k, 0.0625)
    delta = abs(fine["cost"] - coarse["cost"])
    fine.update(
        mesh_difference=delta,
        error_estimate=max(delta, 128 * np.finfo(float).eps * fine["cost"]),
    )
    return fine, pair.distance(gain)
