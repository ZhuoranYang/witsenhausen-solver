"""Refine the separated groups found by particles and project them onto local lines."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import root

from .model import phi
from .quadrature import ScalarPair, rule


class Branches:
    def __init__(self, spec, k, sigma=5.0, order=48):
        self.k, self.sigma = k, sigma
        pair = ScalarPair(spec, sigma)
        jumps = np.diff(pair.a) + pair.cuts * np.diff(pair.b)
        self.cuts = pair.cuts[jumps > 1]
        self.center = pair.a[0] == 0.0
        nodes, weights = rule(order)
        self.t = np.r_[-1.0, nodes, 1.0]
        self.w = np.r_[0.0, weights, 0.0]
        if not len(self.cuts) or self.cuts[-1] >= 10 * sigma:
            raise ValueError(
                "Expected separated branches inside the integration window"
            )
        self.dy = 0.0625
        self.y = np.arange(-70, 70.01, self.dy)
        x, _ = self.panels(self.cuts)
        # Take the one-sided values at the cuts.
        left = np.r_[0.0, self.cuts]
        right = np.r_[self.cuts, 10 * sigma]
        x[:, 0] = np.nextafter(left, right)
        x[:, -1] = np.nextafter(right, left)
        self.initial = np.r_[pair.send(x).ravel(), self.cuts]

    def panels(self, cuts):
        edges = np.r_[0.0, cuts, 10 * self.sigma]
        half = np.diff(edges)[:, None] / 2
        x = edges[:-1, None] + (self.t + 1) * half
        return x, self.w * half * phi(x / self.sigma) / self.sigma

    def unpack(self, v):
        return v[: -len(self.cuts)].reshape(-1, len(self.t)), v[-len(self.cuts) :]

    def update(self, v):
        sites, cuts = self.unpack(v)
        x, w = self.panels(cuts)
        s = sites.ravel()
        z = self.y - s[:, None]
        prob = phi(z)
        pos = w.ravel() @ prob
        moment = (w.ravel() * s) @ prob
        density = pos + pos[::-1]
        good = density > 1e-280
        h = np.empty_like(density)
        np.divide(moment - moment[::-1], density, out=h, where=good)
        if not good.all():
            # Short codebooks can put the ends of the observation grid more
            # than 40 noise scales from every signal. Normalize in log space.
            weights = w.ravel()
            live = weights > 0
            support = np.r_[s[live], -s[live]]
            logits = (
                np.log(np.tile(weights[live], 2))
                - 0.5 * (self.y[~good, None] - support) ** 2
            )
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            h[~good] = (probs @ support) / probs.sum(axis=1)
        # Differentiate the Gaussian density with Bob fixed.
        e = s[:, None] - h
        p = prob * self.dy
        risk = np.sum(p * e**2, axis=1)
        slope = np.sum(p * e * (2 + z * e), axis=1)
        curvature = np.sum(p * (2 + 4 * z * e + (z * z - 1) * e**2), axis=1)
        denom = 2 * self.k**2 + curvature
        grad = 2 * self.k**2 * (s - x.ravel()) + slope
        delta = -grad / denom
        r = risk.reshape(x.shape)
        lft, rgt = sites[:-1, -1], sites[1:, 0]
        crossing = (lft + rgt) / 2 + (r[1:, 0] - r[:-1, -1]) / (
            2 * self.k**2 * (rgt - lft)
        )
        new_x, _ = self.panels(crossing)
        delta += 2 * self.k**2 * (new_x - x).ravel() / denom
        if self.center:
            delta[0] = -s[0]
        return (
            np.r_[delta, crossing - cuts],
            float(2 * w.ravel() @ (self.k**2 * (s - x.ravel()) ** 2 + risk)),
            denom.reshape(x.shape),
        )

    def refine(self, log):
        def residual(v):
            step, cost, _ = self.update(v)
            log.add("branches", "evaluate", cost, residual=float(np.max(abs(step))))
            return step

        sol = root(
            residual,
            self.initial,
            method="anderson",
            options=dict(fatol=5e-11, maxiter=100, jac_options=dict(alpha=1.0, M=5)),
        )
        step, cost, curvature = self.update(sol.x)
        sites, cuts = self.unpack(sol.x)
        x, _ = self.panels(cuts)
        if (
            max(abs(step)) > 1e-9
            or np.min(curvature) <= 0
            or np.min(np.diff(x.ravel())) < -1e-10
        ):
            raise ArithmeticError((sol.message, max(abs(step)), curvature.min()))
        if self.center:
            sites[0, 0] = 0
        return [
            CubicSpline(
                a, s, bc_type=((1, 2 * self.k**2 / d[0]), (1, 2 * self.k**2 / d[-1]))
            )
            for a, s, d in zip(x, sites, curvature)
        ], cost


def export(branches, budget, sigma=5.0):
    """Allocate the half-budget by estimated local fourth-order approximation error."""
    grids = [np.linspace(b.x[0], b.x[-1], 4097) for b in branches]
    cdfs = []
    for b, x in zip(branches, grids):
        density = (phi(x / sigma) * b(x, 2) ** 2 / np.maximum(b(x, 1), 1e-8)) ** 0.2
        cdfs.append(np.r_[0, np.cumsum(density[1:] + density[:-1]) * np.diff(x)[0] / 2])
    load = np.array([v[-1] for v in cdfs])
    counts = np.ones(len(load), dtype=int)
    if budget < len(load):
        raise ValueError("Every branch needs at least one piece")
    for _ in range(budget - len(load)):
        counts[np.argmax(load / (counts + 0.5))] += 1
    nodes, weights = rule(16)
    cuts, slopes, offsets = [], [], []
    for b, x, cdf, n in zip(branches, grids, cdfs, counts):
        edges = np.interp(np.linspace(0, cdf[-1], n + 1), cdf, x)
        midpoint = (edges[1:] + edges[:-1])[:, None] / 2
        t = midpoint + np.diff(edges)[:, None] * nodes / 2
        y = b(t)
        w = phi(t / sigma) * weights / np.maximum(b(t, 1), 1e-8)
        w /= w.sum(axis=1, keepdims=True)
        mean = (w * t).sum(axis=1, keepdims=True)
        target = (w * y).sum(axis=1, keepdims=True)
        if b.x[0] == 0 and b(0) == 0:
            mean[0] = target[0] = 0
        slope = (w * (t - mean) * (y - target)).sum(axis=1) / (w * (t - mean) ** 2).sum(
            axis=1
        )
        offsets.extend((target[:, 0] - mean[:, 0] * slope).tolist())
        slopes.extend(slope.tolist())
        cuts.extend(edges[:-1].tolist())
    return dict(
        type="odd_piecewise_affine",
        breakpoints=cuts[1:],
        intercepts=offsets,
        slopes=slopes,
    )
