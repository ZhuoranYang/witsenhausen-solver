"""Fit every local intercept and slope independently, keeping the cuts fixed."""

import numpy as np
from scipy.optimize import minimize

from .model import phi
from .quadrature import ScalarPair


class LocalLines:
    """Quadrature and orthogonal, mass-scaled coordinates for odd affine cells."""

    def __init__(self, spec, k, sigma):
        pair = ScalarPair(spec, sigma, 10)
        self.x, self.w = pair.x, pair.w
        self.k = k
        self.spec = spec
        self.index = np.searchsorted(pair.cuts, self.x)
        n = len(pair.a)
        # Freeze negligible cells beyond the integration window.
        self.mass = np.bincount(self.index, self.w, minlength=n)
        self.active = self.mass > 1e-22
        self.scale = np.sqrt(np.where(self.active, self.mass, 1.0))
        self.mean = (
            np.bincount(self.index, self.w * self.x, minlength=n) / self.scale**2
        )
        self.dx = self.x - self.mean[self.index]
        var = np.bincount(self.index, self.w * self.dx**2, minlength=n)
        self.width = np.sqrt(np.where(self.active, var, 1.0))
        self.start = np.r_[
            (pair.a + pair.b * self.mean) * self.scale, pair.b * self.width
        ]
        self.dy = 0.125
        self.y = np.arange(0, np.max(abs(pair.s)) + 14 + max(abs(self.dx)), self.dy)

    def table(self, parameters):
        c, b = np.split(parameters, 2)
        slopes = b / self.width
        offsets = c / self.scale - slopes * self.mean
        return dict(self.spec, intercepts=offsets.tolist(), slopes=slopes.tolist())

    def loss(self, parameters):
        c, b = np.split(parameters, 2)
        s = (c / self.scale)[self.index] + self.dx * (b / self.width)[self.index]
        if np.max(abs(s)) > self.y[-1] - 9:
            raise ArithmeticError("Sender left the observation window")
        # The posterior mean minimizes the inner loss. Its derivative cancels.
        # Reflection gives h(-y)=-h(y), so only y >= 0 is needed.
        plus = self.y[:, None] - s
        minus = self.y[:, None] + s
        p, q = phi(plus), phi(minus)
        density = (p + q) @ self.w
        h = ((p - q) @ (self.w * s)) / np.maximum(density, 1e-270)
        p[0] *= 0.5
        q[0] *= 0.5
        u, v = s - h[:, None], s + h[:, None]
        risk = self.dy * np.sum(p * u * u + q * v * v, axis=0)
        slope = self.dy * np.sum(
            p * u * (2 + plus * u) + q * v * (2 - minus * v), axis=0
        )
        value = 2 * self.w @ (self.k**2 * (s - self.x) ** 2 + risk)
        grad = 2 * self.w * (2 * self.k**2 * (s - self.x) + slope)
        gc = np.bincount(self.index, grad, minlength=len(c)) / self.scale
        gb = np.bincount(self.index, grad * self.dx, minlength=len(c)) / self.width
        gc[~self.active] = gb[~self.active] = 0
        return float(value), np.r_[gc, gb]


def polish(spec, k, sigma, history):
    local = LocalLines(spec, k, sigma)

    def loss(x):
        cost, grad = local.loss(x)
        history.add("local", "evaluate", cost, gradient=float(np.linalg.norm(grad)))
        return cost, grad

    movement = np.r_[local.scale, local.width]
    bounds = list(zip(local.start - movement, local.start + movement))
    opt = minimize(
        loss,
        local.start,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(ftol=1e-16, gtol=1e-12, maxiter=60, maxls=30),
    )
    return local.table(opt.x), dict(
        iterations=opt.nit, status=str(opt.message), success=bool(opt.success)
    )
