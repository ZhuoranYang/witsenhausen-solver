"""Local polynomial transports and conditional-mean regression on fixed observations."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from particles.vector.cosets import tilted
from particles.vector.structured import Policy
from particles.vector.sweep import draws


def baseline(d):
    folder = Path("runs/structured")
    if d == 16:
        spec = json.loads((folder / "cosets.json").read_text())["policy"]
    else:
        spec = json.loads((folder / f"d{d}.json").read_text())["stages"]["affine"][
            "policy"
        ]
    return Policy(**spec)


def radial_limit(p):
    # A2 hexagon circumradius. For D_d round then correct the largest residual.
    radius2 = (
        p.spacing**2 / 3 if p.family == "A2" else p.spacing**2 / 2 * max(1, p.d / 4)
    )
    return radius2 / (p.d * p.variance)


def coefficients(p, delta):
    # b(t) in ordinary powers from basis 1, (t-1), (t-1)^2.
    dc, db, g, h = delta
    return p.gain + dc, np.array([p.slope + db - g + h, g - 2 * h, h])


def certificate(p, delta):
    c, b = coefficients(p, delta)

    # Degree-two Bernstein control values on [0,T] enclose each polynomial.
    def bound(poly):
        a, b1, b2 = poly
        t = radial_limit(p)
        return np.array([a, a + b1 * t / 2, a + b1 * t + b2 * t * t])

    tangential = bound(b)
    return np.r_[tangential, c - tangential, bound(b * np.array([1, 3, 5]))]


def send(p, x, delta):
    q = p.centers(x)
    u = x - q
    t = np.mean(u * u, axis=1, keepdims=True) / p.variance
    c, b = coefficients(p, delta)
    return c * q + (b[0] + t * (b[1] + t * b[2])) * u


def features(y, h):
    r = y - h
    a = np.mean(h * h, axis=1, keepdims=True) / 25 - 1
    b = np.mean(r * r, axis=1, keepdims=True) - 1
    return np.stack([h, r, a * h, a * r, b * r], axis=-1)


def decode(p, y, bob):
    h = p.decode(y)
    return h + features(y, h) @ np.asarray(bob)


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


@dataclass
class Cloud:
    p: Policy
    q: np.ndarray
    u: np.ndarray
    z: np.ndarray
    w: np.ndarray
    e: np.ndarray
    h: np.ndarray

    @classmethod
    def sample(cls, p, power, seed):
        x, z, w = tilted(power, seed) if p.d == 16 else draws(p.d, power, seed)
        q = p.centers(x)
        s = p.send(x, q)
        h = p.decode(s + z)
        return cls(p, q, x - q, z, w, s - h, h)

    @property
    def move(self):
        return (self.p.gain - 1) * self.q + (self.p.slope - 1) * self.u

    @property
    def radius(self):
        return dot(self.u, self.u) / (self.p.d * self.p.variance) - 1

    def shifted(self, delta):
        r = self.radius
        a, b, c, d = delta
        v = a * self.q + (b + c * r + d * r * r)[:, None] * self.u
        weights = self.w * np.exp(dot(self.z, v) - 0.5 * dot(v, v))
        return v, weights

    def design(self):
        return features(self.h + self.e + self.z, self.h)

    def fit_bob(self, delta):
        v, w = self.shifted(delta)
        f = self.design()
        gram = (
            f.reshape(-1, 5).T @ (w[:, None, None] * f).reshape(-1, 5)
        ) / self.u.size
        rhs = f.reshape(-1, 5).T @ (w[:, None] * (self.e + v)).ravel() / self.u.size
        return np.linalg.solve(gram + 1e-9 * np.eye(5), rhs)

    def score(self, delta, bob):
        v, w = self.shifted(delta)
        e = self.e + v - self.design() @ bob
        move = 0.04 * np.mean((self.move + v) ** 2)
        mse = w @ dot(e, e) / self.u.size
        return np.array([move, mse, move + mse])

    def objective(self, bob):
        # Cache scalar products to evaluate value and gradient without a new decoder call.
        e = self.e - self.design() @ bob
        m = self.move
        r = self.radius
        q, u = self.q, self.u
        q2, qu, u2 = dot(q, q), dot(q, u), dot(u, u)
        eq, eu, e2 = dot(e, q), dot(e, u), dot(e, e)
        zq, zu = dot(self.z, q), dot(self.z, u)
        mq, mu, m2 = dot(m, q), dot(m, u), dot(m, m)

        def fun(delta):
            a, b, c, d = delta
            s = b + r * (c + r * d)
            vq = a * q2 + s * qu
            vu = a * qu + s * u2
            v2 = a * vq + s * vu
            loss = e2 + 2 * (a * eq + s * eu) + v2
            w = self.w * np.exp(a * zq + s * zu - v2 / 2)
            val = (0.04 * (m2 + 2 * (a * mq + s * mu) + v2) + w * loss).sum()
            dq = 0.08 * (mq + vq) + w * (2 * (eq + vq) + loss * (zq - vq))
            du = 0.08 * (mu + vu) + w * (2 * (eu + vu) + loss * (zu - vu))
            grad = np.array([dq.sum(), du.sum(), du @ r, du @ (r * r)])
            return val / self.u.size, grad / self.u.size

        return fun


def fit_sender(cloud, degree, bob, trials=None):
    """Fit the fixed-Bob loss with linear sufficient conditions for convex transport."""
    if degree not in (1, 3, 5):
        raise ValueError("Expected degree 1, 3 or 5")
    fun = cloud.objective(bob)
    count = (degree + 3) // 2
    scale = np.array([0.002, 0.004, 0.003, 0.002])

    def f(x):
        value, g = fun(scale * x)
        if trials is not None:
            trials.append([*(scale * x), value])
        return value * 1e6, g * scale * 1e6

    opt = minimize(
        f,
        np.zeros(4),
        jac=True,
        method="SLSQP",
        bounds=[(-3.0, 3.0) if j < count else (0.0, 0.0) for j in range(4)],
        constraints=dict(
            type="ineq", fun=lambda x: certificate(cloud.p, scale * x) - 1e-5
        ),
        options=dict(ftol=1e-10, maxiter=70),
    )
    delta = opt.x * scale
    if not opt.success or min(certificate(cloud.p, delta)) < 0:
        raise ArithmeticError(opt.message)
    return delta
