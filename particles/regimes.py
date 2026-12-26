"""Exact common-gain reference, scalar threshold, and a separate blind linear iteration."""

from math import sqrt

import numpy as np
from scipy.optimize import brentq


def threshold(sigma):
    if sigma <= 0:
        raise ValueError("Positive sigma required")
    if sigma <= 0.5:
        return 0.0
    q = brentq(lambda q: sigma**2 * q * (2 - q) * (1 + q) ** 2 - 1, 0, 1, xtol=1e-15)
    return (2 - q) * sqrt(1 - q * q)


def linear_pair(k, sigma, a):
    v = (sigma * a) ** 2
    b = v / (1 + v)
    move = k * k * sigma**2 * (1 - a) ** 2
    return dict(
        a=float(a),
        bob=float(b),
        movement=float(move),
        estimation=float(b),
        cost=float(move + b),
    )


def best_linear(k, sigma):
    """Find every real stationary candidate. Between critical points k²(a) is monotone."""
    if min(k, sigma) <= 0:
        raise ValueError("Positive k and sigma required")

    def deriv(a):
        return k * k * (a - 1) + a / (1 + (sigma * a) ** 2) ** 2

    # Turning points of a / [(1-a)(1+sigma² a²)²] solve 1 + sigma² a²(4a-3)=0.
    cuts = [0.0, 1.0]
    if sigma > 2:

        def turn(a):
            return 1 + sigma**2 * a * a * (4 * a - 3)

        cuts[1:1] = [brentq(turn, 0, 0.5), brentq(turn, 0.5, 1)]
    choices = []
    for lo, hi in zip(cuts, cuts[1:]):
        if deriv(lo) * deriv(hi) <= 0:
            choices.append(linear_pair(k, sigma, brentq(deriv, lo, hi, xtol=1e-15)))
    best = min(choices, key=lambda row: row["cost"])
    return dict(**best, stationary=[r["a"] for r in choices])


def alternating(k, sigma, signal_power):
    """Start by fitting a linear Bob to the incoming law. No critical curve or optimal gain."""
    b = signal_power / (1 + signal_power)
    for iteration in range(1, 10001):
        a = k * k / (k * k + (1 - b) ** 2)
        v = (a * sigma) ** 2
        new = v / (1 + v)
        residual = abs(new - b)
        if residual < 1e-14:
            break
        b = new
    return dict(
        **linear_pair(k, sigma, a), iterations=iteration, residual=float(residual)
    )


def cases():
    return [
        (k, 5.0)
        for k in [
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.75,
            1.0,
            1.5,
            1.97,
            threshold(5),
            2.0,
            3.0,
        ]
    ] + [
        (0.2, 0.25),
        (0.2, 0.5),
        (1.0, 0.5),
        (0.2, 1.0),
        (threshold(1), 1.0),
        (2.0, 1.0),
        (0.2, 2.0),
        (2.0, 2.0),
        (0.2, 10.0),
        (2.0, 10.0),
    ]


def regime(k, sigma):
    crit = threshold(sigma)
    return dict(
        k=k,
        sigma=sigma,
        critical=crit,
        linear_region=bool(k >= crit),
        linear=best_linear(k, sigma),
    )


def rms(x, s):
    return float(np.sqrt(np.mean((x - s) ** 2)))
