"""Distribution transfer for a fitted pair and a separate unrestricted converse."""

import numpy as np
from scipy.special import ndtr


def transfer(training_cost, k, distance):
    """Population cost ceiling for frozen Bob with cheapest-row deployment."""
    if (
        min(training_cost, k, distance) < 0
        or not np.isfinite([training_cost, k, distance]).all()
    ):
        raise ValueError("Expected finite nonnegative cost, price and W2 distance")
    return float((np.sqrt(training_cost) + k * distance) ** 2)


def binary_floor(k, distance, intervals=512):
    """Lower bound the optimal team cost given two equiprobable source values."""
    if distance <= 0 or k <= 0 or intervals < 1:
        raise ValueError("Positive price, distance and interval count required")
    # Signal separations beyond 2d lose to sending the common midpoint.
    endpoints = np.linspace(0, 2 * distance, intervals + 1)
    left, right = endpoints[:-1], endpoints[1:]
    movement = (
        k**2
        * np.maximum.reduce((left - distance, distance - right, np.zeros_like(left)))
        ** 2
    )
    # Lower sum for E sech(t Z/2). Dropping the positive tails is safe.
    z = np.linspace(0, 9, 257)
    weights = 2 * np.diff(ndtr(z))
    u = np.exp(-right[:, None] * z[1:] / 2)
    average = (2 * u / (1 + u * u)) @ weights
    mse = left**2 * np.exp(-(right**2) / 8) * average
    return float(np.min(movement + mse) / 4)


def gaussian_floor(k, sigma):
    """Reveal the pair of possible inputs to Bob. No particle restriction."""
    if not np.isfinite([k, sigma]).all() or min(k, sigma) <= 0:
        raise ValueError("Positive finite k and sigma required")

    # Any one separation is valid. Optimize a small family of lower bounds.
    def floor(d):
        fraction = 4 * ndtr(-d / (2 * sigma)) / (1 + np.exp(-((d / sigma) ** 2)))
        return fraction * binary_floor(k, d)

    return max(floor(d) for d in np.linspace(0.1, min(12.0, 5 * sigma), 49))


def bounded_radius(n, diameter, alpha=0.05):
    """Confidence radius for an iid scalar source in a known bounded interval."""
    if (
        not isinstance(n, int)
        or n < 1
        or not np.isfinite(diameter)
        or diameter < 0
        or not 0 < alpha < 1
    ):
        raise ValueError("Expected sample size, known diameter and 0 < alpha < 1")
    # Couple to uniform quantiles. Check n+1 CDF grid points by a union bound.
    cdf = 1 / n + np.sqrt(np.log(2 * (n + 1) / alpha) / (2 * n))
    return float(diameter * np.sqrt(min(1.0, cdf)))
