"""Gaussian full-line polish of both cuts and sites with a refitted receiver."""

import numpy as np

from .energy import fast
from .model import phi
from .move import direction
from .response import Bob
from .transport import partition


def _metric(source, K, cells):
    """Envelope gradient and a tridiagonal metric, in alternating site/cut order."""
    s, c, p = cells.sites, cells.cuts, cells.mass
    mean = cells.moment / p
    risk, slope, curvature = fast(s, p, reflect=False)
    density = phi(c / source.sigma) / source.sigma
    grad = np.empty(2 * len(s) - 1)
    diag = np.empty_like(grad)
    off = np.empty(len(grad) - 1)
    grad[::2] = p * (2 * K * (s - mean) + slope)
    grad[1::2] = density * (K * ((c - s[:-1]) ** 2 - (c - s[1:]) ** 2) - np.diff(risk))
    diag[::2] = p * (2 * K + np.maximum(0, curvature))
    diag[1::2] = 2 * K * density * np.diff(s)
    off[::2] = 2 * K * density * (mean[:-1] - c)
    off[1::2] = 2 * K * density * (c - mean[1:])
    return cells.movement + p @ risk, grad, diag, off


def joint_polish(source, K, initial, steps=60):
    """Keep the original if independent direct quadrature rejects the result."""
    if source.x is not None:
        raise ValueError("Joint polish requires a Gaussian source")
    if initial.mass.min() < 1e-25:
        return initial
    current = initial
    memory = []
    value, grad, diag, off = _metric(source, K, current)
    for _ in range(steps):
        step = direction(grad, diag, off, memory)
        slope = grad @ step
        if not slope < -1e-16:
            break
        for halvings in range(25):
            change = step * 0.5**halvings
            s = current.sites + change[::2]
            c = current.cuts + change[1::2]
            if (
                np.any(np.diff(s) <= 0)
                or np.any(np.diff(c) <= 0)
                or np.max(np.abs(s)) > max(12 * source.sigma, 40)
            ):
                continue
            trial = partition(source, K, s, c)
            if trial.mass.min() < 1e-25:
                continue
            result = _metric(source, K, trial)
            if result[0] <= value + 2e-4 * 0.5**halvings * slope:
                break
        else:
            break
        current = trial
        delta = result[1] - grad
        dot = change @ delta
        if dot > 1e-20:
            memory.append((change, delta, 1 / dot))
            memory = memory[-6:]
        value, grad, diag, off = result
    if Bob(current).score(current) < Bob(initial).score(initial):
        return current
    return initial
