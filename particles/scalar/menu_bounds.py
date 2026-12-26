"""Simultaneous bounds for a known finite input alphabet with unknown weights."""

from dataclasses import dataclass

import numpy as np
from scipy.special import betaincinv

from .menu import Menu, Policy, Step


def probability_box(counts, alpha):
    """Bonferroni over exact binomial tail inversions, including zero counts."""
    c = np.asarray(counts)
    if (
        c.ndim != 1
        or c.dtype.kind not in "iu"
        or (c < 0).any()
        or c.sum() == 0
        or not 0 < alpha < 1
    ):
        raise ValueError(
            "Expected nonnegative integer counts with positive total and 0 < alpha < 1"
        )
    n = int(c.sum())
    c = c.astype(float)
    tail = alpha / (2 * len(c))
    lo, hi = np.zeros_like(c), np.ones_like(c)
    seen, missing = c > 0, c < n
    lo[seen] = betaincinv(c[seen], n - c[seen] + 1, tail)
    hi[missing] = 1 - betaincinv(n - c[missing], c[missing] + 1, tail)
    return lo, hi


@dataclass(frozen=True)
class Guard:
    """Compare any frozen policy to a reference menu on the same problem."""

    low: np.ndarray
    high: np.ndarray
    baseline: np.ndarray
    floor: float

    def regret(self, policy: Policy):
        """Upper bound the policy's excess over the reference optimum."""
        return self.worst(policy.loss - self.baseline) - self.floor

    def change(self, current: Policy, proposal: Policy):
        """Return the worst paired change. Switch only if this is negative."""
        return self.worst(proposal.loss - current.loss)

    def worst(self, excess):
        """Maximize a conditional cost vector inside the probability box."""
        if excess.shape != self.low.shape:
            raise ValueError("Expected one cost per input")
        weights = self.low.copy()
        remaining = 1.0 - weights.sum()
        for i in np.argsort(-excess):
            add = min(remaining, self.high[i] - weights[i])
            weights[i] += add
            remaining -= add
        return float(weights @ excess)


def build_guard(reference: Menu, counts, *, alpha=0.05, max_width=None):
    """Use only counts, with no access to the test law or to a fitted policy."""
    lo, hi = probability_box(counts, alpha)
    if len(lo) != len(reference.x):
        raise ValueError("Expected one count per input")
    # The best possible movement at each x is common to both comparisons.
    # All remaining losses are nonnegative. Drop the unknown residual mass.
    base = reference.move.min(axis=1)
    path = reference.search(lo / lo.sum(), max_width=max_width)
    last = list(path)[-1]
    floor = max(0.0, lo.sum() * last.lower - lo @ base)
    return Guard(lo, hi, base, floor)


@dataclass(frozen=True)
class Comparison:
    original: list[Step]
    expanded: list[Step]
    guard: Guard
    worst_change: float

    @property
    def selected(self):
        path = self.expanded if self.worst_change < 0 else self.original
        return path[-1].best


def compare(menu: Menu, reference: Menu, counts, *, alpha=0.05, max_width=None):
    """Train both controllers and switch only on a paired improvement."""
    if not np.array_equal(menu.x, reference.x):
        raise ValueError("Both menus must use the same input alphabet")
    indices = np.searchsorted(reference.s, menu.s)
    if (
        np.any(indices == len(reference.s))
        or not np.array_equal(reference.s[indices], menu.s)
        or not np.array_equal(reference.move[:, indices], menu.move)
        or reference.channel.shape[1] != menu.channel.shape[1]
        or not np.allclose(reference.channel[indices], menu.channel, atol=0, rtol=1e-12)
    ):
        raise ValueError(
            "Expected a nested menu with the same movement costs and channel"
        )
    guard = build_guard(reference, counts, alpha=alpha, max_width=max_width)
    q = np.asarray(counts) / np.sum(counts)
    limit = None if max_width is None else min(max_width, len(menu.s) - 1)
    original = list(menu.search(q, max_width=limit))
    expanded = list(reference.search(q, max_width=max_width))
    change = guard.change(original[-1].best, expanded[-1].best)
    return Comparison(original, expanded, guard, change)
