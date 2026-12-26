"""Ordered scalar search for a finite source, signal menu and observation channel.

The optimizer sees only the supplied weights. Probability zero is allowed,
so the returned policy also specifies what to do at unseen source values.
"""

from dataclasses import dataclass
from itertools import combinations_with_replacement, islice

import numpy as np
from scipy.special import ndtr


def _ordered(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all() or (np.diff(a) <= 0).any():
        raise ValueError("Expected a nonempty, finite, strictly increasing vector")
    return a


def gaussian_bins(sites, edges):
    """W[i,j] = P(bin j | site i) for unit Gaussian noise, including both tails."""
    z = np.r_[-np.inf, _ordered(edges), np.inf] - _ordered(sites)[:, None]
    # On the right, subtract survival probabilities to retain small likelihoods.
    return np.where(z[:, :-1] >= 0, -np.diff(ndtr(-z)), np.diff(ndtr(z)))


@dataclass(frozen=True)
class Policy:
    labels: np.ndarray  # index of the signal sent at each possible input
    bob: np.ndarray  # estimate in each observation bin
    loss: np.ndarray  # conditional expected cost at each input, with Bob frozen

    def cost(self, probabilities):
        return float(_weights(probabilities, len(self.loss)) @ self.loss)


def _weights(values, size):
    p = np.asarray(values, dtype=float)
    if (
        p.shape != (size,)
        or not (p >= 0).all()
        or not np.isclose(p.sum(), 1, rtol=1e-12, atol=0)
    ):
        raise ValueError("Expected a probability vector")
    return p / p.sum()


@dataclass(frozen=True)
class Step:
    width: int
    lower: float
    trial: Policy
    best: Policy
    upper: float
    transitions: int

    @property
    def gap(self):
        return max(0.0, self.upper - self.lower)


class Menu:
    """Finite problem. Rows of channel are conditional observation probabilities."""

    def __init__(self, inputs, sites, channel, k=0.2):
        self.x, self.s = _ordered(inputs), _ordered(sites)
        w = np.asarray(channel, dtype=float)
        if (
            w.ndim != 2
            or w.shape[0] != len(self.s)
            or not (w >= 0).all()
            or not np.allclose(w.sum(1), 1, rtol=1e-12, atol=0)
        ):
            raise ValueError("Expected one probability row per site")
        if not np.isfinite(k) or k <= 0:
            raise ValueError("Expected a positive finite price")
        self.channel = w / w.sum(1, keepdims=True)
        self.move = k**2 * (self.x[:, None] - self.s) ** 2

    def fit(self, probabilities, labels):
        """Fit Bob once. Even impossible bins receive a deterministic estimate."""
        p = _weights(probabilities, len(self.x))
        labels = np.asarray(labels)
        if (
            labels.shape != p.shape
            or labels.dtype.kind not in "iu"
            or (labels < 0).any()
            or (labels >= len(self.s)).any()
        ):
            raise ValueError("Expected one valid site index per input")
        masses = np.bincount(labels, weights=p, minlength=len(self.s))
        joint = masses[:, None] * self.channel
        obs = joint.sum(0)
        bob = np.divide(
            self.s @ joint, obs, out=np.full_like(obs, masses @ self.s), where=obs > 0
        )
        risk = np.sum(self.channel * (self.s[:, None] - bob) ** 2, axis=1)
        loss = self.move[np.arange(len(p)), labels] + risk[labels]
        return Policy(labels.copy(), bob, loss)

    def complete(self, probabilities, policy):
        """Give unseen inputs the cheapest signal against the frozen receiver."""
        p = _weights(probabilities, len(self.x))
        risk = np.sum(self.channel * (self.s[:, None] - policy.bob) ** 2, axis=1)
        costs = self.move + risk
        labels = np.where(p == 0, costs.argmin(axis=1), policy.labels)
        return Policy(labels, policy.bob.copy(), costs[np.arange(len(p)), labels])

    def _extensions(self, paths, final):
        n = len(self.x)
        for suffix, (score, history) in paths.items():
            ends = (n,) if final else range(suffix[-1], n + 1)
            for end in ends:
                yield suffix + (end,), score, history

    def _increments(self, i, weights):
        """Variance added by site i, one row per possible local assignment."""
        if weights.shape[1] == 1:
            return np.zeros(len(weights))
        left = i + 1 - weights.shape[1]
        earlier = weights[:, :-1]
        w = self.channel[left:i]
        total = earlier @ w
        moment = (earlier * self.s[left:i]) @ w
        mean = np.divide(moment, total, out=np.zeros_like(total), where=total > 0)
        new = weights[:, -1:] * self.channel[i]
        share = np.divide(
            new, total + new, out=np.zeros_like(total), where=total + new > 0
        )
        return np.sum(total * share * (self.s[i] - mean) ** 2, axis=1)

    def _window(self, p, width):
        # A cut j counts inputs already assigned. States with identical recent
        # cuts have identical future costs, so keep just the cheapest prefix.
        mass = np.r_[0.0, np.cumsum(p)]
        cost = np.vstack(
            [np.zeros(len(self.s)), np.cumsum(p[:, None] * self.move, axis=0)]
        )
        paths = {(0,): (0.0, ())}
        transitions = 0
        for i in range(len(self.s)):
            edges = self._extensions(paths, i == len(self.s) - 1)
            updated = {}
            # Bound intermediate array sizes when the observation grid is large.
            while block := list(islice(edges, 1024)):
                transitions += len(block)
                cuts = np.array([entry[0] for entry in block])
                extra = self._increments(i, np.diff(mass[cuts], axis=1))
                extra += cost[cuts[:, -1], i] - cost[cuts[:, -2], i]
                for (suffix, score, history), delta in zip(block, extra):
                    key = suffix[-(width + 1) :]
                    if key not in updated or score + delta < updated[key][0]:
                        updated[key] = (score + delta, history + (suffix[-1],))
            paths = updated
        lower, ends = min(paths.values())
        labels = np.repeat(np.arange(len(self.s)), np.diff((0,) + ends))
        return float(lower), self.fit(p, labels), transitions

    def search(self, probabilities, *, max_width=None, tolerance=1e-10):
        """Yield increasingly accurate lower bounds and the best feasible pair."""
        p = _weights(probabilities, len(self.x))
        full = len(self.s) - 1
        if max_width is None:
            max_width = full
        if not isinstance(max_width, int) or not 0 <= max_width <= full:
            raise ValueError("Width must be between zero and the menu size minus one")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Expected a finite nonnegative tolerance")
        upper = np.inf
        for width in range(max_width + 1):
            lower, trial, count = self._window(p, width)
            value = trial.cost(p)
            if value < upper:
                best, upper = trial, value
            step = Step(width, lower, trial, self.complete(p, best), upper, count)
            yield step
            if step.gap <= tolerance:
                break

    def oracle(self, probabilities):
        """Independent exhaustive check for tiny menus only."""
        p = _weights(probabilities, len(self.x))
        rows = combinations_with_replacement(range(len(self.s)), len(p))
        return min(
            (self.fit(p, row) for row in rows), key=lambda policy: p @ policy.loss
        )


@dataclass(frozen=True)
class Breakdown:
    representation: float
    optimization: float
    learning: float

    @property
    def total(self):
        return self.representation + self.optimization + self.learning


def decompose(
    *, population_cost, training_cost, menu_optimum, training_optimum, reference
):
    """Audit only. The learning correction is signed before empirical convergence."""
    return Breakdown(
        representation=menu_optimum - reference,
        optimization=training_cost - training_optimum,
        learning=(population_cost - training_cost) + (training_optimum - menu_optimum),
    )
