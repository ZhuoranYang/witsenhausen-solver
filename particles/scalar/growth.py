"""Grow the particle cap until a numerical best-response test passes."""

from dataclasses import dataclass

import numpy as np

from .free import Fit, fit
from .response import response


@dataclass(frozen=True)
class Stage:
    cap: int
    winner: str
    result: Fit
    costs: dict[str, float]
    cost: float
    gap_low: float
    gap_high: float
    step: float
    status: str


def grow(source, k=0.2, *, tolerance=1e-4, limit=224, start=7, step=0.005, rounds=4):
    """Yield every decision. A small residual concerns Alice with this Bob only."""
    if (
        not isinstance(start, int)
        or not isinstance(limit, int)
        or min(start, limit) < 1
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Positive start, limit and finite tolerance required")
    cap = min(start, limit)
    incumbent = None
    while True:
        # A fresh coarse search can escape a poor branch structure. A continuation
        # can preserve a good one. Keep the old deployed pair as a third option.
        trials = {}
        if incumbent is not None:
            trials["keep"] = incumbent
            cells, _ = incumbent.deploy(source)
            trials["continue"] = fit(
                source, k, cap, rounds=rounds, step=step, initial=cells
            )
        trials["restart"] = fit(source, k, cap, rounds=rounds, step=step)
        costs = {key: trial.deploy(source)[1] for key, trial in trials.items()}
        winner = min(costs, key=costs.get)
        incumbent = trials[winner]
        cost = costs[winner]
        # Last logged round prices the *previous* Bob. Test the deployed Bob.
        audit_step = min(0.0025, step)
        while True:
            check = response(source, k * k, incumbent.bob, audit_step)
            lo, hi = max(0.0, cost - check.upper), max(0.0, cost - check.lower)
            if not (lo <= tolerance < hi) or audit_step <= 0.000625:
                break
            audit_step /= 2
        if hi <= tolerance:
            status = "target"
        elif cap == limit:
            status = "limit"
        else:
            status = "grow"
        yield Stage(cap, winner, incumbent, costs, cost, lo, hi, audit_step, status)
        if status != "grow":
            return
        cap = min(limit, 2 * cap)
