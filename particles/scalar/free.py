"""Two-stage scalar search. The budget limits the count, never the site positions."""

from dataclasses import dataclass

import numpy as np

from .adapt import starts
from .model import Model
from .response import Bob, compress, polish, response
from .transport import Cells, Source, partition, power


def expand(source, K, law):
    """Convert an odd initializer to unrestricted full-line cells."""
    s = np.r_[-law.s[::-1], law.s[int(law.center) :]]
    middle = [] if law.center else [0.0]
    return partition(source, K, s, np.r_[-law.cuts[::-1], middle, law.cuts])


def initialize(source, k, budget):
    """Use both adaptive starts as proposals. Score with the actual training law."""
    scale = source.sigma if source.x is None else np.sqrt(source.second)
    model = Model(k, max(scale, 0.5))
    seeds = [
        expand(source, k * k, s)
        for s, _, _ in starts(model, budget=budget, trace=False)
    ]
    # The best one-site controller sends the source mean. This also handles
    # an empirical point mass away from zero without iterative translation.
    mean = 0.0 if source.x is None else float(source.x.mean())
    seeds.append(partition(source, k * k, [mean], []))
    return min(seeds, key=lambda a: Bob(a).score(a))


def refine(source, K, bob, frozen, sites, steps):
    """Alternate power cells and continuous site descent against one Bob."""
    spline = frozen.spline
    for _ in range(steps):
        cells, _ = power(source, K, sites, spline(sites))
        live = cells.mass > 0
        means = cells.moment[live] / cells.mass[live]
        moved = polish(means, cells.sites[live], spline, K)
        sites = np.unique(moved)
    # The final cuts use a direct risk evaluation, independent of the spline.
    return power(source, K, sites, bob.risk(sites))[0]


def split_one(source, K, current, frozen):
    """Spend one spare site. Price a split at each active cell's input mean."""
    mass, moment = current.mass, current.moment
    cuts = np.r_[-np.inf, current.cuts, np.inf]
    mean = np.divide(moment, mass, out=np.zeros_like(moment), where=mass > 0)
    ids = np.flatnonzero((mass > 0) & (mean > cuts[:-1]) & (mean < cuts[1:]))
    if not len(ids):
        return None
    # Insert all trial boundaries at once for one pass through the source.
    child_mass, child_moment = source.moments(np.sort(np.r_[current.cuts, mean[ids]]))
    left = ids + np.arange(len(ids))
    feasible = (child_mass[left] > 0) & (child_mass[left + 1] > 0)
    if not feasible.any():
        return None
    parents = ids[feasible]
    children = left[feasible, None] + np.arange(2)
    p, m = child_mass[children], child_moment[children]
    old = current.sites[parents, None]
    new = polish(m / p, np.broadcast_to(old, p.shape), frozen.spline, K)

    def price(s):
        return p * (K * s**2 + frozen.spline(s)) - 2 * K * m * s

    best = np.argmax((price(old) - price(new)).sum(1))
    return np.unique(np.r_[np.delete(current.sites, parents[best]), new[best]])


@dataclass(frozen=True)
class Proposal:
    name: str
    sites: int
    frozen: float
    refitted: float | None  # None means the guard rejected it before refitting.


@dataclass(frozen=True)
class Round:
    action: str
    before: float
    after: float
    response_lower: float
    response_upper: float
    merge_loss: float
    compression_excess: float
    frozen_gain: float
    refit_gain: float
    cells: Cells
    fine_groups: int
    merges: int
    raw_cost: float
    polished_cost: float
    proposals: list[Proposal]


def improve(source, K, current, budget, step, polish_steps):
    """Compress, compete, guard, refit. Keep the incumbent on ties."""
    bob = Bob(current)
    before = bob.score(current)
    frozen = response(source, K, bob, step)
    mesh_sites, sites, merge_loss = compress(frozen, K, budget)
    # Continuous polish is optional. Preserve the greedy merge bound even
    # if interpolation or a Newton step gave us a worse assignment.
    raw = power(source, K, mesh_sites, bob.risk(mesh_sites))[0]
    polished = refine(source, K, bob, frozen, sites, polish_steps)
    raw_cost, polished_cost = bob.score(raw), bob.score(polished)
    fallback = raw if raw_cost <= polished_cost else polished
    local = refine(source, K, bob, frozen, current.sites, polish_steps)
    allowance = max(0.0, min(raw_cost, polished_cost) - frozen.lower)
    scores = [Proposal("keep", len(current.sites), before, before)]
    fine_groups = int(np.count_nonzero(frozen.cells.mass > 0))
    action, winner, after, price = "keep", current, before, before
    proposals = [("compress", fallback), ("move", local)]
    if len(current.sites) < budget:
        split = split_one(source, K, current, frozen)
        if split is not None:
            proposals.append(
                ("split", refine(source, K, bob, frozen, split, polish_steps))
            )
    for name, trial in proposals:
        frozen_cost = bob.score(trial)
        passes = frozen_cost <= before + allowance + 1e-13
        refitted_cost = Bob(trial).score(trial) if passes else None
        scores.append(Proposal(name, len(trial.sites), frozen_cost, refitted_cost))
        if refitted_cost is not None and refitted_cost < after:
            action, winner, after, price = name, trial, refitted_cost, frozen_cost
    return Round(
        action,
        before,
        after,
        frozen.lower,
        frozen.upper,
        merge_loss,
        allowance,
        before - price,
        price - after,
        winner,
        fine_groups,
        max(0, fine_groups - budget),
        raw_cost,
        polished_cost,
        scores,
    )


@dataclass(frozen=True)
class Fit:
    initial: Cells
    rounds: list[Round]
    K: float
    bob: Bob
    sites: np.ndarray
    risk: np.ndarray

    def deploy(self, source):
        """Hold Bob fixed and extend Alice's cheapest rows to all real inputs."""
        cells, prices = power(source, self.K, self.sites, self.risk)
        return cells, float(cells.movement + cells.mass @ prices)


def fit(
    source: Source,
    k=0.2,
    budget=28,
    *,
    rounds=4,
    step=0.005,
    polish_steps=16,
    initial=None,
):
    if (
        not np.isfinite(k)
        or k <= 0
        or not np.isfinite(step)
        or not 0 < step <= 0.1
        or not isinstance(budget, int)
        or budget < 1
        or rounds < 1
        or polish_steps < 0
    ):
        raise ValueError("Expected positive k, budget and rounds, and 0 < step <= 0.1")
    current = (
        initialize(source, k, budget)
        if initial is None
        else partition(source, k * k, initial.sites, initial.cuts)
    )
    if len(current.sites) > budget:
        raise ValueError("Initial particle count exceeds budget")
    start = current
    path = []
    for _ in range(rounds):
        update = improve(source, k * k, current, budget, step, polish_steps)
        path.append(update)
        current = update.cells
        if update.action == "keep":
            break
    bob = Bob(current)
    return Fit(start, path, k * k, bob, current.sites, bob.risk(current.sites))
