"""Adaptive operations on an odd scalar law. All accepted costs include a new posterior."""

import numpy as np
from scipy.special import ndtr, ndtri

from particles.scalar.energy import evaluate
from particles.scalar.model import Law, initial
from particles.scalar.move import relax


def pool(state, e, start, end):
    """Collapse all sites in [start,end) into their joint barycenter, keeping total mass."""
    mid = (
        0.0
        if state.center and start == 0
        else np.average(state.s[start:end], weights=e.mass[start:end])
    )
    return Law(
        np.r_[state.s[:start], mid, state.s[end:]],
        np.r_[state.cuts[:start], state.cuts[end - 1 :]],
        state.center,
    )


def merges(state, e):
    g = state.groups()
    for start, mid, end in zip(g, g[1:], g[2:]):
        yield (
            pool(state, e, start, end),
            dict(left=int(mid - start), right=int(end - mid), start=int(start)),
        )


def tails(model, state):
    """Offer a far child to the outer cell at a range of distances, in noise units."""
    for gap in np.arange(1.0, max(12.0, 2 * model.sigma) + 0.25, 0.5):
        cut = state.s[-1] + gap / 2
        if (not len(state.cuts) or cut > state.cuts[-1]) and cut < 8.5 * model.sigma:
            yield (
                Law(
                    np.r_[state.s, state.s[-1] + gap],
                    np.r_[state.cuts, cut],
                    state.center,
                ),
                dict(gap=float(gap)),
            )


def split(model, state, e, number, *, adaptive=True):
    """Prioritize wide cells in the local distortion metric and subdivide in parallel."""
    sigma3 = np.sqrt(3.0) * model.sigma
    q = ndtr(-np.r_[0.0, state.cuts, np.inf] / sigma3)
    scale = 2 * model.K / np.maximum(2 * model.K, 2 * model.K + e.curvature)
    priority = -np.diff(q) * (np.cbrt(scale) if adaptive else 1.0)
    part = np.full(len(state.s), 0.5)
    if state.center:
        priority[0] *= 2
        part[0] = 1 / 3
    ids = np.sort(np.argsort(-priority)[:number])
    div = -sigma3 * ndtri(q[ids] * (1 - part[ids]) + q[ids + 1] * part[ids])
    cuts = np.sort(np.r_[state.cuts, div])
    parent = np.repeat(
        np.arange(len(state.s)), 1 + np.isin(np.arange(len(state.s)), ids)
    )
    w, m = model.moments(cuts)
    ref = e.mean.copy()
    if state.center:
        ref[0] = 0.0
    shift = scale[parent] * (m / w - ref[parent])
    if state.center:
        shift[0] = 0.0
    sites = state.s[parent] + shift
    if not np.all(np.diff(sites) > 0):
        sites = np.sort(sites)
    return Law(sites, cuts, state.center)


def starts(model, *, half=None, budget=None, **options):
    """Original adaptive search with both central topologies.

    'half' preserves the precision export convention. 'budget' caps the
    total number of sites, including both signs and counting zero once.
    """
    if (half is None) == (budget is None):
        raise ValueError("Specify either a half-budget or a total budget")
    for center in (True, False):
        count = half if budget is None else (budget + int(center)) // 2
        if count:
            yield solve(model, count, center, **options)


def solve(
    model,
    half=360,
    center=True,
    crowded=True,
    merge=True,
    trace=True,
    *,
    grow_tail=True,
    tail_budget=None,
    rebalance=True,
    adaptive=True,
    progress=None,
    observe=None,
):
    if half < 1:
        raise ValueError("At least one site on the nonnegative half required")
    state = initial(model, center, crowded)
    if len(state.s) > half:
        state = initial(model, center, False)
    e = evaluate(model, state)
    history = []

    if progress:
        progress.start(model, half, center)

    def record(state, e, op="move", **params):
        if progress:
            progress.state(state, e, op, params)
        if observe:
            observe(state, e, op, **params)
        if trace:
            history.append(
                dict(
                    operation=op,
                    cost=e.cost,
                    count=state.count,
                    sites=state.s.tolist(),
                    cuts=state.cuts.tolist(),
                    weights=e.mass.tolist(),
                    **params,
                )
            )

    record(state, e, "start")

    def moves(state, n):
        return relax(
            model,
            state,
            n,
            record if trace or progress or observe else None,
            progress=progress,
        )

    def best(candidates, action):
        tested = 0
        answer = None
        bestcost = e.cost
        for trial, details in candidates:
            tested += 1
            result = evaluate(model, trial)
            if result.cost < bestcost - 5e-16:
                answer = trial, result, details
                bestcost = result.cost
        if progress:
            status = "accept best" if answer else "no improving proposal"
            progress.line(f"  {action} scan   candidates={tested}   {status}")
        return answer

    if merge:
        while True:
            found = best(merges(state, e), "MERGE")
            if not found:
                break
            state, e, params = found
            record(state, e, "merge", **params)
    state, e = moves(state, 80)
    births = 0
    while len(state.s) < half:
        if merge:
            found = best(merges(state, e), "MERGE")
            if found:
                state, e, params = found
                record(state, e, "merge", **params)
                state, e = moves(state, 55)
                continue
        if not grow_tail or (tail_budget is not None and births >= tail_budget):
            break
        found = best(tails(model, state), "TAIL")
        if not found:
            break
        state, e, params = found
        births += 1
        record(state, e, "tail", **params)
        state, e = moves(state, 55)
    while len(state.s) < half:
        batch = min(half - len(state.s), max(1, len(state.s) // 2))
        while batch:
            trial = split(model, state, e, batch, adaptive=adaptive)
            if trial.valid():
                new = evaluate(model, trial)
                if new.cost < e.cost:
                    break
            if progress:
                progress.line(f"  SPLIT rejected   batch={batch}   next={batch // 2}")
            batch //= 2
        if not batch:
            break
        state, e = trial, new
        record(state, e, "split", added=batch)
        state, e = moves(state, 40)
    if rebalance and len(state.s) >= 10:
        for _ in range(3):
            trial = redistribute(model, state, e, len(state.s))
            if not trial.valid():
                break
            new = evaluate(model, trial)
            if new.cost >= e.cost - 1e-16:
                if progress:
                    progress.line(
                        f"  REBALANCE rejected   proposed J={new.cost:.15f}   insufficient decrease"
                    )
                break
            state, e = trial, new
            record(state, e, "rebalance")
            state, e = moves(state, 30)
    if progress:
        progress.finish(state, e)
    return state, e, history


def redistribute(model, state, e, size):
    """Locally rebalance sites by inverse CDF of the estimated distortion density."""
    scale = 2 * model.K / np.maximum(2 * model.K, 2 * model.K + e.curvature)
    sigma3 = np.sqrt(3.0) * model.sigma
    q = ndtr(-np.r_[0.0, state.cuts, np.inf] / sigma3)
    weights = -np.diff(q) * np.cbrt(scale)
    g = state.groups()
    load = np.add.reduceat(weights, g[:-1])
    count = np.ones(len(load), int)
    correction = np.zeros_like(load)
    if state.center:
        correction[0] = 0.5
    # Integer water filling for a fixed number of positive-side particles.
    target = load / load.sum() * (size - correction.sum()) + correction
    count = np.maximum(1, np.floor(target).astype(int))
    while count.sum() < size:
        count[np.argmax(target - count)] += 1
    while count.sum() > size:
        count[np.argmax(np.where(count > 1, count - target, -np.inf))] -= 1
    edges = []
    for a, b, n, c in zip(g, g[1:], count, correction):
        cum = np.r_[0.0, np.cumsum(weights[a:b])]
        ticks = cum[-1] * (np.arange(1, n + 1) - c) / (n - c)
        new = np.interp(ticks, cum, q[a : b + 1])
        new[-1] = q[b]
        edges.extend(new)
    cuts = -sigma3 * ndtri(np.array(edges[:-1]))
    cuts[count.cumsum()[:-1] - 1] = state.cuts[g[1:-1] - 1]
    w, t = model.moments(cuts)
    mean = t / w
    parent = np.searchsorted(state.cuts, mean)
    s = state.s[parent]
    grad = 2 * model.K * (s - mean) + e.slope[parent]
    s = s - grad * scale[parent] / (2 * model.K)
    if state.center:
        s[0] = 0.0
    return Law(s, cuts, state.center)
