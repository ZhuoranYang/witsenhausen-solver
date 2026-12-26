"""Bottom-up removal of redundant neighbors and refinement under a hard budget."""

import heapq
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from particles.records.history import History
from particles.records.storage import save
from particles.scalar.adapt import redistribute, split
from particles.scalar.energy import check, evaluate
from particles.scalar.export import controller
from particles.scalar.model import Law, Model
from particles.scalar.move import relax


@dataclass
class Block:
    weight: float
    x: float
    y: float
    xx: float
    xy: float
    yy: float
    pinned: bool

    def join(self, r):
        """Stable central moment update for an adjacent pair of source cells."""
        mass = self.weight + r.weight
        f = r.weight / mass
        dx, dy = r.x - self.x, r.y - self.y
        w = self.weight * f
        return Block(
            mass,
            self.x + f * dx,
            self.y + f * dy,
            self.xx + r.xx + w * dx * dx,
            self.xy + r.xy + w * dx * dy,
            self.yy + r.yy + w * dy * dy,
            self.pinned,
        )

    def line(self):
        if self.pinned:
            slope = (self.xy + self.weight * self.x * self.y) / (
                self.xx + self.weight * self.x**2
            )
            return slope, 0.0
        slope = self.xy / self.xx
        return slope, self.y - slope * self.x

    def error(self, affine):
        slope, offset = self.line() if affine else (0.0, 0.0 if self.pinned else self.y)
        residual = self.y - slope * self.x - offset
        return (
            self.yy
            - 2 * slope * self.xy
            + slope * slope * self.xx
            + self.weight * residual**2
        )


def adjust(blocks, boundaries, sites, sweeps, progress=None):
    """With a fixed budget, minimize the affine proxy over each adjacent pair's shared cut."""
    starts = list(boundaries) + [len(blocks)]
    for iteration in range(sweeps):
        moved = 0
        order = range(1, len(starts) - 1)
        for k in order if iteration % 2 == 0 else reversed(order):
            a, b, c = starts[k - 1 : k + 2]
            if c - a <= 2 or sites[b] - sites[b - 1] > 1.0:
                continue
            # Each choice has one least-squares fit on either side.
            prefix = blocks[a]
            costs = [prefix.error(True)]
            for j in range(a + 1, c - 1):
                prefix = prefix.join(blocks[j])
                costs.append(prefix.error(True))
            suffix = blocks[c - 1]
            costs[-1] += suffix.error(True)
            for j in range(c - 2, a, -1):
                suffix = blocks[j].join(suffix)
                costs[j - a - 1] += suffix.error(True)
            best = int(np.argmin(costs))
            if costs[best] < costs[b - a - 1]:
                starts[k] = a + 1 + best
                moved += 1
        if progress:
            direction = "left to right" if iteration % 2 == 0 else "right to left"
            progress.line(
                f"  REFINE cuts   pass {iteration + 1}/{sweeps}   {direction}   moved={moved}"
            )
        if not moved:
            break
    groups = {}
    for a, b in zip(starts, starts[1:]):
        group = blocks[a]
        for j in range(a + 1, b):
            group = group.join(blocks[j])
        groups[a] = group
    return groups


def agglomerate(model, state, budget, affine=False, sweeps=0, progress=None):
    """Merge adjacent microcells by least increase in a frozen quadratic proxy."""
    n = len(state.s)
    if not 1 <= budget <= n:
        raise ValueError("Budget must lie between 1 and the current half count")
    energy = evaluate(model, state)
    w, x = energy.mass, energy.mean
    a = 2 * model.K
    h = np.maximum(a, a + energy.curvature)
    # Within-cell source variance. The uniform limit avoids subtracting close moments.
    edge = np.r_[0.0, state.cuts, 0.0]
    variance = model.sigma**2 * (1 - np.diff(edge * model.density(edge)) / w) - x**2
    widths = np.diff(np.r_[0.0, state.cuts, np.inf])
    tiny = widths < 0.002 * model.sigma
    variance[tiny] = widths[tiny] ** 2 / 12
    if min(variance) <= 0:
        raise ArithmeticError("nonpositive source-cell variance")
    width = h * w * variance
    alpha = a / h
    nodes = {}
    for j in range(n):
        pinned = j == 0 and state.center
        y = alpha[j] * x[j] if pinned and affine else state.s[j]
        nodes[j] = Block(
            h[j] * w[j] if affine else w[j],
            x[j],
            y,
            width[j] if affine else 0.0,
            width[j] * alpha[j] if affine else 0.0,
            width[j] * alpha[j] ** 2 if affine else 0.0,
            pinned,
        )
    if sweeps and affine:
        blocks = list(nodes.values())
    right = np.arange(1, n + 1)
    left = np.arange(n) - 1
    versions = np.zeros(n, dtype=int)
    heap = []

    def offer(i):
        if i < 0 or right[i] == n:
            return
        j = right[i]
        lhs, rhs = nodes[i], nodes[j]
        penalty = lhs.join(rhs).error(affine) - lhs.error(affine) - rhs.error(affine)
        if not affine:
            penalty *= 0.5 * (h[i] + h[j])
        across = state.s[j] - state.s[j - 1] > 1.0
        heapq.heappush(
            heap, (bool(across), float(penalty), i, j, versions[i], versions[j])
        )

    for i in range(n - 1):
        offer(i)
    while len(nodes) > budget:
        _, _, i, j, vi, vj = heapq.heappop(heap)
        if versions[i] != vi or versions[j] != vj:
            continue
        nodes[i] = nodes[i].join(nodes.pop(j))
        versions[i] += 1
        versions[j] += 1
        right[i] = right[j]
        if right[i] < n:
            left[right[i]] = i
        offer(left[i])
        offer(i)
    if progress:
        progress.line(
            f"  COMPRESS   {n:,} -> {budget:,} stored sites   adjacent joins={n - budget:,}   affine={affine}"
        )
    if sweeps and affine:
        nodes = adjust(blocks, nodes, state.s, sweeps, progress=progress)
    cuts = state.cuts[np.asarray(list(nodes.keys())[1:], dtype=int) - 1]
    if affine:
        slopes, offsets = zip(*(b.line() for b in nodes.values()))
        return dict(
            type="odd_piecewise_affine",
            breakpoints=cuts.tolist(),
            slopes=list(slopes),
            intercepts=list(offsets),
        )
    return Law(
        np.array([0.0 if b.pinned else b.y for b in nodes.values()]), cuts, state.center
    )


def refine(model, state, observe=None):
    """Free slots, spend them on high-distortion splits, then reoptimize at fixed count."""
    budget = len(state.s)
    e = evaluate(model, state)
    if observe:
        observe(state, e, "compress")
    history = [dict(operation="compress", cost=e.cost, count=state.count)]

    def accept(trial, operation, **meta):
        nonlocal state, e
        if not trial.valid():
            return False
        new = evaluate(model, trial)
        if new.cost >= e.cost - 2e-16:
            return False
        state, e = trial, new
        if observe and operation != "move":
            observe(state, e, operation, **meta)
        history.append(
            dict(operation=operation, cost=e.cost, count=state.count, **meta)
        )
        return True

    for round_id in range(2):
        n = max(1, budget // 6)
        for _ in range(5):
            if budget - n < len(state.groups()) - 1:
                break
            compact = agglomerate(model, state, budget - n)
            trial = split(model, compact, evaluate(model, compact), n)
            if accept(trial, "merge and resplit", slots=n):
                continue
            n //= 2
            if not n:
                break
        if budget > len(state.groups()) - 1:
            accept(redistribute(model, state, e, budget), "redistribute")
        moves = []
        # Emit inner steps only when the outer refinement accepts the phase.
        callback = (lambda s, e: moves.append((s, e))) if observe else None
        candidate, _ = relax(model, state, 60, callback)
        if accept(candidate, "move") and observe:
            for s, val in moves:
                observe(s, val)
    return state, e, history


def load_state(path):
    data = json.loads(Path(path).read_text())
    spec = data["controller"]
    if any(spec["slopes"]):
        raise ValueError("Expected pure atomic input")
    model = Model(**data["setting"])
    sites = np.array(spec["intercepts"])
    return model, Law(sites, np.array(spec["breakpoints"]), bool(sites[0] == 0))


def run(path, budget, out=Path("runs/precision")):
    model, original = load_state(path)
    key = f"k{model.k:.2f}-from{original.count}-n{budget}"
    compact = agglomerate(model, original, budget)
    log = History()
    refined, e, history = refine(model, compact, log.scalar)
    log.write(out / key)
    save(out / key / "compact-flat.json", controller(model, refined, e))
    # A separate experiment retaining the local covariance of each merged block.
    affine = agglomerate(model, original, budget, True)
    candidate = controller(model, refined, e)
    candidate.update(
        name=f"Compressed particle moments ({refined.count} pieces)",
        method="Merge adjacent signal particles using weighted local covariance, retain one slope per merged block.",
        controller=affine,
    )
    save(out / key / "compact-affine.json", candidate)
    candidate.update(
        controller=agglomerate(model, original, budget, True, sweeps=6),
        method=candidate["method"]
        + " Refine the shared cuts by six alternating passes.",
    )
    save(out / key / "refined-affine.json", candidate)
    row = dict(
        source=original.count,
        count=refined.count,
        history=history,
        **check(model, refined),
    )
    save(out / key / "compression.json", row)
    print(key, row, flush=True)
    return row


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--half", type=int, nargs="+", default=[360])
    args = p.parse_args()
    for n in args.half:
        run(args.path, n)
