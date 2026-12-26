"""Two 8D messages for a 16D Reed–Muller shift book. Exact min-sum and sum-product."""

from time import perf_counter

import numpy as np

from particles.records.storage import save
from particles.vector.cosets import tilted
from particles.vector.law import baseline
from particles.vector.structured import Policy, combine

bits = (np.arange(8)[:, None] >> np.arange(3)) & 1
SLOPES = (bits @ bits.T) % 2


def unit_for(p):
    if p.family != "RM16" or p.d != 16:
        raise ValueError("This hierarchy requires the 16D affine binary shift set")
    return p.spacing / np.sqrt(2)


def half_cost(x):
    # Minimum squared cost for each slope, constant bit and integer parity.
    shifts = np.arange(2)[:, None, None] * 0.5
    y = x.T[None, :, :] - shifts
    integers = np.rint(y)
    r = y - integers
    costs = []
    for mask in SLOPES:
        pair = []
        for row in (mask, 1 - mask):
            idx = (row, np.arange(8))
            residual = r[idx]
            base = np.sum(residual**2, 0)
            odd = np.sum(integers[idx], axis=0) % 2
            extra = 1 - 2 * np.max(np.abs(residual), axis=0)
            pair.append([base + odd * extra, base + (1 - odd) * extra])
        costs.append(pair)
    return np.asarray(costs)


def centers(p, x, beam=8):
    """The beam argument emulates pruning on the left. All child costs are cached."""
    if not 1 <= beam <= 8:
        raise ValueError("Keep one through eight slopes")
    unit = unit_for(p)
    y = x / unit
    left, right = half_cost(y[:, :8]), half_cost(y[:, 8:])
    total = left.min(axis=1) + right.min(axis=1)
    row = np.arange(len(x))
    if beam < 8:
        discard = np.argsort(left.min(axis=(1, 2)), axis=0, kind="stable")[beam:]
        total[discard, :, row] = np.inf
    winner = np.argmin(total.reshape(16, len(x)), axis=0)
    slope, parity = winner // 2, winner % 2

    def mask(cost):
        constant = cost[slope, 1, parity, row] < cost[slope, 0, parity, row]
        return SLOPES[slope] ^ constant[:, None]

    shift = 0.5 * np.hstack([mask(left), mask(right)])
    # Recover the best point within the chosen shift.
    u = y - shift
    z = np.rint(u)
    r = u - z
    j = np.argmax(abs(r), axis=1)
    z[row, j] += (z.sum(1) % 2) * np.where(r[row, j] >= 0, 1.0, -1.0)
    return (z + shift) * unit


def coordinate_messages(target, precision, unit, radius):
    # Every coordinate only has two shifts. Cache even/odd weights and first moments.
    y = target.T[None, :, :] / unit - 0.5 * np.arange(2)[:, None, None]
    nearest = np.rint(y)
    even, odd, me, mo = np.zeros((4,) + y.shape)
    for j in range(-radius, radius + 1):
        delta = (nearest + j - y) * unit
        w = np.exp(-0.5 * precision * delta**2)
        if j % 2:
            odd += w
            mo += w * delta
        else:
            even += w
            me += w * delta
    swap = nearest % 2 == 1
    return np.stack(
        (
            np.where(swap, odd, even),
            np.where(swap, even, odd),
            np.where(swap, mo, me),
            np.where(swap, me, mo),
        ),
        axis=2,
    )


def half_sum(table, mask):
    # Integrate over both constant bits for this slope. Return totals by parity.
    out = np.zeros((2, 9, table.shape[-1]))
    for row in (mask, 1 - mask):
        vals = table[row, np.arange(8)]
        prefix = [(1.0, 0.0)]
        for e, o, _, _ in vals:
            prefix.append(combine(prefix[-1], (e, o)))
        out[:, 0] += np.asarray(prefix[-1])
        post = (1.0, 0.0)
        for j in range(7, -1, -1):
            e, o, me, mo = vals[j]
            other = combine(prefix[j], post)
            out[:, j + 1] += np.asarray(combine(other, (me, mo)))
            post = combine(post, (e, o))
    return out


def decode(p, y, radius=3):
    unit = unit_for(p)
    target, precision, gain, residual = p.decoder_parameters(y)
    table = coordinate_messages(target, precision, unit, radius)
    num = np.zeros_like(target.T)
    den = np.zeros(len(target))
    for mask in SLOPES:
        left = half_sum(table[:, :8], mask)
        right = half_sum(table[:, 8:], mask)
        for j in range(2):
            den += left[j, 0] * right[j, 0]
            num[:8] += left[j, 1:] * right[j, 0]
            num[8:] += right[j, 1:] * left[j, 0]
    return (gain * (target + (num / den).T) + residual * y) / (1 + residual)


class HierarchicalPolicy(Policy):
    """Drop-in implementation for the binary 16D policy. Use batches of inputs."""

    def centers(self, x):
        return centers(self, x)

    def decode(self, y, radius=3):
        return decode(self, y, radius)


def run():
    p = baseline(16)
    x, z, _ = tilted(12, 61001)
    y = p.send(x) + z
    errors = {}
    timings = {}
    for label, flat, tree, values in [
        ("alice", p.centers, lambda a: centers(p, a), x),
        ("bob", p.decode, lambda a: decode(p, a), y),
    ]:
        errors[label] = float(np.max(np.abs(flat(values) - tree(values))))
        assert errors[label] < 1e-10
        times = {"flat": [], "tree": []}
        for i in range(7):
            order = [("flat", flat), ("tree", tree)]
            for key, f in order[:: 1 if i % 2 == 0 else -1]:
                start = perf_counter()
                f(values)
                times[key].append(perf_counter() - start)
        timings[label] = times
        print(
            label,
            errors[label],
            {k: np.median(v) for k, v in times.items()},
            flush=True,
        )
    beams = [1, 2, 4, 8]
    rows = {b: [] for b in beams}
    for j in range(12):
        x, z, w = tilted(13, 62000 + j)
        best = centers(p, x)
        for b in beams:
            q = best if b == 8 else centers(p, x, b)
            s = p.send(x, q)
            h = decode(p, s + z)
            move = 0.04 * np.mean((s - x) ** 2)
            mse = w @ np.sum((s - h) ** 2, axis=1) / s.size
            match = np.mean(np.all(q == best, axis=1))
            rows[b].append([move, mse, move + mse, match])
    stages = {}
    for b in beams:
        scores = np.asarray(rows[b])
        stages[b] = dict(
            heldout=rows[b],
            mean=scores.mean(0).tolist(),
            se=scores[:, 2].std(ddof=1) / np.sqrt(len(scores)),
        )
        print(b, stages[b]["mean"], stages[b]["se"], flush=True)
    save(
        "runs/law/hierarchy.json",
        dict(max_error=errors, seconds=timings, stages=stages),
    )


if __name__ == "__main__":
    run()
