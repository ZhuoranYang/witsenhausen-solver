"""Move, merge and expand whole shifted lattices instead of individual sites."""

from dataclasses import replace

import numpy as np

from particles.records.storage import save
from particles.vector.codebooks import Book, learn, policy
from particles.vector.cosets import tilted
from particles.vector.free import normal
from particles.vector.law import baseline
from particles.vector.sweep import score


def expand(d, count):
    """Farthest-first half-cell shifts. Scan all bit masks only for small blocks."""
    if not 1 <= d <= 16 or not 1 <= count <= 2**d:
        raise ValueError("Enumerate at most 16 bits and use a feasible count")
    masks = np.arange(2**d, dtype=np.uint32)
    weight = np.bitwise_count(masks)
    nearest = np.full(len(masks), d + 1)
    selected = []
    gaps = []
    for _ in range(count):
        i = int(np.argmax(nearest))
        selected.append(i)
        gaps.append(int(nearest[i]) if len(selected) > 1 else None)
        nearest = np.minimum(nearest, weight[masks ^ i])
    bits = (np.asarray(selected)[:, None] >> np.arange(d)) & 1
    return 0.5 * bits, gaps


def merge(shifts, radius):
    """Greedy radius clustering with the oldest shift as representative."""
    kept = []
    group = []
    for row in shifts:
        if kept:
            distance = np.count_nonzero(np.asarray(kept) != row, axis=1)
            if min(distance) < radius:
                group.append(int(np.argmin(distance)))
                continue
        group.append(len(kept))
        kept.append(row)
    return np.asarray(kept), np.asarray(group)


def build(p, shifts):
    return Book(
        p.d,
        "binary",
        p.spacing,
        p.gain,
        p.slope,
        p.variance,
        shifts=tuple(map(tuple, shifts)),
    )


def run():
    p = baseline(16)
    shifts, gaps = expand(16, 64)
    compact, group = merge(shifts, 8)
    assert np.array_equal(compact, shifts[:32])
    assert set(map(tuple, compact)) == set(map(tuple, p.geometry[1]))
    policies = {f"n{n}": build(p, shifts[:n]) for n in (8, 16, 32, 64)}
    moved, history = learn(
        5 * normal(16, 12, 40352),
        compact * p.spacing / np.sqrt(2),
        p.spacing / np.sqrt(2),
        0.35,
        90,
    )
    policies["moved"] = policy(p, moved)
    train = tilted(14, 49001)
    grid = []
    for a in np.round(np.arange(9.40, 9.81, 0.025), 3):
        trial = replace(policies["n32"], spacing=float(a))
        grid.append([float(a), score(trial, train)[2]])
    spacing = min(grid, key=lambda x: x[1])[0]
    policies["scale"] = replace(policies["n32"], spacing=spacing)
    print("Selected spacing", spacing, flush=True)
    # This disjoint sample chooses a model. The reported test set never enters the search.
    selection = tilted(14, 49002)
    validation = {key: float(score(pol, selection)[2]) for key, pol in policies.items()}
    selected = min(validation, key=validation.get)
    print("Selected model", selected, validation, flush=True)
    output = dict(
        added_hamming=gaps,
        merge_group=group.tolist(),
        optimizer=history,
        grid=grid,
        validation=validation,
        selected=selected,
        stages={},
    )
    for name, pol in policies.items():
        rows = np.array([score(pol, tilted(13, 50000 + j)) for j in range(12)])
        output["stages"][name] = dict(
            policy=pol.spec(),
            heldout=rows.tolist(),
            mean=rows.mean(0).tolist(),
            se=rows[:, 2].std(ddof=1) / np.sqrt(len(rows)),
        )
        print(name, rows.mean(0), output["stages"][name]["se"], flush=True)
    save("runs/law/orbits.json", output)


if __name__ == "__main__":
    run()
