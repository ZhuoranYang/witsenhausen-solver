"""Separate the change under the particle receiver from the benefit of refitting."""

import csv
import json
from pathlib import Path

import numpy as np

from particles.experiments.precision import FILE
from particles.scalar.quadrature import ScalarPair
from particles.scalar.response import Bob
from particles.scalar.transport import Source, partition


def transfer(pair, old, dy):
    # The proposed controller is odd, but the old particles need not be.
    # On the negative half-line reflect the new joint law only.
    y = np.arange(0, np.max(np.abs(pair.s)) + 12, dy)
    plus = old(y)
    minus = -old(-y)
    frozen = refitted = recovery = 0.0
    start = 0
    for h, joint in pair._posterior(y):
        if start == 0:
            joint[0] *= 0.5
        stop = start + len(h)
        density = joint.sum(axis=1)
        refitted += 2 * (joint * (pair.signals - h[:, None]) ** 2).sum()
        for g in (plus[start:stop], minus[start:stop]):
            frozen += (joint * (pair.signals - g[:, None]) ** 2).sum()
            recovery += density @ (h - g) ** 2
        start = stop
    return dy * np.array([frozen, refitted, recovery])


def decompose(folder):
    data = json.loads((folder / FILE).read_text())
    k = data["setting"]["k"]
    path = json.loads((folder / "particles.json").read_text())
    a = path[-1]
    old = Bob(partition(Source(), k * k, a["sites"], a["cuts"]))
    b = ScalarPair(data["controller"], 5.0)
    movement = 2 * k * k * (b.w @ ((b.x - b.s) ** 2))
    frozen, new, recovery = transfer(b, old, 0.03125)
    error = abs(frozen - new - recovery)
    assert error < 1e-12
    return dict(
        k=k,
        particle=a["cost"],
        frozen=movement + frozen,
        exported=movement + new,
        sender_gain=a["cost"] - movement - frozen,
        refit_gain=recovery,
        total_gain=a["cost"] - movement - new,
        identity_error=error,
    )


def main():
    root = Path("runs/lift")
    with (root / "transfer.csv").open("w") as f:
        w = None
        for folder in sorted(root.glob("k*_s5")):
            row = decompose(folder)
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                w.writeheader()
            print(row, flush=True)
            w.writerow(row)


if __name__ == "__main__":
    main()
