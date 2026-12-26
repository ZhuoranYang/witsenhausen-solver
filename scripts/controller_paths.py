"""Reproduce the finite vector experiments, retaining every accepted controller."""

import json
from pathlib import Path
import numpy as np

from particles.vector.free import pilot
from particles.records.progress import Progress
from particles.records.storage import save


def capture(d):
    states = []
    progress = Progress()
    replay = pilot(d, path=states, progress=progress)
    published = json.loads(Path(f"runs/vector/d{d}.json").read_text())
    expected = [published["stages"]["seed"]["train"], *published["moves"]]
    split = published["stages"]["split"]
    if split["count"] > published["stages"]["free"]["count"]:
        expected.append(split["train"])
    np.testing.assert_allclose([s.cost for s in states], expected, rtol=1e-10)
    for key in published["stages"]:
        for field in ("sites", "offsets", "priors", "heldout"):
            np.testing.assert_allclose(
                replay["stages"][key][field],
                published["stages"][key][field],
                atol=1e-10,
                rtol=1e-10,
            )
    progress.line(
        f"  MATCH   {len(states)} states including seed   all recorded training costs and five held-out policies checked"
    )
    path = []
    for j, s in enumerate(states):
        mse = float(s.mass @ s.risk) / d
        op = (
            "seed" if j == 0 else "split" if len(s.s) > len(states[j - 1].s) else "move"
        )
        path.append(
            dict(
                step=j,
                operation=op,
                sites=s.s.tolist(),
                offsets=s.t.tolist(),
                priors=s.mass.tolist(),
                cost=s.cost,
                movement=s.cost - mse,
                estimation=mse,
            )
        )
    save(
        f"runs/vector/path{d}.json",
        dict(d=d, k=replay["k"], sigma=replay["sigma"], history=path),
    )


if __name__ == "__main__":
    for dimension in (2, 3):
        capture(dimension)
