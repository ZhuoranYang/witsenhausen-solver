"""Small objective logs, independent of console sampling and full site snapshots."""

import csv
import json
from collections import Counter
from pathlib import Path


class History:
    """A series has its own step counter. Never interleave restarts on one curve."""

    def __init__(self):
        self.rows = []
        self.steps = Counter()

    def add(
        self,
        series,
        action,
        objective,
        *,
        movement=None,
        estimation=None,
        sites=None,
        **details,
    ):
        self.rows.append(
            dict(
                series=series,
                step=self.steps[series],
                action=action,
                objective=float(objective),
                movement=movement,
                estimation=estimation,
                sites=sites,
                details=json.dumps(details, separators=(",", ":"), allow_nan=False)
                if details
                else "",
            )
        )
        self.steps[series] += 1

    def scalar(self, state, energy, action="move", **details):
        mse = float(2 * (energy.mass @ energy.risk))
        self.add(
            "center" if state.center else "jump",
            action,
            energy.cost,
            movement=energy.cost - mse,
            estimation=mse,
            sites=state.count,
            **details,
        )

    def write(self, folder):
        folder = Path(folder)
        folder.mkdir(exist_ok=True, parents=True)
        with (folder / "steps.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=self.rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.rows)
