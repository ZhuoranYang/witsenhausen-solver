"""Test which pieces of branch discovery affect the final affine approximation."""

import csv
import json
from pathlib import Path
import tempfile

import numpy as np

from particles.experiments.precision import check
from particles.scalar.branches import export
from particles.scalar.lift import branch_seeds
from scripts.lift import candidates


def run(target="ablation.csv"):
    root = Path("runs/lift")
    with (root / target).open("w") as fp, tempfile.TemporaryDirectory() as tmp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            ["k", "method", "converged", "topology", "pilot", "cost", "grid_difference"]
        )
        for d in sorted(root.glob("k*_s5")):
            history = json.loads((d / "particles.json").read_text())
            result = json.loads((d / "result.json").read_text())
            k = result["k"]
            for method, seeds in [
                ("initial", branch_seeds(history[0]["sites"])),
                ("no-tail", branch_seeds(history[-1]["sites"], extent=0)),
                ("regular", branch_seeds(np.arange(-3, 4) * 6.0)),
            ]:
                fits = list(candidates(k, seeds, Path(tmp)))
                if not fits:
                    writer.writerow([k, method, 0, "", "", "", ""])
                else:
                    info, curves = min(fits, key=lambda x: x[0]["pilot"]["cost"])
                    value = check(export(curves, result["budget"]), k)
                    writer.writerow(
                        [
                            k,
                            method,
                            len(fits),
                            info["topology"],
                            info["pilot"]["cost"],
                            value["cost"],
                            value["grid_difference"],
                        ]
                    )
                fp.flush()


if __name__ == "__main__":
    run()
