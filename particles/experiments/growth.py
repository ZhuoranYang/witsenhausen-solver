"""Reproduce the adaptive scalar fits and save each accepted controller."""

import argparse
import csv
import json
from pathlib import Path

from particles.scalar.export import free_record
from particles.scalar.growth import grow
from particles.scalar.transport import Source


def run(folder, source, k, tolerance, limit, step=0.005):
    folder.mkdir(parents=True, exist_ok=True)
    with (
        (folder / "stages.csv").open("w", newline="") as stream,
        (folder / "run.log").open("w") as log,
    ):
        writer = None
        for stage in grow(source, k, tolerance=tolerance, limit=limit, step=step):
            cells, _ = stage.result.deploy(source)
            case = f"cap-{stage.cap}"
            row = dict(
                k=k,
                tolerance=tolerance,
                cap=stage.cap,
                used=len(cells.sites),
                restart=stage.costs["restart"],
                continuation=stage.costs.get("continue"),
                previous=stage.costs.get("keep"),
                winner=stage.winner,
                cost=stage.cost,
                gap_low=stage.gap_low,
                gap_high=stage.gap_high,
                audit_step=stage.step,
                status=stage.status,
            )
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            text = (
                f"======== k={k}  cap={stage.cap}  used={len(cells.sites)}  "
                f"{stage.winner}  J={stage.cost:.12f}  "
                f"Alice gap [{stage.gap_low:.3g}, {stage.gap_high:.3g}]  {stage.status}"
            )
            print(text, flush=True)
            print(text, file=log, flush=True)
            record = dict(**row, **free_record(stage.result, cells))
            (folder / f"{case}.json").write_text(
                json.dumps(
                    record,
                    default=lambda a: a.tolist(),
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/local/growth"))
    parser.add_argument("--k", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5])
    parser.add_argument("--limit", type=int, default=896)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    for price in args.k:
        run(args.out / f"k{price:.2f}", Source(), price, args.tolerance, args.limit)
