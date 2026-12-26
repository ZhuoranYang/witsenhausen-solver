"""Independent interval evaluation. Install the tails extra before running."""

import argparse
import csv
from decimal import Decimal, localcontext
import json
from pathlib import Path

from particles.scalar.verify import endpoints, gaussian_cost

# External comparison only, never passed to fitting or stopping.
# Zhang & Astra v14, Theorem 6.1, eq. (6.6), doi:10.5281/zenodo.25402366
LOW = Decimal("0.166922310095540647682618169")
HIGH = Decimal("0.166922310095540647682618269")


def pairs(free, growth):
    with (free / "summary.csv").open() as f, (free / "trace.jsonl").open() as trace:
        for item, line in zip(csv.DictReader(f), trace, strict=True):
            pair = json.loads(line)
            assert pair["run"] == int(item["run"])
            yield "fixed", item["run"], item["k"], int(item["budget"]), pair
    pair = json.loads((growth / "k0.20/cap-112.json").read_text())
    yield "growth", "k0.20/cap-112", "0.2", 112, pair


def verify(free, growth, target):
    target.parent.mkdir(exist_ok=True, parents=True)
    with localcontext() as ctx, target.open("w", newline="") as out:
        ctx.prec = 50
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            (
                "experiment",
                "id",
                "k",
                "cap",
                "cost_lower",
                "cost_upper",
                "gap_lower_v14",
                "gap_upper_v14",
            )
        )
        for case, key, k, n, pair in pairs(free, growth):
            lo, hi = endpoints(gaussian_cost(pair, k))
            gap = (lo - HIGH, hi - LOW) if Decimal(k) == Decimal("0.2") else ("", "")
            writer.writerow((case, key, k, n, lo, hi, *gap))
            print(case, key, lo, hi, flush=True)
            out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--free", type=Path, default=Path("runs/free"))
    parser.add_argument("--growth", type=Path, default=Path("runs/growth"))
    parser.add_argument("--out", type=Path, default=Path("runs/local/intervals.csv"))
    args = parser.parse_args()
    verify(args.free, args.growth, args.out)
