"""Enclose a reversal of two 28-site policies when Bob is refitted."""

import csv
import json
from pathlib import Path

from particles.scalar.receiver_bounds import observation_bounds
from particles.scalar.verify import (
    endpoints,
    gaussian_cross_cost,
    gaussian_refitted_cost,
)


def main():
    policies = {}
    for line in Path("runs/segmentation/pairs.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["k"] == 0.5 and r["cap"] == 28:
            policies[r["method"]] = r
    a, b = policies["fine-greedy"], policies["fine-dp"]
    counts = [2**i for i in range(12)]
    with Path("runs/lift/observation.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["bins", "a_low", "a_high", "b_low", "b_high"])
        for n, (la, ua), (lb, ub) in zip(
            counts,
            observation_bounds(a, 0.5, counts),
            observation_bounds(b, 0.5, counts),
            strict=True,
        ):
            writer.writerow(
                [
                    n,
                    endpoints(la)[0],
                    endpoints(ua)[1],
                    endpoints(lb)[0],
                    endpoints(ub)[1],
                ]
            )
    with Path("runs/lift/witness.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["alice", "bob", "lower", "upper"])
        for x, y in [(a, a), (b, a), (b, b), (a, b)]:
            value = gaussian_cross_cost(x, y, 0.5)
            if x is y:
                assert value.overlaps(gaussian_refitted_cost(x, 0.5, bits=192))
            else:
                assert value.overlaps(gaussian_cross_cost(x, y, 0.5, bits=192))
            lo, hi = endpoints(value)
            writer.writerow([x["method"], y["method"], lo, hi])
            print(x["method"], y["method"], lo, hi, flush=True)


if __name__ == "__main__":
    main()
