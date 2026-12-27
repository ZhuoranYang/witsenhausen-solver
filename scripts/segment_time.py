"""From identical saved starts, take complete decisions within a wall-time budget."""

import csv
import json
from pathlib import Path
from time import perf_counter

from particles.scalar.free import fit
from particles.scalar.response import Bob
from particles.scalar.segmentation import allocate
from particles.scalar.transport import Source, partition


def race(k, n, method, initial, seconds=3.0):
    p = Source()
    start = perf_counter()
    best = Bob(initial).score(initial)
    current = initial
    for i in range(1, 51):
        if method == "legacy":
            result = fit(p, k, n, initial=current)
            trial, _ = result.deploy(p)
        else:
            trial = allocate(p, k, n, current, method=method)
        value = Bob(trial).score(trial)
        elapsed = perf_counter() - start
        yield dict(
            k=k,
            cap=n,
            method=method,
            iteration=i,
            seconds=elapsed,
            value=value,
            eligible=int(elapsed <= seconds),
            best=min(value, best) if elapsed <= seconds else best,
        )
        if elapsed >= seconds or value >= best - 1e-13:
            break
        best, current = value, trial


def main():
    with Path("runs/segmentation/timing.csv").open("w") as out:
        writer = None
        methods = ["legacy", "greedy", "dp"]
        for k, n in [(0.2, 112), (0.3, 112), (0.3, 224)]:
            path = Path(f"runs/growth/k{k:.2f}/cap-{n}.json")
            a = json.loads(path.read_text())["initial"]
            initial = partition(Source(), k * k, a["sites"], a["cuts"])
            for rep in range(3):
                for method in methods[rep:] + methods[:rep]:
                    for row in race(k, n, method, initial):
                        row["rep"] = rep
                        if writer is None:
                            writer = csv.DictWriter(out, list(row), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                        out.flush()
                        print(*row.values(), flush=True)


if __name__ == "__main__":
    main()
