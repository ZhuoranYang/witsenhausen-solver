"""Measure the incremental effect of one final DP after cheap updates."""

import csv
import json
from pathlib import Path
from time import perf_counter

from particles.scalar.response import Bob
from particles.scalar.segmentation import audited, allocate
from particles.scalar.transport import Source, partition
from scripts.compare_segments import cases


def main():
    source = Source()
    out = Path("runs/segmentation")
    with (out / "audit.csv").open("w") as fp, (out / "audit.jsonl").open("w") as pairs:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["k", "cap", "step", "method", "count", "cost", "seconds"])
        for k, n, record in cases():
            a = record["initial"]
            initial = partition(source, k * k, a["sites"], a["cuts"])
            t = perf_counter()
            writer.writerow(
                [k, n, 0, "start", len(initial.sites), Bob(initial).score(initial), 0]
            )
            for i, (method, state) in enumerate(audited(source, k, n, initial), 1):
                cost = Bob(state).score(state)
                writer.writerow(
                    [k, n, i, method, len(state.sites), cost, perf_counter() - t]
                )
                print(
                    json.dumps(
                        dict(
                            k=k,
                            cap=n,
                            step=i,
                            method=method,
                            sites=state.sites.tolist(),
                            cuts=state.cuts.tolist(),
                        )
                    ),
                    file=pairs,
                )
                fp.flush()
                pairs.flush()
            print(k, n, cost, flush=True)


def control():
    """From the same pre-audit receiver spend one more proposal on greedy."""
    out = Path("runs/segmentation")
    source = Source()
    with (out / "control.csv").open("w") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["k", "cap", "extra_greedy", "audit", "difference"])
        for line in (out / "audit.jsonl").read_text().splitlines():
            r = json.loads(line)
            k, n = r["k"], r["cap"]
            a = partition(source, k * k, r["sites"], r["cuts"])
            if r["method"] == "greedy":
                previous = a
                continue
            b = allocate(source, k, n, previous, method="greedy")
            x, y = Bob(b).score(b), Bob(a).score(a)
            writer.writerow([k, n, x, y, x - y])


if __name__ == "__main__":
    main()
    control()
