"""Run the free-site scalar study. Write the full fitted paths and a summary table."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from particles.scalar.bounds import gaussian_floor, transfer
from particles.scalar.free import fit
from particles.scalar.export import free_record, round_log
from particles.scalar.transport import Source


def study(folder, quick=False):
    folder.mkdir(exist_ok=True, parents=True)
    population = Source(5)
    rows = []
    with (
        (folder / "run.log").open("w") as log,
        (folder / "trace.jsonl").open("w") as trace,
    ):

        def report(line):
            print(line, flush=True)
            print(line, file=log, flush=True)

        def record(k, budget, source, lower, seed=-1, step=0.005):
            run = len(rows)
            report(
                f"======== {run}   k={k:.2f}   N={budget}   seed={seed}   mesh={step:g}"
            )
            result = fit(source, k, budget, step=step)
            for i, r in enumerate(result.rounds):
                report(
                    f"{i:2d} {r.action:9}  J={r.after:.12f}  Alice={r.frozen_gain:+.4e}  "
                    f"Bob={r.refit_gain:+.4e}  response=[{r.response_lower:.10f}, {r.response_upper:.10f}]"
                )
                for line in round_log(r):
                    report(line)
            policy, training = result.deploy(source)
            _, cost = result.deploy(population)
            dist = source.gaussian_distance(5.0)
            ceiling = transfer(training, k, dist)
            if cost > ceiling + 1e-10 or cost < lower - 1e-10:
                raise ArithmeticError("Cost outside the expected range")
            report(
                f"deploy   train={training:.12f}   population={cost:.12f}   transfer ceiling={ceiling:.12f}"
            )
            rows.append(
                dict(
                    run=run,
                    k=k,
                    budget=budget,
                    used=len(policy.sites),
                    seed=seed,
                    samples=0 if seed < 0 else len(source.x),
                    step=step,
                    original=result.rounds[0].before,
                    refitted=result.rounds[-1].after,
                    training=training,
                    population=cost,
                    w2=dist,
                    ceiling=ceiling,
                    global_floor=lower,
                    regret_ceiling=ceiling - lower,
                )
            )
            data = dict(run=run, **free_record(result, policy))
            print(
                json.dumps(
                    data,
                    default=lambda x: x.tolist(),
                    allow_nan=False,
                    separators=(",", ":"),
                ),
                file=trace,
                flush=True,
            )

        for k in [0.2] if quick else [0.1, 0.2, 0.3, 0.4, 0.5]:
            lower = gaussian_floor(k, 5.0)
            for n in [7, 28] if quick else [7, 14, 28, 56, 110]:
                record(k, n, population, lower)
        lower = gaussian_floor(0.2, 5.0)
        if not quick:
            for step in [0.02, 0.01, 0.0025]:
                record(0.2, 28, population, lower, step=step)
        for n in [1024] if quick else [256, 1024, 4096, 16384]:
            for seed in range(1 if quick else 6):
                x = np.random.default_rng(seed).normal(0, 5, n)
                record(0.2, 28, Source(samples=x), lower, seed)
    with (folder / "summary.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/local/free"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    study(args.out, args.quick)
