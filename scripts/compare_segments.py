"""Replay saved starts. Freeze Bob once, compare allocation, then refit equally."""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from particles.scalar.free import refine
from particles.scalar.joint import joint_polish
from particles.scalar.response import Bob, compress, response
from particles.scalar.segmentation import segment, retabulate, uniform_moments
from particles.scalar.transport import Source, partition


def cases():
    for k, n in [(0.2, 112), (0.3, 112), (0.3, 224)]:
        path = Path(f"runs/growth/k{k:.2f}/cap-{n}.json")
        yield k, n, json.loads(path.read_text())
    lines = Path("runs/free/trace.jsonl").read_text().splitlines()
    for j, line in enumerate(lines[:25]):
        yield (j // 5 + 1) / 10, [7, 14, 28, 56, 110][j % 5], json.loads(line)


def trial(source, k, n, record):
    K = k * k

    def read(a):
        return partition(source, K, a["sites"], a["cuts"])

    initial = read(record["initial"])
    bob = Bob(initial)
    coarse = response(source, K, bob, 0.005)
    fine = retabulate(source, K, coarse)
    uniform = source.moments(np.arange(-1400, 1401) / 40)
    for method in (
        "greedy",
        "dp",
        "uniform",
        "fine-greedy",
        "fine-dp",
        "initial",
        "archive",
    ):
        frozen = fine if method.startswith("fine") else coarse
        start = perf_counter()
        if method in ("initial", "archive"):
            cells = initial if method == "initial" else read(record["alice"])
            loss = seconds = None
        else:
            if method.startswith("fine"):
                compressor = segment if method == "fine-dp" else compress
                _, sites, loss = compressor(
                    frozen, K, n, moments=uniform_moments(source)
                )
            elif method == "greedy":
                _, sites, loss = compress(frozen, K, n)
            else:
                moments = uniform if method == "uniform" else None
                _, sites, loss = segment(frozen, K, n, moments=moments)
            seconds = perf_counter() - start
            cells = refine(source, K, bob, frozen, sites, 16)
        fixed = bob.score(cells)
        before = Bob(cells).score(cells)
        result = joint_polish(source, K, cells, steps=90)
        cost = Bob(result).score(result)
        yield (
            dict(
                k=k,
                cap=n,
                method=method,
                count=len(result.sites),
                grouping_loss=loss,
                compression_sec=seconds,
                frozen=fixed,
                refitted=before,
                polished=cost,
                elapsed_sec=perf_counter() - start,
            ),
            result,
        )


def main():
    out = Path("runs/segmentation")
    out.mkdir(exist_ok=True)
    source = Source()
    with (out / "scores.csv").open("w") as fp, (out / "pairs.jsonl").open("w") as pairs:
        writer = None
        for k, n, record in cases():
            for row, result in trial(source, k, n, record):
                if writer is None:
                    writer = csv.DictWriter(
                        fp, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
                print(
                    json.dumps(
                        dict(
                            k=k,
                            cap=n,
                            method=row["method"],
                            sites=result.sites.tolist(),
                            cuts=result.cuts.tolist(),
                        )
                    ),
                    file=pairs,
                )
                print(k, n, row["method"], row["count"], row["polished"], flush=True)
            fp.flush()
            pairs.flush()


if __name__ == "__main__":
    main()
