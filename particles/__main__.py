"""Fit free scalar particles with --budget or replay the odd starts with --half."""

import argparse
from pathlib import Path

from particles.records.progress import Progress
from particles.records.storage import session_folder
from particles.scalar.export import run, run_key
from particles.scalar.model import Model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k", type=float, nargs="+", default=[0.2])
    size = p.add_mutually_exclusive_group()
    size.add_argument("--half", type=int, nargs="+", default=[360])
    size.add_argument(
        "--budget", type=int, help="Total free sites, including both signs"
    )
    p.add_argument(
        "--response-tol",
        type=float,
        help="Grow from seven sites up to --budget until the estimated Alice gap is small enough",
    )
    p.add_argument(
        "--samples", type=Path, help="One scalar per line, requires --budget"
    )
    p.add_argument(
        "--out",
        type=Path,
        help="Write to this folder instead of starting a new local session",
    )
    p.add_argument(
        "--trace-limit",
        type=int,
        default=360,
        help="Save all accepted iterates up to this half-budget.",
    )
    p.add_argument("--every", type=int, default=1, help="Print one in N accepted moves")
    args = p.parse_args()
    if args.response_tol is not None and (
        args.budget is None or args.response_tol <= 0
    ):
        p.error("--response-tol must be positive and requires --budget")
    if args.samples is not None and args.budget is None:
        p.error("--samples requires --budget")
    if args.budget is not None and args.budget < 1:
        p.error("--budget must be positive")
    folder = args.out or session_folder(Path.cwd(), "scalar")
    print(f"Saving session in {folder}")
    if args.budget is not None:
        import numpy as np
        from particles.scalar.transport import Source
        from particles.scalar.export import run_free

        source = (
            Source()
            if args.samples is None
            else Source(samples=np.loadtxt(args.samples, ndmin=1))
        )
        for k in args.k:
            if args.response_tol is None:
                run_free(folder / f"free-k{k}-n{args.budget}", k, args.budget, source)
            else:
                from particles.experiments.growth import run as run_growth

                run_growth(
                    folder / f"growth-k{k}-n{args.budget}",
                    source,
                    k,
                    args.response_tol,
                    args.budget,
                )
        return
    try:
        from particles.records.charts import plot
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        plot = None
        print("Install the report extra to also generate objective plots.")
    for k in args.k:
        for half in args.half:
            case = folder / run_key(k, half)
            case.mkdir(parents=True, exist_ok=True)
            with (case / "run.log").open("w", encoding="utf-8") as out:
                result = run(
                    Model(k),
                    half,
                    trace=half <= args.trace_limit,
                    folder=folder,
                    progress=Progress(args.every, stream=out, echo=True),
                )
            if plot:
                plot(
                    case,
                    f"Scalar search   /   k = {k:g}   ·   budget {half:,}",
                    f"Direct atomic J = {result['cost']:.15f}",
                    kind="descent",
                )


if __name__ == "__main__":
    main()
