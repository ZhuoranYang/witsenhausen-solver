"""Solve two odd particle initializations without importing controller data."""

import argparse
from pathlib import Path

from particles.records.progress import Progress
from particles.records.storage import session_folder
from particles.scalar.export import run, run_key
from particles.scalar.model import Model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k", type=float, nargs="+", default=[0.2])
    p.add_argument("--half", type=int, nargs="+", default=[360])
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
    folder = args.out or session_folder(Path.cwd(), "scalar")
    print(f"Saving session in {folder}")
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
