"""Solve two odd particle initializations without importing controller data."""

import argparse
from pathlib import Path
from .model import Model
from .progress import Progress
from .report import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k", type=float, nargs="+", default=[0.2])
    p.add_argument("--half", type=int, nargs="+", default=[360])
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument(
        "--trace-limit",
        type=int,
        default=360,
        help="Save all accepted iterates up to this half-budget.",
    )
    p.add_argument(
        "--every", type=int, default=10, help="Print one in N accepted moves"
    )
    args = p.parse_args()
    for k in args.k:
        for half in args.half:
            run(
                Model(k),
                half,
                trace=half <= args.trace_limit,
                folder=args.out,
                progress=Progress(args.every),
            )


if __name__ == "__main__":
    main()
