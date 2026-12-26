"""Run one named local experiment from the repository root."""

import argparse
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
JOBS = {
    "controllers": (
        "Rebuild and verify the five selected scalar pairs",
        ("scripts.controllers",),
    ),
    "demo": ("Fit the classical problem in 1D, 2D and 3D", ()),
    "paths": (
        "Replay the free-site pilots, verify scores and save every accepted state",
        ("scripts.controller_paths",),
    ),
    "precision": (
        "Check dense scalar exports at five prices against the saved files",
        ("scripts.rerun",),
    ),
    "sweep": (
        "Run 23 settings, compose blocks, check the mixed policy and refresh tables",
        (
            "scripts.scalar_regimes",
            "particles.benchmark",
            "particles.compose",
            "scripts.check_composition",
            "scripts.regime_report",
        ),
    ),
    "check": (
        "Simulate the ten saved 2D and 3D controllers on fresh Gaussian draws",
        ("scripts.check_low_dimensions",),
    ),
    "figures": (
        "Rebuild the overview figures, tables and offline scalar replay from saved runs",
        (
            "scripts.controller_figures",
            "scripts.regime_report",
            "scripts.replay",
            "scripts.mesh",
        ),
    ),
}


def demo():
    from particles.benchmark import fit_vector, evaluate
    from scripts.scalar_regimes import run
    from particles.progress import Progress

    progress = Progress()

    k, sigma = 0.2, 5.0
    print(f"Classical case   k = {k}, sigma = {sigma:g}    cost per coordinate")
    one = run(k, sigma, progress=progress)
    summary = []
    progress.section("CLASSICAL COSTS   scalar candidates")
    print(f"Linear reference   {one['linear']['cost']:.9f}")
    for name, stage in one["stages"].items():
        print(f"1D {name:12} {stage['score']['cost']:.9f}    Gaussian quadrature")
    for d in (2, 3):
        fit = fit_vector(d, k, sigma, 1010000 + 100 * d, progress=progress)
        test = evaluate(fit, d, progress=progress)
        lattice = "triangular" if d == 2 else "checkerboard"
        summary.append(
            f"{d}D {lattice:12} {test['cost']:.9f}    integration SE {test['se']:.6f}"
        )

    progress.section("DEMO RESULTS   cost per coordinate")
    print(f"Linear reference   {one['linear']['cost']:.9f}")
    selected = one["choice"]
    cost = (
        one["linear"]["cost"]
        if selected == "linear"
        else one["stages"][selected]["score"]["cost"]
    )
    print(f"1D {selected:12} {cost:.9f}    Gaussian quadrature")
    print(*summary, sep="\n")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="\n".join(f"{k:12}{v[0]}" for k, v in JOBS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("experiment", choices=list(JOBS), default="demo", nargs="?")
    parser.add_argument(
        "--every",
        type=int,
        default=10,
        metavar="N",
        help="Show every Nth scalar move, always show structural changes",
    )
    parser.add_argument(
        "--log", type=Path, help="Also save live terminal output to this file"
    )
    args = parser.parse_args()
    if args.every < 1:
        parser.error("--every must be positive")
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            args.experiment,
            "--every",
            str(args.every),
        ]
        with (
            args.log.open("w", encoding="utf-8") as out,
            subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
            ) as child,
        ):
            for line in child.stdout:
                print(line, end="", flush=True)
                out.write(line)
                out.flush()
            raise SystemExit(child.wait())
    os.environ["WITS_MOVE_EVERY"] = str(args.every)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    from particles.progress import Progress

    reporter = Progress()
    reporter.section(f"RUN   {args.experiment}   {JOBS[args.experiment][0]}")
    if args.experiment in {"demo", "controllers", "sweep", "precision"}:
        reporter.line(
            f"  Showing every {args.every} accepted scalar moves and every structural change."
        )
    if args.experiment == "demo":
        demo()
    else:
        modules = JOBS[args.experiment][1]
        for i, module in enumerate(modules, 1):
            reporter.section(f"STAGE {i}/{len(modules)}   {module}")
            subprocess.run([sys.executable, "-u", "-m", module], check=True)
    reporter.section(f"COMPLETE   {args.experiment}")


if __name__ == "__main__":
    main()
