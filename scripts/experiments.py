"""Run one named local experiment from the repository root."""

import argparse
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS = {
    "blind": (
        "Refit all 23 settings without access to a reference controller",
        ("particles.experiments.blind", "scripts.blind_report"),
    ),
    "refined": (
        "Refine five scalar exports using their learned switch locations",
        ("particles.experiments.precision", "scripts.refined_report"),
    ),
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
            "particles.vector.benchmark",
            "particles.vector.compose",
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


def demo(folder):
    from particles.records.history import History
    from particles.records.progress import Progress
    from particles.records.storage import save
    from particles.vector.benchmark import evaluate, fit_vector
    from scripts.archive.catalog import scalar_chart, vector_chart
    from scripts.scalar_regimes import run

    progress = Progress()

    k, sigma = 0.2, 5.0
    print(f"Classical case   k = {k}, sigma = {sigma:g}    cost per coordinate")
    history = History()
    one = run(k, sigma, progress=progress, history=history)
    save(folder / "scalar/result.json", one)
    history.write(folder / "scalar")
    scalar_chart(
        folder / "scalar",
        "Classical demo   /   1D",
        "Atomic paths    ·    budget 96 per half    ·    k = 0.2, σ = 5",
    )
    summary = []
    progress.section("CLASSICAL COSTS   scalar candidates")
    print(f"Linear reference   {one['linear']['cost']:.9f}")
    for name, stage in one["stages"].items():
        print(f"1D {name:12} {stage['score']['cost']:.9f}    Gaussian quadrature")
    for d in (2, 3):
        fit = fit_vector(d, k, sigma, 1010000 + 100 * d, progress=progress)
        test = evaluate(fit, d, progress=progress)
        fit["test"] = test
        save(folder / f"d{d}/result.json", fit)
        vector_chart(folder / f"d{d}", fit)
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
        default=1,
        metavar="N",
        help="Show every Nth scalar move, always show structural changes",
    )
    parser.add_argument(
        "--log", type=Path, help="Also save live terminal output to this file"
    )
    parser.add_argument("--session", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.every < 1:
        parser.error("--every must be positive")
    sys.path.insert(0, str(ROOT))
    if args.session is None:
        from particles.records.storage import session_folder

        folder = session_folder(ROOT, args.experiment)
        print(f"Saving session in {folder}", flush=True)
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            args.experiment,
            "--every",
            str(args.every),
            "--session",
            str(folder),
        ]
        with ExitStack() as stack:
            files = [folder / "run.log"]
            if args.log:
                args.log.parent.mkdir(parents=True, exist_ok=True)
                files.append(args.log)
            outputs = [
                stack.enter_context(p.open("w", encoding="utf-8", buffering=1))
                for p in files
            ]
            child = stack.enter_context(
                subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                )
            )
            for line in child.stdout:
                print(line, end="", flush=True)
                for out in outputs:
                    out.write(line)
            raise SystemExit(child.wait())
    os.environ["WITS_MOVE_EVERY"] = str(args.every)
    os.chdir(ROOT)
    for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    from particles.records.progress import Progress

    reporter = Progress()
    reporter.section(f"RUN   {args.experiment}   {JOBS[args.experiment][0]}")
    if args.experiment in {"demo", "controllers", "sweep", "precision"}:
        reporter.line(
            f"  Showing every {args.every} accepted scalar moves and every structural change."
        )
    if args.experiment == "demo":
        demo(args.session)
    else:
        modules = JOBS[args.experiment][1]
        for i, module in enumerate(modules, 1):
            reporter.section(f"STAGE {i}/{len(modules)}   {module}")
            cmd = [sys.executable, "-u", "-m", module]
            if module == "scripts.controllers":
                cmd.append(str(args.session))
            subprocess.run(cmd, check=True)
        if args.experiment in {
            "precision",
            "sweep",
            "check",
            "paths",
            "blind",
            "refined",
        }:
            from scripts.archive.session import snapshot

            snapshot(args.experiment, args.session)
    reporter.section(f"COMPLETE   {args.experiment}")


if __name__ == "__main__":
    main()
