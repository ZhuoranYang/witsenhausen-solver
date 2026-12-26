"""Run one named local experiment from the repository root."""

import argparse
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
JOBS = {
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
        ("scripts.controller_figures", "scripts.regime_report", "scripts.replay"),
    ),
}


def demo():
    from particles.benchmark import fit_vector, evaluate
    from scripts.scalar_regimes import run

    k, sigma = 0.2, 5.0
    print(f"Classical case   k = {k}, sigma = {sigma:g}    cost per coordinate")
    one = run(k, sigma)
    print(f"Linear reference   {one['linear']['cost']:.9f}")
    for name, stage in one["stages"].items():
        print(f"1D {name:12} {stage['score']['cost']:.9f}    Gaussian quadrature")
    for d in (2, 3):
        fit = fit_vector(d, k, sigma, 1010000 + 100 * d)
        test = evaluate(fit, d)
        lattice = "triangular" if d == 2 else "checkerboard"
        print(
            f"{d}D {lattice:12} {test['cost']:.9f}    integration SE {test['se']:.6f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="\n".join(f"{k:12}{v[0]}" for k, v in JOBS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("experiment", choices=list(JOBS), default="demo", nargs="?")
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    if args.experiment == "demo":
        demo()
    else:
        for module in JOBS[args.experiment][1]:
            subprocess.run([sys.executable, "-m", module], check=True)


if __name__ == "__main__":
    main()
