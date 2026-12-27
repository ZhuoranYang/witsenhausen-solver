"""Rebuild the five continuous controllers without loading any saved policies."""

import argparse
from pathlib import Path

import numpy as np

from particles.experiments.precision import BUDGETS, FILE, check
from particles.records.history import History
from particles.records.storage import save
from particles.scalar.branches import Branches, export
from particles.scalar.free import initialize
from particles.scalar.lift import branch_seeds
from particles.scalar.response import Bob
from particles.scalar.segmentation import audited
from particles.scalar.transport import Source


def evaluations(log, folder):
    # These are root-solver evaluations. They include rejected trial points.
    log.write(folder)
    (folder / "steps.csv").replace(folder / "evaluations.csv")


def candidates(k, seeds, folder):
    for idx, seed in enumerate(seeds):
        label = "center" if seed.center else "jump"
        log = History()
        solver = Branches(seed.spec(), k)
        try:
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                curves, estimate = solver.refine(log)
                spec = export(curves, 160)
                score = check(spec, k)
        except (ArithmeticError, ValueError) as exc:
            print(k, label, "rejected", exc, flush=True)
            if log.rows:
                evaluations(log, folder / label)
            continue
        evaluations(log, folder / label)
        info = dict(
            topology=label,
            alternate=bool(idx),
            seed=seed.spec(),
            branches=len(curves),
            iterations=len(log.rows),
            stationary=estimate,
            pilot=score,
            cuts=[float(c.x[0]) for c in curves[1:]],
        )
        print(k, label, "pilot", score["cost"], flush=True)
        yield info, curves


def run(k, target, folder):
    p = Source()
    start = initialize(p, k, 110)
    history = []
    for method, state in [("initialize", start), *audited(p, k, 110, start)]:
        history.append(
            dict(
                method=method,
                cost=Bob(state).score(state),
                sites=state.sites.tolist(),
                cuts=state.cuts.tolist(),
            )
        )
        print(k, method, len(state.sites), history[-1]["cost"], flush=True)
    save(folder / "particles.json", history)
    results = list(candidates(k, branch_seeds(state.sites), folder))
    if not results:
        raise ArithmeticError("No converged branch candidate. Keep the particle fit.")
    winner, curves = min(results, key=lambda pair: pair[0]["pilot"]["cost"])
    spec = export(curves, target)
    score = check(spec, k)
    if not score["cost"] < history[-1]["cost"]:
        raise ArithmeticError("Export failed the particle comparison")
    save(
        folder / "result.json",
        dict(
            k=k,
            budget=target,
            candidates=[r for r, _ in results],
            winner=winner["topology"],
            score=score,
        ),
    )
    save(
        folder / FILE,
        dict(
            schema="witsenhausen-controller/v1",
            name="Adaptive transport particles",
            authors=["Zhuoran Yang"],
            date="2026-12-27",
            setting=dict(k=k, sigma=5.0),
            method="Allocate transport particles by greedy and Monge DP updates. Explore two odd branch patterns, solve for the receiver and switches, then project onto local lines.",
            source=dict(
                kind="code", url="https://github.com/ZhuoranYang/witsenhausen-solver"
            ),
            ai_assistance="OpenAI Codex (GPT-6) assisted with algorithm design, implementation and numerical checks.",
            claimed_cost=score["cost"],
            controller=spec,
        ),
    )
    print(k, "final", winner["topology"], score, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/lift"))
    args = parser.parse_args()
    for i, (_, _, target) in enumerate(BUDGETS, 1):
        run(i / 10, target, args.out / f"k{i / 10:.2f}_s5")


if __name__ == "__main__":
    main()
