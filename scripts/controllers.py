"""Rebuild the five selected dense laws and check the actual affine exports locally."""

import json
import sys
from pathlib import Path

from particles.records.history import History
from particles.records.progress import Progress
from particles.records.storage import save
from particles.scalar.adapt import solve
from particles.scalar.compress import agglomerate
from particles.scalar.energy import check
from particles.scalar.model import Model
from particles.scalar.quadrature import evaluate


def main(folder=None):
    log = Progress()
    selected = json.loads(Path("runs/precision/reproduction.json").read_text())[
        "scores"
    ]
    selected = [v for v in selected if Path(v["file"]).stem == "refined-affine"]
    cases = [
        (0.1, 2048, 80),
        (0.2, 18000, 72),
        (0.3, 2048, 360),
        (0.4, 4608, 360),
        (0.5, 4608, 360),
    ]
    results = []
    for n, (k, half, budget) in enumerate(cases, 1):
        log.section(
            f"CASE {n}/{len(cases)}   k={k:g}   sigma=5   fit two odd starts, compress and verify"
        )
        model = Model(k)
        history = History()
        options = [
            solve(
                model, half, center, trace=False, progress=log, observe=history.scalar
            )
            for center in (True, False)
        ]
        state, energy, _ = min(options, key=lambda item: item[1].cost)
        log.section(
            f"CASE {n}/{len(cases)}   SELECT atomic law and fit piecewise affine sender"
        )
        log.line(
            f"  Central site J={options[0][1].cost:.15f}   jump J={options[1][1].cost:.15f}"
        )
        name = "central site" if state.center else "jump"
        log.line(
            f"  Winner={name}   sites={state.count:,}   checking the atomic mixture by direct summation"
        )
        direct = check(model, state)
        if abs(direct["cost"] - energy.cost) > 1e-11:
            raise ArithmeticError("Atomic quadrature discrepancy")
        log.line(
            f"  Atomic J={direct['cost']:.15f}   movement={direct['movement']:.12f}   estimation={direct['mse']:.12f}"
        )
        spec = agglomerate(model, state, budget, True, sweeps=6, progress=log)
        path = Path(
            f"runs/precision/k{k:.2f}-from{state.count}-n{budget}/refined-affine.json"
        )
        if spec != json.loads(path.read_text())["controller"]:
            raise ValueError(f"Export changed at {path}")
        log.line(f"  MATCH   all breakpoints, slopes and intercepts agree with {path}")
        score, _ = evaluate(spec, k, model.sigma)
        expected = next(r for r in selected if r["file"] == str(path))
        if abs(score["cost"] - expected["cost"]) > 1e-12:
            raise ArithmeticError(f"Cost mismatch at {path}")
        pieces = 2 * len(spec["slopes"]) - int(spec["intercepts"][0] == 0)
        log.line(f"  RESCORE   pieces={pieces}   Bob recomputed for the affine sender")
        log.line(
            f"  J={score['cost']:.15f}   movement={score['stage1']:.12f}   estimation={score['mmse']:.12f}"
        )
        log.line(
            f"  Gain over atomic={direct['cost'] - score['cost']:+.3e}   grid difference={score['mesh_difference']:.3e}"
        )
        if folder:
            from scripts.archive.catalog import scalar_chart

            case = folder / f"k{k:.2f}-n{half}"
            history.write(case)
            save(
                case / "result.json",
                dict(k=k, half=half, budget=budget, score=score, controller=spec),
            )
            scalar_chart(
                case,
                f"Scalar search   /   k = {k:g}",
                "Atomic paths    ·    final affine export J = "
                + format(score["cost"], ".15f"),
            )
        results.append((k, state.count, pieces, score["cost"]))
    log.section(
        "VERIFIED   all five saved affine controllers reproduced   local Gaussian quadrature"
    )
    for k, count, pieces, cost in results:
        log.line(
            f"  k={k:.2f}   dense sites={count:6,d}   affine pieces={pieces:3d}   J={cost:.15f}"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
