"""Refine the five existing particle fits using no benchmark costs or controllers."""

import json
from pathlib import Path

from particles.records.history import History
from particles.records.storage import save
from particles.scalar.branches import Branches, export
from particles.scalar.quadrature import ScalarPair

BUDGETS = [
    (4095, 80, 200),
    (35999, 72, 420),
    (4095, 360, 880),
    (9216, 360, 1500),
    (9216, 360, 2100),
]
OUT = Path("runs/refined")
FILE = "zhuoran-yang-transport-particles.json"


def check(spec, k):
    first = ScalarPair(spec, 5.0, 8).score(k, 0.0625)
    fine = ScalarPair(spec, 5.0, 12).score(k, 0.03125)
    return dict(**fine, grid_difference=abs(first["cost"] - fine["cost"]))


def run():
    for i, (count, budget, target) in enumerate(BUDGETS, 1):
        k = i / 10
        folder = OUT / f"k{k:.2f}_s5"
        path = Path(
            f"runs/precision/k{k:.2f}-from{count}-n{budget}/refined-affine.json"
        )
        original = json.loads(path.read_text())["controller"]
        log = History()
        solver = Branches(original, k)
        curves, collocation = solver.refine(log)
        for n in [budget, target]:
            spec = export(curves, n)
            value = check(spec, k)
            log.add(
                "export",
                "project",
                value["cost"],
                sites=2 * n - int(solver.center),
                movement=value["stage1"],
                estimation=value["mmse"],
                grid=value["grid_difference"],
            )
        result = dict(
            input=str(path),
            stationary_estimate=collocation,
            branches=len(curves),
            budget=target,
            score=value,
        )
        submission = dict(
            schema="witsenhausen-controller/v1",
            name="Adaptive transport particles",
            authors=["Zhuoran Yang"],
            date="2026-12-26",
            setting=dict(k=k, sigma=5.0),
            method="Move, merge and split transport particles, refine the separated branches and their switches against the posterior mean, then fit local lines on a curvature-adapted grid.",
            source=dict(
                kind="code", url="https://github.com/ZhuoranYang/witsenhausen-solver"
            ),
            ai_assistance="OpenAI Codex (GPT-6) assisted with algorithm design, implementation and numerical checks.",
            claimed_cost=value["cost"],
            controller=spec,
        )
        save(folder / FILE, submission)
        save(folder / "result.json", result)
        log.write(folder)
        print(k, len(curves), target, value, flush=True)


if __name__ == "__main__":
    run()
