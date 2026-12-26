"""Reoptimize scalar laws and score each export with local Gaussian quadrature."""

from particles.records.history import History
from particles.records.storage import save
from particles.regimes import alternating, cases, regime
from particles.scalar.adapt import solve
from particles.scalar.compress import agglomerate
from particles.scalar.export import tangent
from particles.scalar.model import Model
from particles.scalar.quadrature import evaluate


def run(k, sigma, half=96, *, progress=None, history=None):
    model = Model(k, sigma)
    info = regime(k, sigma)
    state, e, _ = min(
        (
            solve(
                model,
                half,
                center,
                trace=False,
                tail_budget=6,
                progress=progress,
                observe=history.scalar if history else None,
            )
            for center in (True, False)
        ),
        key=lambda row: row[1].cost,
    )
    if progress:
        name = "central site" if state.center else "jump"
        progress.section(
            f"1D EXPORT   k={k:g}   selected {name}   sites={state.count}   atomic J={e.cost:.15f}"
        )
    specs = dict(
        atomic=state.spec(),
        tangent=tangent(model, state, e),
        compressed=agglomerate(
            model,
            state,
            min(32, len(state.s)),
            affine=True,
            sweeps=6,
            progress=progress,
        ),
    )
    rows = {}
    for name, spec in specs.items():
        score, rmse = evaluate(spec, k, sigma, info["linear"]["a"])
        if progress:
            progress.line(
                f"  RESCORE {name:11} J={score['cost']:.15f}   motion={score['stage1']:.10f}   estimation={score['mmse']:.10f}"
            )
            progress.line(
                f"    grid difference={score['mesh_difference']:.3e}   sender RMS distance from linear={rmse:.6g}"
            )
        rows[name] = dict(score=score, rmse=rmse, sender=spec)
    alt = alternating(k, sigma, rows["compressed"]["score"]["second_moment"])
    linear = info["linear"]["cost"]
    winner = min(rows, key=lambda key: rows[key]["score"]["cost"])
    best = rows[winner]["score"]
    choice = winner if best["cost"] + best["error_estimate"] < linear else "linear"
    if progress:
        progress.line(
            f"  SELECT {choice}   best numerical J={best['cost']:.15f}   allowance={best['error_estimate']:.3e}   linear J={linear:.15f}"
        )
    return dict(**info, half=half, stages=rows, alternating=alt, choice=choice)


if __name__ == "__main__":
    from particles.records.progress import Progress

    progress = Progress()
    for index, (k, sigma) in enumerate(cases()):
        progress.section(
            f"SCALAR SWEEP   {index + 1}/{len(cases())}   k={k:g}   sigma={sigma:g}"
        )
        history = History()
        row = run(k, sigma, progress=progress, history=history)
        history.write(f"runs/regimes/scalar/{index:02d}")
        save(f"runs/regimes/scalar/{index:02d}/result.json", row)
