"""Reproduce the finite scalar audit with python -m particles.experiments.menu."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np

from particles.scalar.menu import Menu, decompose, gaussian_bins
from particles.scalar.menu_bounds import compare


def problem():
    x = np.array([-8, -6, -3, -0.6, 1, 3, 5, 6, 9])
    sites = np.arange(-8.0, 9, 2)
    channel = gaussian_bins(sites, np.arange(-14, 14.1, 0.25))
    return (
        Menu(x, sites[1:-1], channel[1:-1]),
        Menu(x, sites, channel),
        np.full(len(x), 1 / len(x)),
    )


def audit(path, p, q, v_menu, v_ref):
    """Score the frozen policies after both searches and selection are over."""
    if path[-1].gap > 1e-10:
        raise ArithmeticError("Training optimum is unresolved")
    raw = path[0].trial
    for step in path:
        if step.trial.cost(q) < raw.cost(q):
            raw = step.trial
        deployed = step.best.cost(p)
        terms = decompose(
            population_cost=deployed,
            training_cost=step.upper,
            menu_optimum=v_menu,
            training_optimum=path[-1].upper,
            reference=v_ref,
        )
        if abs(terms.total - (deployed - v_ref)) > 1e-10:
            raise ArithmeticError("Gap accounting failed")
        yield dict(
            width=step.width,
            transitions=step.transitions,
            lower=step.lower,
            training=step.upper,
            gap=step.gap,
            population=deployed,
            before_completion=raw.cost(p),
            **asdict(terms),
            total=terms.total,
            trial=" ".join(map(str, step.trial.labels)),
            labels=" ".join(map(str, step.best.labels)),
        )


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    menu, ref, p = problem()
    with (out / "run.log").open("w") as log:

        def report(line):
            print(line, flush=True)
            print(line, file=log)

        values = []
        for model in (menu, ref):
            exact = model.oracle(p).cost(p)
            values.append(exact)
            report(f"======== {len(model.s)} sites | enumeration {exact:.12f}")
            for step in model.search(p):
                report(
                    f"w={step.width}   [{step.lower:.12f}, {step.upper:.12f}]   Alice {model.s[step.best.labels]}"
                )
            if abs(step.upper - exact) > 1e-10 or step.gap > 1e-10:
                raise ArithmeticError("Ordered search disagrees with exhaustive check")

        paths, results = [], []
        for n in (16, 64, 256, 1024, 4096, 16384):
            report(f"======== {n} training draws | 32 independent fits")
            for seed in range(32):
                counts = np.random.default_rng(seed).multinomial(n, p)
                fit = compare(menu, ref, counts)
                for model, path, value in zip(
                    (menu, ref), (fit.original, fit.expanded), values
                ):
                    for row in audit(path, p, counts / n, value, values[1]):
                        paths.append(dict(n=n, seed=seed, sites=len(model.s), **row))
                        if model is menu and seed == 7 and n == 256:
                            report(
                                f"seed 7 | w={row['width']}  train {row['training']:.9f}  "
                                f"deployed {row['population']:.9f}  R {row['representation']:.9f}  "
                                f"O {row['optimization']:.9f}  L {row['learning']:+.9f}"
                            )
                current, proposal = fit.original[-1].best, fit.expanded[-1].best
                results.append(
                    dict(
                        n=n,
                        seed=seed,
                        counts=" ".join(map(str, counts)),
                        original=current.cost(p),
                        expanded=proposal.cost(p),
                        worst_change=fit.worst_change,
                        selected=fit.selected.cost(p),
                        selected_bound=fit.guard.regret(fit.selected),
                    )
                )
            group = [r for r in results if r["n"] == n]
            report(
                f"expanded {sum(r['worst_change'] < 0 for r in group)} / {len(group)}"
            )
            for key in ("original", "expanded", "selected", "selected_bound"):
                report(f"mean {key:<20} {np.mean([r[key] for r in group]):.10f}")
        write_csv(out / "paths.csv", paths)
        write_csv(out / "selection.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/local/menu"))
    run(parser.parse_args().out)
