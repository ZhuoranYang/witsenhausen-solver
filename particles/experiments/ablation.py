"""Same budget, three initializations or operation sets, classical centered case."""

from collections import Counter

from particles.records.history import History
from particles.records.storage import save
from particles.scalar.adapt import solve
from particles.scalar.energy import check
from particles.scalar.model import Model


def run():
    model = Model()
    results = []
    for crowd, merge in [(True, False), (True, True), (False, True)]:
        path = History()
        state, e, h = solve(
            model, 360, center=True, crowded=crowd, merge=merge, observe=path.scalar
        )
        path.write(f"runs/precision/ablation-{len(results)}")
        row = dict(
            crowded=crowd,
            merge=merge,
            initial=h[0]["count"],
            final=state.count,
            initial_cost=h[0]["cost"],
            operations=Counter(frame["operation"] for frame in h),
            **check(model, state),
        )
        print(row, flush=True)
        results.append(row)
    save("runs/precision/ablation.json", results)


if __name__ == "__main__":
    run()
