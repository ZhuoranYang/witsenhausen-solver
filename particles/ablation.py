"""Same budget, three initializations or operation sets, classical centered case."""

from collections import Counter
from .model import Model
from .adapt import solve
from .energy import check
from .report import save


def run():
    model = Model()
    results = []
    for crowd, merge in [(True, False), (True, True), (False, True)]:
        state, e, h = solve(model, 360, center=True, crowded=crowd, merge=merge)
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
    save("runs/ablation.json", results)


if __name__ == "__main__":
    run()
