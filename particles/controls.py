"""Paired scalar controls for allocation, rebalancing, and distant births."""

from collections import Counter

from .adapt import solve
from .energy import check
from .model import Model
from .report import save


def run():
    model = Model()
    rows = []
    for adaptive in [False, True]:
        for rebalance in [False, True]:
            for grow_tail in [False, True]:
                options = dict(
                    adaptive=adaptive, rebalance=rebalance, grow_tail=grow_tail
                )
                state, _, history = solve(model, 360, center=True, **options)
                row = dict(
                    **options,
                    final=state.count,
                    groups=len(state.groups()) - 1,
                    operations=Counter(frame["operation"] for frame in history),
                    **check(model, state),
                )
                print(row, flush=True)
                rows.append(row)
    save("runs/controls.json", rows)


if __name__ == "__main__":
    run()
