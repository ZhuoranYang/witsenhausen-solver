"""Paired scalar controls for allocation, rebalancing, and distant births."""

from collections import Counter

from particles.records.history import History
from particles.records.storage import save
from particles.scalar.adapt import solve
from particles.scalar.energy import check
from particles.scalar.model import Model


def run():
    model = Model()
    rows = []
    for adaptive in [False, True]:
        for rebalance in [False, True]:
            for grow_tail in [False, True]:
                options = dict(
                    adaptive=adaptive, rebalance=rebalance, grow_tail=grow_tail
                )
                path = History()
                state, _, history = solve(
                    model, 360, center=True, observe=path.scalar, **options
                )
                path.write(f"runs/precision/control-{len(rows)}")
                row = dict(
                    **options,
                    final=state.count,
                    groups=len(state.groups()) - 1,
                    operations=Counter(frame["operation"] for frame in history),
                    **check(model, state),
                )
                print(row, flush=True)
                rows.append(row)
    save("runs/precision/controls.json", rows)


if __name__ == "__main__":
    run()
