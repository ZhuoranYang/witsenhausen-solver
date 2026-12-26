"""Search the 28 remaining settings. Run from the project root."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

from particles.records.history import History
from particles.records.palette import INK, MUTED, BLUE, ORANGE, PAPER

OUT = Path("runs/tails")


def cases():
    with Path("runs/blind/results.csv").open() as f:
        for row in csv.DictReader(f):
            if row["linear_optimal"] == "False" and row["block_comparison"] == "match":
                if float(row["sigma"]) != 5:
                    raise ValueError("The tail experiment assumes sigma=5")
                yield row["k"], int(row["d"])


def run():
    from particles.vector.tails import search, verify

    history = History()
    results = []
    for k, d in cases():
        shell = search(k, d, history)
        gain = verify(k, d, shell)
        exponent = int(gain.floor().unique_fmpz())
        if not gain > exponent:
            raise ArithmeticError("Indeterminate lower bound")
        print(
            f"k={k:>4}   d={d:2}   T={shell.T:5}   gain per coordinate > 10^({exponent})"
        )
        results.append(dict(k=k, d=d, **asdict(shell), exponent=exponent))
    history.write(OUT)
    with (OUT / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    plot(history.rows)


def check(bits=384):
    from particles.vector.tails import Shell, verify

    with (OUT / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [(r["k"], int(r["d"])) for r in rows] != list(cases()) or not rows:
        raise ValueError("Cases differ from the blind matches")
    for r in rows:
        policy = Shell(int(r["T"]), r["B"], r["C"])
        gain = verify(r["k"], int(r["d"]), policy, bits)
        e = int(r["exponent"])
        if not (gain > e and gain < e + 1):
            raise ArithmeticError(r)
    print(f"Verified {len(rows)} strict gains at {bits} bits")


def plot(rows):
    import json
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(7, 4, figsize=(12, 12), facecolor=PAPER)
    groups = {}
    for row in rows:
        groups.setdefault(row["series"], []).append(row)
    for ax, (label, series) in zip(axes.flat, groups.items(), strict=True):
        probes = {}
        for row in series:
            t = json.loads(row["details"])["T"]
            probes[t] = max(probes.get(t, float("-inf")), float(row["objective"]))
        winner = min(t for t, g in probes.items() if g > 0)
        items = list(probes.items())
        for i, (t, g) in enumerate(items):
            color = BLUE if g > 0 else ORANGE
            ax.scatter(i, g, s=23, marker="o" if g > 0 else "x", color=color)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.axhline(0, color="#899291", linewidth=0.8)
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.set_yticks([0])
        ax.tick_params(colors="#647572", length=0, labelsize=8)
        k, d = label[1:].split("/d")
        ax.set_title(f"k = {k}    d = {d}     T⁺ = {winner:,}", fontsize=10, color=INK)
    fig.suptitle(
        "Testing radial switches in the 28 matched cases",
        color=INK,
        fontsize=19,
        y=0.984,
    )
    from matplotlib.lines import Line2D

    fig.legend(
        handles=[
            Line2D(
                [], [], ls="", marker="o", color=BLUE, label="Strict improvement proved"
            ),
            Line2D([], [], ls="", marker="x", color=ORANGE, label="Inconclusive"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.954),
        frameon=False,
        ncol=2,
        fontsize=11,
    )
    fig.text(
        0.5,
        0.012,
        "Best margin by search step, on separate symmetric log scales. T⁺ is the smallest successful radius tried.",
        ha="center",
        color=MUTED,
        fontsize=10,
    )
    fig.tight_layout(rect=(0.015, 0.03, 0.985, 0.936))
    fig.savefig(OUT / "objective.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--plot",
        action="store_true",
        help="draw saved probes without running the search",
    )
    modes.add_argument(
        "--check",
        action="store_true",
        help="verify saved thresholds without any search or plotting",
    )
    args = parser.parse_args()
    if args.plot:
        with (OUT / "steps.csv").open() as f:
            plot(list(csv.DictReader(f)))
    else:
        if not args.check:
            run()
        check()
