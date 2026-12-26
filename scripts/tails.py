"""Search the 28 remaining settings. Run from the project root."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

from particles.records.history import History
from particles.vector.tails import Shell, search, verify

OUT = Path("runs/tails")


def cases():
    with Path("runs/blind/results.csv").open() as f:
        for row in csv.DictReader(f):
            if row["linear_optimal"] == "False" and row["block_comparison"] == "match":
                if float(row["sigma"]) != 5:
                    raise ValueError("The tail experiment assumes sigma=5")
                yield row["k"], int(row["d"])


def run():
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

    fig, axes = plt.subplots(7, 4, figsize=(12, 12))
    groups = {}
    for row in rows:
        groups.setdefault(row["series"], []).append(row)
    for ax, (label, series) in zip(axes.flat, groups.items(), strict=True):
        probes = {}
        for row in series:
            t = json.loads(row["details"])["T"]
            probes[t] = max(probes.get(t, float("-inf")), row["objective"])
        winner = min(t for t, g in probes.items() if g > 0)
        items = list(probes.items())
        for i, (t, g) in enumerate(items):
            color = "#53877e" if g > 0 else "#b27864"
            ax.scatter(i, g, s=19, color=color)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.axhline(0, color="#899291", linewidth=0.8)
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.set_yticks([])
        ax.tick_params(colors="#647572", length=0, labelsize=8)
        k, d = label[1:].split("/d")
        ax.set_title(
            f"k = {k}    d = {d}     T⁺ = {winner:,}", fontsize=10, color="#354844"
        )
    fig.suptitle(
        "A radial switch in each of the 28 unresolved fits",
        color="#354844",
        fontsize=19,
        y=0.984,
    )
    fig.text(
        0.5,
        0.946,
        "Best margin at each radius in search order    •    Green proves improvement    •    Brown is inconclusive",
        ha="center",
        color="#526866",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.012,
        "T⁺ is the smallest successful radius tried. Each panel has its own symmetric log scale.",
        ha="center",
        color="#526866",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.015, 0.03, 0.985, 0.936))
    fig.savefig(OUT / "objective.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify saved thresholds without any search or plotting",
    )
    if not parser.parse_args().check:
        run()
    check()
