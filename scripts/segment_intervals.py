"""Certify selected post-polish controllers, including numerical reversals."""

import csv
import json
from pathlib import Path

from particles.scalar.verify import endpoints, gaussian_refitted_cost


def audit_intervals():
    folder = Path("runs/segmentation")
    with (folder / "audit_intervals.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["k", "cap", "step", "method", "lower", "upper"])
        for line in (folder / "audit.jsonl").read_text().splitlines():
            row = json.loads(line)
            k, n, method = row["k"], row["cap"], row["method"]
            if not ((method == "dp" and k == 0.2) or (n >= 112 and row["step"] >= 2)):
                continue
            low, high = endpoints(gaussian_refitted_cost(row, k))
            print(k, n, method, low, high, flush=True)
            writer.writerow((k, n, row["step"], method, low, high))
            out.flush()


def main():
    folder = Path("runs/segmentation")
    with (folder / "intervals.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["k", "cap", "method", "lower", "upper"])
        for line in (folder / "pairs.jsonl").read_text().splitlines():
            row = json.loads(line)
            k, n, method = row["k"], row["cap"], row["method"]
            if n < 112 and (k, n) not in [(0.1, 110), (0.4, 14), (0.1, 7)]:
                continue
            if method not in ("fine-dp", "fine-greedy", "archive"):
                continue
            low, high = endpoints(gaussian_refitted_cost(row, k))
            print(k, n, method, low, high, flush=True)
            writer.writerow((k, n, method, low, high))
            out.flush()


if __name__ == "__main__":
    main()
    audit_intervals()
