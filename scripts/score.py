"""Run the benchmark scorer locally against a saved feed. No submissions."""

import argparse
from pathlib import Path
import json
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("feed", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.reference.resolve()))
    from scripts.score_all import assign_records, ranked, score_file
    from witsenhausen import EVALUATOR_VERSION

    feed = json.loads(args.feed.read_bytes())
    assert feed["evaluator_version"] == EVALUATOR_VERSION
    tol = feed["record_rule"]["tolerance"]
    for path in args.files:
        k = json.loads(path.read_text())["setting"]["k"]
        setting = next(s for s in feed["settings"] if s["k"] == k and s["sigma"] == 5.0)
        _, entry, errors = score_file(path.resolve(), setting)
        if errors:
            raise ValueError((path, errors))
        old = next(e for e in setting["entries"] if e["id"] == setting["record_id"])
        entries = [*setting["entries"], entry]
        rec, _ = assign_records(entries, tol)
        ranked(entries, tol)
        row = dict(
            file=path.parent.name + ".json",
            mode=path.stem,
            sha256=entry["sha256"],
            generated=feed["generated_at"],
            reference=old["result"]["cost"],
            excess=entry["result"]["cost"] - old["result"]["cost"],
            margin=tol
            + old["result"]["error_estimate"]
            + entry["result"]["error_estimate"],
            rank=entry["rank"],
            tied=entry["tied"],
            record=rec["id"],
            result=entry["result"],
        )
        print(
            path,
            row["result"]["cost"],
            row["excess"],
            row["rank"],
            row["tied"],
            flush=True,
        )
        out = Path("runs/precision/scores") / (path.stem + "-" + row["file"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(row, indent=2) + "\n")


if __name__ == "__main__":
    main()
