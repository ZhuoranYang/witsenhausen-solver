"""Optional offline comparison using an independently obtained, trusted evaluator."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluator", type=Path)
    parser.add_argument("feed", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("runs/refined"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.evaluator.resolve()))
    from scripts.score_all import assign_records, ranked, score_file
    from witsenhausen import EVALUATOR_VERSION

    feed = json.loads(args.feed.read_bytes())
    if feed["evaluator_version"] != EVALUATOR_VERSION:
        raise ValueError("Feed and evaluator versions differ")
    tolerance = feed["record_rule"]["tolerance"]
    items = []
    for s in sorted(feed["settings"], key=lambda s: s["k"]):
        path = args.folder / s["id"] / "zhuoran-yang-transport-particles.json"
        _, entry, errors = score_file(path.resolve(), s)
        if errors:
            raise ValueError(errors)
        ref = next(e for e in s["entries"] if e["id"] == s["record_id"])
        field = [e for e in s["entries"] if e["id"] != entry["id"]] + [entry]
        rec, _ = assign_records(field, tolerance)
        ranked(field, tolerance)
        score = entry["result"]
        row = dict(
            k=s["k"],
            file=str(path),
            sha256=entry["sha256"],
            cost=score["cost"],
            error=score["error_estimate"],
            pieces=score["n_pieces"],
            reference=ref["result"]["cost"],
            margin=tolerance
            + score["error_estimate"]
            + ref["result"]["error_estimate"],
            rank=entry["rank"],
            tied=entry["tied"],
            record=rec["id"],
        )
        print(row, flush=True)
        items.append(row)
    report = dict(
        evaluator=EVALUATOR_VERSION,
        generated=feed["generated_at"],
        feed_sha256=hashlib.sha256(args.feed.read_bytes()).hexdigest(),
        tolerance=tolerance,
        items=items,
    )
    (args.folder / "verification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
