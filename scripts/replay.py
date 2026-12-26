"""Package selected accepted atomic steps into one offline HTML file."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = {}
for path in sorted((ROOT / "runs/precision").glob("*-n360/trace.json")):
    d = json.loads(path.read_text())
    h = d["history"]
    keep = {0, len(h) - 1}
    for i, row in enumerate(h):
        if row["operation"] != "move":
            keep.update([max(0, i - 1), i])
            if i + 1 < len(h) and h[i + 1]["operation"] == "move":
                keep.add(i + 1)
    data[f"{d['k']:.1f}"] = [dict(**h[i], step=i) for i in sorted(keep)]
src = (ROOT / "scripts/replay.html.in").read_text()
(ROOT / "docs/replay.html").write_text(
    src.replace("__TRACE__", json.dumps(data, separators=(",", ":")))
)
