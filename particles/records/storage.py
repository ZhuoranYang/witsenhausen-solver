"""JSON output shared by scalar and vector experiments."""

import json
from datetime import datetime, timezone
from pathlib import Path


def save(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")


def session_folder(root, label):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = root / "runs/local" / f"{stamp}-{label}"
    folder.mkdir(parents=True)
    return folder
