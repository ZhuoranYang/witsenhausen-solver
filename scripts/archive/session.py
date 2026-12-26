"""Archive a named run separately from the reproducible reference tables."""

import shutil
from pathlib import Path

from .catalog import precision, sweep
from .studies import compositions, pilots


def snapshot(job, destination):
    if job in {"blind","refined"}:
        shutil.copytree(Path("runs")/job,destination/job)
    elif job == "precision":
        precision()
        shutil.copytree("runs/precision", destination / "precision")
    elif job == "sweep":
        sweep()
        compositions()
        shutil.copytree("runs/regimes", destination / "regimes")
    elif job in {"paths", "check"}:
        pilots()
        source = Path("runs/vector")
        prefixes = ("path", "d") if job == "paths" else ("gaussian-check", "check-")
        for entry in source.iterdir():
            if entry.name.startswith(prefixes):
                if entry.is_dir():
                    shutil.copytree(entry, destination / entry.name)
                else:
                    shutil.copyfile(entry, destination / entry.name)
