"""Regenerate controllers and histories from scratch, then score the compact policies again."""

from pathlib import Path
import hashlib
import json
import sys
import argparse
import tempfile
import os
import platform
import subprocess
import numpy
import scipy

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))


def main():
    from particles.model import Model
    from particles.report import run
    from particles.compress import run as compress
    from particles.scale import run as large
    from particles.ablation import run as ablate

    from particles.controls import run as controls

    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("feed", type=Path)
    args = p.parse_args()
    reference = args.reference.resolve()
    feed = args.feed.resolve()
    report = dict(
        python=sys.version.split()[0],
        platform=platform.machine(),
        numpy=numpy.__version__,
        scipy=scipy.__version__,
        feed_hash=hashlib.sha256(feed.read_bytes()).hexdigest(),
        replicas={},
        scores=[],
    )
    with tempfile.TemporaryDirectory() as temp:
        os.chdir(temp)
        chosen = []
        for j, dense, budget in [
            (1, 2048, 80),
            (2, 18000, 72),
            (3, 2048, 360),
            (4, 4608, 360),
            (5, 4608, 360),
        ]:
            k = j / 10
            for limit in sorted({360, 2048, dense}):
                run(Model(k), limit, trace=limit == 360)
            for limit in sorted({2048, dense}):
                for n in sorted(
                    ({360, budget} if limit == dense else {360})
                    | ({80, 128} if j == 2 and limit == dense else set())
                ):
                    r = compress(f"runs/atomic/k{k:.2f}-n{limit}.json", n)
                    if limit == dense and n == budget:
                        chosen.append(
                            Path(
                                f"runs/refined-affine/k{k:.2f}-from{r['source']}-n{n}.json"
                            )
                        )
        ablate()
        controls()
        large()
        for file in sorted(Path("runs").glob("*/*.json")):
            sha = hashlib.sha256(file.read_bytes()).hexdigest()
            report["replicas"][str(file)] = sha
            if sha != hashlib.sha256((root / file).read_bytes()).hexdigest():
                raise AssertionError(f"Changed controller, trace or run data {file}")
        for file in ["runs/scale.json", "runs/ablation.json", "runs/controls.json"]:
            if Path(file).read_bytes() != (root / file).read_bytes():
                raise AssertionError(file)
        print(
            "Matched regenerated controller, trace and experiment files",
            len(report["replicas"]),
            flush=True,
        )
        chosen += [
            Path("runs/atomic/k0.20-n360.json"),
            Path("runs/compact-flat/k0.20-from35999-n360.json"),
            Path("runs/compact-affine/k0.20-from35999-n72.json"),
        ]
        subprocess.run(
            [sys.executable, root / "scripts/score.py", reference, feed, *chosen],
            check=True,
        )
        for f in chosen:
            score = Path("runs/scores") / (f.parent.name + "-" + f.name)
            a = json.loads(score.read_text())
            b = json.loads((root / score).read_text())
            assert a == b, score
            report["scores"].append(
                dict(
                    file=str(f),
                    cost=a["result"]["cost"],
                    rank=a["rank"],
                    tied=a["tied"],
                )
            )
        os.chdir(root)
    (root / "runs/reproduction.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
