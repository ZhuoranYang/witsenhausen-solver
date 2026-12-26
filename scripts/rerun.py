"""Regenerate controllers and histories from scratch, then score the compact policies again."""

import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import numpy
import scipy

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))


def main():
    from particles.experiments.ablation import run as ablate
    from particles.experiments.controls import run as controls
    from particles.experiments.scale import run as large
    from particles.records.progress import Progress
    from particles.scalar.compress import run as compress
    from particles.scalar.export import run
    from particles.scalar.model import Model
    from particles.scalar.quadrature import evaluate

    progress = Progress()

    report = dict(
        python=sys.version.split()[0],
        platform=platform.machine(),
        numpy=numpy.__version__,
        scipy=scipy.__version__,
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
                run(Model(k), limit, trace=limit == 360, progress=progress)
            for limit in sorted({2048, dense}):
                for n in sorted(
                    ({360, budget} if limit == dense else {360})
                    | ({80, 128} if j == 2 and limit == dense else set())
                ):
                    r = compress(f"runs/precision/k{k:.2f}-n{limit}/atomic.json", n)
                    if limit == dense and n == budget:
                        chosen.append(
                            Path(
                                f"runs/precision/k{k:.2f}-from{r['source']}-n{n}/refined-affine.json"
                            )
                        )
        ablate()
        controls()
        large()
        for file in sorted(Path("runs/precision").glob("*/*.json")):
            sha = hashlib.sha256(file.read_bytes()).hexdigest()
            report["replicas"][str(file)] = sha
            if sha != hashlib.sha256((root / file).read_bytes()).hexdigest():
                raise AssertionError(f"Changed controller, trace or run data {file}")
        for file in [
            "runs/precision/scale.json",
            "runs/precision/ablation.json",
            "runs/precision/controls.json",
        ]:
            if Path(file).read_bytes() != (root / file).read_bytes():
                raise AssertionError(file)
        print(
            "Matched regenerated controller, trace and experiment files",
            len(report["replicas"]),
            flush=True,
        )
        chosen += [
            Path("runs/precision/k0.20-n360/atomic.json"),
            Path("runs/precision/k0.20-from35999-n360/compact-flat.json"),
            Path("runs/precision/k0.20-from35999-n72/compact-affine.json"),
        ]
        for f in chosen:
            data = json.loads(f.read_text())
            setting = data["setting"]
            score, _ = evaluate(data["controller"], setting["k"], setting["sigma"])
            print(f, score["cost"], flush=True)
            report["scores"].append(dict(file=str(f), **score))
        for file in Path("runs/precision").glob("*/steps.csv"):
            (root / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, root / file)
        os.chdir(root)
    (root / "runs/precision/reproduction.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
