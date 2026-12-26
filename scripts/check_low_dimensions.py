"""Independent Gaussian simulation of the ten frozen 2D and 3D benchmark pairs."""

from pathlib import Path
import json
import numpy as np

from particles.vector.benchmark import make_policy
from particles.records.storage import save
from particles.vector.free import normal


def simulate(fit, seed, batches=128, size=32768):
    p = make_policy(fit["policy"])
    assert fit["choice"] in ("raw", "refit")
    b, c = fit["bob"] if fit["choice"] == "refit" else (1.0, 0.0)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(batches):
        x = fit["sigma"] * rng.standard_normal((size, p.d))
        s = p.send(x)
        y = s + rng.standard_normal(s.shape)
        e = s - (b * p.decode(y) + c * y)
        values.append(float(fit["k"] ** 2 * np.mean((x - s) ** 2) + np.mean(e**2)))
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1) / np.sqrt(batches))
    t = fit["test"]
    # A third estimate with fresh, untilted joint Sobol scrambles.
    fresh = []
    for j in range(16):
        u = normal(2 * p.d, 17, 100 * seed + j)
        x = fit["sigma"] * u[:, : p.d]
        s = p.send(x)
        y = s + u[:, p.d :]
        err = s - b * p.decode(y) - c * y
        fresh.append(float(fit["k"] ** 2 * np.mean((x - s) ** 2) + np.mean(err**2)))
    return dict(
        fresh_sobol=dict(
            mean=float(np.mean(fresh)),
            se=float(np.std(fresh, ddof=1) / 4),
            samples=fresh,
        ),
        d=p.d,
        k=fit["k"],
        sigma=fit["sigma"],
        seed=seed,
        batches=batches,
        size=size,
        mean=mean,
        se=se,
        original=t["cost"],
        original_se=t["se"],
        difference_in_combined_se=(mean - t["cost"]) / np.hypot(se, t["se"]),
        samples=values,
    )


if __name__ == "__main__":
    results = []
    for d in (2, 3):
        for i in range(5):
            record = json.loads(Path(f"runs/regimes/d{d}/{i:02d}/result.json").read_text())
            row = simulate(record, 473162 + 100 * d + i)
            results.append(row)
            print(d, row["k"], row["mean"], row["difference_in_combined_se"])
    save("runs/vector/gaussian-check.json", results)
