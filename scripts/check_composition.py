"""Fresh paired Monte Carlo evaluation of two frozen mixed-width controllers."""

import numpy as np

from particles.vector.benchmark import OUT
from particles.vector.compose import Team, archived, scalar_record
from particles.records.storage import save


def check(seed=9217021, batches=32, size=8192):
    index, k, sigma, d = 19, 0.2, 2.0, 16
    records = archived(index)
    pairs = [Team(d, k, sigma, records, s) for s in (None, scalar_record(index))]
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(batches):
        x = sigma * rng.normal(size=(size, d))
        z = rng.normal(size=x.shape)
        losses = []
        for team in pairs:
            s = team.send(x)
            residual = s - team.decode(s + z)
            losses.append(np.mean(k * k * (x - s) ** 2 + residual**2))
        samples.append([*losses, losses[0] - losses[1]])
    return dict(
        index=index,
        k=k,
        sigma=sigma,
        d=d,
        seed=seed,
        batches=batches,
        size=size,
        blocks=[team.blocks for team in pairs],
        columns=["without_atomic", "with_atomic", "paired_gain"],
        mean=np.mean(samples, axis=0).tolist(),
        se=(np.std(samples, axis=0, ddof=1) / np.sqrt(batches)).tolist(),
        samples=samples,
    )


if __name__ == "__main__":
    result = check()
    save(OUT / "check_composition.json", result)
    print(result["mean"], result["se"])
