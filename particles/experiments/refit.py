"""Compare conditional-mean regression and degree 1/3/5 transport on paired scrambles."""

import argparse

import numpy as np

from particles.records.storage import save
from particles.vector.law import Cloud, baseline, certificate, fit_sender


def fit(cloud, trials=None):
    origin = np.zeros(4)
    frozen = np.zeros(5)
    # Every stage is a complete policy. Bob only receives the observation.
    result = {"baseline": (origin, frozen), "bob": (origin, cloud.fit_bob(origin))}
    for degree in (1, 3, 5):
        a = fit_sender(
            cloud,
            degree,
            frozen,
            trials.setdefault(str(degree), []) if trials is not None else None,
        )
        result[f"alice{degree}"] = (a, frozen)
        result[f"both{degree}"] = (a, cloud.fit_bob(a))
    return result


def paired(a, b):
    diff = (np.asarray(a) - np.asarray(b))[:, 2]
    return dict(
        reduction=float(diff.mean()), se=float(diff.std(ddof=1) / np.sqrt(len(diff)))
    )


def run(d, train_power=18, test_power=15, count=12):
    p = baseline(d)
    cloud = Cloud.sample(p, train_power, 30600 + d)
    trials = {}
    policies = fit(cloud, trials)
    stages = {}
    for name, (a, b) in policies.items():
        stages[name] = dict(
            delta=a.tolist(),
            bob=b.tolist(),
            certificate=certificate(p, a).tolist(),
            train=cloud.score(a, b).tolist(),
            heldout=[],
        )
    del cloud
    for j in range(count):
        cloud = Cloud.sample(p, test_power, 36000 + d * 100 + j)
        for name, (a, b) in policies.items():
            stages[name]["heldout"].append(cloud.score(a, b).tolist())
    for row in stages.values():
        scores = np.asarray(row["heldout"])
        row["mean"] = scores.mean(0).tolist()
        row["se"] = scores[:, 2].std(ddof=1) / np.sqrt(count)
    comparisons = {}
    for name, alt in [
        ("baseline", "bob"),
        ("baseline", "alice1"),
        ("baseline", "both1"),
        ("baseline", "both5"),
        ("alice1", "alice3"),
        ("alice3", "alice5"),
        ("alice5", "both5"),
        ("both1", "both3"),
        ("both3", "both5"),
    ]:
        r = paired(stages[name]["heldout"], stages[alt]["heldout"])
        comparisons[name + "-" + alt] = r
        print(
            d,
            name,
            alt,
            round(r["reduction"] * 1e6, 4),
            round(r["se"] * 1e6, 4),
            flush=True,
        )
    save(
        f"runs/law/d{d}.json",
        dict(
            policy=p.spec(),
            train_power=train_power,
            test_power=test_power,
            replicates=count,
            stages=stages,
            trials=trials,
            paired=comparisons,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", nargs="+", type=int, default=[2, 3, 4, 5, 8, 16])
    for dim in parser.parse_args().dims:
        run(dim)
