"""Joint vector benchmark. Fit, select and evaluate using disjoint Sobol scrambles."""

import argparse
from dataclasses import replace
from pathlib import Path
import json

import numpy as np

from .hierarchy import HierarchicalPolicy
from .structured import Policy
from .regimes import cases, regime, alternating, rms
from .report import save
from .vector import normal

GEOMETRY = {
    2: ("A2", 6.95),
    3: ("D", 7.2),
    4: ("D", 7.45),
    5: ("D", 7.7),
    8: ("E8", 8.5),
    16: ("RM16", 9.6),
}
OUT = Path("runs/regimes")


def proposal_scale(d, sigma, k):
    return (
        1.0
        if k >= 0.75 or sigma <= 1
        else (1.25 if d >= 16 else 1.35 if d >= 8 else 1.55)
    )


def sample(d, sigma, k, power, seed):
    a = normal(2 * d, power, seed)
    scale = proposal_scale(d, sigma, k)
    z = scale * a[:, d:]
    w = scale**d * np.exp(-0.5 * (1 - scale**-2) * (z * z).sum(1))
    return sigma * a[:, :d], z, w


def make_policy(spec):
    return (HierarchicalPolicy if spec["family"] == "RM16" else Policy)(**spec)


def signals(p, data, q=None):
    x, z, w = data
    s = p.send(x, q)
    y = s + z
    h = p.decode(y)
    return x, s, y, h, w


def score(k, values, weights=(1.0, 0.0)):
    x, s, y, h, w = values
    move = k * k * np.mean((s - x) ** 2)
    err = s - weights[0] * h - weights[1] * y
    mse = w @ np.sum(err * err, 1) / s.size
    return [float(move), float(mse), float(move + mse)]


def refit(values):
    _, s, y, h, w = values
    design = np.stack([h, y], axis=-1) * np.sqrt(w[:, None, None])
    target = s * np.sqrt(w[:, None])
    return np.linalg.lstsq(design.reshape(-1, 2), target.ravel(), rcond=1e-9)[0]


def search(d, k, sigma, data):
    family, base = GEOMETRY[d]
    cls = HierarchicalPolicy if d == 16 else Policy
    # Match the scale of the prior for small sigma and search in noise units otherwise.
    center = min(3 * sigma, np.sqrt(max(12, base**2 - 16 * np.log(k / 0.2))))
    start_slope = 0.88 * k * k / (1 + k * k)
    x = data[0]
    trials = []

    def offer(p, q):
        v = score(k, signals(p, data, q))[-1]
        trials.append((v, p))

    for spacing in center * np.array([0.8, 0.9, 0.96, 1, 1.04, 1.1, 1.2]):
        p = cls(d, family, float(spacing), 0.996, start_slope, 1.0, sigma=sigma)
        q = p.centers(x)
        p = replace(p, variance=float(np.mean((x - q) ** 2)))
        offer(p, q)
    best = min(trials, key=lambda t: t[0])[1]
    for width in [0.04, 0.012]:
        q = best.centers(x)
        for c, b in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            p = replace(
                best,
                gain=best.gain + c * width * 0.3,
                slope=max(0.0, best.slope + b * width),
            )
            if p.slope <= p.gain:
                offer(p, q)
        best = min(trials, key=lambda t: t[0])[1]
    return best, [[p.spacing, p.gain, p.slope, v] for v, p in trials]


def stats(rows):
    rows = np.asarray(rows)
    return dict(
        mean=rows.mean(0).tolist(),
        se=float(rows[:, 2].std(ddof=1) / np.sqrt(len(rows))),
        samples=rows.tolist(),
    )


def fit_vector(d, k, sigma, seed=75813):
    """Fit a joint block from disjoint training, calibration and validation scrambles."""
    if d not in GEOMETRY or not (k > 0 and sigma > 0):
        raise ValueError("Use a supported dimension and positive k, sigma")
    info = regime(k, sigma)
    train = sample(d, sigma, k, 12, seed)
    p, trials = search(d, k, sigma, train)
    calibration = signals(p, sample(d, sigma, k, 13, seed + 1))
    bob = refit(calibration)
    alt = alternating(k, sigma, float(np.mean(calibration[1] ** 2)))
    options = {"raw": (1.0, 0.0), "refit": bob}
    validation = {key: [] for key in options}
    for j in range(4):
        values = signals(p, sample(d, sigma, k, 12, seed + 2 + j))
        for key, w in options.items():
            validation[key].append(score(k, values, w))
    validation = {key: stats(v) for key, v in validation.items()}
    winner = min(validation, key=lambda key: validation[key]["mean"][2])
    v = validation[winner]
    # Use the exact linear comparator as a fallback. Do not use the theorem as a label.
    if v["mean"][2] + 2 * v["se"] >= info["linear"]["cost"]:
        winner = "linear"
    return dict(
        **info,
        d=d,
        seed=seed,
        policy=p.spec(),
        search=trials,
        bob=bob.tolist(),
        alternating=alt,
        validation=validation,
        choice=winner,
    )


def evaluate(fit, d):
    p = make_policy(fit["policy"])
    k, sigma = fit["k"], fit["sigma"]
    if d % p.d:
        raise ValueError("Whole blocks required")
    rows = {"raw": [], "refit": []}
    rms_errors = []
    for j in range(8):
        # Independent joint scramble over all coordinates. Only noise in the
        # current block needs a likelihood ratio for its additive loss.
        size = 13 if d <= 16 else 13 - int(np.log2(d // 16))
        a = normal(2 * d, size, fit["seed"] + 10 + j + 100000 * d)
        x = sigma * a[:, :d].reshape(-1, p.d)
        scale = proposal_scale(p.d, sigma, k)
        z = scale * a[:, d:].reshape(-1, p.d)
        w = scale**p.d * np.exp(-0.5 * (1 - scale**-2) * np.sum(z * z, 1))
        values = signals(p, (x, z, w))
        rows["raw"].append(score(k, values))
        rows["refit"].append(score(k, values, fit["bob"]))
        rms_errors.append(rms(values[1], fit["linear"]["a"] * x) ** 2)
    out = {name: stats(row) for name, row in rows.items()}
    diff = np.subtract(rows["raw"], rows["refit"])[:, 2]
    selected = fit["choice"]
    return dict(
        d=d,
        blocks=d // p.d,
        **out,
        sender_rmse=float(np.sqrt(np.mean(rms_errors))),
        refit_gain=float(diff.mean()),
        paired_se=float(diff.std(ddof=1) / np.sqrt(8)),
        cost=fit["linear"]["cost"]
        if selected == "linear"
        else out[selected]["mean"][2],
        se=0.0 if selected == "linear" else out[selected]["se"],
    )


def run(d):
    for index, (k, sigma) in enumerate(cases()):
        if d in (32, 64):
            result = json.loads((OUT / f"d16/{index:02d}.json").read_text())
            del result["test"]
        else:
            result = fit_vector(d, k, sigma, 1000000 + index * 10000 + d * 100)
        result["test"] = evaluate(result, d)
        print(d, index, k, sigma, result["choice"], result["test"]["cost"], flush=True)
        save(OUT / f"d{d}/{index:02d}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dims",
        nargs="+",
        type=int,
        choices=[*GEOMETRY, 32, 64],
        default=[*GEOMETRY, 32, 64],
    )
    for d in parser.parse_args().dims:
        run(d)
