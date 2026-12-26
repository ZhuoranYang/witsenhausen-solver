"""Compare finite planar constellations to the rounded product in Zhu Fig. 19."""

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from particles.records.storage import save
from particles.scalar.model import Model
from particles.vector.free import assign, evaluate, noise, normal, relax, risks


def product_reference(a=7.059):
    # Nearest-neighbor switches at ±a/2. Each coordinate factors.
    sites = np.array([-a, 0.0, a])
    t = a / 10
    p = ndtr(-t)
    mass = np.array([p, 1 - 2 * p, p])
    move = 0.04 * (25 + 2 * p * a**2 - 20 * a * np.exp(-t * t / 2) / np.sqrt(2 * np.pi))

    def risk(y):
        w = mass * np.exp(-0.5 * (sites - y) ** 2) / np.sqrt(2 * np.pi)
        return w @ ((sites - w @ sites / w.sum()) ** 2)

    mse = quad(risk, -30, 30, epsabs=1e-13, epsrel=1e-12)[0]
    return [move, mse, move + mse]


def verify(state):
    # A deterministic noise rule, then eight independent source scrambles.
    def risk(h):
        t = np.arange(-9, 9 + h / 2, h)
        z = np.array(np.meshgrid(t, t)).reshape(2, -1).T
        weights = h**2 * np.exp(-0.5 * np.sum(z * z, 1)) / (2 * np.pi)
        return risks(state.s, state.mass, (z, weights))[0]

    fine = risk(0.1)
    discrepancy = np.max(np.abs(fine - risk(0.15)))
    rows = []
    for i in range(8):
        x = 5 * normal(2, 18, 3000 + i)
        ids = assign(x, state.s, state.t)
        move = 0.04 * np.mean((x - state.s[ids]) ** 2)
        mse = fine[ids].mean() / 2
        rows.append([move, mse, move + mse])
    return dict(
        sites=state.s.tolist(),
        offsets=state.t.tolist(),
        priors=state.mass.tolist(),
        noise_check=discrepancy,
        heldout=rows,
        mean=np.mean(rows, 0).tolist(),
        se=np.std(rows, 0, ddof=1)[2] / np.sqrt(len(rows)),
    )


def run():
    model = Model()
    x = 5 * normal(2, 16, 191)
    rule = noise(2, 11, 192)
    result = {"zhu_product": product_reference()}
    theta = np.arange(8) * np.pi / 4
    ring = np.vstack([np.zeros(2), np.c_[np.cos(theta), np.sin(theta)] * 9])
    for n, s in [
        (9, ring),
        (9, np.indices((3, 3)).reshape(2, -1).T * 7.059 - 7.059),
        (25, np.indices((5, 5)).reshape(2, -1).T * 7 - 14),
    ]:
        key = "ring" if s is ring else f"grid{n}"
        start = evaluate(model, x, rule, s, np.zeros(n))
        free, moves = relax(model, x, rule, start, steps=35)
        result[key] = dict(**verify(free), train_start=start.cost, moves=moves)
        print(key, result[key]["mean"], result[key]["se"], flush=True)
    for size in [3, 5]:
        s = np.indices((size, size)).reshape(2, -1).T.astype(float) - size // 2
        s[:, 0] += 0.5 * (s[:, 1] % 2)
        s[:, 0] -= s[:, 0].mean()
        s[:, 1] *= np.sqrt(0.75)
        start = evaluate(model, x, rule, 7 * s, np.zeros(size**2))
        free, moves = relax(model, x, rule, start, steps=35)
        key = f"staggered{size**2}"
        result[key] = dict(**verify(free), train_start=start.cost, moves=moves)
        print(key, result[key]["mean"], result[key]["se"], flush=True)
    save("runs/structured/planar.json", result)


if __name__ == "__main__":
    run()
