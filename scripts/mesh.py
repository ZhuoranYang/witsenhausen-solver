"""Mesh of the frozen 2D pair. Clip each sender cell separately to preserve jumps."""

import json
from pathlib import Path
import numpy as np

from particles.vector.benchmark import make_policy


def clip(poly, axis, sign, bound):
    out = []
    for a, b in zip(poly, [*poly[1:], poly[0]]):
        start = sign * a[axis] - bound
        end = sign * b[axis] - bound
        if start <= 0:
            out.append(a)
        if (start <= 0) != (end <= 0):
            out.append(a + (b - a) * start / (start - end))
    return out


def patches(policy, bound=10):
    theta = np.pi / 6 + np.arange(6) * np.pi / 3
    corners = np.c_[np.cos(theta), np.sin(theta)] * policy.spacing / np.sqrt(3)
    edges = np.arange(
        -int(4 * bound / policy.spacing) - 3, int(4 * bound / policy.spacing) + 4
    )
    for j in edges:
        for i in edges:
            q = policy.spacing * np.array([i + j / 2, j * np.sqrt(3) / 2])
            poly = list(q + corners)
            for axis in range(2):
                for sign in (-1, 1):
                    if poly:
                        poly = clip(poly, axis, sign, bound)
            if len(poly) >= 3:
                xy = np.array(poly)
                # Take one-sided limits at ties using the center of this cell.
                yield np.column_stack((xy, policy.send(xy, q)))


def main():
    record = json.loads(Path("runs/regimes/d2/01/result.json").read_text())
    policy = make_policy(record["policy"])
    if policy.family != "A2" or record["choice"] != "raw":
        raise ValueError("This figure describes the triangular raw-decoder fit")
    n = 81
    t = np.linspace(-10, 10, n)
    y = np.stack(np.meshgrid(t, t), -1)
    bob = policy.decode(y.reshape(-1, 2)).reshape(n, n, 2)
    data = dict(
        alice=[p.round(8).tolist() for p in patches(policy)], bob=bob.round(6).tolist()
    )
    template = Path("scripts/mesh.html.in").read_text()
    Path("docs/mesh.html").write_text(
        template.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    )
    print(
        f"  MESH   Alice {len(data['alice'])} clipped cells   Bob {n} x {n} observations   docs/mesh.html"
    )


if __name__ == "__main__":
    main()
