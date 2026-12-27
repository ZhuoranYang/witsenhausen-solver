"""Build continuous odd scalar candidates from the gaps between particle groups."""

import numpy as np

from .model import Law


def branch_seeds(sites, *, gap=1.0, extent=42.0, growth=1.05):
    """Return two odd starts, first preserving then changing the central topology.

    Designed for the separated groups at sigma=5. The size of the gaps and
    tail extrapolation are proposal heuristics, not properties of an optimum.
    """
    sites = np.asarray(sites, float)
    if (
        sites.ndim != 1
        or not np.all(np.isfinite(sites))
        or np.any(np.diff(sites) <= 0)
        or not gap > 0
        or not 0 <= extent < 50
        or not 1 <= growth <= 2
    ):
        raise ValueError("Expected ordered sites and valid tail parameters")
    groups = np.split(sites, 1 + np.flatnonzero(np.diff(sites) > gap))
    if len(groups) < 5:
        raise ValueError("Need at least five separated groups for both starts")
    levels = np.array([(g[0] + g[-1]) / 2 for g in groups])
    levels = (levels - levels[::-1]) / 2
    seeds = []
    for base in [levels, (levels[1:] + levels[:-1]) / 2]:
        a = list(base[len(base) // 2 :])
        spacing = a[-1] - a[-2]
        while a[-1] + spacing / 2 < extent:
            spacing *= growth
            if a[-1] + spacing / 2 >= 50:
                break
            a.append(a[-1] + spacing)
        s = np.asarray(a)
        seeds.append(Law(s, (s[:-1] + s[1:]) / 2, bool(s[0] == 0)))
    return seeds
