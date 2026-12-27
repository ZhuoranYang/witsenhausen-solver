"""Optimal ordered scalar compression for one frozen receiver and two finite meshes."""

import numpy as np

from .response import Mesh, polish
from .transport import power


def _layer(previous, cost, first, last):
    """Minimize previous[i] + cost(i,j) for i < j, exploiting Monge order.

    Process one depth of divide-and-conquer at a time. Each search rectangle
    covers columns [lo, hi] with possible left boundaries in [left, right].
    Leftmost minimizers are nondecreasing, so split both ranges at the winner.
    """
    value = np.full_like(previous, np.inf)
    parent = np.zeros(len(value), dtype=np.int32)
    lo, hi = np.array([first]), np.array([last])
    left, right = lo - 1, hi - 1
    while len(lo):
        mid = (lo + hi) // 2
        counts = np.minimum(right, mid - 1) - left + 1
        starts = np.cumsum(counts) - counts
        i = np.arange(starts[-1] + counts[-1]) + np.repeat(left - starts, counts)
        j = np.repeat(mid, counts)
        scores = previous[i] + cost(i, j)
        value[mid] = np.minimum.reduceat(scores, starts)
        best = np.minimum.reduceat(np.where(scores == value[j], i, last), starts)
        parent[mid] = best
        a, b = lo < mid, mid < hi
        lo, hi = np.r_[lo[a], mid[b] + 1], np.r_[mid[a] - 1, hi[b]]
        left, right = np.r_[left[a], best[b]], np.r_[best[a], right[b]]
    return value, parent


def _sums(x, switch):
    # Count in from the nearer probability tail. Right-tail masses can be
    # far smaller than the spacing between adjacent floats near one.
    prefix = np.r_[0.0, np.cumsum(x)]
    suffix = np.r_[np.cumsum(x[::-1])[::-1], 0.0]

    def interval(i, j):
        return np.where(i < switch, prefix[j] - prefix[i], suffix[i] - suffix[j])

    return interval


def segment(frozen, K, budget, *, moments=None):
    """Return mesh sites, continuously polished sites and pre-polish grouping loss.

    By default use the same occupied response cells as greedy compression.
    Optional (mass, first moment) arrays describe another ordered input mesh.
    The Bellman recurrence is exact in real arithmetic for the two meshes.
    The floating-point search itself is not an interval certificate.
    """
    if budget < 1:
        raise ValueError("Expected a positive budget")
    cells = frozen.cells
    p, m = (cells.mass, cells.moment) if moments is None else moments
    live = p > 0
    p, m = p[live], m[live]
    n = len(p)
    if not n:
        raise ValueError("Empty source mesh")
    count = min(n, budget)
    switch = np.searchsorted(p.cumsum(), p.sum() / 2) + 1
    mass, moment = _sums(p, switch), _sums(m, switch)

    def price(weight, first):
        index = np.searchsorted(cells.cuts, first / weight)
        s = cells.sites[index]
        return weight * (K * s**2 + frozen.prices[index]) - 2 * K * s * first

    # Subtract a partition-independent baseline to resolve small merge costs.
    base = _sums(price(p, m), switch)

    def cost(i, j):
        return price(mass(i, j), moment(i, j)) - base(i, j)

    ends = np.arange(count + 1)
    if count < n:
        ends[-1] = n
        dp = np.full(n + 1, np.inf)
        j = np.arange(1, n - count + 2)
        dp[j] = cost(0, j)
        parents = []
        for r in range(2, count + 1):
            dp, parent = _layer(dp, cost, r, n - count + r)
            parents.append(parent)
        for r in range(count, 1, -1):
            ends[r - 1] = parents[r - 2][ends[r]]
    i, j = ends[:-1], ends[1:]
    means = moment(i, j) / mass(i, j)
    raw = frozen.site(means)
    moved = polish(means, raw, frozen.spline, K)
    return np.unique(raw), np.unique(moved), float(cost(i, j).sum())


def retabulate(source, K, frozen, step=0.001):
    """Densify signal choices on the existing spline for proposal generation."""

    radius = min(9 * source.sigma, frozen.spline.x[-1])
    n = int(radius / step)
    sites = step * np.arange(-n, n + 1)
    cells, prices = power(source, K, sites, frozen.spline(sites))
    return Mesh(cells, prices, frozen.spline)


def uniform_moments(source):
    """5,602 input cells, including tails beyond seven standard deviations."""
    return source.moments(np.arange(-2800, 2801) * (source.sigma / 400))


def allocate(source, k, budget, current, *, method="dp"):
    """One Gaussian round. Compare the incumbent, raw allocation and polish.

    Use 'greedy' for a quick approximation or 'dp' for the full mesh search.
    Shared setup and postprocessing make the two policies directly comparable.
    """
    from .free import refine
    from .joint import joint_polish
    from .response import Bob, compress, response

    if not np.isfinite(k) or k <= 0 or not isinstance(budget, int):
        raise ValueError("Expected a positive price and integer budget")
    if source.x is not None or len(current.sites) > budget:
        raise ValueError("Expected a Gaussian source and a feasible incumbent")
    if method not in ("dp", "greedy"):
        raise ValueError("Unknown compression method")
    K = k * k
    bob = Bob(current)
    frozen = retabulate(source, K, response(source, K, bob, 0.005))
    compressor = segment if method == "dp" else compress
    raw, sites, _ = compressor(frozen, K, budget, moments=uniform_moments(source))
    cells = refine(source, K, bob, frozen, sites, 16)
    trial = joint_polish(source, K, cells, steps=90)
    fallback = power(source, K, raw, bob.risk(raw))[0]
    return min((current, fallback, trial), key=lambda a: Bob(a).score(a))


def audited(source, k, budget, initial, *, greedy_steps=2):
    """Try cheap rounds until stalled, then always run one DP round.

    Yield every accepted state (including a retained incumbent). The last
    audit concerns the receiver fitted to the state entering the DP round.
    """
    current = initial
    for _ in range(greedy_steps):
        after = allocate(source, k, budget, current, method="greedy")
        yield "greedy", after
        if after is current:
            break
        current = after
    yield "dp", allocate(source, k, budget, current)
