"""Bound a scalar policy's Bayes risk by adaptively quantizing the observation.

All inputs are read as in verify.py. Requires the optional python-flint extra.
Only the priority order and choice of bisection points use floating point.
"""

from heapq import heappop, heappush
from math import inf

from flint import arb, ctx

from .verify import _masses, exact


def _bounds(alice, k, sigma, counts):
    s = list(map(exact, alice["sites"]))
    z = [exact(c) / sigma for c in alice["cuts"]]
    if (
        len(s) != len(z) + 1
        or not sigma > 0
        or not k > 0
        or not all(x < y for x, y in zip(s, s[1:]))
    ):
        raise ValueError("Expected ordered sites and positive parameters")
    p = _masses(z)
    if not all(m > 0 for m in p):
        raise ValueError("Unresolved or unordered cuts")
    normalizer = 1 / (2 * arb.pi()).sqrt()
    pdf = [arb(0), *(normalizer * (-v * v / 2).exp() for v in z), arb(0)]
    movement = sigma**2 + sum(
        m * x * x - 2 * sigma * x * (lo - hi)
        for m, x, lo, hi in zip(p, s, pdf, pdf[1:])
    )

    # At an observation cut store all Gaussian CDF values and the posterior mean.
    def boundary(y):
        if y == -inf:
            return [arb(0)] * len(s), s[0]
        if y == inf:
            return [arb(1)] * len(s), s[-1]
        t = [exact(y) - x for x in s]
        weights = [m * (-v * v / 2).exp() for v, m in zip(t, p)]
        mean = sum(w * x for w, x in zip(weights, s)) / sum(weights)
        return [(-v / arb(2).sqrt()).erfc() / 2 for v in t], mean

    queue = []

    def push(lo, hi, left, right):
        a, u = left
        b, v = right
        w = [m * (y - x) for m, x, y in zip(p, a, b)]
        mass = sum(w)
        if not mass > 0:
            raise ArithmeticError("Unresolved observation mass. Increase precision.")
        mean = sum(m * x for m, x in zip(w, s)) / mass
        risk = sum(m * (x - mean) ** 2 for m, x in zip(w, s))
        # For h(Y) in [u,v] with conditional mean mean, its variance is
        # at most (mean-u)(v-mean). The risk of the bin mean is feasible.
        loss = mass * (mean - u) * (v - mean)
        heappush(queue, (-float(loss.upper()), lo, hi, left, right, risk, loss))
        return risk, loss

    risk, loss = push(-inf, inf, boundary(-inf), boundary(inf))
    for count in counts:
        if count < len(queue):
            raise ValueError("Use positive, increasing observation budgets")
        while len(queue) < count:
            _, lo, hi, left, right, old, err = heappop(queue)
            if lo == -inf:
                mid = 0.0 if hi == inf else hi - 1
            else:
                mid = lo + 1 if hi == inf else (lo + hi) / 2
            middle = boundary(mid)
            first, e1 = push(lo, mid, left, middle)
            second, e2 = push(mid, hi, middle, right)
            risk += first + second - old
            loss += e1 + e2 - err
        upper = k * k * movement + risk
        if not upper.is_finite() or not loss.is_finite():
            raise ArithmeticError("Nonfinite enclosure")
        yield (upper - loss).lower(), upper.upper()


def observation_bounds(alice, k, counts, sigma=5, *, bits=192):
    """Return a lower and upper cost bound per requested observation count."""
    with ctx.workprec(bits):
        return list(_bounds(alice, exact(str(k)), exact(str(sigma)), counts))


def compare(first, second, k, *, sigma=5, max_bins=2048, bits=192):
    """Return the cheaper sender's index or None if the bounds still overlap."""
    if not isinstance(max_bins, int) or max_bins < 1:
        raise ValueError("Expected a positive bin budget")
    counts = [1]
    while counts[-1] < max_bins:
        counts.append(min(max_bins, 2 * counts[-1]))
    with ctx.workprec(bits):
        price, scale = exact(str(k)), exact(str(sigma))
        a = _bounds(first, price, scale, counts)
        b = _bounds(second, price, scale, counts)
        for n, (la, ua), (lb, ub) in zip(counts, a, b, strict=True):
            if ua < lb:
                return 0, n
            if ub < la:
                return 1, n
    return None, max_bins
