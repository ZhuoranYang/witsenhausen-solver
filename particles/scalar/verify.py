"""Independent interval evaluation of a saved continuous scalar policy.

Optional dependency python-flint. The sender and receiver are distinct:
gaussian_cost keeps the archived prior. gaussian_refitted_cost rebuilds it.
See docs/growth.md for the strip and tail estimates.
"""

from decimal import Decimal
from fractions import Fraction
from math import ceil

from flint import arb, ctx


def exact(number):
    """Treat archived site, cut and prior floats as exact binary64 values."""
    q = Fraction(number)
    return arb(q.numerator) / q.denominator


def gaussian_cost(pair, k, sigma=5, *, bits=160):
    """Enclose the population cost. Interpret k and sigma as decimal inputs."""
    if pair["bob"] is None:
        raise ValueError(
            "A saved receiver is required. Use gaussian_refitted_cost to refit."
        )
    with ctx.workprec(bits):
        return _integrate(pair, exact(str(k)), exact(str(sigma)))


def gaussian_refitted_cost(alice, k, sigma=5, *, bits=160):
    """Enclose the cost with a fresh Bayes receiver using Gaussian cell masses."""
    with ctx.workprec(bits):
        return _integrate(
            {"alice": alice, "bob": None}, exact(str(k)), exact(str(sigma))
        )


def gaussian_cross_cost(alice, receiver_source, k, sigma=5, *, bits=160):
    """Use Alice's new partition but keep the posterior for a different partition."""
    with ctx.workprec(bits):
        return _integrate(
            {"alice": alice, "bob": None},
            exact(str(k)),
            exact(str(sigma)),
            receiver_source=receiver_source,
        )


def _masses(z):
    cdf = [arb(0), *[(v / arb(2).sqrt()).erfc() / (-2) + 1 for v in z], arb(1)]
    return [b - a for a, b in zip(cdf, cdf[1:])]


def _integrate(pair, k, sigma, *, receiver_source=None):
    alice, bob = pair["alice"], pair["bob"]
    s, c = alice["sites"], alice["cuts"]
    if (
        not s
        or len(s) != len(c) + 1
        or not all(a < b for a, b in zip(c, c[1:]))
        or (
            bob is not None
            and (
                s != bob["sites"] or len(s) != len(bob["mass"]) or min(bob["mass"]) <= 0
            )
        )
        or not sigma > 0
        or not k > 0
    ):
        raise ValueError(
            "Expected common sites, positive prior, ordered cuts and positive parameters"
        )
    radius = max(1, ceil(max(map(abs, s))))
    sites = list(map(exact, s))
    normalizer = 1 / (2 * arb.pi()).sqrt()

    def density(z):
        return normalizer * (-z * z / 2).exp()

    # Exact Gaussian cell integrals for Alice's movement and signal masses.
    z = [exact(x) / sigma for x in c]
    pdf = [arb(0), *map(density, z), arb(0)]
    masses = _masses(z)
    prior = masses if bob is None else list(map(exact, bob["mass"]))
    receiver_sites = sites
    if receiver_source is not None:
        other, cuts = receiver_source["sites"], receiver_source["cuts"]
        if len(other) != len(cuts) + 1 or not all(
            a < b for a, b in zip(cuts, cuts[1:])
        ):
            raise ValueError("Expected an ordered receiver source partition")
        prior = _masses([exact(x) / sigma for x in cuts])
        radius = max(radius, ceil(max(map(abs, other))))
        receiver_sites = list(map(exact, other))
    if not all(p > 0 for p in prior):
        raise ArithmeticError("Could not resolve cell masses. Increase precision.")
    movement = sigma**2
    for i, x in enumerate(sites):
        movement += x * x * masses[i] - 2 * x * sigma * (pdf[i] - pdf[i + 1])

    # Infinite trapezoid rule truncated to [-R-11,R+11]. Shift the normal
    # kernels by one step via a geometric recurrence in ball arithmetic.
    rate = 9 * radius
    h = arb(1) / rate
    extent = radius + 11
    support = sites if receiver_source is None else sites + receiver_sites
    weights = [density(-extent - x) for x in support]
    ratios = [((x + extent) * h - h * h / 2).exp() for x in support]
    factor = (-h * h).exp()
    total = arb(0)
    for _ in range(2 * extent * rate + 1):
        den = num = arb(0)
        for a, x, w in zip(prior, receiver_sites, weights[-len(receiver_sites) :]):
            p = a * w
            den += p
            num += p * x
        estimate = num / den
        for i, x in enumerate(sites):
            error = x - estimate
            total += masses[i] * weights[i] * error * error
        for i in range(len(support)):
            weights[i] *= ratios[i]
            ratios[i] *= factor

    # On |Im y| <= 1/R, |Bob| <= 2R. Each shifted density has L1 norm
    # less than 2 there, giving a boundary integral at most 18 R^2.
    strip = 36 * radius**2 / ((18 * arb.pi()).exp() - 1)
    tail = 8 * radius**2 * (-arb(121) / 2).exp()
    value = k * k * movement + h * total + arb(0, (strip + tail).upper())
    if not value.is_finite():
        raise ArithmeticError("Nonfinite ball. Increase the working precision.")
    return value


def endpoints(value, places=17):
    """Round outwards onto an integer grid, avoiding formatted midpoint rounding."""
    with ctx.workprec(160):
        scaled = value * 10**places
        lo = scaled.lower().floor().unique_fmpz()
        hi = scaled.upper().ceil().unique_fmpz()
        if lo is None or hi is None:
            raise ArithmeticError("Could not resolve an endpoint")
        return tuple(Decimal(int(v)).scaleb(-places) for v in (lo, hi))
