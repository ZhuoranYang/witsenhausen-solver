"""Finite radial tail policies for sigma=5. Optional dependency: python-flint.

Only the search proposes thresholds using floats. The verifier starts from
decimal strings and encloses the exact linear optimum and the gain using Arb.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, log1p, sqrt

from flint import arb, ctx


def decimal(value):
    q = Fraction(str(value))
    return arb(q.numerator) / q.denominator


def linear(k):
    """Enclose the unique minimizer for k >= 3/4 and its decoder."""
    price = Fraction(str(k))
    if price < Fraction(3, 4):
        raise ValueError("Root isolation here assumes k >= 0.75")
    K = price**2
    lo, hi = Fraction(99, 100), Fraction(1)
    for _ in range(ctx.prec):
        a = (lo + hi) / 2
        if K * (1 - a) * (1 + 25 * a * a) ** 2 > a:
            lo = a
        else:
            hi = a
    a = decimal(lo).union(decimal(hi))
    s = (1 + 25 * a * a).sqrt()
    return a, 1 - 1 / s**2, s


def survival(x):
    return (x / arb(2).sqrt()).erfc() / 2


def moments(d, t):
    """Unnormalized upper moments of order 0,1,2 of a chi_d radius."""
    if d < 1 or not t > 0:
        raise ValueError("Expected a positive dimension and radius")
    u = t / arb(2).sqrt()
    e = (-u * u).exp()
    # g[j] = upper incomplete gamma(j/2, u^2), j >= 1.
    g = [None, arb.pi().sqrt() * u.erfc(), e]
    gamma = [None, arb.pi().sqrt(), arb(1)]
    term = e
    for j in range(1, d + 1):
        term *= u
        g.append(j * g[j] / 2 + term)
        gamma.append(j * gamma[j] / 2)
    return g[d] / gamma[d], arb(2).sqrt() * g[d + 1] / gamma[d], 2 * g[d + 2] / gamma[d]


@dataclass(frozen=True)
class Shell:
    T: int
    B: str
    C: str


@dataclass(frozen=True)
class Bound:
    probability: arb
    baseline: arb
    movement: arb
    detection: arb
    miss: arb
    false_alarm: arb

    @property
    def margin(self):
        return (
            self.baseline
            - self.movement
            - self.detection
            - self.miss
            - self.false_alarm
        )

    def log_gain(self, d):
        if not self.margin > 0:
            raise ValueError("No strict advantage established")
        return (self.probability * self.margin / d).log() / arb(10).log()


def evaluate(k, d, shell, gains):
    """Lower bound the reduction in total cost per sender-tail event."""
    T, B, C = map(decimal, (shell.T, shell.B, shell.C))
    if not (C > B and B > T and T > 0):
        raise ValueError("Require C > B > T > 0")
    K = decimal(k) ** 2
    a, b, s = gains
    p, m1, m2 = moments(d, T / 5)
    q, n1, n2 = moments(d, B / s)
    baseline = K * (1 - a) * 25 * m2 / p + d * b * b
    movement = K * (25 * m2 / p - 10 * C * m1 / p + C * C)
    detection = 4 * C * C * survival(B + C) if d == 1 else d * C / B
    w = C - B
    phi = (-w * w / 2).exp() / (2 * arb.pi()).sqrt()
    offset = (1 - b) * C
    miss = (offset**2 + d * b * b) * survival(w) + (2 * b * offset + b * b * w) * phi
    false_alarm = ((d * b + C * C) * q - 2 * C * b * s * n1 + (b * s) ** 2 * n2) / p
    return Bound(p, baseline, movement, detection, miss, false_alarm)


def verify(k, d, shell, bits=256):
    """Rebuild all enclosures independently of the search."""
    with ctx.workprec(bits):
        bound = evaluate(k, d, shell, linear(k))
        return bound.log_gain(d)


def search(k, d, history):
    """Double, then bisect the sender radius. Keep the best certified probe."""
    with ctx.workprec(160):
        gains = linear(k)
        a, _, s = map(float, gains)
        gap = 1 + sqrt(1 - a) - s / 5
        if gap <= 0:
            raise ValueError("No tail window")
        best = None

        def probe(T):
            nonlocal best
            ok = False
            # Move B just beyond the matched Gaussian exponent. Reserve
            # a fraction of the remaining window for correct detection.
            for scale in (0.5, 1.0, 2.0):
                z = scale * 5 * s * log1p(T) / T
                B = s * T / 5 + z
                for fraction in (0.4, 0.6, 0.8):
                    C = B + fraction * max(0.1, gap * T - z)
                    shell = Shell(T, f"{B:.9f}", f"{C:.9f}")
                    bound = evaluate(k, d, shell, gains)
                    log_gain = None
                    if bound.margin > 0:
                        ok = True
                        log_gain = float(bound.log_gain(d))
                        if best is None or log_gain > best[0]:
                            best = log_gain, shell
                    history.add(
                        f"k{k}/d{d}",
                        "probe",
                        bound.margin,
                        T=T,
                        B=shell.B,
                        C=shell.C,
                        log_gain=log_gain,
                    )
            return ok

        lo, hi = 0, max(10, ceil(1 / gap))
        for _ in range(20):
            if probe(hi):
                break
            lo, hi = hi, 2 * hi
        else:
            raise ValueError("No improving shell found")
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if probe(mid):
                hi = mid
            else:
                lo = mid
        return best[1]
