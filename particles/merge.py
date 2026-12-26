"""Coarsen an arbitrary sender and decoder by fitting a shared affine cell.

The input is a fitted pair F,H. A state (w,a,b) represents w F(x)+a x
and w H(y)+b y. Scalar scoring can instead integrate out Bob exactly.
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Mix:
    weight: float = 1.0
    alice: float = 0.0
    bob: float = 0.0

    def halfway(self, other):
        return Mix(
            self.weight / 2, (self.alice + other.alice) / 2, (self.bob + other.bob) / 2
        )


@dataclass(frozen=True)
class Measurement:
    cost: float
    power: float
    allowance: float = 0.0

    @property
    def criterion(self):
        return self.cost + self.allowance


def project(k, sigma, power):
    """One response to a least-squares projection of Bob, then one Bob update."""
    slope = power / (1 + power)
    a = k * k / (k * k + (1 - slope) ** 2)
    v = (a * sigma) ** 2
    return Mix(0.0, a, v / (1 + v))


def one_cell(k, sigma, pair):
    """Population risk for the current coefficients, even away from stationarity."""
    if pair.weight:
        raise ValueError("A residual is still present")
    power = (sigma * pair.alice) ** 2
    loss = (
        (k * sigma * (1 - pair.alice)) ** 2 + power * (1 - pair.bob) ** 2 + pair.bob**2
    )
    return Measurement(loss, power)


def merge(k, sigma, measure, history, limit=100):
    """Compare retaining the current fit with a partial and a complete merge."""
    current = Mix()
    report = measure(current)

    def record(action, state, value):
        history.add(
            "merge",
            action,
            value.cost,
            **asdict(state),
            allowance=value.allowance,
            power=value.power,
        )

    record("start", current, report)
    for _ in range(limit):
        full = project(k, sigma, report.power)
        score = one_cell(k, sigma, full)
        record("full", full, score)
        if current.weight == 0:
            # Exact coordinate minimization can continue beyond cost resolution.
            delta = abs(full.alice - current.alice)
            current, report = full, score
            if delta < 1e-14:
                break
            continue
        half = current.halfway(full)
        partial = measure(half)
        record("half", half, partial)
        if score.criterion <= min(report.criterion, partial.criterion):
            current, report = full, score
        elif partial.criterion < report.criterion:
            current, report = half, partial
        else:
            break
        record("accept", current, report)
    else:
        raise ArithmeticError("Merge iteration did not converge")
    record("finish", current, report)
    return current, report
