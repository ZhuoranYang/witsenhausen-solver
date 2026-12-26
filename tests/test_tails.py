"""Recheck the stored rational policies and independently test the moments."""

import numpy as np
import pytest
from scipy.special import gamma, gammaincc
from scipy.stats import norm

pytest.importorskip("flint")
import flint

from particles.records.history import History
from particles.vector.tails import Shell, evaluate, linear, moments, search
from scripts.tails import cases, check


def test_matches():
    assert len(set(cases())) == 28
    check(192)


@pytest.mark.parametrize("d", [1, 2, 3, 5, 16, 64])
def test_chi_integrals(d):
    for t in (1.25, 9.0, 19.0):
        with flint.ctx.workprec(160):
            actual = list(map(float, moments(d, flint.arb(t))))
        expected = [
            2 ** (j / 2)
            * gamma((d + j) / 2)
            / gamma(d / 2)
            * gammaincc((d + j) / 2, t * t / 2)
            for j in range(3)
        ]
        np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=0)


def test_scalar_certificate_against_direct_gaussian_integrals():
    # Direct 1D integration for the first row. Condition on Alice's tail
    # for both movement and Bob's loss. Overcount false alarms on purpose.
    from scipy.integrate import quad

    shell = Shell(71, "72.987494454", "73.987876389")
    T, B, C = float(shell.T), float(shell.B), float(shell.C)
    with flint.ctx.workprec(192):
        gains = linear(".75")
        bound = evaluate(".75", 1, shell, gains)
        a, b, s = map(float, gains)
    p = 2 * norm.sf(T / 5)

    def tail(fn, cut, scale):
        return quad(lambda u: fn(u) * 2 * norm.pdf(u / scale) / scale / p, cut, np.inf)[
            0
        ]

    old = tail(
        lambda x: 0.75**2 * (x - a * x) ** 2 + ((1 - b) * a * x) ** 2 + b * b, T, 5
    )
    move = tail(lambda x: 0.75**2 * (x - C) ** 2, T, 5)
    miss = quad(lambda z: ((1 - b) * C - b * z) ** 2 * norm.pdf(z), -np.inf, B - C)[0]
    false = tail(lambda y: b + (b * y - C) ** 2, B, s)
    np.testing.assert_allclose(
        [old, move, miss, false],
        list(
            map(float, [bound.baseline, bound.movement, bound.miss, bound.false_alarm])
        ),
        rtol=1e-10,
    )
    assert old - move - miss - false - 4 * C * C * norm.sf(B + C) > 0


def test_search_and_negative_control():
    log = History()
    policy = search("1.97", 64, log)
    assert log.rows and policy.T > 1000
    with pytest.raises(ValueError, match="window"):
        search("2", 1, History())
    with pytest.raises(ValueError, match="strict"):
        evaluate("2", 64, policy, linear("2")).log_gain(64)
