"""Descent in particle locations and source boundaries at a fixed level count."""

import numpy as np
from scipy.linalg import solveh_banded

from particles.scalar.energy import evaluate
from particles.scalar.model import Law


def metric(model, state, e):
    # Interleave sites and cuts. Approximate the frozen-decoder Hessian by
    # dropping residual terms in the off-diagonal and boundary entries.
    a = 2 * model.K
    p = model.density(state.cuts)
    diag = np.empty(state.count + int(state.center) - 1)
    diag[::2] = e.mass * np.maximum(a, a + e.curvature)
    diag[1::2] = a * p * np.diff(state.s)
    off = np.empty(len(diag) - 1)
    off[::2] = a * p * (e.mean[:-1] - state.cuts)
    off[1::2] = a * p * (state.cuts - e.mean[1:])
    if state.center and len(off):
        off[0] = 0
    v = np.empty_like(diag)
    site, cut = e.gradient(model, state)
    v[::2] = site * e.mass
    v[1::2] = cut * diag[1::2]
    return v, diag, off


def precondition(v, diag, off):
    if len(v) == 1:
        return v / diag
    scale = np.sqrt(diag)
    ab = np.zeros((2, len(v)))
    ab[0] = 1.0
    ab[1, :-1] = off / scale[:-1] / scale[1:]
    for damping in [1e-10, 0.002, 0.05, 0.3, 1.0, 4.0]:
        ab[0] = 1 + damping
        try:
            return solveh_banded(ab, v / scale, lower=True, check_finite=False) / scale
        except np.linalg.LinAlgError:
            pass
    return v / diag


def direction(v, diag, off, memory):
    # Two-loop quasi-Newton acceleration of the transport and boundary descent.
    q = v.copy()
    coeff = []
    for step, delta, rho in reversed(memory):
        coeff.append(rho * (q @ step))
        q -= coeff[-1] * delta
    z = precondition(q, diag, off)
    for (step, delta, rho), a in zip(memory, reversed(coeff)):
        z += step * (a - rho * (z @ delta))
    return -z


def relax(model, state, steps=60, callback=None, progress=None):
    e = evaluate(model, state)
    memory = []
    v, diag, off = metric(model, state, e)
    initial_cost = e.cost
    accepted = halvings = 0
    reason = "iteration limit"
    for _ in range(steps):
        step = direction(v, diag, off, memory)
        slope = v @ step
        if -slope < 3e-17:
            reason = "predicted gain below 3e-17"
            break
        eta = 1.0
        while eta > 1e-9:
            trial = Law(
                state.s + eta * step[::2], state.cuts + eta * step[1::2], state.center
            )
            if (
                trial.valid()
                and trial.s[-1] < max(12 * model.sigma, 40)
                and (not len(trial.cuts) or trial.cuts[-1] < 10 * model.sigma)
            ):
                new = evaluate(model, trial)
                if new.cost <= e.cost + 2e-4 * eta * slope:
                    break
            eta *= 0.5
            halvings += 1
        else:
            if memory:
                memory.clear()
                continue
            reason = "line search exhausted"
            break
        accepted += 1
        state, e = trial, new
        if callback:
            callback(state, e)
        old = v
        v, diag, off = metric(model, state, e)
        delta = v - old
        step *= eta
        dot = step @ delta
        if dot > 1e-20:
            memory.append((step, delta, 1 / dot))
            memory = memory[-6:]
    if progress:
        progress.stop_moves(initial_cost, state, e, accepted, reason, halvings)
    return state, e
