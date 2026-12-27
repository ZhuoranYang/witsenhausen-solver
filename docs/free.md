# Free particles for the continuous scalar problem

[Code](../particles/scalar/free.py) · [Derivations](free-bounds.md) · [All runs](../runs/free/README.md) · [Earlier precision solver](algorithm.md)

**Choose how many signals Alice may use. Let the optimizer decide where they go.** A particle has a real location and a probability. The probability is the mass of the inputs Alice assigns to it. Bob observes the transmitted value plus continuous Gaussian noise.

![How a 14-site controller reallocates its signals and savings at five budgets](../runs/free/objective.png)

Each dot at left represents one signal. We stack nearby signals vertically so that they remain visible. The starting rule spends sites as far out as ±40. The new rule moves more of that budget into the groups that most inputs use. The right panel gives the saving over the **same starting controller**. This comparison allows additional computation.

**The prior is known in the classical problem.** The designer computes particle probabilities by integrating the Gaussian over Alice’s cells. Only the optional [sample experiment](../runs/free/README.md#training-on-samples) replaces the prior with historical input frequencies.

[See a worked round and the automatic cap rule](growth.md). To grow from seven sites until the numerical response test passes, try `python -m particles --budget 896 --response-tol 1e-5`.

## Run one fit

```sh
python -m pip install -e .
python -m particles --budget 28 --k 0.2
```

The default input law is a centered Gaussian with standard deviation 5. Use `--samples draws.txt` to learn from one scalar observation per line. Use `--out my-run` for a specific directory. The command writes `run.log` and `fit.json`. The older `--half` command still reproduces the odd, symmetric precision export. A **total budget** of 28 permits at most 28 signals across both signs.

```python
from particles.scalar.free import Source, fit

population = Source(sigma=5)
result = fit(population, k=0.2, budget=28)
alice, cost = result.deploy(population)
print(alice.sites, cost)
print(alice.send([-4, 0, 5]))      # Alice sees the original inputs
print(result.bob([-4, 0, 5]))     # Bob sees noisy observations
assert len(alice.sites) <= 28
assert cost < 0.16706
```

## How one round works

Suppose two particles are in a remote tail while the middle of a branch is represented by a single signal. Moving each particle downhill can leave the counts on each branch unchanged. Instead, ask **what would Alice send if she could use as many signals as she liked, and Bob kept decoding as he does now?** Then compress that response into the available slots.

```text
Try the original adaptive search with and without a central zero.
Compare both against sending the source mean and keep the cheapest start.
Release the symmetry constraint.

Repeat up to four times
    fit Bob to the current signal probabilities
    approximate Alice's full response to this Bob
    merge neighboring groups until the response fits the budget
    polish the resulting signals and compare against the unpolished proposal
    also try moving the current signals and splitting if there is a spare slot
    check each proposal against the old Bob, then refit Bob and score the pair
    keep the cheapest pair, including the incumbent
    stop if the incumbent wins

Fix Bob and assign every real input to its cheapest learned signal.
```

| Step | What to inspect |
|---|---|
| Coarse search | [`starts`](../particles/scalar/adapt.py) runs the original site and cut descent, merges, tail proposals, splits and redistribution. For samples, the Gaussian start uses the empirical root mean square. Both candidates and a constant signal at the source mean are scored under the actual source. |
| Bob | [`Bob`](../particles/scalar/response.py) averages the signals weighted by their masses and Gaussian likelihoods. |
| Alice | [`power`](../particles/scalar/transport.py) computes all intersections needed to assign the entire real line. It discards sites with empty power cells. |
| Compression | [`compress`](../particles/scalar/response.py) keeps a heap of adjacent merge prices. After a merge it reprices the two affected neighbors. |
| Continuous moves | [`refine` and `split_one`](../particles/scalar/free.py) update locations at fixed cell means and rebuild the cells. A single split can use a spare site without requiring a mirror image. |
| Selection | [`improve`](../particles/scalar/free.py) compares feasible pairs. It records the change against the old Bob and the further saving after refitting. |

The [finite menu experiment](menu.md) restricts every policy to the listed signals. Here an auxiliary mesh is rebuilt around the current receiver to approximate a one-variable function. The proposals move off it. Gaussian likelihoods are integrated numerically and the noisy observation stays continuous. Mesh spacing affects accuracy and which local solution we find.

### What do we charge for a merge?

Fix Bob and write the conditional risk of a signal $`s`$ as $`R(s)`$. A group with mass $`p`$ and first input moment $`m`$ has optimized cost, after dropping the common input second moment,

```math
B(p,m)=\min_s\{p[k^2s^2+R(s)]-2k^2ms\}.
```

A merge costs $`B(p_1+p_2,m_1+m_2)-B(p_1,m_1)-B(p_2,m_2)`$. This is nonnegative because the pooled group has to use a single signal. The heap uses the exact price for the working mesh up to integration and arithmetic errors. Continuous descent can improve this candidate. We keep the raw merged alternative as a safeguard.

### Why keep Bob frozen at the end?

For a learned set of signals $`S`$ and trained receiver $`h`$, deployment uses

```math
a(x)\in\arg\min_{s\in S}\{k^2(x-s)^2+R_h(s)\},\qquad
R_h(s)=\mathbb E[(s-h(s+Z))^2].
```

This rule applies even to inputs absent from training. It also makes the square root of the minimum row cost $`k`$-Lipschitz. This gives a learning bound that holds simultaneously for all learned positions. Calling `deploy` on a different source changes only the integration weights. Bob's saved masses can differ from the final frequencies of Alice's assignments.

```python
import numpy as np
from particles.scalar.bounds import transfer

draws = np.random.default_rng(0).normal(0, 5, 1024)
training = Source(samples=draws)
learned = fit(training, budget=28)
rule, train_cost = learned.deploy(training)
test_rule, test_cost = learned.deploy(population)
np.testing.assert_array_equal(rule.cuts, test_rule.cuts)
distance = training.gaussian_distance(5)
assert test_cost <= transfer(train_cost, 0.2, distance) + 1e-10
```

Here we know the test distribution and can compute its distance from the empirical distribution. That is an audit. For iid samples with a **known bounded support**, `bounded_radius` gives a conservative data-only alternative. The observed sample range does not supply that assumption.

## How much is left to improve?

- **Representation.** How much would a globally optimal pair lose under the cap? The best possible cost over all choices of up to $`N`$ real signals defines this term.
- **Optimization.** How far is the actual training fit from the best pair under that cap? We can bound Alice's unilateral gap for the current Bob numerically. A different Bob could still unlock a better pair.
- **Learning.** How far can the frozen pair's cost move when input probabilities change? This is controlled by the Wasserstein distance to the training distribution.

See [the inequalities and their limits](free-bounds.md). The current implementation is a scalar research solver. Its continuous moves are local, the mesh estimates use floating point, and it does not prove that it reaches the global optimum.
