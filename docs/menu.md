# Where does the remaining cost come from?

[Solver guide](README.md) · [Search](../particles/scalar/menu.py) · [Statistical check](../particles/scalar/menu_bounds.py) · [Every fit](../runs/menu/README.md)

Imagine Alice has seven keys on a keyboard. Bob hears a noisy version of the key she plays. If the cost is still high, should we spend another minute searching, give Alice more keys, or collect more training examples?

We built a small problem where we can check each answer. **Both population optima use three signals.** Adding two keys changes which three Alice chooses and which inputs share a signal. No amount of search over the original seven keys can reproduce that change.

![Search bounds meet at width three, the selected signals change from plus or minus six to plus or minus eight, and the guarded rule starts switching as sample size grows.](../runs/menu/objective.png)

The left panel shows a training run. The middle uses the true probabilities. The right averages 32 fresh fits per sample size. The guarded rule sometimes keeps seven sites even when the larger menu would have helped.

## Try it in a minute

From the repository root, install with `python -m pip install -e .`. Run the Python blocks in order. The [walkthrough test](../tests/test_menu.py) also executes them.

```python
import numpy as np
from particles.experiments.menu import problem
from particles.scalar.menu_bounds import compare

small, large, population = problem()
counts = np.array([30, 35, 31, 23, 25, 33, 16, 29, 34])
fit = compare(small, large, counts)
for step in fit.original:
    print(step.width, round(step.lower, 6), round(step.upper, 6),
          small.s[step.best.labels])
assert fit.original[-1].gap < 1e-10
```

Here Alice sees one of nine values $`X`$. Her signal $`S`$ must belong to the chosen menu. Bob sees the **bin** containing $`S+Z`$, where $`Z`$ is independent standard normal noise. He chooses an estimate $`h(Y)`$. The cost of a pair of rules $`f=(a,h)`$ is

```math
J_p(f)=\sum_i p_i\left[0.04(x_i-a(x_i))^2+
\sum_y W_{a(x_i),y}(a(x_i)-h(y))^2\right].
```

- The inputs are $`-8,-6,-3,-0.6,1,3,5,6,9`$. In the audit each has probability $`1/9`$. The solver receives counts.
- The small menu $`D`$ contains the even integers from $`-6`$ to $`6`$. The reference menu $`F`$ adds $`-8`$ and $`8`$.
- The channel row $`W_{s,y}`$ is the probability of bin $`y`$ given signal $`s`$. Its 113 boundaries run from $`-14`$ to $`14`$ in steps of $`0.25`$. Both outer tails are bins.

This is a finite version of Witsenhausen’s problem. The Gaussian bin probabilities define the sensor itself. All scores below concern this sensor and these inputs. The [continuous solver](algorithm.md) still uses its own particle moves, splits and merges.

## Three ways to spend the next unit of effort

Let $`V_p(D)`$ be the smallest cost on menu $`D`$ with probabilities $`p`$. Write $`q`$ for the training frequencies. For **any** fitted pair $`f`$ on $`D`$, add and subtract the two menu optima and the training score.

```math
\begin{aligned}
J_p(f)-V_p(F)&=R+O+L,\\
R&=V_p(D)-V_p(F),\\
O&=J_q(f)-V_q(D),\\
L&=[J_p(f)-J_q(f)]+[V_q(D)-V_p(D)].
\end{aligned}
```

| Term | Question | What can change it? |
|---|---|---|
| Representation $`R`$ | How much does the smaller menu cost even under perfect fitting? | Add or move allowed signals |
| Optimization $`O`$ | How much training cost could we still remove? | Explore more assignments on the same menu |
| Learning correction $`L`$ | How does the gap to the menu optimum change between training and deployment? | Improve the data or the rule for unseen inputs |

The first two terms are nonnegative. **The learning correction can be negative.** A bad fit can look worse on its particular training sample than it does in deployment. Once $`O=0`$, the correction equals the nonnegative population regret on $`D`$. An upper bound on $`O`$ alone says nothing about the other two terms.

For the 256 counts above the reference optimum is 0.168335316360 and the seven-site optimum is 0.193040122462. We independently enumerated all 24,310 and 5,005 ordered assignments, respectively.

| Width | Training lower | Training cost | Deployed cost | $`R`$ | $`O`$ | $`L`$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.084262 | 0.679059 | 0.682996 | 0.024705 | 0.472813 | +0.017142 |
| 1 | 0.090012 | 0.486468 | 0.482716 | 0.024705 | 0.280222 | +0.009454 |
| 2 | 0.164262 | 0.213826 | 0.198697 | 0.024705 | 0.007580 | −0.001923 |
| 3 | 0.206246 | 0.206246 | 0.193352 | 0.024705 | 0.000000 | +0.000312 |

At width two, search can still save at most 0.049563 on the training problem. Solving it shows that only 0.007580 was recoverable. At width three, about 99% of the remaining **population** gap comes from the menu.

```python
from particles.scalar.menu import decompose

last = fit.original[-1]
pair = last.best
# Population probabilities enter only here, after training and selection.
v_small, v_large = [list(m.search(population))[-1].upper for m in (small, large)]
parts = decompose(population_cost=pair.cost(population), training_cost=last.upper,
                  menu_optimum=v_small, training_optimum=last.upper, reference=v_large)
assert np.isclose(parts.total, pair.cost(population) - v_large)
print(parts, pair.bob[:3])
```

`pair.cost(population)` reweights the conditional losses of the **frozen** Alice and Bob. Calling `small.fit(population, pair.labels)` would give Bob information he never had during training.

## Algorithm 1 · Search over groups

For fixed Bob, the cost of assigning input $`x`$ to signal $`s`$ is $`k^2(x-s)^2+r_s`$, where $`r_s`$ is Bob’s conditional squared error. For $`s<t`$, the cost of $`t`$ minus the cost of $`s`$ decreases with $`x`$. Choosing the cheapest signal with consistent tie breaking gives a nondecreasing Alice. Starting with a globally optimal pair, that replacement cannot increase cost. Thus an ordered optimum exists even with unequal probabilities or unused signals.

This is the scalar transport step. A list of cuts partitions sorted inputs into consecutive groups. The group masses give the signal distribution $`Q`$. Repeat a cut to skip a signal. The posterior mean minimizes Bob’s conditional squared loss, so for each bin we only need weighted means and variances.

```text
for width w from 0 through number of sites minus one
    start with zero inputs assigned
    for each site from left to right
        try every possible end of its input group, including an empty group
        add movement and the variance increment using w preceding sites
        keep the cheapest prefix for each suffix of w + 1 cuts
    recover the cheapest complete path and its lower bound
    refit Bob using every site and keep the best full cost so far
    complete unseen inputs against that Bob
    stop if the best cost minus the lower bound meets tolerance
```

**Why the lower bound works.** In one bin, write $`a`$ for the new site’s joint mass, $`s`$ for its signal, $`A`$ for the earlier mass and $`m`$ for the earlier mean. Expanding the squares around the updated mean gives the increase in minimized squared error

```math
\Delta=\frac{aA}{a+A}(s-m)^2.
```

Use zero if either mass vanishes. Dropping the oldest sites decreases $`A`$ and moves $`m`$ toward $`s`$. Both factors can only shrink. Summing shortened increments therefore gives a lower bound for every assignment. Width counts menu positions, including empty ones. Increasing it tightens the bound. At full width the increments telescope to the complete variance.

The next increment needs the masses on the preceding $`w`$ sites, which are differences of $`w+1`$ cuts. Prefixes with the same suffix have the same future options and costs. This justifies pruning. With $`m`$ inputs, $`M`$ sites and $`B`$ bins, a loose arithmetic bound for the scoring work per width is $`O(MB(w+1)(m+1)^{w+2})`$. Start with a small `max_width` on larger problems. The full search is combinatorial. The floating-point brackets use ordinary double precision.

**Unseen inputs.** An input with zero count has no effect on Bob’s fitted probabilities. Sending it to the cheapest site against this Bob weakly improves that row for every possible population. It changes neither training cost nor Bob. At 16 draws this step reduced average deployment cost from 0.255414 to 0.220009 on the small menu.

## Algorithm 2 · Decide whether to expand

The audit above knows the true source law. The switch below only needs counts, the known input alphabet and conditional costs under the known channel.

```python
print(fit.worst_change)              # about +0.03044, keep seven
assert fit.selected is fit.original[-1].best
more = compare(small, large, [455, 443, 440, 427, 460, 474, 463, 462, 472])
print(more.worst_change)             # about -0.00749, switch to nine
assert more.selected is more.expanded[-1].best
print(more.guard.regret(more.selected))  # about 0.03253 relative to nine
```

1. Train both menus on the same counts. Compute their conditional loss vectors $`c_D,c_F`$, one number per input.
2. Build simultaneous lower and upper limits $`l_i,u_i`$ for each input probability. For $`m`$ inputs and failure probability $`\alpha`$, invert the two binomial tails at $`\alpha/(2m)`$ each. Use zero for the lower limit of an unseen input and one for the upper limit of a certain count. A union bound gives coverage at least $`1-\alpha`$ for independent draws at a fixed sample size.
3. Maximize $`p^\top(c_F-c_D)`$ over all probabilities in this box. Start at $`l`$, then give the remaining mass to the largest differences first, up to their upper limits. Moving mass from a smaller difference to a larger one proves the greedy rule.
4. Switch only when that maximum is negative. On the coverage event the true change is no larger than this maximum. The same event covers every proposal computed from these counts because the box constrains the source law itself.

**Can we bound the distance to the best nine-site pair?** Let $`b_i`$ be the nearest-site movement cost on $`F`$. Every reference pair has nonnegative excess $`c_f-b`$. Write $`t=\sum_i l_i`$. Run Algorithm 1 at weights $`l/t`$ and call its lower bound $`A`$. For every covered $`p`$,

```math
V_p(F)-p^\top b
=\min_f p^\top(c_f-b)
\ge \min_f l^\top(c_f-b)
\ge tA-l^\top b.
```

Subtract the larger of zero and this floor from the worst-case excess of the selected controller over the box. That is `guard.regret`. It bounds the **total** gap to the nine-site reference, even if search stopped early. Its conservatism is visible in the [experiment report](../runs/menu/README.md). With several sample sizes one needs a separate simultaneous adjustment to claim coverage across looks.

A continuous global guarantee would also need a bound on the difference between the reference problem and the continuous problem. Neither this finite audit nor its confidence calculation supplies one.
