# Designing a signal that survives noise

[Code map](../particles/README.md) · [Run archive](../runs/README.md) · [Example of both scalar starts](../runs/precision/k0.20-n360/steps.csv)

[Guide](README.md) · [Results](results.md) · [Detailed scalar derivation](scalar.md) · [Comparison with Zhu and Zhang](comparison.md)

**How to use this guide.** Start with the objective and then run the Python examples in order. The first example needs only three letters. By the end you will have checked a gradient, fitted a scalar law, inspected a vector controller and reconstructed its uncertainty from the saved samples.

| Question | Jump to |
|---|---|
| Who knows the prior and how many signals should we use? | [Worked example and adaptive stopping](growth.md) |
| How do free particles use the full budget? | [Continuous search and sample-based fitting](free.md) |
| Should we search longer, change the menu or get more data? | [A finite problem with a checkable optimum](menu.md) |
| Which distribution do the particles represent? | [Optimal transport](#from-a-pair-of-rules-to-a-distribution) |
| What does a stored particle mean? | [Three-letter example](#build-a-three-letter-controller) |
| How do we update a level or a cut? | [Gradient check](#check-the-gradient-and-take-one-step) |
| Why merge and then split? | [Changing the number of particles](#change-the-number-of-particles) |
| What does a 2D controller look like? | [Controller mesh](#read-the-triangular-controller-directly) |
| How do we estimate uncertainty? | [Integration standard error](#what-integration-se-measures) |
| How do small policies combine? | [Block selection](#large-vectors) |
| How do we check linear recovery? | [Linear optimality](#linear-optimality) |

## The decision problem

Alice knows the initial state $`X`$. Bob observes the state **after** Alice has changed it, through a noisy sensor. They agree on both rules before the experiment. Bob knows Alice’s rule, but he never sees her realized action. They want the final state $`S-h(Y)`$ to be small.

```math
X\sim N(0,\sigma^2 I_d),\qquad S=T(X),\qquad
Y=S+Z,\qquad Z\sim N(0,I_d),\quad Z\perp X.
```

Take $`k\gt 0`$ and $`\sigma\gt 0`$, and write $`K=k^2`$. The price of writing a clearer signal competes with the cost of decoding it. We report loss per coordinate throughout.

```math
J(T,h)=\frac{1}{d}\mathbb E\left[K\|S-X\|^2+\|S-h(Y)\|^2\right].
```

Imagine rounding to multiples of six. For most noise draws, Bob can see which multiple Alice used. At a midpoint he might confuse two distant values. A small slope within each rounding cell saves Alice some movement while making Bob’s job harder. That tradeoff explains why we start with discrete particles and then test local slopes.

## From a pair of rules to a distribution

Let $`P`$ be the law of $`X`$ and $`Q`$ the law of $`S`$. Squared error makes Bob’s problem an orthogonal projection. Set $`h_Q(y)=\mathbb E[S\mid Y=y]`$. Expanding the square gives

```math
\mathbb E\|S-h(Y)\|^2
=\underbrace{\mathbb E\|S-h_Q(Y)\|^2}_{M(Q)}
+\mathbb E\|h_Q(Y)-h(Y)\|^2 .
```

The cross term vanishes because the residual has conditional mean zero. For $`T(x)=ax`$ with $`a\ne0`$, dividing Bob’s estimate by $`a`$ would target the original state. The quantity Bob needs to cancel is $`S`$ itself.

For a fixed $`Q`$ with finite second moment, all senders inducing it give Bob the same joint law of $`(S,Y)`$. Alice can therefore minimize movement separately. The Gaussian source has a density, so quadratic optimal transport attains the minimum by a map. This gives the reduction in [Wu and Verdú](https://www.stat.yale.edu/~yw562/reprints/wasswitz.cdc11.pdf) and the measure formulation in [Zhu](https://arxiv.org/abs/2609.18992).

```math
\inf_{T,h}J=\frac1d\inf_Q\left[K W_2^2(P,Q)+M(Q)\right].
```

Bob’s exact rule follows from the Gaussian likelihood.

```math
h_Q(y)=\frac{\int s\,e^{-\|y-s\|^2/2}\,dQ(s)}
{\int e^{-\|y-s\|^2/2}\,dQ(s)} .
```

The two terms pull in different directions. Mixing two transport plans gives convexity of the transport cost in $`Q`$. For a fixed decoder its risk is linear in $`Q`$, so the infimum over decoders is concave. The sum has no automatic convexity guarantee. Restricting the sender to scalar gains can already give two separate local minima. The projection identity also gives a way to check the decoder. Any error in Bob’s posterior adds exactly the squared discrepancy above.

![Controller search from Alice’s input to Bob’s estimate](figures/flow.svg)

## One dimension

For ordered sites $`s_i`$ with masses $`p_i`$, Alice uses $`T=F_Q^{-1}\circ F_P`$. Equivalently the cut $`t_i`$ satisfies $`F_P(t_i)=\sum_{j\le i}p_j`$. Sorting solves the transport problem exactly, even when a whole interval moves to one site. We optimize cuts directly so every valid iterate already gives a sender.

Let $`R(s)=\mathbb E_Z[(s-h_Q(s+Z))^2]`$ with the current decoder frozen. Bob is optimal at the current law. A first-order change in his rule contributes zero by the projection identity. For distinct sites with positive masses, differentiating the finite Gaussian mixture at fixed cuts gives the transport gradient

```math
\frac{1}{p_i}\frac{\partial J(T,h_Q)}{\partial s_i}
=2K(s_i-\mathbb E[X\mid t_{i-1}\lt X\lt t_i])+R'(s_i).
```

Here $`d=1`$ and the derivative refers to a single site on the full line. The code stores only the positive half and uses reflection symmetry. The pinned origin stays fixed. The mass division is the Wasserstein scaling. Moving a site by $`\delta`$ costs $`p_i\delta^2`$ in squared transport distance. Moving a cut changes the two masses instead. For $`k\gt 0`$, an interior stationary cut makes the adjacent actions equally expensive at that input.

```math
t_i=\frac{s_i+s_{i+1}}2+\frac{R(s_{i+1})-R(s_i)}{2K(s_{i+1}-s_i)} .
```

```text
For each odd start (central site or central jump)
    Relax the sites and cuts, recomputing Bob after each trial.
    Test removing a whole group and adding a distant group.
    Use the remaining budget to split cells and redistribute sites.
Keep the lower-cost atomic law.
Try a slope within each cell and a separate compressed affine fit.
Recompute Bob for each exported map and compare with the linear pair.
```

The [full search](scalar.md) specifies the preconditioner, splitting priorities, acceptance checks and stopping rules. The [ablation](ablation.md) separates the effects of changing the law and changing its representation. [Zhu’s finite levels](https://arxiv.org/pdf/2609.18992v2#page=46) are a close antecedent. [Astra and Zhang](https://github.com/kzhang66/kzhang66.github.io/tree/master/assets/Witsenhausen-Counterexample) solve for smooth branches and switches directly. Our atomic search infers groups first. The affine exports share the local approximation idea.

### Build a three-letter controller

Run the Python blocks in this guide **in order**, in one Python session from the repository root after [setup](README.md#reproduce). They call the actual implementation. They fit the small classical example and read the larger saved policies without overwriting the results.

Start with three letters at −6, 0 and 6. Alice sends zero for inputs between −3 and 3. She sends the corresponding outer letter elsewhere. A cut is in **input** units. Moving a cut changes how often an output is used.

```python
import json
from pathlib import Path
import numpy as np
from particles.scalar.model import Law, Model, initial, posterior

model = Model(k=0.2, sigma=5.0)
toy = Law(s=np.array([0., 6.]), cuts=np.array([3.]), center=True)
assert toy.valid() and toy.count == 3
inputs = np.array([-7., -2., 0., 1., 4.])
np.testing.assert_array_equal(toy.encode(inputs), [-6., 0., 0., 0., 6.])
```

[`Law`](../particles/scalar/model.py) stores the nonnegative half. The flag `center=True` pins the first site to zero. With `center=False` the first positive site has a distinct negative partner and the map jumps across zero. Values exactly at cuts have probability zero under a Gaussian source.

| Object | Shape for `n` stored sites | Interpretation |
|---|---|---|
| `law.s` | `(n,)` | Ordered output levels |
| `law.cuts` | `(n-1,)` | Positive input boundaries |
| `energy.mass` | `(n,)` | Probabilities of the positive input intervals, summing to 0.5 |
| `energy.mean` | `(n,)` | Conditional input means in those intervals |
| `energy.risk` | `(n,)` | Expected estimation loss at each level with Bob fixed |
| `energy.slope`, `energy.curvature` | `(n,)` each | First and second derivatives of that loss with respect to the transmitted value |

### Compute weights and Bob’s rule

For an input cell with edges $`l,u`$, standard normal density $`\phi`$ and cumulative distribution $`\Phi`$, the two quantities returned by `model.moments` are

```math
w=\Phi(u/\sigma)-\Phi(l/\sigma),\qquad
m=\int_l^u x\,dP(x)=\sigma[\phi(l/\sigma)-\phi(u/\sigma)].
```

The mean is `m / w`. The implementation takes differences of upper tails on the positive side to retain accuracy for remote cells.

```python
w, m = model.moments(toy.cuts)
np.testing.assert_allclose(w.sum(), 0.5)
levels = np.array([-6., 0., 6.])
probability = np.array([w[1], 2*w[0], w[1]])
print(probability.round(6))  # [0.274253 0.451494 0.274253]

y = np.array([-3., 0., 3., 6.])
likelihood = np.exp(-0.5 * (y[:, None] - levels[None, :])**2)
joint = likelihood * probability
h = joint @ levels / joint.sum(axis=1)
np.testing.assert_allclose(h, posterior(y, toy.s, w), atol=1e-12)
print(h.round(5))  # [-2.26735  0.       2.26735  6.     ]
```

At observation 3 the letters 0 and 6 have equal likelihood. Zero has higher prior probability, so Bob’s estimate is below 3. The small contribution from −6 is included too. This explains why Bob’s estimate depends on Alice’s cuts even when the signal levels stay fixed.

### Recover the objective from the arrays

[`energy.evaluate`](../particles/scalar/energy.py) updates Bob and integrates his error. Below 48 stored sites it evaluates the finite mixture directly. Larger systems use interpolated Gaussian kernels and convolution. The independent check sums the original mixture in batches.

```python
from particles.scalar.energy import evaluate as atomic_energy, check

e = atomic_energy(model, toy)
movement = model.K * (model.sigma**2 + 2 * (w * toy.s - 2*m) @ toy.s)
estimation = 2 * w @ e.risk
np.testing.assert_allclose(movement + estimation, e.cost, atol=1e-12)
np.testing.assert_allclose(e.cost, check(model, toy)["cost"], atol=1e-10)
print(f"J = {e.cost:.9f}")  # 0.242808933
```

Expand the movement square. The source contributes $`\sigma^2`$, the signal contributes $`2\sum_i w_i s_i^2`$, and the cross term contributes $`-4\sum_i m_i s_i`$. The factors of two come from reflection. Zero has two input halves but appears just once in the output alphabet.

### Check the gradient and take one step

[`Energy.gradient`](../particles/scalar/energy.py) returns mass-scaled site derivatives and cut residuals. [`metric`](../particles/scalar/move.py) converts them to the gradient used by the optimizer. In this example the slots contain the pinned site, the cut and the outer site, in that order.

```python
from particles.scalar.move import metric, relax

g, diagonal, off_diagonal = metric(model, toy, e)
assert g.shape == (3,) and off_diagonal.shape == (2,)
assert g[0] == 0.0

def objective(cut, site):
    candidate = Law(np.array([0., site]), np.array([cut]), True)
    return atomic_energy(model, candidate).cost

eps = 1e-5
numeric = np.array([
    objective(3+eps, 6) - objective(3-eps, 6),
    objective(3, 6+eps) - objective(3, 6-eps),
]) / (2*eps)
np.testing.assert_allclose(numeric, 2*g[1:], atol=1e-8, rtol=1e-6)
```

The numerical derivative changes both halves of the law. The optimizer drops the common reflection factor from its gradient and approximate Hessian. This is why the check multiplies by two. Each call to `objective` recomputes Bob, so the comparison checks the frozen-decoder derivative against the reoptimized objective.

```python
moved, after = relax(model, toy, steps=1)
assert moved.valid() and after.cost < e.cost
print(moved.cuts.round(5), moved.s.round(5))
print(f"{e.cost:.9f} -> {after.cost:.9f}")
# [3.01218] [0.      6.05582]
# 0.242808933 -> 0.238991524
```

The first step changes both the outer letter and its switch. Inside [`relax`](../particles/scalar/move.py) the solver follows four steps.

1. Interleave sites and cuts. A cut directly interacts with its two neighbors in the frozen quadratic approximation. The resulting matrix has only three populated diagonals.
2. Scale by the diagonal and solve a damped banded system. Increase damping if the factorization fails. The fallback uses just the diagonal.
3. Use up to six previous step and gradient differences to correct the direction. Each support change starts a fresh call with an empty history.
4. Try the full step. Halve it if ordering, tail limits or the sufficient-decrease condition fail. Every valid trial recomputes Bob. The log records the halvings and the stopping reason.

The matrix couples the two updates. The sign of the cut derivative alone does not determine which way an accepted cut moves.

### Change the number of particles

![Examples from the recorded first merge and first split, showing the signal levels before and after](figures/merge-split.png)

With site motion alone, a crowded alphabet can settle near a poor stationary point. Reproduce the first merge in the [classical demo](../runs/logs/demo.log).

```python
from particles.scalar.adapt import merges, solve, split

start = initial(model, center=True, crowded=True)
start_energy = atomic_energy(model, start)
offers = [
    (atomic_energy(model, trial).cost, trial, details)
    for trial, details in merges(start, start_energy)
]
price, merged, details = min(offers, key=lambda offer: offer[0])
assert price < start_energy.cost
print(start.count, merged.count, details)
# 31 25 {'left': 2, 'right': 2, 'start': 0}
```

The first two stored groups have two sites each. They collapse to the pinned origin. Removing three positive-half slots removes six full-line sites. Away from zero the replacement is the mass-weighted average. The merge scan chooses by recomputed cost, so the shortest gap need not win.

| Log event | What changes | Decision |
|---|---|---|
| `MERGE` | Replace two adjacent groups by one site | Score each proposal and choose the largest sufficient reduction |
| `TAIL` | Try a distant letter for unusually large inputs | Scan gaps in half-unit steps with a tail guard |
| `SPLIT` | Add nearby levels within selected cells | Halve the batch until a valid improving trial is found or the batch reaches zero |
| `REBALANCE` | Reallocate a fixed number of levels across groups | Keep outer group cuts and accept sufficient improvement |
| `MOVE` | Change sites and cuts at fixed count | Apply the line search above |

Let $`\alpha_i`$ be the local slope predicted by frozen risk curvature. The [high-resolution calculation](scalar.md) gives the cell priority as the integral of $`(p_X\alpha_i)^{1/3}`$ over that cell. A Gaussian density raised to power one third is proportional to a Gaussian density with standard deviation $`\sqrt{3}\sigma`$. This permits an inverse-CDF split without a numerical integral over each interval.

```python
proposal = split(model, moved, after, number=1)
assert proposal.valid() and proposal.count == moved.count + 2
print("trial cost", atomic_energy(model, proposal).cost)
```

This scores a proposal. The acceptance logic belongs to [`solve`](../particles/scalar/adapt.py). The same distinction applies to the five vector split displacements below.

### Replay both starting configurations

```python
from collections import Counter

fits = [
    solve(model, half=96, center=center, trace=True, tail_budget=6)
    for center in (True, False)
]
for law, energy, history in fits:
    print(law.count, round(energy.cost, 10),
          Counter(row["operation"] for row in history))
law, energy, history = min(fits, key=lambda result: result[1].cost)
assert law.count == 191
np.testing.assert_allclose(energy.cost, 0.166924971575, atol=1e-10)
```

The demo uses 96 stored sites and caps accepted tail insertions at six. The central start ends with 191 levels and the jump start with 192. The central start wins. Its recorded trace has one initialization, five merges, 289 moves, three tail insertions, eight split batches and one redistribution. Floating-point comparisons near convergence can change the trace length.

For large budgets use `trace=False` and pass `progress=Progress(every=10)` from [`particles.records.progress`](../particles/records/progress.py). This prints each structural change and every tenth accepted move without retaining a full copy of each array.

### Replace flat letters with short lines

The first export keeps the sites flat. The second keeps the cuts and tilts the output inside each cell. The third starts again from the atomic law, merges neighboring regressions and refines the remaining cuts.

```python
from particles.scalar.compress import agglomerate
from particles.scalar.export import tangent
from particles.scalar.quadrature import ScalarPair, evaluate as score_table

exports = {
    "atomic": law.spec(),
    "tangent": tangent(model, law, energy),
    "compressed": agglomerate(model, law, budget=32, affine=True, sweeps=6),
}
for label, spec in exports.items():
    result, _ = score_table(spec, model.k, model.sigma)
    print(label, len(spec["slopes"]), f"{result['cost']:.12f}")
# atomic     96  0.166924971575
# tangent    96  0.166922310200
# compressed 32  0.166922310202
```

The two sloped costs differ by roughly $`3\times10^{-12}`$, comparable to the grid diagnostic here. The small affine table captures most of the benefit of the dense one.

[`agglomerate`](../particles/scalar/compress.py) maintains a heap of adjacent merges. Each block stores weighted means and centered second moments. Neighboring blocks can be joined without visiting every source sample. The merge penalty is a weighted regression error. After compression, up to six alternating sweeps move shared cuts when the two neighboring regressions improve. The final score comes from a new posterior because the regression proxy ignores Bob’s response.

### Load the larger 143-piece controller

The larger classical export uses 18,000 nonnegative training sites and 35,999 distinct levels. Compression retains 72 stored pieces, including one through the origin. Reflection gives 143 pieces. The [five-case driver](../scripts/controllers.py) checks every coefficient against the archived export before scoring.

```python
file = Path("runs/precision/k0.20-from35999-n72/refined-affine.json")
record = json.loads(file.read_text())
pair = ScalarPair(record["controller"], record["setting"]["sigma"])
x = np.array([-4., 0., 4.])
z = np.array([0.2, -0.4, 0.1])
s = pair.send(x)
estimate = pair.decode(s + z)
print(np.column_stack([x, s, s + z, estimate, s - estimate]).round(4))
```

Each row gives the original state, signal, observation, estimate and final residual. Three illustrative inputs cannot establish a cost. [`ScalarPair`](../particles/scalar/quadrature.py) uses Gaussian quadrature over the affine pieces to compute the posterior. The [precision report](results.md#scalar-precision) describes the two-grid check.

## Small vectors

In two or three dimensions a free site can own a power cell. Its score at $`x`$ is $`K\|x-s_i\|^2+r_i`$. For fixed sites, one can solve for offsets that realize prescribed positive masses. With variable masses the frozen-decoder choice $`r_i=R(s_i)`$ represents the risk of each action. An active cell wall lies on the hyperplane where the two scores tie and neither exceeds any other score. The [free-site experiment](vector.md) estimates cell moments and moves the sites and offsets. Integrating over many small cells becomes expensive.

The [larger sweep](../particles/vector/benchmark.py) ties many sites together. Let $`q(x)`$ be the closest lattice point. Use

```math
T(x)=c q(x)+\beta(x-q(x)),\qquad 0\le\beta\le c.
```

There is an exact transport reason for this choice. Away from ties this map is the gradient of the convex function

```math
\psi(x)=\tfrac12\beta\|x\|^2
+(c-\beta)\max_{q\in\Lambda}\{\langle q,x\rangle-\tfrac12\|q\|^2\}.
```

The maximizer minimizes squared distance. Thus the sender implements optimal transport to **its own induced law**. Searching only over lattice shape, spacing and two coefficients restricts which laws we can reach. We use a triangular lattice in 2D, checkerboards in 3D–5D and $`E_8`$ in 8D.

Bob starts with a tractable approximation $`h_0`$. Fit $`v=\mathbb E\|X-q(X)\|^2/d`$ and approximate the center prior by a discrete Gaussian with variance parameter $`V=\sigma^2+v`$. Within a cell use mean $`gq`$ and covariance $`rI_d`$, where $`g=c-\beta v/V`$ and $`r=\beta^2v\sigma^2/V`$. Conditioning this model gives

```math
h_0(y)=\frac{g\,\mathbb E_{\rm model}[q\mid y]+r y}{1+r}.
```

The model assigns each center a posterior weight given by

```math
\Pr_{\rm model}(q\mid y)\propto
\exp\left(-\frac{\|q\|^2}{2V}-\frac{\|y-gq\|^2}{2(1+r)}\right).
```

The implementation truncates the lattice sums. The [lattice derivation](lattices.md) explains parity and shifts. We fit two more coefficients by weighted least squares on separate calibration draws, $`h(y)=B h_0(y)+C y`$. This step leaves Alice’s map unchanged. Validation chooses between the two decoders and can reject both in favor of a linear pair.

### Inspect a vector split

The [free-site search](../particles/vector/free.py) and the [shared lattice search](../particles/vector/benchmark.py) use different parameters. The former has one location and offset per site. The latter uses a few numbers describing the whole tessellation. A lattice fit is a separate experiment, not the next iteration after the free-site split.

For a finite alphabet the implementation divides the assignment cost by $`K`$. The stored offsets therefore have the units of squared distance. A smaller offset makes the site more attractive. The decoder takes a soft average over all sites using the **training** prior probabilities.

```python
from particles.vector.free import assign, decode

path = json.loads(Path("runs/vector/path2.json").read_text())["history"]
parent, children = path[-2:]
for state in (parent, children):
    points = np.asarray(state["sites"])
    offsets = np.asarray(state["offsets"])
    priors = np.asarray(state["priors"])
    samples = np.array([[-1., 0.], [1., 0.], [5., 2.]])
    ids = assign(samples, points, offsets)
    sent = points[ids]
    observed = sent + np.array([[0.3, 0.1], [-0.4, 0.2], [0.1, -0.1]])
    estimates = decode(observed, points, priors)
    print(state["operation"], len(points), ids, round(state["cost"], 8))
    assert estimates.shape == samples.shape
assert children["cost"] < parent["cost"]
```

To propose a split, group the source samples by their current assignments. In each cell subtract its empirical mean, build the unnormalized scatter matrix and compute its largest eigenvalue. The largest of those eigenvalues identifies a cell and the corresponding eigenvector gives a direction. **Unnormalized** matters. A populous cell can be worth splitting even when another has larger conditional variance.

The [path log](../runs/logs/paths.log) reports five offsets along this direction. For each candidate the algorithm reassigns all inputs, estimates the new masses and recomputes Bob. In the recorded 2D run the winning displacement is 0.0625 on each side of the old site. The child separation is 0.125. The pilot keeps at most one extra site. See the [split argument](vector.md#why-splitting-can-help-even-at-a-stationary-codebook) for why the finite alphabet has room to improve.

### Read the triangular controller directly

![Mesh of both sender coordinates and both decoder coordinates](figures/mesh.png)

The [interactive version](mesh.html) rotates all four surfaces together. The two left plots give the components of one map $`T:\mathbb R^2\to\mathbb R^2`$. The input axes on the right are observations. Compare two points on either side of the first cell wall.

```python
from particles.vector.benchmark import make_policy

fit2 = json.loads(Path("runs/regimes/d2/01/result.json").read_text())
policy = make_policy(fit2["policy"])
assert fit2["choice"] == "raw"    # use the original model decoder
x2 = np.array([[3.4, 0.], [3.5, 0.], [3., 5.]])
q = policy.centers(x2)
s2 = policy.send(x2)
np.testing.assert_allclose(s2, policy.gain*q + policy.slope*(x2-q))
print(q.round(3))
print(s2.round(3))
print(policy.decode(x2).round(3))  # same coordinates, now interpreted as observations
```

| Coordinates | Nearest center | Alice’s signal | Bob’s estimate if these coordinates are the observation |
|---|---|---|---|
| (3.4, 0) | (0, 0) | (0.115, 0) | (1.632, 0) |
| (3.5, 0) | (6.95, 0) | (6.805, 0) | (2.624, 0) |
| (3, 5) | (3.475, 6.019) | (3.445, 5.960) | (3.446, 5.967) |

Along the first axis the switch occurs at $`6.95/2=3.475`$. Moving the input only 0.1 across this wall changes the first signal coordinate by about 6.69. Bob averages plausible centers near the transition. The last column evaluates Bob at the **first** column to compare the functions on a common grid. To simulate a trial, add noise to the third column before calling Bob.

Inside [`closest`](../particles/vector/structured.py) the triangular lattice is represented as a rectangular grid with an even-sum constraint. Round in the two scaled coordinates. If the resulting integers have odd sum, change one coordinate by one grid unit. Choose the coordinate with the smallest increase in squared distance. This avoids searching a list of lattice points.

```python
unit, shifts, parity = policy.geometry
assert parity and len(shifts) == 1
integer_centers = np.rint(q / unit).astype(int)
assert np.all(integer_centers.sum(axis=1) % 2 == 0)
print(unit.round(4))  # [3.475  6.0189]
```

Bob must sum probabilities over both parity states. If a partial sum carries even and odd weights $`(E,O)`$ and the next coordinate contributes $`(e,o)`$, the combined weights are $`(Ee+Oo,Eo+Oe)`$. Applying this identity twice, once from each end, gives the prefix and suffix products needed for the individual coordinate means. The [lattice notes](lattices.md) derive the Gaussian approximation and discuss the truncation radius.

### Trace the 15 lattice trials

Each search row contains spacing, center gain, within-cell slope and training cost. Look for the best trial *so far*. Some later trials cost more because the optimizer deliberately probes both directions.

```python
trials = np.asarray(fit2["search"])
spacing, gain, beta, train_cost = trials.T
best_so_far = np.minimum.accumulate(train_cost)
winner = int(np.argmin(train_cost))
print(winner + 1, trials[winner].round(6))
assert winner == 3 and len(trials) == 15
np.testing.assert_allclose(
    [policy.spacing, policy.gain, policy.slope], trials[winner, :3]
)
```

The first seven trials vary spacing. At the winning spacing the solver reuses the same nearest centers for four local perturbations and then four finer perturbations. This reuse is valid because changing gain or slope does not change the nearest input center. Each trial must still recompute the signal, observation and decoded estimate.

### Fit Bob and inspect selection

The [benchmark driver](../particles/vector/benchmark.py) fits Alice’s parameters on 4,096 training pairs. The next 8,192 pairs fit the two coefficients multiplying the initial estimate and the observation. Here we replay the calibration using the same seed and verify the saved coefficients.

```python
from particles.vector.benchmark import sample, signals, refit

calibration = sample(2, fit2["sigma"], fit2["k"], 13, fit2["seed"] + 1)
values = signals(policy, calibration)
source, signal, observation, initial_estimate, weights = values
assert source.shape == (8192, 2) and weights.shape == (8192,)
np.testing.assert_allclose(refit(values), fit2["bob"], atol=1e-10)

validation = fit2["validation"]
candidate = min(validation, key=lambda name: validation[name]["mean"][2])
v = validation[candidate]
selected = candidate if v["mean"][2] + 2*v["se"] < fit2["linear"]["cost"] else "linear"
assert selected == fit2["choice"] == "raw"
```

The noise sampler sometimes widens its proposal to see more confusable observations. `weights` is the Gaussian density ratio. Regression multiplies each design row and response by the square root of that ratio. The movement term depends only on the source, so it needs no noise weight. The selection rule compares validation estimates before opening the test results. Its two-standard-error allowance is a heuristic for deciding whether to switch away from linear.

### What integration SE measures

**Integration standard error** is the estimated standard deviation of our numerical average if we repeated the integration with fresh randomized point sets, keeping both controllers fixed. Each scramble gives a complete estimate $`J_r`$ of the same expected cost. With $`R`$ independent scrambles, we report

```math
\bar J=\frac{1}{R}\sum_{r=1}^{R}J_r,\qquad
\widehat{\mathrm{SE}}(\bar J)=
\sqrt{\frac{\sum_{r=1}^{R}(J_r-\bar J)^2}{R(R-1)}}.
```

Within a Sobol scramble the points are deliberately spread out and dependent. The independent units in this formula are the **eight scramble averages**. Treating every Sobol point as an independent observation would give a different error estimate.

```python
test = fit2["test"]
parts = np.asarray(test[fit2["choice"]]["samples"])
move_cost, estimation_cost, totals = parts.T
np.testing.assert_allclose(move_cost + estimation_cost, totals)
R = len(totals)
mean = totals.mean()
integration_se = totals.std(ddof=1) / np.sqrt(R)
np.testing.assert_allclose([mean, integration_se], [test["cost"], test["se"]])
print(totals.round(6))
print(f"Mean {mean:.6f}   integration SE {integration_se:.6f}")
# [0.153006 0.152429 0.151939 0.151441 0.151184 0.152138 0.151020 0.152137]
# Mean 0.151912   integration SE 0.000236
```

For intuition, a new integration can easily change the fourth decimal of this estimate. A standard error is neither a deterministic tolerance nor a bound on $`J-J^\star`$. The latter asks how much a different controller could improve. Training variability, numerical bias and the gap to an unknown optimum require separate checks. The [independent integrations](results.md#checking-the-vector-costs) compare three numerical procedures for each of ten frozen pairs.

To compare two decoders evaluated on the same draws, take the difference **within** each scramble before computing the standard error. This preserves their correlation.

```python
raw = np.asarray(test["raw"]["samples"])[:, 2]
refitted = np.asarray(test["refit"]["samples"])[:, 2]
delta = raw - refitted
np.testing.assert_allclose(
    [delta.mean(), delta.std(ddof=1)/np.sqrt(len(delta))],
    [test["refit_gain"], test["paired_se"]],
)
```

A positive gain favors calibration. Even if the test ordering differs from the validation ordering, we report the policy already selected. Choosing again on the test set would make the comparison optimistic.

## Large vectors

The 16D code uses a union of shifted checkerboards. A shared binary index couples two 8D halves. Conditional on the index, the nearest-center calculation separates and posterior weights factor. Retaining the shared alternatives permits joint inference. [Hierarchy experiments](hierarchy.md) measure the loss from greedy pruning.

For larger $`d`$, fit a menu of blocks. If block $`m`$ costs $`C_m`$ per coordinate, $`n_m`$ copies contribute $`m n_m C_m/d`$. Independence makes each block’s decoder valid without seeing the others. Optimizing the partition takes a short dynamic program.

```math
D(0)=0,\qquad D(j)=\min_{m\in\mathcal B,\ m\le j}\{D(j-m)+m U_m\}.
```

Here $`\mathcal B\subseteq\{1,2,3,4,5,8,16\}`$ contains the available widths, including one. For widths above one, $`U_m`$ is the validation mean plus two estimated integration standard errors for the chosen vector rule. Width one has the analytic linear cost and, if supplied, the scalar atomic score plus its numerical error estimate. This allowance is a selection heuristic. The recursion is exact for these input prices, with no guarantee for all joint controllers.

```text
Fit each supported block width up to min(d,16).
    Try seven spacings, then two rounds of gain and slope adjustments.
    Calibrate Bob on independent samples.
    Choose the decoder by validation mean and compare its adjusted price to linear.
Include the linear option and any supplied scalar law at width one.
Fill D from 1 to d. Backtrack to recover the blocks.
Apply each stored sender and decoder to its own coordinates.
Use fresh integration draws or combine frozen held-out block estimates.
```

The [implementation](../particles/vector/compose.py) supports arbitrary integer $`d\ge2`$. This example reconstructs the mixed 16D controller from the saved runs. Run it from the repository root.

```python
import numpy as np
from particles.vector.compose import Team, archived, scalar_record

i = 19  # k = 0.2, sigma = 2
team = Team(16, 0.2, 2, archived(i), scalar_record(i))
assert team.blocks == [1, 5, 5, 5]
rng = np.random.default_rng(42)
x = 2 * rng.normal(size=(1024, 16))
s = team.send(x)
estimate = team.decode(s + rng.normal(size=s.shape))
```

For a fresh fit, use `particles.vector.compose.train(d, k, sigma)`. Supply a matching `scalar=` record to enable the additional atomic option. Repetition alone preserves expected cost per coordinate. It provides a scalable upper bound and leaves the gains from genuinely larger joint codes open.

### Verify the block choice

The menu in [`compose.py`](../particles/vector/compose.py) prices each block using validation results. Multiplication by the width converts a per-coordinate cost into the total contribution. To see why this matters, compare the case above with the same menu after removing the atomic option.

```python
from particles.vector.compose import estimate, partition, validation_prices

records = archived(i)
scalar = scalar_record(i)
baseline = Team(16, 0.2, 2, records)
prices = validation_prices(records, baseline.linear)
assert sorted(partition(prices, 16)) == baseline.blocks == [2, 4, 5, 5]
assert team.blocks == [1, 5, 5, 5]
for candidate_team in [baseline, team]:
    row = estimate(candidate_team, records, scalar)
    print(row["blocks"], round(row["cost"], 6))
# [2, 4, 5, 5] 0.111696
# [1, 5, 5, 5] 0.110664
```

The estimate uses the held-out samples for each chosen width. Three copies of one fitted 5D block share the same numerical estimate, so repetition does not create three independent measurements. The [paired simulation](results.md#choosing-blocks-by-validation-cost) evaluates the assembled rules directly on fresh 16D Gaussian vectors.

The [blind refit experiment](blind.md) learns the controller without calling the benchmark solver. The following formulas are used for comparison after fitting.

## Linear optimality

If $`S=aX`$, Gaussian conditioning gives $`h(Y)=bY`$ with $`b=v/(1+v)`$ and $`v=a^2\sigma^2`$. The per-coordinate cost and the stationary equation are

```math
L(a)=K\sigma^2(1-a)^2+\frac{v}{1+v},\qquad
K(a-1)+\frac{a}{(1+v)^2}=0.
```

To derive the stationary equation, differentiate $`L`$ with respect to $`a`$ and divide by $`2\sigma^2`$. At $`a=0`$ the derivative is negative and at $`a=1`$ it is positive. Every stationary gain lies strictly between the two.

A general matrix sender cannot improve on $`\min_a L(a)`$ in this isotropic model. Its estimation error depends only on its singular values. For those values the trace is largest when the sender is positive semidefinite, minimizing movement. The resulting cost is the average of the scalar costs along the eigenvectors. A constant offset adds movement and can be subtracted by Bob.

The [linear solver](../particles/regimes.py) brackets all stationary gains in $`(0,1)`$ by splitting where $`1+\sigma^2a^2(4a-3)=0`$. This matters at $`(k,\sigma)=(0.2,5)`$, where gains near $`0.04174`$ and $`0.95826`$ both cost $`0.96`$. Choosing just one initial gain could select a poor local minimum elsewhere.

[Lu and Li, Theorem 1](https://arxiv.org/pdf/2610.25853v2#page=3) give the scalar threshold. For $`\sigma\le 1/2`$ set $`k_*=0`$. Otherwise take the unique $`q\in(0,1)`$ satisfying

```math
\sigma^2q(2-q)(1+q)^2=1,\qquad k_*=(2-q)\sqrt{1-q^2}.
```

Linear control is globally optimal for $`k\ge k_*`$. Below the curve the scalar theorem gives strict improvement by a nonlinear rule. Applying that rule independently in every coordinate proves the same strict comparison with linear control for any finite $`d`$.

### Why the sufficient condition extends to independent coordinates

Here is a dimension-independent calculation for the Gaussian model above. Take any stationary linear pair and any competing signal $`S=aX+e(X)`$ of finite energy. With Bob fixed at $`bY`$, expanding the two squares cancels the cross term by stationarity. Allowing Bob to reoptimize subtracts the projection error. Thus

```math
d\,[J(T,h_Q)-L(a)]
=\left[K+(1-b)^2\right]\mathbb E\|e\|^2
-\mathbb E\|\mathbb E[S\mid Y]-bY\|^2 .
```

We only need an upper bound on how much Bob can gain. Compare the actual joint law of $`(X,Y)`$ with the reference law of $`(X,aX+Z)`$. Their relative entropy is $`\mathbb E\|e\|^2/2`$ by conditioning on $`X`$. Under the reference, $`X`$ given $`Y=y`$ is Gaussian with mean $`\ell y`$ and covariance $`V I_d`$, where $`\ell=a\sigma^2/(1+v)`$ and $`V=\sigma^2/(1+v)`$. Conditioning the entropy in the opposite order, dropping the nonnegative output divergence and retaining the conditional mean shift gives

```math
\mathbb E\|\mathbb E[X\mid Y]-\ell Y\|^2\le V\mathbb E\|e\|^2 .
```

For the mean-shift step, insert a Gaussian with the actual conditional mean and the reference covariance into the log density ratio. The remaining divergence to this shifted Gaussian is nonnegative. Now $`a\ell=b`$. Decompose Bob’s correction into $`\mathbb E[e\mid Y]+a(\mathbb E[X\mid Y]-\ell Y)`$. The triangle inequality in $`L^2`$ and contraction of conditional expectation give

```math
d\,[J(T,h_Q)-L(a)]
\ge \left[K+(1-b)^2-(1+\sqrt b)^2\right]\mathbb E\|e\|^2 .
```

To see the threshold directly, put $`r=\sqrt b`$. Stationarity gives $`K=a(1-b)^2/(1-a)`$. The bracket is nonnegative exactly when $`a\ge 2r-r^2`$, or $`\sigma^2(1-r^2)(2-r)^2\le1`$. For $`\sigma\le1/2`$ this holds for every positive stationary gain. Otherwise equality gives $`q=1-r`$ and the critical price above. The stationary gain at equality is $`1-q^2`$. As $`a`$ increases from there to one, $`r`$ increases and the stationary price varies continuously to infinity. Every higher price therefore has a stationary pair satisfying the bound. This proves sufficiency for finite isotropic vectors. At equality this estimate alone leaves uniqueness undecided.

### Three different meanings of recovery

1. **Local affine export.** Fit many short lines to the scalar particles. Their combined sender can approach a global line. Check its actual root mean square distance to $`aX`$.
2. **Decoder calibration.** The vector regression changes only Bob. It cannot turn a nonlinear Alice into a linear Alice.
3. **Explicit linear branch.** The selector can choose the analytic pair. As a separate check, start with $`b=P_S/(1+P_S)`$ using the measured signal power per coordinate. Alternate $`a=K/[K+(1-b)^2]`$ and $`b=a^2\sigma^2/(1+a^2\sigma^2)`$. This diagnostic restricts both rules to be linear and can have multiple fixed points. It does not consult the critical curve.

The [original recovery experiment](results.md#linear-recovery) measures all three. The [new experiment](blind.md) removes the explicit linear fallback and tests the local affine fit separately.

### Check the linear reference in code

```python
from particles.regimes import best_linear, threshold, alternating

reference = best_linear(0.2, 5.0)
print(np.round(reference["stationary"], 6))
np.testing.assert_allclose(reference["cost"], 0.96)
assert 1.98 < threshold(5.0) < 1.99
assert threshold(0.5) == 0.0

known = best_linear(2.0, 5.0)
diagnostic = alternating(2.0, 5.0, signal_power=25.0)
np.testing.assert_allclose(diagnostic["a"], known["a"], atol=1e-12)
```

At the classical price there are three stationary gains. The middle gain is a local maximum. The other two minimize the linear cost. At the higher price in the last example the restricted best responses reach the expected gain. This check imposes linearity on both rules. It tests a different mechanism from fitting a slope inside each cell.

## How to inspect a run

The short demo reoptimizes the classical case. The five-controller experiment uses much larger training budgets and compares exported tables. The path experiment follows the finite vector alphabets.

```sh
python scripts/experiments.py demo --every 1 --log tmp/demo.log
python scripts/experiments.py controllers --log tmp/controllers.log
python scripts/experiments.py paths --log tmp/paths.log
```

| If the log shows… | Check next |
|---|---|
| A large drop after `MERGE` | Compare movement and estimation. A worse first-stage cost can be worthwhile if Bob’s error drops more. |
| Many step halvings | Inspect the search direction, ordering constraints and decrease test in [`move.py`](../particles/scalar/move.py). |
| A rejected split | Compare the proposed batch with the next smaller one. The inclusion of a site must pay for the new estimation error. |
| A different cost after `RESCORE` | Check which sender was scored. Tilting the cells changes the posterior. |
| A linear fallback | Compare the validation mean plus its allowance to the analytic benchmark, then consult the threshold separately. |
| A small integration SE | Examine the independent cost check and the range of policies searched before drawing a conclusion about optimality. |

The [test for this walkthrough](../tests/test_walkthrough.py) executes the Python examples in reading order. See the [results](results.md) for the measured costs, the [scalar derivation](scalar.md) for the local approximation and the [comparison](comparison.md) for connections to other algorithms.
