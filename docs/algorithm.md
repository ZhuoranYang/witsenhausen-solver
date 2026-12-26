# Designing a signal that survives noise

[Guide](README.md) · [Results](results.md) · [Detailed scalar derivation](scalar.md) · [Comparison with Zhu and Zhang](comparison.md)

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

## Small vectors

In two or three dimensions a free site can own a power cell. Its score at $`x`$ is $`K\|x-s_i\|^2+r_i`$. For fixed sites, one can solve for offsets that realize prescribed positive masses. With variable masses the frozen-decoder choice $`r_i=R(s_i)`$ represents the risk of each action. An active cell wall lies on the hyperplane where the two scores tie and neither exceeds any other score. The [free-site experiment](vector.md) estimates cell moments and moves the sites and offsets. Integrating over many small cells becomes expensive.

The [larger sweep](../particles/benchmark.py) ties many sites together. Let $`q(x)`$ be the closest lattice point. Use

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

The [implementation](../particles/compose.py) supports arbitrary integer $`d\ge2`$. This example reconstructs the mixed 16D controller from the saved runs. Run it from the repository root.

```python
import numpy as np
from particles.compose import Team, archived, scalar_record

i = 19  # k = 0.2, sigma = 2
team = Team(16, 0.2, 2, archived(i), scalar_record(i))
assert team.blocks == [1, 5, 5, 5]
rng = np.random.default_rng(42)
x = 2 * rng.normal(size=(1024, 16))
s = team.send(x)
estimate = team.decode(s + rng.normal(size=s.shape))
```

For a fresh fit, use `particles.compose.train(d, k, sigma)`. Supply a matching `scalar=` record to enable the additional atomic option. Repetition alone preserves expected cost per coordinate. It provides a scalable upper bound and leaves the gains from genuinely larger joint codes open.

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

The [recovery experiment](results.md#linear-recovery) measures all three and records failures below the curve.
