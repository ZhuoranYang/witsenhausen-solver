# Can particles learn when to use a line?

[Home](README.md) · [207 direct and block comparisons](../runs/blind/README.md) · [Numerical CSV](../runs/blind/results.csv) · [Five refined controllers](../runs/refined/README.md)

**Yes in the ten scalar settings where a line is optimal.** Give each of up to 32 positive-side cells its own intercept and slope. Fit them to the control objective with a fresh posterior for Bob. Before any proposal to merge all cells, the fitted sender is within $`10^{-9}`$ RMS of the optimal line at all ten settings. This is an empirical observation. A nearly straight sender also appears at three settings where a nonlinear improvement is known to exist.

For vectors we test a different claim. A shared merge operation can erase the lattice and learn the gains of a linear pair. That operation explicitly allows a line. The experiment does **not** demonstrate that unmodified lattice learning alone recovers a straight line.

## What the fit knows

The [experiment](../particles/experiments/blind.py) reads only [the 23 price and scale pairs](../runs/blind/settings.csv). We fixed the search budgets, geometries and seeds to match the [earlier sweep](results.md). We know the previous results, so this is an ablation on familiar problems. The training routine receives neither an optimal gain, a reference cost nor a regime label. We retrained both the scalar particles and vector policies. The [report](../scripts/blind_report.py) computes the analytic benchmark after fitting.

The labels use [Lu and Li, Theorem 1](https://arxiv.org/pdf/2610.25853v2#page=3) for scalars. Our [finite-dimensional argument](algorithm.md#why-the-sufficient-condition-extends-to-independent-coordinates) extends the sufficient condition to isotropic Gaussian vectors with independent unit noise. Below the threshold, repeating a better scalar policy improves on every linear matrix policy in this model. There is no claim here about arbitrary covariances.

| Theorem label | Evaluations | Direct below / match / above linear | With block choice |
|---|---:|---:|---:|
| Linear globally optimal | 90 | 0 / 90 / 0 | 0 / 90 / 0 |
| Strict nonlinear improvement known | 117 | 78 / 36 / 3 | 89 / 28 / 0 |

In a [separate experiment using the exact linear solution](tails.md), a radial switch proves a strict saving for every one of the 28 matches in the last column. The table preserves the blind results.

![Both fits match linear in 90 of 90 linear-optimal cases. Where linear is suboptimal, direct fits beat it in 78 of 117 cases and block selection in 89 of 117.](../runs/blind/comparison.png)

“Match” means the per-coordinate costs agree within $`10^{-12}`$. The labels describe point estimates. Every direct vector improvement in this run exceeds 11 estimated integration standard errors. These errors measure randomized numerical integration for a fixed policy and give no guarantee of global optimality. The 32D and 64D direct policies use two and four copies of a 16D policy. They are separate evaluations of the same fit.

## Scalar experiment without a shared line

The [adaptive search](scalar.md) starts from both symmetry classes, uses at most 96 nonnegative sites and allows six distant insertions. We form atomic, tangent and compressed affine senders. Starting from the compressed fit, we also [optimize each cell independently](../particles/scalar/polish.py) while keeping the cuts fixed. “Independently” refers to the parameters. The shared posterior couples all the cells through the objective.

On a positive cell of mass $`m_j`$, mean $`\mu_j`$ and unnormalized central moment $`v_j`$, write

```math
F(x)=\frac{u_j}{\sqrt{m_j}}+
      \frac{v'_j}{\sqrt{v_j}}(x-\mu_j).
```

The two basis functions have unit norm on the cell and are orthogonal in the Gaussian measure. The coordinate scaling prevents a small tail cell from receiving a tiny update solely because it is rare. Reflect the fit oddly. The local optimizer can create small downward jumps. It produces feasible senders without imposing monotonicity or exact optimal transport after refitting.

Let $`h(y)=\mathbb E[F(X)\mid Y=y]`$ and define the risk with Bob frozen as

```math
R_h(s)=\int (s-h(y))^2\phi(y-s)\,dy.
```

The derivative of the minimized risk through the new Bob vanishes by conditional-mean orthogonality. Differentiate the Gaussian likelihood and the square to obtain

```math
R'_h(s)=\int \left[2(s-h(y))+(y-s)(s-h(y))^2\right]\phi(y-s)\,dy.
```

Project $`2k^2(F(x)-x)+R'_h(F(x))`$ onto the two basis functions of each cell. L-BFGS-B updates the coefficients. Every loss evaluation recomputes Bob. The fit uses ten Gauss–Legendre nodes per source panel and observation spacing 0.125. The local mean and slope may each change by at most one in their original units. We freeze cells with integrated mass below $`10^{-22}`$. A second integration scores the four candidates. The cheapest starts the shared merge step.

| k | σ | Linear optimal? | Best linear J | Local fit J before global merge | Sender RMS error |
|---:|---:|:---:|---:|---:|---:|
| 0.1 | 5 | No | 0.247518702310645 | 0.052319619096226 | 5.36 |
| 0.2 | 5 | No | 0.960000000000000 | 0.166922310198514 | 1.85 |
| 0.3 | 5 | No | 0.960900080431513 | 0.314845327246969 | 1.62 |
| 0.4 | 5 | No | 0.961187185540393 | 0.477670963453195 | 1.44 |
| 0.5 | 5 | No | 0.961315854358875 | 0.640991208756559 | 1.26 |
| 0.6 | 5 | No | 0.961384688564052 | 0.823319918432756 | 1.02 |
| 0.75 | 5 | No | 0.961440467907527 | 0.961531889054915 | 0.687 |
| 1 | 5 | No | 0.961483522331046 | 0.961483522331046 | 6.02e-09 |
| 1.5 | 5 | No | 0.961514101487189 | 0.961514101487189 | 9.58e-11 |
| 1.97 | 5 | No | 0.961524349628413 | 0.961524349628413 | 3.47e-11 |
| 1.980192395 (critical) | 5 | Yes | 0.961524494683354 | 0.961524494683354 | 2.26e-12 |
| 2 | 5 | Yes | 0.961524770253688 | 0.961524770253689 | 8.72e-10 |
| 3 | 5 | Yes | 0.961532380085335 | 0.961532380085335 | 3.98e-12 |
| 0.2 | 0.25 | Yes | 0.002403837603554 | 0.002403837603554 | 4.58e-11 |
| 0.2 | 0.5 | Yes | 0.009615247702537 | 0.009615247702537 | 1.29e-10 |
| 1 | 0.5 | Yes | 0.120833992706517 | 0.120833992706517 | 9.97e-10 |
| 0.2 | 1 | No | 0.038459340893242 | 0.038459011637049 | 0.0177 |
| 1.566440868 (critical) | 1 | Yes | 0.471662187944271 | 0.471662187944272 | 1.21e-10 |
| 2 | 1 | Yes | 0.483335970826070 | 0.483335970826070 | 3.31e-11 |
| 0.2 | 2 | No | 0.153810536697420 | 0.124888992211415 | 1.85 |
| 2 | 2 | Yes | 0.798363677323021 | 0.798363677323021 | 1.37e-10 |
| 0.2 | 10 | No | 0.990074809242578 | 0.170912327669914 | 1.86 |
| 2 | 10 | Yes | 0.990098769638472 | 0.990098769638472 | 8.37e-10 |

The error column measures $`\sqrt{\mathbb E[(F(X)-a_*X)^2]}`$. The evaluator computes it after optimization. The example at $`k=0.6,\sigma=5`$ illustrates a substantial nonlinear gain. The earlier tangent fit cost 0.910700413634327. Refitting the local lines reduced it to 0.823319918432756. A 24-node check with observation step 0.03125 agreed to within $`10^{-14}`$.

## A shared merge for scalar and vector policies

Begin with a fitted pair $`F,H`$. The [merge routine](../particles/merge.py) stores three numbers, initially $`(w,a,b)=(1,0,0)`$.

```math
S=w F(X)+aX,\qquad \widehat S=w H(Y)+bY.
```

In 1D we recompute the full posterior mean instead of interpolating Bob. In every dimension, estimate the current per-coordinate signal power $`P`$. Regress the signal on the observation with one shared coefficient $`c=P/(1+P)`$. With this trial decoder, minimizing the cost at each source point gives a trial sender slope. Refit Bob to that sender.

```math
a'=\frac{k^2}{k^2+(1-c)^2},\qquad
b'=\frac{\sigma^2(a')^2}{1+\sigma^2(a')^2}.
```

Compare keeping the current pair, moving halfway to $`(0,a',b')`$, and going all the way. Recompute the observation after moving Alice. Every step appears in the CSV. On a full merge, both responses are affine and further alternating updates use the same rule until the gain changes by less than $`10^{-14}`$. This procedure can converge to a local stationary point. It never enumerates the stationary gains. On the 90 linear-optimal evaluations the largest absolute error in the learned gain was $`1.12\times10^{-15}`$ or less.

For scalar proposals we use numerical cost plus the quadrature allowance. For vectors the [lattice search](../particles/vector/benchmark.py) first fits on 4,096 points and calibrates Bob on 8,192 fresh points. Four validation scrambles choose the cheaper decoder by mean cost. The merge comparison uses validation mean plus twice its integration SE. For a fully merged pair its population cost is available directly for the **current** gains. Neither a partial merge nor an unmerged policy receives the analytic optimum as a candidate. Eight separate test scrambles evaluate the frozen nonlinear policies. The same seeds as the earlier study allow paired checks.

No final policy retained a fractional weight in this sweep. The fitted pair either survived or merged completely. We have no evidence here that the extra halfway proposal improves the final costs.

## Where it fails

- At $`k=0.2,\sigma=2`$, the direct [16D fit](../runs/blind/d16/19/result.json) costs about 0.21013 versus 0.15381 for linear. The first full-merge proposal is too expensive to accept. Repeating this block accounts for the other two losses.
- At $`k=0.75,\sigma=5`$, the scalar fit missed an improvement that the 2D lattice found. At $`k=1,1.5,1.97`$ and $`\sigma=5`$, every tested dimension missed the known nonlinear advantage. A global comparison can depend on behavior far in the tails. A local fit near a line cannot decide the theorem label.

As a separate extension, [dynamic programming](../particles/vector/compose.py) chooses widths from 1, 2, 3, 4, 5, 8 and 16 using the stored merge criteria before reading test costs. Width 1 uses the learned scalar policy. If $`p_m`$ is the selection criterion at width $`m`$, start with $`D(0)=0`$ and minimize $`D(n-m)+m p_m`$ over feasible widths. Report the dimension-weighted mean of the selected blocks’ held-out costs. Repeated copies share their estimate. The reported block SE uses eight weighted batch means and excludes deterministic scalar quadrature error. These are derived estimates from the same data. The additional 11 improvements warrant testing on new settings.

## Refining the five scalar controllers

The high-precision run has a larger budget than the blind sweep. It starts from our [five previous scalar exports](../runs/precision/README.md). No competing controller or target cost enters the refinement.

1. **Find the branches.** Read the jumps larger than one noise unit from the particle fit. Keep their number fixed. Put 48 Gauss–Legendre nodes and both one-sided endpoints on each positive branch.
2. **Update the sender.** With the posterior fixed, solve $`2k^2(s-x)+R'_h(s)=0`$ by a Newton correction. Recompute Bob at each evaluation. The observation spacing is 0.0625. Source integration ends at ten standard deviations.
3. **Update the switches.** Equal cost at a switch between $`s_L`$ and $`s_R`$ places it at
   ```math
   x_*=\frac{s_L+s_R}{2}+
   \frac{R_h(s_R)-R_h(s_L)}{2k^2(s_R-s_L)}.
   ```
   Move the source nodes with the cuts. Anderson acceleration solves the coupled system. A small residual establishes numerical stationarity on these branches.
4. **Place affine pieces.** Cubic splines interpolate the branch values and endpoint derivatives. Where $`F'`$ is positive, allocate pieces with density proportional to $`[p_X(x)F''(x)^2/F'(x)]^{1/5}`$. The reason is that affine approximation of curvature on an interval of length $`h`$ gives integrated squared error of order $`h^5`$. The objective curvature along a stationary branch is $`2k^2/F'(x)`$. Minimizing this local error model at fixed piece count gives the fifth root. Fit the lines by weighted least squares. Recompute the posterior for the exported sender.

[Branch equations in Python](../particles/scalar/branches.py) · [Export budgets](../particles/experiments/precision.py) · [Controllers and convergence plots](../runs/refined/README.md)

| k | Linear optimal? | Old export J | Refined J | Refined minus record | Required reduction |
|---:|:---:|---:|---:|---:|---:|
| 0.1 | No | 0.052319619095065 | 0.052319619095064 | +0 | 1.09e-13 |
| 0.2 | No | 0.166922310095648 | 0.166922310095541 | -8.33e-17 | 1.33e-13 |
| 0.3 | No | 0.314845326691030 | 0.314845326690990 | -3.55e-15 | 1.77e-13 |
| 0.4 | No | 0.477670954731612 | 0.477670954731568 | +3.33e-16 | 3.2e-13 |
| 0.5 | No | 0.640991185341105 | 0.640991185340857 | +4.44e-16 | 4.47e-13 |

Costs use the reference evaluator. The signed differences use unrounded floating-point values. A new [record](https://github.com/hassanmunif/witsenhausen-leaderboard#how-verification-works) requires a reduction greater than $`10^{-13}`$ plus both error estimates. All five tie for first in the [offline verification](../runs/refined/verification.json). No entry was submitted. A negative difference smaller than the error estimate does not establish a better controller. The new fits use more pieces, so changes reflect both the refinement and the increased budget. The procedure does not exclude other branch layouts or certify a global minimum.

## Reproduce

After [setup](README.md#reproduce), run these from the repository root.

```sh
python scripts/experiments.py blind
python scripts/experiments.py refined
```

To rebuild the tables and plots alone use `python -m scripts.blind_report` and `python -m scripts.refined_report`. The optional `scripts/verify_refined.py` loads Python from a separate trusted [reference evaluator checkout](https://github.com/hassanmunif/witsenhausen-leaderboard/tree/faae1f6064ba054ff140603b98857d5dcb8b21f0) and takes a saved feed as its second argument. The recorded feed is dated 2026-12-18. Its hash and the controller hashes are in the verification file. A new feed may change the result.
