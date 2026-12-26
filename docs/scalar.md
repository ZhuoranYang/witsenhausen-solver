# How the scalar particle solver works

[Home](README.md) · [Ablations](ablation.md) · [Vector extension](vector.md) · [Replay](replay.html)

**The search variable is a distribution.** Think of Alice as designing a noisy alphabet. Each letter costs something to reach from her input. Letters too close together confuse Bob. A particle is a letter, its weight is its probability of use, and its input interval tells Alice when to send it. The solver can remove an entire group of letters, open a distant group, or spend extra letters within a group. A separate export step can replace many nearby letters by a single sloping line.

## Comparison with Zhang

The two searches solve related first-order equations in different coordinates. The comparison below concerns the public controller generator in [Astra and Zhang's project](https://github.com/kzhang66/kzhang66.github.io/tree/master/assets/Witsenhausen-Counterexample), specifically [generation settings](https://github.com/kzhang66/kzhang66.github.io/blob/master/assets/Witsenhausen-Counterexample/code/fit_costs/solver/generate.py) and [the collocation and projection code](https://github.com/kzhang66/kzhang66.github.io/blob/master/assets/Witsenhausen-Counterexample/code/fit_costs/solver/collocation.py). Their separate global verification argument is outside this comparison.

| Question | Zhang's released scalar generator | This solver |
|---|---|---|
| What is stored during search? | Values on Chebyshev nodes of smooth branches and switch locations | Ordered output sites and ordered source cuts |
| Where do jumps come from? | Supply a branch configuration and solve for its switches | Try two odd symmetries, merge groups and propose new sites. Gaps emerge in the finite law |
| What drives an update? | Root solving for branch stationarity and matching across switches | Preconditioned energy descent plus discrete proposals, with a new posterior at each trial |
| How is the export fitted? | Weighted spline projection within smooth branches | Optional local lines and adjacent weighted regressions with movable cuts. Neighboring lines can differ at a cut |
| What does it establish? | A controller construction, complemented by separate proof work | Numerical upper-bound candidates only |

Zhang's Chebyshev nodes represent a smooth function efficiently on each branch. Our kernel interpolation accelerates Gaussian sums. Our final affine pieces **are** degree-one polynomials. The approximation objectives even agree locally, as derived below. We have no head-to-head runtime or reliability study.

The closest antecedent for the particle search is [Zhu, Remarks 4.12–4.13](https://arxiv.org/pdf/2609.18992v2#page=46), including finite levels and splitting. [Section 6](https://arxiv.org/pdf/2609.18992v2#page=64) also discusses vector geometry. The particular combination of group removal, tail growth, redistribution and compression is what the experiments below evaluate. The finite-level equations and the vector geometry have prior art.

## Workflow

```mermaid
flowchart TD
    A["Gaussian source, noise, k, half budget"] --> B["Run each odd configuration"]
    B --> C["Merge whole groups while cost falls"]
    C --> D["Relax sites and source cuts"]
    D --> E{"Room and an improving group merge or distant birth?"}
    E -->|Yes| F["Take merge first, otherwise best distant birth"]
    F --> D
    E -->|No| G["Split high-priority cells in batches and relax"]
    G --> H["Redistribute at fixed count and relax"]
    H --> I["Choose lower atomic cost across starts and check by direct sums"]
    I --> J["Export atoms or local tangent lines"]
    I --> K["Flat merge, resplit and relax"]
    I --> L["Merge local line moments and refine shared cuts"]
    J --> M["Evaluate actual export with a new decoder"]
    K --> M
    L --> M
```

![Evolution of the signal law and the noisy observations](figures/signal-law.png)

## 1. From a team to a law

Let $`X\sim N(0,\sigma^2)`$ and $`Z\sim N(0,1)`$ be independent. Alice sees $`X`$, picks $`S=f(X)`$ and pays for $`S-X`$. Bob observes only $`Y=S+Z`$ and applies $`h(Y)`$ to leave a small residual $`S-h(Y)`$. Both know the policy. For $`K=k^2\gt 0`$ their cost is

```math
J(f,h)=K\,\mathbb E (X-S)^2+\mathbb E (S-h(Y))^2.
```

Bob estimates $`S`$ because it is the quantity in the second square. Writing $`h_Q(y)=\mathbb E[S\mid Y=y]`$ for $`S\sim Q`$, the second term equals $`M(Q)+\mathbb E(h_Q(Y)-h(Y))^2`$, where $`M`$ is the minimum mean square error. This follows by conditioning the cross term on $`Y`$.

For fixed $`Q`$, changing who sends each letter leaves $`M(Q)`$ unchanged. A crossed assignment of $`x_1\lt x_2`$ to $`s_2\gt s_1`$ wastes $`2(x_2-x_1)(s_2-s_1)`$ in total squared distance. Sorting gives the quantile map $`f(x)=F_Q^{-1}(F_X(x))`$. This yields the [Wu–Verdú transport formulation](https://www.stat.yale.edu/~yw562/reprints/wasswitz.cdc11.pdf)

```math
\inf_{Q\in\mathcal P_2(\mathbb R)}\mathcal J(Q),\qquad
\mathcal J(Q)=K W_2^2(P_X,Q)+M(Q).
```

For fixed $`h`$ write $`R_h(s)=\mathbb E_Z (s-h(s+Z))^2`$. The identity for Bob implies

```math
M(Q')-M(Q)=\int R_{h_Q}\,d(Q'-Q)
-\mathbb E_{Q',Z}\bigl(h_{Q'}(S+Z)-h_Q(S+Z)\bigr)^2.
```

Freezing Bob gives an upper model tight at $`Q`$. At smooth finite configurations its first derivative is exact. It overstates the new cost by the amount Bob can gain by adapting. Also $`M`$ is an infimum of linear functionals of $`Q`$, hence concave in mixture weights. The transport term is convex in those weights. Global convexity does not follow.

## 2. Coordinates and gradients

Use full-line notation $`Q=\sum_i w_i\delta_{s_i}`$ with strictly increasing sites. Alice sends $`s_i`$ on $`I_i=(b_{i-1},b_i]`$ with infinite outer endpoints. For standard normal density $`\phi`$ and CDF $`\Phi`$,

```math
w_i=\Phi(b_i/\sigma)-\Phi(b_{i-1}/\sigma),\quad
m_i=\mathbb E[X\mid I_i]
=\frac{\sigma}{w_i}\bigl[\phi(b_{i-1}/\sigma)-\phi(b_i/\sigma)\bigr].
```

[The implementation](../particles/scalar/model.py) stores only $`X\geq0`$, evaluates upper-tail differences, and reflects each contribution. The centered case pins $`s_1=0`$ on the stored half and combines its two reflected masses. The jump case starts at $`s_1\gt 0`$. Both are odd up to the single point zero. Odd symmetry is a search restriction.

```math
h_Q(y)=\frac{\sum_j w_j s_j \phi(y-s_j)}{\sum_j w_j\phi(y-s_j)},\qquad
\mathcal J=K\left(\sigma^2+\sum_i w_i(s_i^2-2s_i m_i)\right)+\sum_i w_iR_{h_Q}(s_i).
```

Set $`R=R_{h_Q}`$ and hold the function $`h_Q`$ fixed. To see the derivatives, write $`R(s)=\int (s-h_Q(y))^2\phi(y-s)\,dy`$. Differentiating the kernel once multiplies it by $`y-s`$, twice by $`(y-s)^2-1`$. Substituting $`e=s-h_Q(s+Z)`$ **after** differentiation gives

```math
D(s)=R'(s)=\mathbb E[2e+Ze^2],\qquad
H(s)=R''(s)=\mathbb E[2+4Ze+(Z^2-1)e^2].
```

**Move a letter.** With cuts fixed, an ordered perturbation costs $`\sum_i w_i(ds_i)^2`$ in squared Wasserstein distance. Dividing the ordinary site derivative by $`w_i`$ gives the restricted transport gradient

```math
g_i=2K(s_i-m_i)+D(s_i).
```

**Move a boundary.** Increasing $`b_i`$ transfers an infinitesimal strip from the right cell to the left. Write $`C_i(x)=K(x-s_i)^2+R(s_i)`$ and $`\Delta s_i=s_{i+1}-s_i`$. Then

```math
\partial_{b_i}\mathcal J=p_X(b_i)[C_i(b_i)-C_{i+1}(b_i)]
=2K p_X(b_i)\Delta s_i
\left[b_i-\frac{s_i+s_{i+1}}2-\frac{R(s_{i+1})-R(s_i)}{2K\Delta s_i}\right].
```

A risky letter receives a smaller interval. Equality of the two costs is the finite-alphabet switch equation. Changing a cut changes masses. The complete algorithm combines this operation with transport descent.

### Numerical relaxation

[The move routine](../particles/scalar/move.py) interleaves sites and cuts. It uses the ordinary gradient in these coordinates, removing the common reflection factor on the stored half. Define $`L_i=\max(2K,2K+H(s_i))`$. The tridiagonal approximation uses site diagonal $`w_iL_i`$, cut diagonal $`2Kp_X(b_i)\Delta s_i`$, and cross entries $`2Kp_X(b_i)(m_i-b_i)`$ and $`2Kp_X(b_i)(b_i-m_{i+1})`$ around that cut. These are the frozen-Bob entries at stationarity with a curvature floor. The pinned coordinate has zero gradient and no coupling.

The code scales by the diagonal, increases damping if factorization fails, and applies six-pair L-BFGS acceleration. It halves a unit step until the sites and cuts remain ordered, the tail guards pass, and the recomputed cost satisfies Armijo decrease with coefficient $`2\times10^{-4}`$ in the code's gradient convention. It stops on a tiny predicted decrease, failed backtracking after clearing memory, or an iteration cap. Memory resets after each change of support.

[Energy evaluation](../particles/scalar/energy.py) uses direct quadrature below 48 nonnegative sites. Larger laws use a 12-node interpolation stencil for translated kernels and grid spacing $`1/16`$. The final atomic check sums the original mixture directly at spacing $`0.04`$ out to 12 noise standard deviations past the largest site. Agreement is a numerical check. It supplies no rigorous quadrature enclosure.

## 3. When to merge, move, or split

[Support adaptation](../particles/scalar/adapt.py) addresses two different failures. A poor spacing between groups makes letters hard to distinguish. Once groups are separated, a flat approximation within each group still costs Alice extra movement.

**Group removal.** Consecutive stored sites separated by at most one noise standard deviation form a group. For each pair of neighboring groups, pool all their letters at the mass-weighted mean, pinning the origin if included. Eliminate the internal cuts and reflect. Choose the largest measured decrease. This can be a large, discontinuous change in the law.

**Distant births.** Try a new outer letter $`s_{\max}+g`$ with cut $`s_{\max}+g/2`$ for $`g=1,1.5,\ldots,\max(12,2\sigma)`$ on the half-unit grid. Require the cut to increase and stay below $`8.5\sigma`$. The acceptance test for group removal and distant births uses an improvement threshold of $`5\times10^{-16}`$.

**Local resolution.** On a smooth stationary branch, $`2K(f(x)-x)+D(f(x))=0`$, so differentiating gives $`f'(x)=2K/(2K+H(f(x)))`$ when the denominator is positive. Use the safeguarded slope $`\alpha_i=2K/L_i`$. Near the cell mean, approximate the desired output by $`s_i+\alpha_i(x-m_i)`$. A cell of length $`\ell`$ with nearly constant density and curvature incurs approximate excess frozen risk

```math
\frac{L_i}{2}\alpha_i^2 p_X(m_i)\int_{-\ell/2}^{\ell/2}u^2\,du
=\frac{K\alpha_i p_X(m_i)}{12}\ell^3.
```

For a local density $`\rho`$ of cells per unit length, replace $`\ell`$ by $`1/\rho`$. Minimizing $`\int p_X\alpha/\rho^2`$ at fixed $`\int\rho`$ gives $`\rho\propto(p_X\alpha)^{1/3}`$. This is a high-resolution heuristic. It can fail near switches. Because $`p_X^{1/3}`$ is proportional to a Gaussian density of standard deviation $`\sqrt{3}\sigma`$, the priority used by the code is

```math
P_i=\alpha_i^{1/3}
\left[\Phi\left(\frac{b_i}{\sqrt{3}\sigma}\right)-
\Phi\left(\frac{b_{i-1}}{\sqrt{3}\sigma}\right)\right].
```

Bisect that Gaussian mass. For the centered half-cell, double its priority, split one third of the way through its mass, and keep the innermost site at zero. Initialize each child at $`s_i+\alpha_i(m_{\rm child}-m_i)`$, using zero as the parent mean for the pinned origin. Reorder sites if necessary and check the new energy. At fixed count, redistribute slots among groups by their total priority with at least one per group. Preserve the outer cuts between groups and reset sites by one local quadratic step.

### Pseudocode for the search

```text
Solve(K, σ, half budget N)
  for symmetry in {centered, jump at zero}
    initialize close pairs at offsets ±0.08 on a grid of spacing 2
    if the start exceeds N, use the minimal start for this symmetry
    repeat best improving adjacent-group removal until none qualifies
    relax up to 80 steps
    while n < N
      choose best improving group removal if available
      otherwise choose best improving distant birth, or break if none
      apply it and relax up to 55 steps
    while n < N
      q ← min(N − n, max(1, floor(n/2)))
      while q > 0
        split the q highest-priority cells in a trial copy
        if the trial is valid and cheaper, accept it and exit inner loop
        q ← floor(q/2)
      if q = 0, exit growth loop
      relax up to 40 steps
    if n ≥ 10, try up to three fixed-count redistributions
      stop on invalid trial or insufficient improvement
      after each acceptance relax up to 30 steps
  keep the lower numerical atomic energy and check by independent summation
```

Here $`n`$ counts nonnegative sites. Total full-line counts are $`2n-1`$ and $`2n`$ respectively. At equal half budgets the two starts can therefore differ by one full-line letter.

![Accepted operations and costs](figures/trajectory.png)

The same schedule produces different group counts at different prices. The next plot tracks the five scalar runs with 360 nonnegative sites each.

![Cost and alphabet size along the five scalar trajectories](figures/settings.png)

## 4. What to deploy at a fixed budget

There are four outputs. The atomic law and its uncompressed tangents use the same cuts. The two compressed outputs start **independently** from dense atoms. Their implementation is in [compress.py](../particles/scalar/compress.py).

* **Atomic** sends $`s_i`$ throughout the cell.
* **Tangent** sends $`g_i(x)=s_i+\alpha_i(x-m_i)`$, or $`\alpha_i x`$ on the pinned half-cell.
* **Flat compression** uses a heap of adjacent pairs ranked by the increase in constant-fit squared error times average representative curvature. The ordinary unpinned increase is $`w_iw_j(s_i-s_j)^2/(w_i+w_j)`$. At the budget the solver can temporarily remove slots, spend the same number on local splits, redistribute and relax. Acceptance uses actual recomputed atomic energy.
* **Affine compression** approximates the local lines $`g_i`$ by a smaller number of lines. For a block $`B`$ of consecutive microcells minimize

```math
E_B(a,c)=\sum_{i\in B}L_i\int_{I_i}(g_i(x)-a x-c)^2\,dP_X(x).
```

This step imputes local variation from curvature. A collection of flat atoms alone has zero within-cell output variance. Put $`u_i=L_iw_i`$ and $`V_i=\operatorname{Var}(X\mid I_i)`$. Each initial block carries weight $`u_i`$, means $`(m_i,g_i(m_i))`$ and centered scatter entries

```math
(S_{xx},S_{xy},S_{yy})=u_i V_i(1,\alpha_i,\alpha_i^2).
```

Use truncated Gaussian moments with the short-interval approximation $`V_i\approx\ell^2/12`$ when $`\ell\lt 0.002\sigma`$. Merge scatters by adding the two matrices and $`u_Au_B(\mu_A-\mu_B)(\mu_A-\mu_B)^\top/(u_A+u_B)`$. For a free block the solution is $`a=S_{xy}/S_{xx}`$ and $`c=\bar y-a\bar x`$. For the pinned block take $`c=0`$ and $`a=(S_{xy}+u\bar x\bar y)/(S_{xx}+u\bar x^2)`$.

```text
AffineExport(dense law, half budget B)
  initialize one moment block per microcell
  put every adjacent pair on a min-heap
  key ← (crosses a gap above 1, increase in best-fit error)
  while more than B blocks remain
    pop the cheapest still-valid pair and join their moments
    invalidate stale pairs and update the two neighbors
  for up to six alternating forward and backward sweeps
    for each shared cut away from a large gap
      try every internal microcell boundary of the two blocks
      use prefix and suffix moments to compute both optimal lines
      keep the best strict decrease in the sum of proxy errors
    stop if no cut moved
  export one line per block and reflect by odd symmetry
  recompute Bob for the exported map and score it
```

The proxy ignores how Bob adapts. Even with positive within-block slopes, arbitrary fitted lines need not meet or preserve global monotonicity across cuts. A feasible sender can still be scored directly. The cost of the atomic law cannot be reused for a sloping sender.

![Zoom on the scalar central group and local slope](figures/central.png)

## 5. What has been established?

For exact finite Gaussian mixtures the derivative identities above follow by conditioning and differentiation. The support proposals, clipping, computational stopping rules and compression are numerical choices. A finite solution need not be even locally optimal for unrestricted laws, as the [split argument](vector.md) illustrates. The [ablation](ablation.md) separates measured improvements from assumptions. The [three-way derivation](comparison.md) explains the shared mathematical structure.
