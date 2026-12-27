# Which cost should decide a particle edit?

If Alice changes the signals that carry information, Bob may need to reinterpret the same observation. A rule that rejects every change that hurts the old receiver can discard a better pair. The [28-signal example](../runs/lift/README.md#why-a-frozen-comparison-can-be-misleading) measures the size of this effect.

## One objective, two decisions

Let $`S=a(X)`$, $`Y=S+Z`$ and $`K=k^2`$. Bob minimizes squared loss by using $`h_a(y)=\mathbb E[S\mid Y=y]`$. Under a fixed signal law $`Q`$ his error depends only on $`Q`$. With a Gaussian source $`P`$, the best coupling from $`P`$ to $`Q`$ minimizes movement. This gives the [transport objective and related work](algorithm.md)

```math
\inf_Q\{K W_2^2(P,Q)+\operatorname{mmse}(Q)\}.
```

For any receiver $`g`$, define $`C_g(x,v)=K\|x-v\|^2+\mathbb E\|v-g(v+Z)\|^2`$ and $`J(a,g)=\mathbb E C_g(X,a(X))`$. Write $`J(a)=J(a,h_a)`$. The following are different decisions.

1. **Where to spend a limited number of signals given Bob.** The [scalar segmentation problem](segmentation.md) prices every possible grouping. Adjacent merges and splits use the same price. A full dynamic program (DP) solves the finite problem in exact arithmetic.
2. **Whether to change the pair.** Generate alternatives, including completely different groupings. Score the resulting receivers too. Keep the incumbent eligible.

For the first decision let $`V(g)`$ be the unrestricted frozen optimum and $`D_N(g)`$ the optimum with at most $`N`$ signals. For any such candidate $`b`$, orthogonal projection of the signal onto functions of the observation gives

```math
\begin{aligned}
J(b)-J^\star={}&\underbrace{V(g)-J^\star}_{\text{receiver choice}}
+\underbrace{D_N(g)-V(g)}_{\text{representation}}\\
&+\underbrace{J(b,g)-D_N(g)}_{\text{frozen optimization}}
-\underbrace{\mathbb E_b\|h_b(Y)-g(Y)\|^2}_{\text{refit saving}} .
\end{aligned}
```

The expectation in the last term uses the **new** observation law. The DP controls the frozen optimization term after charging [mesh and numerical errors](segmentation.md). The representation term pays for the signal budget. The first term can remain large. The classical source is known. Estimating an unknown source would introduce a separate statistical problem.

## How far does Bob need to move?

Take $`g=h_a`$ and switch to Alice $`b`$. Put $`R=\mathbb E_b\|h_b-h_a\|^2`$ and $`G=J(a)-J(b)`$. Under the interpolated receiver $`g_\alpha=(1-\alpha)h_a+\alpha h_b`$, the cost change is exactly

```math
J(b,g_\alpha)-J(a)=(1-\alpha)^2R-G .
```

Indeed the cross term vanishes conditionally on $`Y`$. If $`0<G<R`$, the switch helps precisely when $`\alpha>1-\sqrt{G/R}`$ on the unit interval. For the [two stored policies](../runs/lift/witness.csv) this threshold lies strictly between 0.98970 and 0.98971. Thus a 98% adjustment still loses. This statement concerns those two policies and that interpolation path. It does not prove that all optimization paths between them encounter a barrier.

## A check that can stop before high-precision integration

For a finite scalar policy split the observation line into intervals $`I`$. Let $`p_I=\Pr(Y\in I)`$, $`m_I=\mathbb E[S\mid Y\in I]`$ and $`u_I,v_I`$ be the posterior mean at the two endpoints. Infinite endpoints use the smallest and largest active signal. For a unit Gaussian channel, differentiating the posterior weights gives $`h'(y)=\operatorname{Var}(S\mid Y=y)\ge0`$. Thus the posterior stays inside $`[u_I,v_I]`$.

Let $`U`$ be the cost of using the constant receiver $`m_I`$ in each interval. Squared-loss projection and the elementary inequality $`(h-u_I)(v_I-h)\ge0`$ give

```math
U-\sum_I p_I(m_I-u_I)(v_I-m_I)\le J(a)\le U .
```

To compute $`U`$, each signal $`s_j`$ contributes joint mass $`q_j[\Phi(r-s_j)-\Phi(l-s_j)]`$ to $`I=(l,r]`$, with standard normal CDF $`\Phi`$. These masses give both the conditional mean and the squared error without numerical integration over observations.

[The interval implementation](../particles/scalar/receiver_bounds.py) splits the interval with the largest uncertainty contribution, using bisection and unit steps into the tails. It doubles the bin budget until two cost intervals separate or the budget runs out. An overlap means undecided. On the stored pair, 512 bins overlap and 1,024 separate. The independent [trapezoid verifier](growth.md) supports the same ordering.

A related theoretical rule places boundaries at equal increments of the posterior mean. For signals spanning length $`L`$ the width is then at most $`L^2/(4m^2)`$ with $`m`$ bins, by bounding each product by a quarter of the squared range. This is a guarantee for the equal-increment construction. The measured run used adaptive bisection.

## What transfers to the final export?

The output of DP is a finite grouping. [Branch refinement](../particles/scalar/branches.py) changes the representation. It solves local stationarity equations and equal-cost switch equations, updates Bob, then approximates the smooth parts by lines. This is a numerical search. The DP guarantee applies to its earlier frozen candidate.

There is a useful conditional way to retain a guarantee. Let $`b`$ be that candidate and $`c`$ any new export. If valid bounds give $`U(c)\le L(b)+\epsilon`$, then $`J(c)\le J(b)+\epsilon`$. Any upper bound for $`J(b)`$ carries over with additive allowance $`\epsilon`$. The saved affine exports use numerical checks, not such enclosures. See the [precision comparison and ablations](../runs/lift/README.md).

In several dimensions the projection identity still holds and the posterior Jacobian is a covariance matrix. The ordered segmentation and scalar endpoint argument use the line. Higher-dimensional algorithms need their own allocation and integration bounds.

## Reference evaluation

The [reproduction commands](../runs/lift/README.md#reproduction) use the [evaluator checkout](https://github.com/hassanmunif/witsenhausen-leaderboard/tree/faae1f6064ba054ff140603b98857d5dcb8b21f0) at revision `faae1f6` and a fixed feed. Both the old and new checks used version 1.1.0. The solver runs offline without this optional comparison.
