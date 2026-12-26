# What can the free-particle fit guarantee?

[Algorithm](free.md) · [Implementation](../particles/scalar/free.py) · [Bounds](../particles/scalar/bounds.py) · [Results](../runs/free/README.md)

Use $`K=k^2>0`$ and independent standard Gaussian observation noise. Write $`J_P(a,h)`$ for total expected movement plus squared estimation loss, $`J_P(a)`$ for the cost with the conditional mean refitted, and $`J_P^\star`$ for the unrestricted infimum.

## Three terms without a fixed menu

Let $`V_N(P)`$ be the infimum over all pairs using at most $`N`$ real signals, including optimization over every location. Let $`\widehat P`$ denote the training **source** distribution on this page. Write $`f`$ for the deployed pair. The signal law may differ from both $`P`$ and $`\widehat P`$.

```math
\begin{aligned}
J_P(f)-J_P^\star
&= [V_N(P)-J_P^\star]+[J_{\widehat P}(f)-V_N(\widehat P)]\\
&\quad +[J_P(f)-J_{\widehat P}(f)+V_N(\widehat P)-V_N(P)].
\end{aligned}
```

The terms are representation, empirical optimization and a signed learning correction. With the known population as the training source the last term is zero. Neither $`V_N`$ nor $`J^\star`$ is assumed known.

For sets $`S`$ of at most $`N`$ signals and any fixed receiver $`h`$, deploy the cheapest row. Then

```math
\sqrt{c(x)}=\min_{s\in S}\sqrt{k^2\|x-s\|^2+R_h(s)}
```

is $`k`$-Lipschitz by the reverse triangle inequality and a common Lipschitz constant for the minimum. Couple two inputs and apply the reverse triangle inequality in $`L^2`$. This gives

```math
|\sqrt{J_P(f)}-\sqrt{J_{\widehat P}(f)}|\le kW_2(P,\widehat P).
```

Here $`c`$ is an expected loss conditional on the input. The argument holds for **every** choice of the sites and receiver, including choices learned from $`\widehat P`$. It also holds for $`\sqrt{V_N}`$ by taking infima, since cheapest-row assignment is feasible and cannot increase the cost. Thus a nonnegative upper bound in root-cost units is

```math
\sqrt{J_P(f)}-\sqrt{J_P^\star}
\le [\sqrt{V_N(P)}-\sqrt{J_P^\star}]
+[\sqrt{J_{\widehat P}(f)}-\sqrt{V_N(\widehat P)}]+2kW_2(P,\widehat P).
```

This part works in any dimension. A rule keeping arbitrary old cuts may fail the Lipschitz argument. If numerical prices differ from the true risks uniformly by at most $`\delta`$, the deployed row is within $`2\delta`$ of the minimum in cost units. Add $`\sqrt{2\delta}`$ to the root bound. The implementation uses numerical prices without a verified $`\delta`$.

**Obtaining a radius.** For scalar Gaussian validation the monotone coupling integrates the quantile exactly on each empirical probability interval. For a scalar source with known support diameter $`D`$, draw $`n`$ iid uniform quantiles and map through the generalized inverse CDF. At $`n+1`$ equally spaced uniform grid points, a binomial Hoeffding bound and union bound control the CDF errors by $`\sqrt{\log(2(n+1)/\alpha)/(2n)}`$. Monotonicity adds at most $`1/n`$ between grid points. This also controls the input CDF, including atoms. In one dimension $`W_2^2\le D W_1\le D^2\sup|F_n-F|`$. This proves `bounded_radius` with probability at least $`1-\alpha`$. This conservative rate requires a known bound on support.

## Compressing Alice's response

Fix Bob's rule $`h`$ and write $`V(h)=\mathbb E\inf_s C_h(X,s)`$ with $`C_h(x,s)=K(x-s)^2+R_h(s)`$. For an ordered response on any finite auxiliary mesh, neighboring groups have sorted means $`u_i`$ and optimally chosen sites $`s_i`$. To merge groups $`i,j`$ one feasible choice sends both to $`s_j`$. Comparing the two actions at $`u_j`$ and then at $`u_i`$ gives

```math
0\le D_{ij}\le 2K p_i (u_j-u_i)(s_j-s_i)
\le \tfrac K2 p_i(w_j-w_i)^2,\qquad w_i=u_i+s_i .
```

The same bound holds with $`p_j`$ by reversing the roles. This prices the **reoptimized** merge. Pooled means stay ordered, and recomputing the minimizing signal at the pooled mean preserves site order. The code uses the actual mesh price. It also retains the raw compressed candidate if continuous polishing is worse.

**An explicit scalar rate.** Suppose the range of $`w`$ throughout merging has length at most $`B`$. This holds for bounded inputs and a bounded working mesh. With $`m`$ groups apply Hölder to all adjacent prices,

```math
(m-1)\min_i D_{i,i+1}^{1/3}
\le (K/2)^{1/3}(\sum_i p_i)^{1/3}
(\sum_i(w_{i+1}-w_i))^{2/3}
\le (KB^2/2)^{1/3}.
```

The cheapest adjacent merge costs at most $`KB^2/[2(m-1)^3]`$. Summing from the initial count down to $`N\ge2`$ costs at most $`KB^2/[4(N-1)^2]`$. Add the error of the initial response approximation. The bound applies to one frozen response. It does not control which receiver the algorithm finds. A fixed $`B`$ is not automatic for a Gaussian source.

**Removing the bounded-range assumption in one dimension.** Suppose the source has a finite moment of order $`q>2`$ and that $`R_h(0)`$ stays bounded. Include zero in the working mesh. A group of mean $`u`$ chooses a minimizing signal $`s`$ satisfying
```math
K(s-u)^2\le Ku^2+R_h(0).
```
Thus $`\sum_i p_i|w_i|^q\le M`$ uniformly, by conditional Jensen. For $`m`$ groups let $`L=\max_i|w_i|`$. If $`L>m^{3/(q-2)}`$, merge an extreme group attaining $`L`$ with its neighbor. The price is at most $`2KM L^{2-q}\le 2KM/m^3`$.

Otherwise partition the ordered $`w_i`$ into $`[-1,1]`$ and dyadic intervals of each sign, assigning boundary points consistently. There are at most $`O_q(\log m)`$ nonempty intervals. Exclude only edges crossing between intervals. At least half the edges remain for sufficiently large $`m`$. By the preceding Hölder calculation, within an interval of length $`2^j`$ starting at absolute value $`2^j`$, the sum of cube roots of prices is at most
```math
(KM/2)^{1/3} 2^{-j(q-2)/3}.
```
These bounds sum to a constant over both signs. The central interval contributes another constant. Thus some adjacent merge costs $`O(m^{-3})`$. Finitely many small counts are absorbed by increasing the constant, using the extreme-group bound when $`L>1`$ and the bounded-range estimate otherwise. Summation proves $`O(N^{-2})`$ for **greedy adjacent compression** plus the initial response approximation error.

This also bounds the best scalar representation gap. Start with an arbitrarily near-optimal pair and refit Bob. Its movement bounds the signal second moment uniformly. For a signal $`S`$ the Gaussian likelihood at $`y`$ decreases with $`|S-y|^2`$, so the posterior expectation of that squared distance is at most its prior expectation. Jensen gives $`|h(y)|\le 2|y|+\sqrt{\mathbb E S^2}`$ and hence a uniform bound on $`R_h(0)`$. Take nested finite meshes containing zero and becoming dense in the real line. Frozen costs converge to the unrestricted row minimum by continuity and domination by the zero row. Compress, refit and let both approximation errors vanish. Consequently $`0\le V_N(P)-J_P^\star\le C N^{-2}`$ for fixed $`k,P`$. This argument establishes an approximation rate. The implemented search does not know the near-optimal receiver used in the proof.

## What follows after refitting Bob?

Write $`J_t=J_P(a_t)`$, $`h_t`$ for its posterior mean, $`b`$ for the compressed proposal and $`a_{t+1}`$ for the selected proposal. Define $`e_t=J_P(b,h_t)-V(h_t)`$. In exact arithmetic the selected cost satisfies

```math
J_{t+1}\le\min(J_t,J_P(b,h_t)),\qquad
J_t-V(h_t)\le J_t-J_{t+1}+e_t .
```

This follows from retaining the incumbent and the compressed fallback and optimizing Bob by conditional expectation. Hence the minimum unilateral gap over $`T`$ rounds is at most $`(J_0-J_P^\star+\sum_t e_t)/T`$. The log uses an estimated lower bound on $`V(h_t)`$ to upper bound $`e_t`$. For a selected edit let $`Y'=a_{t+1}(X)+Z`$. Conditional orthogonality gives the exact accounting

```math
J_t-J_{t+1}
= [J_t-J_P(a_{t+1},h_t)]
+\mathbb E\big|h_{t+1}(Y')-h_t(Y')\big|^2.
```

The guard limits frozen deterioration to the computed allowance. The second term is therefore at most the observed total drop plus that allowance. This measures Bob's change under the new observation distribution. Even an exact mutual best response can leave a positive receiver gap $`V(h_t)-J_P^\star`$.

### Numerical response bracket

On $`|x|\le A`$ comparing with signal zero confines a minimizer to $`|s|\le A+\sqrt{A^2+R_h(0)/K}`$. The program uses $`A=8\sigma`$ or the largest absolute training draw. The mesh extends beyond this radius. The mesh minimum is an upper bound. For a lower estimate, put $`G(s)=Ks^2+R_h(s)`$. For a posterior bounded by $`M`$, let $`D=M+\max|s|`$ over the mesh. Differentiating the Gaussian density four times and using Cauchy–Schwarz with the Gaussian Hermite scores gives

```math
|G^{(4)}|\le B_4=12\sqrt{2}+8D\sqrt{6}+D^2\sqrt{24}.
```

The central second difference differs from $`G''`$ by at most $`B_4h^2/12`$ for mesh spacing $`h`$. Linear interpolation of $`G''`$ adds at most $`B_4h^2/8`$. The larger neighboring second difference plus $`5B_4h^2/24`$ therefore bounds curvature above. Discount the two endpoint prices of each interval by $`h^2/8`$ times this positive curvature bound, using the larger discount at shared nodes. The minimum discounted row is a lower bound on the interval minimum. Outside the input cutoff, subtract the integrated zero-signal cost as a tail allowance.

These arguments assume exact risk values. The program uses convolution, direct quadrature, finite tails and floating-point arithmetic. The recorded endpoints are numerical estimates. They are **not interval certificates**.

## A global lower bound that allows every real signal

For a Gaussian source density $`p`$ of scale $`\sigma`$ and any separation $`d>0`$, place probability mass $`2q(x)\,dx`$ on a fair pair of inputs $`x,x+d`$, where

```math
q(x)=\frac{\min(p(x),p(x+d))}{1+\exp(-d^2/\sigma^2)}.
```

The used density $`q(x)+q(x-d)`$ is at most $`p(x)`$. Divide by $`p(x)`$ to check this. Between $`-d/2`$ and $`d/2`$ the numerator of the ratio is the sum of two exponentials, maximized at the endpoints. Outside that interval one term is one and the other only decreases. Total paired probability is $`4\Phi(-d/(2\sigma))/(1+\exp(-d^2/\sigma^2))`$.

Reveal the pair to both controllers and charge zero on the remaining probability. For output separation $`t`$, centering the outputs at the input midpoint bounds movement below by $`K(d-t)^2/4`$. The two Gaussian likelihoods have posterior mean relative to the midpoint $`(t/2)\tanh(tY/2)`$. Integrating its posterior variance against the mixture density gives the conditional floor

```math
\frac14\inf_{0\le t\le 2d}
\left\{K(d-t)^2+t^2e^{-t^2/8}\mathbb E[\operatorname{sech}(tZ/2)]\right\}.
```

Larger separations lose to the common midpoint by movement alone. `binary_floor` lower bounds the expression on each interval using its left endpoint for $`t^2`$, right endpoint for the decreasing factors and the exact minimum of the movement term. It integrates the positive, decreasing hyperbolic secant by a lower sum and discards the tails. Multiply by paired probability and maximize over candidate separations. The resulting bound is independent of the codebook, particle cap and learned Bob.

At the classical parameters this calculation gives about 0.09483. It is deliberately loose. Subtracting any valid global lower bound from a feasible cost, or from `transfer` with a valid distance radius, controls **total regret**. It cannot identify the exact three terms separately.
