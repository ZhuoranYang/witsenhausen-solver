# Learning the signal law and the decoder

[Home](README.md) · [Previous lattice experiments](lattices.md) · [Relation to Zhu and Zhang](comparison.md) · [Run files](../runs/law)

**Practical choice.** Keep a shared affine map within each cell. Learn which points to use for signaling and fit Bob by regression. Higher polynomial degree has no consistent benefit in these experiments.

## Baseline and objective

All costs use $`k=0.2`$, $`X\sim N(0,25I_d)`$ and independent $`Z\sim N(0,I_d)`$. The sender $`S=f(X)`$ induces a law $`Q`$. For a given $`Q`$, the best possible movement cost comes from quadratic optimal transport, and the best decoder is $`h_Q(y)=\mathbb E[S\mid S+Z=y]`$. Write

```math
J(Q)=\frac{0.04 W_2^2(P_X,Q)+\mathbb E\|S-h_Q(S+Z)\|^2}{d}.
```

For any sender and decoder, the measured cost is $`J(Q)`$ plus two nonnegative terms. The first is excess movement over optimal transport times $`0.04/d`$. The second is $`\mathbb E\|h(Y)-h_Q(Y)\|^2/d`$, by conditional orthogonality. Our sender families below remove the first term. Regression aims to reduce the second one.

The [previous round](lattices.md) used nearest lattice center $`q`$, local displacement $`u=x-q`$ and $`f(x)=cq+\beta u`$. Its decoder $`h_0`$ approximates the posterior by a discrete Gaussian sum. Use that policy as the control for each dimension.

## Round 1A · Is a higher-degree local map useful?

[Transport and regression](../particles/vector/law.py) · [Ablation driver](../particles/experiments/refit.py)

Try a radial polynomial shared across all cells. With $`v`$ the baseline mean squared displacement per coordinate, let

```math
t=\frac{\|u\|^2}{dv},\qquad b(t)=\beta+\delta_1+\delta_2(t-1)+\delta_3(t-1)^2,\qquad
f(x)=(c+\delta_0)q+b(t)u.
```

Keeping zero, one or two nonconstant powers of $`t`$ gives degrees 1, 3 and 5 in the input. This tests a particular rotation-symmetric family, without fitting every multivariate monomial. The degree-one control refits both the center gain and slope.

### Why the map transports optimally

Set $`C=c+\delta_0`$. Within a cell the sender is the gradient of

```math
\Phi(x)=\frac{C}{2}\|x\|^2+\frac{dv}{2}\int_0^t(b(r)-C)\,dr.
```

The Hessian eigenvalues are $`b(t)`$ in tangential directions and $`b(t)+2tb'(t)`$ radially. At a Voronoi face the two distances agree, so the potential is continuous. Crossing from center $`q_i`$ to $`q_j`$ changes its gradient by $`(C-b(t))(q_j-q_i)`$, an outward normal jump. Thus $`0\le b\le C`$ and $`b+2tb'\ge0`$ suffice for convexity. Restricting to any line gives a convex function between crossings and nondecreasing slopes at crossings. Degenerate lines follow by continuity. The gradient of this convex potential transports the absolutely continuous Gaussian optimally to its own law.

The code enforces sufficient polynomial bounds via degree-two Bernstein coefficients on $`[0,T]`$. For $`a_0+a_1t+a_2t^2`$ the three coefficients are $`a_0`$, $`a_0+a_1T/2`$, and $`a_0+a_1T+a_2T^2`$. The polynomial is a convex combination of these numbers. We save all nine coefficients for $`b`$, $`C-b`$, and $`b+2tb'`$.

For the triangular grid, $`T=a^2/(3dv)`$ at spacing $`a`$. For a checkerboard in integer units, rounding leaves a largest absolute residual $`m\le1/2`$. Parity repair gives squared error at most $`dm^2+1-2m\le\max(1,d/4)`$. The physical unit is $`a/\sqrt{2}`$. A union of shifted checkerboards can use its nearest copy, so the same radius bound holds. These checks address transport feasibility only.

### How to reuse observations when Alice changes

Sample the baseline output $`s_0`$ and observation $`y=s_0+z`$. For a trial sender write $`\Delta=f(x)-s_0`$. Keeping the same observation, the noise likelihood changes by

```math
L=\frac{\phi_d(z-\Delta)}{\phi_d(z)}
=\exp(z^\top\Delta-\|\Delta\|^2/2).
```

This is an exact change of measure for the conditional observation distribution. The movement term uses the original source samples. For the estimation term multiply by $`L`$ and by the baseline importance weight $`w`$ for the tilted noise draws. This lets us reuse a costly baseline posterior across local trials. Large changes can cause high variance, so the search uses small bounded increments.

Fit each sender against the frozen baseline decoder by minimizing the empirical objective with an analytic gradient and linear constraints. Fit Bob once for each resulting law by weighted least squares. Write $`h=h_0(y)`$, $`r=y-h`$, $`A=\|h\|^2/(25d)-1`$ and $`B=\|r\|^2/d-1`$. Use the five columns $`F(y)=[h,r,Ah,Ar,Br]`$ and solve

```math
\min_\gamma \frac{1}{Nd}\sum_n w_n L_n
\|s_{0n}+\Delta_n-h_0(y_n)-F(y_n)\gamma\|^2+10^{-9}\|\gamma\|^2.
```

At deployment Bob sees only $`y`$. The regression targets a conditional mean in a five-feature class. It does not compute the exact conditional mean for the new law.

### Paired reductions in cost

Units are $`10^{-6}`$ per coordinate. Positive means the change helped. Each entry gives the mean difference and one standard error across 12 paired held-out scrambles. The Bob-only column changes the decoder of the original policy. The other three columns use a newly fitted Bob for each candidate.

| $`d`$ | Baseline → Bob only | Baseline → refit affine | Affine → cubic | Cubic → quintic |
|---:|---:|---:|---:|---:|
| [2](../runs/law/d2.json) | 1.056 ± .103 | 1.997 ± .444 | −.172 ± .192 | −.385 ± .304 |
| [3](../runs/law/d3.json) | .737 ± .100 | .684 ± .126 | −.122 ± .163 | −.017 ± .088 |
| [4](../runs/law/d4.json) | .595 ± .052 | .765 ± .113 | −.098 ± .079 | .046 ± .087 |
| [5](../runs/law/d5.json) | .492 ± .036 | .557 ± .175 | .001 ± .003 | .034 ± .013 |
| [8](../runs/law/d8.json) | .267 ± .065 | .234 ± .131 | −.069 ± .091 | −.030 ± .022 |
| [16](../runs/law/d16.json) | .058 ± .027 | −.053 ± .132 | −.055 ± .046 | .009 ± .016 |

Training uses $`2^{18}`$ source-noise pairs and each evaluation scramble uses $`2^{15}`$. The full JSON files include the sender-only controls. The small 5D quintic gain is an exploratory result among multiple comparisons. It does not generalize across the other dimensions. The standard errors measure integration variability for fixed fits, excluding retraining variability.

## Round 1B · Can we learn a 16D codebook from samples?

[Training](../particles/vector/codebooks.py) · [Policies, training traces and paired scores](../runs/law/books.json)

Use the union $`\mathcal C=\bigcup_{j=1}^M(a_j+H)`$, where $`H`$ is the even-sum integer checkerboard scaled by $`9.6/\sqrt{2}`$. The trainable parameters are the $`M`$ shift vectors $`a_j\in\mathbb R^{16}`$. Each shift moves an entire repeated set of sites, giving an infinite codebook with only 512 parameters for $`M=32`$. This shares information across rare cells. With $`q`$ the nearest site of the union, use the baseline gain and slope. The sender is still optimal transport because $`f(x)=\beta x+(c-\beta)q`$ is the gradient of a convex potential for any such set and $`0\le\beta\le c`$.

A movement-only fit is periodic k-means. Add one penalty to account for how easily Bob confuses different signals. The overlap of two unit-covariance Gaussian densities, integrated as the square root of their product, is $`\exp(-\|s_i-s_j\|^2/8)`$. Use the surrogate

```math
\frac{0.04}{Nd}\sum_n\mathrm{dist}(x_n,\mathcal C)^2+
\frac{\lambda}{M}\sum_{i\ne j}\sum_{h\in H}
\exp\left(-\frac{\|a_i-a_j-h\|^2}{8}\right).
```

The first term uses sampled inputs. The second uses channel geometry and ignores the transmitted residual and unequal priors. Within-copy terms are constant at fixed spacing. The implemented sum truncates each integer index to three places on either side of the nearest integer, using the parity recurrence. This is a training proxy. Evaluation uses the actual sender and decoder.

```text
Initialize 32 shifts with Gaussian input samples
Assign each training input to its nearest shifted checkerboard point
Differentiate squared movement through the winning site
Add the derivative of the Gaussian overlap penalty
Update shifts by L-BFGS and refresh assignments at every trial
Evaluate the frozen codebook and its corresponding decoder on fresh draws
```

We train with 4,096 inputs and at most 90 optimizer iterations. Use the same start for movement alone and $`\lambda=0.35`$. For 64 shifts multiply spacing by $`2^{1/16}`$ to preserve nominal point density. That comparison changes both count and spacing. All methods use the same eight tilted scrambles of 4,096 joint draws. The reference is the [hand-designed 32 shifts](lattices.md) scored on these samples.

| 16D design | Movement | Estimation | Total ± SE |
|---|---:|---:|---:|
| 32 sampled shifts | .084524 | .022502 | .107026 ± .000321 |
| Fit movement only | .083782 | .018382 | .102164 ± .000380 |
| Fit movement and overlap | .083006 | .014644 | **.097650 ± .000220** |
| 64 shifts at matched density | .083344 | .016337 | .099682 ± .000420 |
| Hand-designed reference | .082194 | .011081 | **.093274 ± .000098** |

The channel penalty reduces held-out cost by $`0.004514\pm0.000456`$ relative to movement alone. The learned codebook trails the reference by $`0.004376\pm0.000148`$. Most of the gap comes from estimation. The 64-shift fit had less training data per shift, and one run cannot isolate the cause of its higher cost.

## Reproduction

Run from the project root after [setup](README.md#reproduce). The scripts read the saved baseline policies, including the 16D construction. The saved training traces include optimizer trial evaluations, which can increase even during a successful line search.

```sh
python -m particles.experiments.refit
python -m particles.vector.codebooks
python -m pytest -q
```

## Round 2 · Expand, merge and move whole families of sites

[Algorithm](../particles/vector/orbits.py) · [Results and search trace](../runs/law/orbits.json)

![Training, binary shifts and the effect of expanding the alphabet](figures/learning.png)

One representative stands for a whole translated checkerboard. Restrict its shift to a binary mask divided by two, in integer grid units. Begin with zero. Repeatedly add the mask whose minimum Hamming distance to the existing masks is largest. Break ties by the smallest integer mask. This scans $`2^{16}`$ masks, so we use it within a small block.

**Why stop at 32?** Two different masks differing in $`h`$ places give minimum squared distance $`h/4`$ in grid units. Each differing coordinate contributes at least $`1/4`$, and choosing the zero checkerboard point attains that distance. The checkerboard itself has minimum squared distance 2. Preserving that separation requires $`h\ge8`$.

At most 32 such masks coexist in 16 dimensions. Map bits to signs, normalize each row to a unit vector and let $`G`$ be their Gram matrix. Off-diagonal dot products are in $`[-1,0]`$, so $`G_{ij}^2\le-G_{ij}`$ for $`i\ne j`$. For $`M`$ masks, $`\sum_{ij}G_{ij}\ge0`$ gives $`\operatorname{tr}(G^2)\le2M`$. Cauchy–Schwarz on the eigenvalues now yields $`M^2\le16\operatorname{tr}(G^2)\le32M`$. The greedy run attains 32 and exactly recovers the [reference shift set](lattices.md). This proves a cardinality bound for this binary separation criterion only.

After expanding to 64, assign each shift closer than eight bits to an earlier retained representative and reassign the source by nearest-site lookup. This merge retains an existing representative. It returns exactly the 32-shift codebook. We also try moving all 512 entries with the previous overlap surrogate or fitting one shared spacing on a local grid.

| Choice | Movement | Estimation | Cost ± SE |
|---|---:|---:|---:|
| 8 shifts | .101825 | .006377 | .108201 ± .000078 |
| 16 shifts | .091678 | .008119 | .099796 ± .000099 |
| 32 shifts, also after merging | .082176 | .011145 | .093320 ± .000160 |
| 64 shifts, same spacing | .076817 | .029388 | .106205 ± .000260 |
| 32 shifts, free movement | .082283 | .011510 | .093794 ± .000154 |
| 32 shifts, fit spacing alone | .082605 | .010714 | .093319 ± .000147 |

The 64-shift row keeps $`a=9.6`$ and doubles the point density, unlike the matched-density trial in Round 1B. The added shifts all enter at Hamming distance six. They save movement but raise estimation loss sharply. Moving all entries from the separated start raises paired cost by $`0.000473\pm0.000077`$. The training objective is only a proxy for the control loss.

The spacing search tests 17 values from 9.40 to 9.80 on one tilted sample of size $`2^{14}`$. A separate sample of the same size selects the model among the six rows. The winner uses 9.625. On 12 held-out tilted scrambles with $`2^{13}`$ points each, its paired reduction relative to 9.6 is only $`0.0000011\pm0.0000219`$. There is no resolved advantage. The two panels of cost results in the plot use their own paired samples. Rerun with `python -m particles.vector.orbits` and `python scripts/learning.py`.
