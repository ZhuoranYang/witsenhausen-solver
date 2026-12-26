# One decision problem, three numerical methods

[Home](README.md) · [Our complete algorithm](scalar.md) · [Scalar controls](ablation.md) · [Vector experiments](vector.md)

**What is a switch?** Fix Bob's decoder. For some inputs Alice may prefer to move the state toward the origin. For others she may prefer to send a larger, easier-to-recognize signal. At a switch these two plans cost exactly the same. The set of inputs where this happens lives in Alice's **source space**. Bob need never see the boundary.

![A scalar threshold, a straight particle boundary and a curved branch boundary](figures/switches.png)

The right panel is a worked quadratic example below. The dashed line illustrates a change in relative cost. These are explanatory models, separate from the measured runs.

## A common equation

Let $`X\sim N(0,\sigma^2 I_d)`$, $`S=f(X)`$ and $`Y=S+Z`$ with independent $`Z\sim N(0,I_d)`$. Write $`K=k^2`$. We use squared Euclidean loss and omit the common factor $`1/d`$ from the equations. Alice and Bob minimize

```math
\mathbb E\left[K\lVert X-S\rVert^2+\lVert S-h(Y)\rVert^2\right].
```

Given Alice, let $`Q=f_\#P_X`$ denote the distribution of $`S`$. Bob uses the conditional mean

```math
h_Q(y)=\frac{\int s\phi_d(y-s)\,dQ(s)}{\int\phi_d(y-s)\,dQ(s)}.
```

Now freeze that function. Define the **price of sending** $`s`$ due to Bob's residual error and the total cost at input $`x`$ by

```math
R(s)=\int\lVert s-h_Q(y)\rVert^2\phi_d(y-s)\,dy,\qquad
C(x,s)=K\lVert x-s\rVert^2+R(s).
```

The dependence of $`R`$ on the current law matters. It changes after each policy update. For a first variation we can freeze Bob by the [conditional-mean identity](scalar.md#1-from-a-team-to-a-law). With $`e=s-h_Q(s+Z)`$,

```math
G(x,s)=\nabla_s C(x,s)=2K(s-x)+\mathbb E[2e+Z\lVert e\rVert^2].
```

At an unrestricted team optimum Alice must choose a global minimizer of $`C(x,\cdot)`$ almost everywhere. A local interior minimizer satisfies $`G=0`$. Multiple roots can be maxima or more expensive local minima. That distinction is why a small stationarity residual by itself cannot prove optimality.

## Zhang — solve the smooth pieces and match costs at switches

[The released fit routine](https://github.com/kzhang66/kzhang66.github.io/blob/master/assets/Witsenhausen-Counterexample/code/fit_costs/solver/collocation.py#L14-L69) takes a scalar branch count $`B`$, degree $`D`$, a finite endpoint $`T`$, an initialization and a symmetry choice. On $`[0,T]`$ let $`0=b_0\lt \cdots\lt b_B=T`$. On branch $`j`$ write

```math
f_j(x)=\sum_{\ell=0}^{D} a_{j\ell}T_\ell\left(\frac{2x-b_{j-1}-b_j}{b_j-b_{j-1}}\right),
\qquad T_\ell(\cos\theta)=\cos(\ell\theta).
```

The unknowns are equivalently the values $`v_{jr}`$ at the $`D+1`$ rescaled Chebyshev extrema $`x_{jr}`$, the $`B-1`$ interior switches, and one constant tail value $`s_\infty`$. Odd reflection supplies the negative side. Rebuild $`h_Q`$ from quadrature over these branches for each residual evaluation. Solve the square system

```math
G(x_{jr},v_{jr})=0\qquad \text{at every node},
```

```math
C(b_j,f_j(b_j))=C(b_j,f_{j+1}(b_j))\qquad 1\le j\lt B,
```

```math
G(\mathbb E[X\mid X\gt T],s_\infty)=0\qquad \text{on the constant tail}.
```

Both branches have a value at a shared endpoint. Their **costs** match even if their **outputs** jump. The terminal cutoff $`T`$ is supplied. The interior switches move during root solving. [The export pass](https://github.com/kzhang66/kzhang66.github.io/blob/master/assets/Witsenhausen-Counterexample/code/fit_costs/solver/collocation.py#L72-L125) then fits continuous piecewise linear splines within each retained branch.

```text
Choose B, D, T and seed branch heights and switches
Repeat inside the nonlinear root solver
    Interpolate nodal values and integrate the induced law to update Bob
    Evaluate all stationarity, switch and tail residuals jointly
    Update branch values, switches and tail value
Check residuals, ordering and observation range
Allocate knots and project each branch into a weighted linear spline
```

This describes generating candidate controllers. The [project's verification work](https://github.com/kzhang66/kzhang66.github.io/tree/master/assets/Witsenhausen-Counterexample) is a separate task.

## Zhu — optimize a quantizer or a discretized transport map

It matters which algorithm we compare. [Zhu's finite-level formulation](https://arxiv.org/pdf/2609.18992v2#page=40) restricts Alice to $`n`$ letters $`s_i`$. Let $`A_i`$ be the input cells, $`w_i=P_X(A_i)`$ and $`m_i=\mathbb E[X\mid A_i]`$. Zhu's $`\Psi(s)`$ is exactly $`R(s)`$ here, by expanding the square. At a stationary site

```math
0=\int_{A_i}G(x,s_i)\,dP_X(x)
=w_i[2K(s_i-m_i)+\nabla R(s_i)].
```

The finite-level condition is the **cell average** of Zhang's pointwise condition. Equivalently, $`G(m_i,s_i)=0`$ since $`G`$ is affine in $`x`$. If mass can change, Alice compares letters by

```math
A_i=\left\{x:\ \lVert x-s_i\rVert^2+R(s_i)/K
\le \lVert x-s_j\rVert^2+R(s_j)/K\ \text{for every }j\right\}.
```

This is a power diagram. For ordered scalar neighbors the threshold is

```math
b_i^*=\frac{s_i+s_{i+1}}2+
\frac{R(s_{i+1})-R(s_i)}{2K(s_{i+1}-s_i)}.
```

| Part of Zhu's paper | What moves |
|---|---|
| [Algorithm 1 and §4](https://arxiv.org/pdf/2609.18992v2#page=40) | In the equal-mass problem the source quantiles stay fixed and projected descent moves ordered levels |
| [Proposition 4.9 and Remarks 4.12–4.13](https://arxiv.org/pdf/2609.18992v2#page=46) | The full program allows both levels and thresholds. A generalized Lloyd iteration alternates a corrected centroid update with a corrected assignment. The paper discusses splitting and continuation |
| [Algorithm 2](https://arxiv.org/pdf/2609.18992v2#page=78) | Seed a map on a source grid from a smoothed staircase, optimize its values by L-BFGS-B with odd symmetry, then check monotonicity |
| [§6, Figures 19–23](https://arxiv.org/pdf/2609.18992v2#page=64) | Vector theory gives the power assignment. The reported computations use ordinary nearest-site cells and check the size of the offset correction |

```text
Generalized Lloyd iteration for the full finite problem
    Recompute cell means, masses and Bob
    Move levels toward m_i − ∇R(s_i)/(2K) with a descent check
    Refresh Bob and compute corrected thresholds or power assignments
    Damp the assignment update and check the new objective
    Repeat until the stopping rule is met
```

For Algorithm 2, grid points $`x_j`$ with prior weights $`p_j`$ carry values $`u_j=f(x_j)`$. The continuum-noise version of its discrete objective is $`K\sum_j p_j\lVert u_j-x_j\rVert^2+M(\sum_j p_j\delta_{u_j})`$ with derivative $`p_jG(x_j,u_j)`$. Optimizing a fixed prior grid differs from moving the boundaries of Gaussian intervals.

## Our solver — adapt the alphabet and couple the updates

At fixed scalar count the variables are interleaved $`z=(s_1,b_1,s_2,b_2,\ldots)`$. The unscaled gradient is exactly

```math
g_{s_i}=w_iG(m_i,s_i),\qquad
g_{b_i}=2K p_X(b_i)(s_{i+1}-s_i)(b_i-b_i^*).
```

In particular, both equations vanish at the same regular interior stationary configurations as Zhu's full scalar equations. Dividing $`g_{s_i}`$ by $`w_i`$ gives the fixed-mass Wasserstein gradient. We use the joint step $`z^+=z-\eta B^{-1}g`$, where $`B^{-1}`$ denotes the damped tridiagonal preconditioner with a limited-memory quasi-Newton correction. Backtracking recomputes Bob and checks the cost.

```text
For centered and jump starts independently
    Remove whole groups when doing so decreases cost
    Relax sites and cuts together
    Try group removal and distant tail insertions, relaxing after acceptance
    Split cells in local batches, then redistribute within a fixed budget
Select by atomic cost and verify by direct Gaussian sums
Optionally compress local affine approximations and evaluate the actual export
```

The [full algorithm](scalar.md) gives the priority formula and stopping rules. The [free-site vector pilot](vector.md) uses a damped joint fixed-point update for sites and power offsets. The [structured search](algorithm.md#small-vectors) tunes shared lattice parameters separately. The pilot is particularly close to Zhu's generalized Lloyd proposal. Our [experiments](vector.md) isolate the assignment correction within our own solver. They do not benchmark Zhu's software.

**Another shared equation.** Differentiating $`G(x,f(x))=0`$ on a regular scalar branch gives $`(2K+R''(f(x))) f'(x)=2K`$. The leading cost of perturbing that branch with Bob fixed is weighted by

```math
\tfrac12 p_X(x)(2K+R''(f(x)))=\frac{Kp_X(x)}{f'(x)}.
```

The right-hand side is Zhang's projection weight. The left-hand side motivates our local regression weights before clipping and discretization. The same local geometry explains why both methods can select similar slopes.

## What moves when a switch moves?

### Fixed letters give flat faces

Take two distinct sites $`s_i,s_j`$ in $`\mathbb R^d`$. Cancelling the common $`K\lVert x\rVert^2`$ in the tie equation leaves

```math
2(s_j-s_i)^\top x=\lVert s_j\rVert^2-\lVert s_i\rVert^2+
\frac{R(s_j)-R(s_i)}{K}.
```

For $`s_i=(-1,0)`$ and $`s_j=(1,0)`$ this says $`x_1=(R(s_j)-R(s_i))/(4K)`$. If Bob becomes worse at estimating letter $`j`$, the line moves right and fewer inputs use $`j`$. Moving the sites can also rotate the line. Only the part where both beat all other options is an active face. The code recovers all such faces implicitly by comparing costs.

### Smooth competing branches can give curved faces

For a vector extension of Zhang's branch method, suppose $`u_i(x)`$ and $`u_j(x)`$ are two local minima in signal space. Write $`V_i(x)=C(x,u_i(x))`$ and $`F_{ij}=V_i-V_j`$. The active switch set is

```math
\Gamma_{ij}=\{x:F_{ij}(x)=0,\ V_i(x)\le V_\ell(x)\text{ for all }\ell\}.
```

Since $`G(x,u_i(x))=0`$, the chain rule cancels the term involving $`D u_i`$ in the value derivative. Thus

```math
\nabla_x V_i=2K(x-u_i(x)),\qquad
\nabla_x F_{ij}=2K(u_j(x)-u_i(x)).
```

At a regular two-way tie between distinct outputs the normal is parallel to the jump vector. If that vector changes direction along the interface, the interface bends. Locally the tie set has dimension $`d-1`$, giving a point in 1D, a curve in 2D and a surface in 3D. Triple ties and vanishing jumps require separate treatment.

**Worked example for the figure.** Approximate two local wells of the frozen risk by $`R_A(s)=(s_1+1)^2+s_2^2/3`$ and $`R_B(s)=(s_1-1)^2+s_2^2+c`$, and take $`K=1`$. This is a toy local model, with no claim that these wells are a Gaussian posterior risk. Minimizing each quadratic plus $`\lVert x-s\rVert^2`$ gives

```math
u_A(x)=((x_1-1)/2,3x_2/4),\qquad V_A=(x_1+1)^2/2+x_2^2/4,
```

```math
u_B(x)=((x_1+1)/2,x_2/2),\qquad V_B=(x_1-1)^2/2+x_2^2/2+c.
```

The tie curve is $`x_1=x_2^2/8+c/2`$. Raising $`c`$ from zero to $`0.84`$ shifts it right by $`0.42`$. In the fixed-letter panel the same shift occurs for a price increase of $`1.68`$ at $`K=1`$. [Rebuild the illustration](../scripts/switches.py).

More generally, if a parameter $`\theta`$ changes Bob or the fitted branches, differentiating $`F_{ij}(x(\theta),\theta)=0`$ gives the signed normal speed

```math
\frac{dx}{d\theta}\cdot\frac{\nabla_x F_{ij}}{\lVert\nabla_x F_{ij}\rVert}
=-\frac{\partial_\theta F_{ij}}{\lVert\nabla_x F_{ij}\rVert}.
```

For an explicit 2D policy with a circular switch, see the [radial tail experiment](tails.md). It prescribes a jump and verifies a cost improvement. It leaves the optimal boundary unknown.

A direct generalization of scalar collocation would have to enforce indifference across the interface and integrate each branch over its changing region. **An explicit surface mesh is optional.** One alternative is to evaluate several local branches at each integration point, choose the cheapest, and rebuild Bob. The active regions then change implicitly. This is a proposed hybrid, separate from the released Zhang code and from our current vector experiments.

## Which parts scale?

| Method | What survives for $`d\gt 1`$ | Main obstacle |
|---|---|---|
| Zhang-style branch fit | Vector stationarity and equal-cost matching | Finding branches and integrating their changing domains. A naive tensor polynomial uses $`(D+1)^d`$ nodes per branch |
| Zhu-style finite quantizer | Corrected centroids and power cells | Estimating cell moments and summing a large Gaussian mixture |
| Our vector pilot | Same geometry, joint damped moves, empirical cell moments, adaptive split | Dense posterior comparisons, sparse tail samples, and growing codebook size |

The polynomial count is the cost of one naive extension, never a lower bound on all branch algorithms. Likewise the particle representation avoids a tensor mesh but can still need exponentially many letters. See [a cardinality bound and measured costs](vector.md).
