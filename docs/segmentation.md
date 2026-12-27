# When is a dynamic program worth running?

Alice has a fixed number of signals. Spending one more signal near zero means taking one away somewhere else. In one dimension there is an exact way to allocate that budget **for a given Bob on two finite grids**. We can also approximate it by merging neighboring groups. The two choices share the same objective. This makes it possible to measure the price of the shortcut.

The [28-start comparison](../runs/segmentation/README.md) favors using both. For a quick result try greedy. For an accurate scalar fit try the full dynamic program (DP) at least once. Always retain the best pair seen. The optional function below leaves the original [free solver](free.md) unchanged.

```python
from particles.scalar.free import initialize
from particles.scalar.response import Bob
from particles.scalar.segmentation import audited
from particles.scalar.transport import Source

source, k, budget = Source(sigma=5), 0.2, 112
start = initialize(source, k, budget)
for method, cells in audited(source, k, budget, start, greedy_steps=2):
    print(method, len(cells.sites), Bob(cells).score(cells))
```

Set `greedy_steps=0` for an immediate DP. With two greedy calls the final DP can inspect a different receiver. In a nonconvex problem the order can matter.

[From finite decisions to continuous controllers](lift.md) · [Precision and ablations](../runs/lift/README.md)

## What the dynamic program solves

Write $`K=k^2`$. For fixed Bob $`g`$, let $`R_g(v)=\mathbb E[(v-g(v+Z))^2]`$ and $`C_g(x,v)=K(x-v)^2+R_g(v)`$. For any two signals the difference between their costs is affine in $`x`$. The larger signal becomes more attractive as $`x`$ increases. Thus we may assign ordered source intervals to ordered signals.

Discretize possible cuts into $`M`$ elementary source cells. Pick a common finite signal menu $`S`$. For consecutive elementary cells $`[i,j)`$ let $`p,m,q`$ denote integrated mass, first and second moments. Their optimal single-signal cost is

```math
W(i,j)=Kq+\min_{v\in S}\big\{p(Kv^2+R_g(v))-2Kvm\big\}.
```

The minimizing signal is the cheapest row at the conditional mean $`m/p`$. With $`\Phi_g(u)=\max_{v\in S}\{uv-v^2/2-R_g(v)/(2K)\}`$, the cost is $`Kq-2Kp\Phi_g(m/p)`$. This is the Bregman quantization formulation. The same convex potential prices both a local merge and a complete segmentation.

Discard zero-mass cells. Allow repeated sites to use fewer than $`N`$ distinct values. The last segment starts at some $`i`$, so

```math
F_1(j)=W(0,j),\qquad
F_r(j)=\min_{r-1\le i<j}\{F_{r-1}(i)+W(i,j)\}.
```

The answer is $`F_{\min(M,N)}(M)`$. Every elementary interval contributes its second moment exactly once. The [implementation](../particles/scalar/segmentation.py) also subtracts the sum of elementary best costs. These common terms cancel in comparisons. This leaves `grouping_loss`, the extra cost of pooling cells. Compare this loss only on identical grids under identical receivers.

### Why we can skip most candidate splits

For $`a<b<c<d`$ the interval prices obey the Monge inequality

```math
W(a,c)+W(b,d)\le W(a,d)+W(b,c).
```

Choose signals $`u,v`$ minimizing the union $`[a,d)`$ and overlap $`[b,c)`$, respectively. Suppose $`v\ge u`$. Serve $`[a,c)`$ with $`u`$ and $`[b,d)`$ with $`v`$. Compared with the right side, only the right strip changes from $`u`$ to $`v`$. Its cost cannot rise because $`C_g(x,v)-C_g(x,u)`$ is nonincreasing and its mean on the overlap is nonpositive. When $`v<u`$, reverse the assignments and use the left strip. An empty overlap can use the union signal twice. Optimizing the two proposed intervals proves the inequality.

The predecessor values add row constants. If the leftmost optimal split for a later endpoint lay strictly to the left of that for an earlier endpoint, both splits would be feasible for both columns. The inequality would force a tie at the earlier endpoint, contradicting leftmost selection. Thus the split indices are nondecreasing. Solve the middle column and reuse its split as an upper bound on the left and a lower bound on the right.

The code batches all searches at the same recursion depth. Each depth scans a total of $`O(M)`$ candidates per layer, including shared endpoints. There are $`O(NM\log M)`$ interval queries and $`O(NM)`$ storage for backtracking. Each query uses cumulative moments and a binary search over active rows. The floating-point implementation was compared with exhaustive enumeration on small instances. Rounding in near ties can affect decisions.

## Keeping the proof when some calls are heuristic

Write $`J_t`$ for the current pair cost after refitting, $`D_t`$ for the continuous minimum with Bob fixed and at most $`N`$ signals, and $`V(g_t)`$ for the minimum with unrestricted signals. Let $`A`$ be the nonempty set of iterations where a candidate is guaranteed to have frozen cost at most $`D_t+\eta_t`$. A DP is one way to produce such a candidate. Keep that candidate eligible and also keep the incumbent.

Refitting Bob cannot increase cost. Hence on a checked round,

```math
J_t-D_t\le J_t-J_{t+1}+\eta_t .
```

Between checks, **any** update that does not increase cost is allowed. The sum of decreases on checked rounds is bounded by the total decrease. If $`J_N^\star`$ is the best joint cost with at most $`N`$ signals, then

```math
\min_{t\in A}(J_t-D_t)
\le \frac{J_0-J_N^\star+\sum_{t\in A}\eta_t}{|A|}.
```

A single check gives a local statement for the receiver **entering** that check. For the unrestricted sender add $`D_t-V(g_t)`$, the [representation error](free-bounds.md). The joint gap includes $`V(g_t)-J^\star`$, which neither method controls. A floating-point trace alone cannot establish these inequalities for exact costs.

### What belongs in the approximation error?

The following conservative bound separates truncation, rounding and search. Assume a bounded receiver $`|g|\le G`$ as for a finite posterior mean, unit Gaussian noise and a source density bounded by $`F`$. Use a signal grid on $`[-B,B]`$ of maximum spacing $`d`$ including both endpoints and zero. Use a cut grid on $`[-T,T]`$ of maximum spacing $`h`$ including both endpoints and two exterior cells. Take $`L\ge0`$ with $`B\ge L+\sqrt{L^2+R_g(0)/K}`$.

1. Replace all sites outside the signal range by zero. On $`|x|\le L`$ this can only help. Else charge at most $`Kx^2+R_g(0)`$. Reassign by the cheapest row.
2. Clamp exterior cuts to the cut range and round interior cuts to their nearest grid points, preserving order and coalescing ties. Outside $`[-T,T]`$ charge the entire new cost. Inside, adjacent rows agree at an original power boundary $`c`$. Moving it by $`\delta`$ costs at most $`KF(v_{j+1}-v_j)\delta^2`$ by integrating their linear difference. Summing telescopes over the signal span.
3. Reoptimize one continuous signal in $`[-B,B]`$ per rounded interval. An endpoint is already on the grid. At an interior minimizer the derivative vanishes. Rounding costs at most $`Hd^2/8`$ after summing the masses, where $`H`$ bounds the absolute second derivative of the conditional row in its signal. Differentiating the translated Gaussian density twice and using Cauchy–Schwarz gives $`H=2K+2+4(B+G)+\sqrt{2}(B+G)^2`$.
4. Suppose all tabulated risks have error at most $`\epsilon`$, the returned segmentation is within $`\rho`$ of the computed mesh minimum, and selection adds at most $`\tau`$ in true cost. Charge risk error for both the comparator and the chosen partition. Reassignment of the raw sites under exact risk can only help. Include any inexact reassignment in $`\tau`$.

A sufficient allowance is the sum

```math
\begin{aligned}
\eta_t={}&\mathbb E[(KX^2+R_g(0))\mathbf1_{\{|X|>L\}}]\\
&+\mathbb E[(K(|X|+B)^2+(B+G)^2)\mathbf1_{\{|X|>T\}}]\\
&+KFBh^2/2+Hd^2/8+2\epsilon+\rho+\tau .
\end{aligned}
```

Exact arithmetic DP makes $`\rho=0`$. A greedy segmentation has $`\rho`$ equal to its computed excess over DP on the same two grids. Without computing DP, the total merge loss is a conservative upper bound because the elementary best costs are a lower bound. This is how an approximate solver can fit the same theorem. The displayed bounds can be loose. Our [interval evaluations](growth.md) enclose achieved policy costs only. We have not validated a numerical value for every term in $`\eta_t`$.

## Implementation choices

- [Mesh construction](../particles/scalar/response.py) evaluates Gaussian risk by convolution and builds a lower envelope. For the fine comparison we sample the same cubic spline more densely. This reduces signal rounding while leaving the original risk interpolation error.
- [Greedy](../particles/scalar/response.py) prices adjacent pairs using the same conditional-mean lookup as DP. Every merge is irreversible within that call. DP revisits all allocations implicitly.
- [Joint polish](../particles/scalar/joint.py) changes sites and cuts using a preconditioned quasi-Newton step. At the refitted receiver the first variation in Bob vanishes by least squares. Site derivatives are $`p_i[2K(s_i-\mu_i)+R'_g(s_i)]`$. A cut derivative is its source density times the left row cost minus the right row cost, with the density multiplying the entire difference. The line search refits Bob. A separate quadrature checks the returned pair.
- [Selection](../particles/scalar/segmentation.py) compares the incumbent, the raw sites reassigned by power cells, and the polished candidate after refitting Bob. The extra option protects against a poor polish. The older solver remains useful as a further competing start.

In higher dimensions there is no single order of power cells to exploit. The incumbent and approximation arguments still apply if another method supplies the candidate and error bound. The scalar recurrence itself does not transfer.
