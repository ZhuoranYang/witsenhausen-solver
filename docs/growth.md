# What does another particle buy?

[Run one fit](free.md) · [All adaptive stages](../runs/growth/README.md) · [Cost intervals](../runs/free/intervals.csv) · [Proofs for the moving particles](free-bounds.md)

## Who knows what?

**The classical problem gives Alice and Bob the same prior.** They design both rules together before the experiment. Only Alice sees the realized input. There are two different distributions in the control problem.

| Symbol | Meaning | Where it comes from |
|---|---|---|
| $`P`$ | Law of the input $`X`$ | Given as $`\mathcal N(0,25)`$ in the classical problem |
| $`Q`$ | Law of Alice’s signal $`S=a(X)`$ | Chosen indirectly through Alice’s rule. A particle has location $`s_i`$ and weight $`P(a(X)=s_i)`$ |
| $`\widehat P_n`$ | Empirical distribution of historical inputs | Optional substitute for $`P`$ in a separate learning experiment |

Suppose a design sends every input from $`-3`$ to $`3`$ to zero, and no others. The particle at zero has weight $`P(-3\le X\le3)=2\Phi(3/5)-1`$, about 0.4515. The solver computes this probability from the Gaussian CDF. Bob uses the **signal weights** to calculate the posterior mean after observing $`Y=S+Z`$. In operation Alice never has to estimate the input distribution.

If the source were unknown, an offline designer could instead use $`n`$ past observations and assign mass $`1/n`$ to each. For example, with 46 of 100 observations in that interval the estimated particle weight would be 0.46. That experiment asks how the two rules generalize to a new input. A numerical integration mesh is yet another object. Refining it changes the numerical calculation, without collecting any data.

## One round, by the numbers

![A zoomed comparison of Alice’s fine and compressed responses, savings by proposal, and the subsequent small improvements](../runs/free/rounds.png)

Take $`k=0.2`$ and a cap of 28. The better original start uses 27 signals. Its cost is 0.167104266488.

**Compress.** Pretend Bob cannot change his decoder. For each $`x`$, find the signal that minimizes $`k^2(x-s)^2+R_h(s)`$, where $`R_h`$ is the expected error of that particular Bob. A fine numerical mesh produced 2,795 occupied cells. These are temporary groups of inputs. For every adjacent pair, compute the extra cost of sharing one reoptimized signal. Join the cheapest pair, update its neighbors and repeat. After 2,767 joins, 28 groups remain. Reassign inputs, move signals off the mesh, and recompute the cuts. This proposal can shift many particles between branches at once.

**Compete.** The compressed solution is only one candidate. Also try moving the existing signals, splitting a single group if the cap permits, and retaining the current pair. Check each edit against the old Bob. The [guard](free-bounds.md) limits deterioration. For each survivor, refit Bob to that candidate's actual signal probabilities. Pick the smallest resulting cost.

| Candidate | Sites | Old Bob | Refitted Bob |
|---|---:|---:|---:|
| Keep current pair | 27 | 0.167104266488 | 0.167104266488 |
| Move existing sites | 27 | 0.167104266488 | 0.167104266488 |
| Split one group | 28 | 0.167093380331 | 0.167093374638 |
| Compress and polish | 28 | 0.167053015578 | **0.167052894693** |

In this round compression changes the allocation substantially. Local motion wins the next three rounds. The final reassignment with Bob frozen costs 0.167052042660. See [the complete transcript](../runs/free/run.log) under run 7. Across the 100 rounds of the 25 known-source fits, motion won 58 times, compression 40 and splitting twice. The guard rejected no proposal in that sweep. These counts describe which edit won at the visited states. They do not measure the causal effect of disabling an edit.

## Let the cap evolve

```sh
python -m particles --k 0.2 --budget 896 --response-tol 1e-5
```

Without `--response-tol`, the requested budget is used in a single fit. With it, the solver starts with a cap of seven or the specified maximum if smaller. At each larger cap, it compares the previous deployed controller, a continuation from that controller, and a fresh two-stage fit. It retains the lowest deployment cost on the design distribution. The actual number of signals may be smaller than the cap.

**Stop test.** For the selected Bob $`h`$ let

```math
V(h)=\mathbb E\min_{s\in\mathbb R}\{k^2(X-s)^2+R_h(s)\},
\qquad r=J(a,h)-V(h).
```

This is everything Alice could save by herself if she could choose any real signal. Recompute the numerical bracket $`[L,U]`$ for the **deployed** Bob. The last logged training round priced proposals under an earlier Bob. The gap endpoints are $`\max(0,J-U)`$ and $`\max(0,J-L)`$. Halve the audit mesh when the target lies inside the bracket, down to a default spacing of 0.000625. If the upper endpoint passes, stop. Otherwise double the cap, clipping the last jump to the specified maximum. The run reports `target` or `limit`.

![The five known-source runs stop at different caps, and the classical cost gap tracks an inverse-square curve](../runs/growth/progress.png)

The left panel measures a unilateral improvement. A poor pair can pass this test. For example, at the classical parameters let $`a=(1-\sqrt{1-4/25})/2`$. If Alice sends $`aX`$, Bob's best rule is $`aY`$ because $`25a^2/(1+25a^2)=a`$. Against that Bob, Alice's minimizing gain is $`0.04/(0.04+(1-a)^2)=a`$. Therefore $`r=0`$ while the team cost is 0.96. This example uses unrestricted linear rules. It explains why we need an independent comparison in the right panel.

## What can be quantified at fixed N?

With the true prior in the objective the learning correction vanishes. Write $`V_N`$ for the unknown best team cost over all choices of at most $`N`$ real signals. For our particular pair $`f_N`$,

```math
J(f_N)-J^\star
=\underbrace{V_N-J^\star}_{\text{representation}}
+\underbrace{J(f_N)-V_N}_{\text{optimization}}.
```

Both terms lie between zero and the total gap. We used the classical unrestricted comparison in [Zhang and Astra, v14, Theorem 6.1, equation (6.6)](https://doi.org/10.5281/zenodo.25402366) as an external input. The authors distinguish the sharp paper bound from the weaker lower bound established by their unconditional Lean checks. We did not independently verify their theorem. Our interval calculation below concerns only the achieved cost of each saved pair.

| Cap | Achieved cost | Total gap to the paper reference | $`N^2`$ × gap |
|---:|---:|---:|---:|
| 7 | 0.169478361352 | 0.002556051256 | 0.12525 |
| 14 | 0.167410038256 | 0.000487728161 | 0.09559 |
| 28 | 0.167052042660 | 0.000129732564 | 0.10171 |
| 56 | 0.166953394365 | 0.000031084269 | 0.09748 |
| 110 | 0.166930612488 | 0.000008302392 | 0.10046 |
| 112 | 0.166930304997 | 0.000007994902 | 0.10029 |

The values are rounded. The near-constant scaled gap after the first row is evidence for this family of fits. The [inverse-square representation theorem](free-bounds.md) is an upper bound for the best possible representation. It does not imply a sharp coefficient or global convergence of these runs.

**A lower bound on optimization error at 28 sites.** The default mesh gave a cost at least 0.16705204266002949. Another 28-site run with spacing 0.0025 gave a cost at most 0.16704700952800740. Since $`V_{28}`$ cannot exceed the latter cost,

```math
J(f_{28})-V_{28}\ge0.00000503313202209.
```

This conclusion uses our two feasible pairs alone. Combining the better controller with the paper lower bound gives $`V_{28}-J^\star<0.000124699433`$. This partially separates the two terms. We have no matching lower bound on the representation cost at 28 sites.

## How the fixed-policy cost intervals work

[Verifier](../particles/scalar/verify.py) · [Reproduction script](../scripts/free_intervals.py) · [Outward-rounded endpoints](../runs/free/intervals.csv)

The verifier interprets archived sites, cuts and Bob's prior as the exact binary64 numbers read from JSON. The price and input standard deviation are decimal parameters. Gaussian cell masses and first moments give movement by integration. Keep the archived Bob even when his prior differs from the deployed signal probabilities.

For the estimation cost write $`p_i`$ for Alice's actual masses, $`b_i`$ for Bob's positive prior weights and $`\phi`$ for the unit Gaussian density. Integrate

```math
F(y)=\sum_i p_i\phi(y-s_i)(s_i-h(y))^2,\qquad
h(y)=\frac{\sum_i b_i s_i\phi(y-s_i)}{\sum_i b_i\phi(y-s_i)}.
```

Choose an integer $`R\ge\max(1,\max_i |s_i|)`$. In the complex strip $`|\operatorname{Im} y|\le1/R`$, cancel the common Gaussian phase in the ratio. All remaining terms of the denominator have phase at most one radian in magnitude. Their real parts are at least half their magnitudes, so the denominator never vanishes and $`|h|\le2R`$. Each shifted Gaussian has integral of absolute value below two on both boundary lines. Hence each boundary integral of $`|F|`$ is at most $`18R^2`$.

For Fourier frequency $`\omega`$, shifting the contour to the decaying boundary bounds the transform by $`18R^2e^{-|\omega|/R}`$. The vertical edges vanish by Gaussian decay. Periodize $`F`$ at spacing $`d=1/(9R)`$ and sum its absolutely convergent Fourier series at zero. The nonzero frequencies $`2\pi j/d`$ contribute at most $`36R^2/(e^{18\pi}-1)`$ to the infinite trapezoid error. Truncating the sum at $`\pm(R+11)`$ adds at most $`8R^2e^{-121/2}`$ by monotonicity of each Gaussian tail beyond that cutoff and the real bound $`|s_i-h|\le2R`$.

The script adds both errors to the 160-bit ball arithmetic result. These intervals enclose a policy cost. The growth stopping test still uses floating-point response estimates, and the reference optimum has its own external assumptions.
