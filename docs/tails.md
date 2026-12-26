# How can a rounded tie hide a strict improvement?

[Original blind fits](blind.md) · [All 28 policies and search paths](../runs/tails/README.md) · [Bound](../particles/vector/tails.py) · [Experiment](../scripts/tails.py)

At $`k=0.75`$ and $`\sigma=5`$ our scalar search merged to one line. Modify it only when $`|X|\ge71`$, more than fourteen standard deviations from zero. Send a signal of magnitude $`73.987876389`$ with the sign of the input. Bob switches to the same magnitude when $`|Y|\ge72.987494454`$ and uses the sign he sees. With the exact linear rules elsewhere this saves **more than** $`10^{-48}`$ in expected cost. Ordinary sampling would almost certainly never see the change.

[Lu and Li, §2.3](https://arxiv.org/pdf/2610.25853v2#page=5) use a remote scalar signal to prove strict improvement. We adapt the idea to a sphere, give a finite bound and check explicit radii in each of the 28 remaining settings. This experiment uses the analytic linear solution. It does **not** change the blind fit count of 89 numerical improvements among 117 cases. We have no useful estimate of the distance to the optimum from this argument alone.

## A switch on a sphere

Take independent $`X\sim N(0,25I_d)`$ and $`Z\sim N(0,I_d)`$, set $`Y=S+Z`$, and write $`K=k^2`$. Let $`a,b`$ be the optimal linear gains and $`s^2=1+25a^2`$. Our rules for radii $`T<B<C`$ are

```math
S(x)=\begin{cases} ax & \|x\|<T \\ Cx/\|x\| & \|x\|\ge T,\end{cases}
\qquad
h(y)=\begin{cases} by & \|y\|<B \\ Cy/\|y\| & \|y\|\ge B.\end{cases}
```

In 2D Alice keeps the direction and places the outer mass on a circle. The jump at radius $`T`$ has size $`C-aT`$. This is a feasible switch we prescribe. [Zhang's indifference condition](comparison.md) would be an additional requirement if we were solving for the optimal boundary. In transport terms this sender is the gradient of a radial convex function with radial derivative $`ar`$ inside and $`C`$ outside. It therefore realizes quadratic optimal transport to its signal law. Bob is deliberately simple. Refitting him to the posterior mean can only improve the bound.

## Which line are we beating?

The [linear reduction](algorithm.md#why-the-sufficient-condition-extends-to-independent-coordinates) gives the best cost per coordinate among linear matrix policies by minimizing

```math
L(a)=25K(1-a)^2+\frac{25a^2}{1+25a^2},\quad
b=1-s^{-2},\quad K(1-a)=a/s^4.
```

For the four prices $`k\ge 3/4`$, the minimizer is the unique stationary point in $`(0.99,1)`$. Indeed, the derivative is negative below zero and positive above one. On the intervals with endpoints $`0,1/4,3/4,0.99`$, the ratio $`a/[(1-a)(1+25a^2)^2]`$ is bounded above respectively by $`1/3,3/(1+25/16)^2,99/(1+225/16)^2`$, each below $`9/16`$. From 0.99 to 1 it increases to infinity, as its derivative has the sign of $`1+25a^2(4a-3)`$. The solver isolates the root by rational bisection.

## Bound the difference before taking expectations

Write $`r=\|X\|`$, $`p=P(r\ge T)`$, and use $`E_T`$ for expectation conditional on that tail. We bound total loss there before dividing by dimension. Under the old line the conditional loss is $`L_T`$. Alice's new movement costs $`M`$.

```math
L_T=K(1-a)E_T[r^2]+db^2,\qquad M=K E_T[(r-C)^2].
```

The first equality uses $`K(1-a)^2+a^2(1-b)^2=K(1-a)`$. Three terms cover everything else.

1. **Detection.** On the tail write $`S=Cu`$ and $`Y=\rho v`$ for unit vectors. Since $`\|Z\|^2=(C-\rho)^2+C\rho\|u-v\|^2`$, on $`\rho\ge B`$ the squared error is at most $`(C/B)\|Z\|^2`$. Its contribution is bounded by $`D=dC/B`$. In 1D only a sign reversal hurts, giving $`D=4C^2 Q(B+C)`$.
2. **Miss.** If $`\rho<B`$, the parallel component of the noise is below $`-w=B-C`$. Integrate $`\|(1-b)Cu-bZ\|^2`$ over that larger half-space. With $`m=(1-b)C`$, standard normal density $`\phi`$ and survival function $`Q`$, this gives

```math
H=(m^2+db^2)Q(w)+(2bm+b^2w)\phi(w).
```

3. **False alarm.** On the body Alice is unchanged. Drop Bob's old nonnegative error on a false alarm and extend the new error integral to the whole **old** channel. Conditional on its observation, the old signal has mean $`bY`$ and covariance $`bI_d`$. Hence with $`R\sim s\chi_d`$, the extra unconditional cost is at most

```math
F=E[(db+(bR-C)^2)\mathbf 1_{\{R\ge B\}}].
```

The per-coordinate cost $`J`$ therefore satisfies

```math
L(a)-J\ \ge\ \frac{p}{d}\underbrace{\left(L_T-M-D-H-F/p\right)}_{G}.
```

This subtraction is practical even when $`p`$ is much smaller than the smallest positive double. We only need to prove $`G>0`$.

## Why the search works

For fixed dimension, choose fixed ratios $`s/5<B/T<C/T<1+\sqrt{1-a}`$. As $`T`$ grows the false alarm decays exponentially faster than the source tail, the miss term tends to zero and detection costs stay bounded. The leading terms of $`L_T-M`$ are $`KT^2[(1-a)-(C/T-1)^2]`$, positive in this window. The finite search tries thresholds closer to the lower edge to keep the source tail as large as possible. The verified inequality above applies to every candidate without using asymptotics.

For $`U\sim\chi_d`$ all required integrals use only

```math
E[U^j\mathbf 1_{\{U\ge t\}}]=
2^{j/2}\frac{\Gamma((d+j)/2,t^2/2)}{\Gamma(d/2)},\qquad j=0,1,2.
```

The [implementation](../particles/vector/tails.py) uses the upper incomplete gamma recurrence starting from the exponential and complementary error function. After search at 160 bits it recomputes the selected policies using Arb interval arithmetic at 256 bits and verifies the saved integer exponents at 384 bits. [Tests](../tests/test_tails.py) compare the moments to SciPy and the first scalar case to direct integration. This is a numerical enclosure with a mathematical derivation, without a formal proof assistant.

**Precision matters.** Each policy uses the exact algebraic gains just defined. The decimal thresholds are exact rationals. A floating-point approximation to the gains can introduce more loss in the body than the entire tail saving. The stored exponents support strict inequalities for the specified mathematical policies. They do not give a visible leaderboard improvement.
