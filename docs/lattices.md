# How far can lattice particles take us?

[Home](README.md) · [Free particles](vector.md) · [Derivations](comparison.md) · [Saved policies and scores](../runs/structured)

**Start with a triangular lattice in 2D. Its nearest-point regions are hexagons.** There are two ways to build on this idea. For a small fixed alphabet we can move each site independently. For a large alphabet we can apply the same local refinement inside every cell. The experiments below separate these approaches.

All results use simultaneous decisions, independent $`X\sim N(0,25I_d)`$ and $`Z\sim N(0,I_d)`$, $`k=0.2`$, and cost **per coordinate**. Alice sees the whole block and Bob sees the whole noisy block. All numbers here are numerical evaluations of feasible policies. The [23-setting sweep](results.md) uses a separate training budget and independent integration draws.

![Cost by dimension, local particle resolution and large-block comparisons](figures/dimension-sweep.png)

## 1. Where the published comparisons apply

| Work | Question answered | Relevance to these runs |
|---|---|---|
| [Zhu, §6 and Figs. 19–23](https://arxiv.org/pdf/2609.18992v2#page=64) | Vector stationarity, power-cell geometry and approximation by finite laws. All five vector figures use $`d=2`$ | Fig. 19 provides a nine-site comparison. Fig. 20 varies the number of sites. Figs. 21–23 change the source or price |
| [Grover, Park and Sahai, Theorem 4](https://arxiv.org/pdf/1003.0514#page=15) | Finite-length lower bounds and approximation guarantees for lattice and simple strategies | Provides a guarantee across dimensions and parameters. The uniform factor in this version is below 1600. Its tighter numerical factor of eight concerns the scalar setting |
| [Grover, Wagner and Sahai](https://arxiv.org/pdf/1306.5018#page=1) | Joint communication and control as block length grows, including the zero-message case | An asymptotic comparison. A random-code achievability result does not score a specific 5D encoder |
| [Zhao, Oechtering and Le Treust, 2026 revision](https://arxiv.org/abs/2401.16926v3) and [their feedback work](https://arxiv.org/abs/2408.03037) | Which costs are attainable under causal information and feedback | Alice's access to the input differs. These policies belong in a separate comparison |

Zhu explicitly discusses the possibility of improving a product grid with a [hexagonal start](https://arxiv.org/pdf/2609.18992v2#page=66). The additive first variation explains why a separable configuration can be stationary even when a different arrangement is better. The decreasing sequence of **global** finite-alphabet optima in that framework gives no success guarantee for a particular initialization.

## 2. A fair nine-site comparison

[Source](../particles/experiments/planar.py) · [Results](../runs/structured/planar.json)

Zhu's Fig. 19 reports roughly $`0.42`$ for the **sum** over two coordinates. The [published rounded levels](https://arxiv.org/src/2609.18992v2/anc/vector_solution.json) form $`\{-7.059,0,7.059\}^2`$. A nearest-site encoder on this product factors into two scalar encoders. For one axis the two tail masses are $`\Phi(-7.059/10)`$. Integrate the movement analytically and the conditional-mean estimation risk by one-dimensional quadrature. This yields **0.21243325 per coordinate** under the continuous source and a refitted posterior. The published mesh and this reconstructed policy need not give identical answers.

For our free-site controls, keep the same number of letters and vary the start. Apply [joint site and power-offset updates](vector.md) with up to 35 accepted steps. The grid starts have equal spacing on each axis. Staggered starts shift alternate rows by half a spacing and use a vertical separation of $`\sqrt{3}/2`$ spacings. The ring starts with a central site and eight on a circle.

| Start | Letters | Held-out cost | One source SE |
|---|---:|---:|---:|
| Zhu rounded product, fixed with nearest assignment | 9 | 0.21243325 | deterministic integration |
| Ring | 9 | 0.21732399 | 0.00000153 |
| Square, initialized at the published levels | 9 | 0.21223933 | 0.00000149 |
| Staggered | 9 | **0.20271287** | 0.00000178 |
| Square | 25 | 0.17113678 | 0.00000098 |
| Staggered | 25 | **0.15692255** | 0.00000089 |

![Optimized planar cells and sites at matched counts](figures/lattice-starts.png)

The staggered run lowers cost by about **4.58%** relative to the reconstructed nine-site reference. The ring loses. This test compares starts and final policies, without timing Zhu's code or claiming the best possible nine-site solution. The 25-site square run is our own control. Training used $`2^{16}`$ input points and $`2^{11}`$ tilted noise points plus reflections. Evaluation froze both policies, including the decoder priors, and used eight fresh source scrambles of $`2^{18}`$ points. A conditional noise grid on $`[-9,9]^2`$ at steps 0.10 and 0.15 differed by less than $`1.4\times10^{-8}`$ in every site risk. This discrepancy is a diagnostic.

## 3. Larger alphabets without a list of all sites

[Policy implementation](../particles/vector/structured.py) · [Training and evaluation](../particles/vector/sweep.py)

Write $`\Lambda`$ for a lattice with minimum distance $`a`$. Let $`q`$ be its nearest point to $`x`$ and $`u=x-q`$. Our shared controller is

```math
S=cq+\beta T(u).
```

The flat baseline sends $`q`$. For a discrete refinement, $`T`$ sends each coordinate of $`u`$ to its nearest level in a shared one-dimensional table. For the affine version $`T(u)=u`$. At $`d=5`$, a table of 27 levels gives up to $`27^5=14,348,907`$ combinations **per outer cell**. Only some intersect its actual shape. We store 27 values and apply them coordinate by coordinate. This is a structured, countably infinite outer alphabet. The local levels share parameters across cells and axes. They are not millions of separately optimized sites.

### Nearest point and decoder

For $`A_2`$ use points $`(a n_1/2,\sqrt{3}a n_2/2)`$ with even $`n_1+n_2`$. In dimensions 3–5 the checkerboard $`D_d`$ has points $`an/\sqrt{2}`$ with even coordinate sum. $`D_3`$ is face-centered cubic. The $`E_8`$ test uses two shifts of $`D_8`$, with integer-coordinate offsets $`0`$ and $`(1/2,\ldots,1/2)`$ before scaling. Within one shifted grid, round each coordinate. If parity fails, flip the coordinate with smallest extra squared distance. Choose the nearest result across shifts.

Bob uses an approximate decoder. The following derivation specifies what is approximated. Let $`v`$ be training mean squared residual per coordinate and $`V=25+v`$. Pretend that $`X`$ and $`U`$ are independent Gaussian variables with variances 25 and $`v`$ per coordinate, so $`Q=X-U`$ has variance $`V`$. Gaussian regression gives $`\mathbb E[U\mid Q=q]=-vq/V`$ and conditional variance $`25v/V`$. This motivates a discrete Gaussian prior on lattice centers with mass proportional to $`\exp(-\|q\|^2/(2V))`$ and the conditional approximation

```math
S\mid q\ \sim N(gq,rI_d),\qquad
g=c-\beta v/V,\quad r=25\beta^2v/V.
```

For observation $`y`$ complete the square to obtain

```math
A=V^{-1}+g^2/(1+r),\qquad t=\frac{gy}{(1+r)A},
\qquad
\hat q(y)=\frac{\sum_{q\in\Lambda}q\,e^{-A\|q-t\|^2/2}}{\sum_{q\in\Lambda}e^{-A\|q-t\|^2/2}},
\qquad
h(y)=\frac{g\hat q(y)+r y}{1+r}.
```

The real residual is bounded and depends on the center. We use the same decoder parameters for all residual resolutions and the affine sender. Validation always simulates the actual sender followed by this decoder. Hence the measured estimation term can exceed the exact MMSE.

The discrete Gaussian factors across axes except for parity. Summarize each coordinate by its total even and odd weight $`(e,o)`$. Joining independent groups uses

```math
(e,o)\star(e',o')=(ee'+oo',eo'+oe').
```

Prefix and suffix products give each coordinate's first moment without enumerating the other coordinates. We sum over the nearest integer and three on each side per coordinate per shift. Doubling this radius on the first validation scramble changed no displayed affine cost. For $`C`$ shifts and radius $`r_0`$ the work per observation is $`O(C d r_0)`$, excluding the local table lookup. This advantage depends on preserving the shared structure.

### Growth, merging and refitting

```text
Select a lattice family and test 13 spacings on the training sample
Fit the center gain c and slope β by two local quadratic searches
Pool absolute within-cell residual coordinates and impose sign symmetry
Fit 3, 9 and 27 levels separately by 30 scalar Lloyd iterations
Greedily merge adjacent levels of the 27-level table until 9 remain
Refit the 9 levels by 30 more Lloyd iterations from the merged table
Evaluate every saved policy and the continuous local slope on paired samples
```

The merge cost for two unpinned levels is $`w_iw_j(\ell_i-\ell_j)^2/(w_i+w_j)`$. The center stays pinned to zero. Lloyd iterations minimize a residual squared-error proxy. The gain and slope search uses the full control cost. The affine version is optimized first and supplies the target for the particle approximations.

## 4. Results through five dimensions and the 8D test

| Dimension | Lattice | Spacing | Movement | Estimation | Affine cost ± one SE |
|---:|---|---:|---:|---:|---:|
| [1](../runs/structured/d1.json) | $`\mathbb Z`$ | 6.60 | 0.134530 | 0.032551 | 0.167081 ± 0.000006 |
| [2](../runs/structured/d2.json) | $`A_2`$ | 6.95 | 0.124645 | 0.027317 | 0.151962 ± 0.000018 |
| [3](../runs/structured/d3.json) | $`D_3`$ | 7.20 | 0.119467 | 0.024802 | 0.144269 ± 0.000026 |
| [4](../runs/structured/d4.json) | $`D_4`$ | 7.45 | 0.111688 | 0.022519 | 0.134207 ± 0.000027 |
| [5](../runs/structured/d5.json) | $`D_5`$ | 7.70 | 0.109147 | 0.020267 | 0.129414 ± 0.000034 |
| [8](../runs/structured/d8.json) | $`E_8`$ | 8.50 | 0.095266 | 0.015339 | 0.110605 ± 0.000031 |

Our separate [scalar solver](ablation.md) gets 0.1669223100955411. The shared 1D lattice is a simpler control. Repeating a scalar policy gives the same per-coordinate cost in every dimension. The 5D shared lattice estimate is about 22.5% lower than this stronger scalar reference.

| $`d`$ | Flat | 3 levels | Direct 9 | 27 levels | 27 → 9 | 27 → 9 + refit | Affine |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | .171664 | .167651 | .167144 | .167088 | .167154 | .167144 | .167081 |
| 2 | .156227 | .152580 | .152041 | .151972 | .152042 | .152039 | .151962 |
| 3 | .148517 | .145009 | .144364 | .144283 | .144374 | .144364 | .144269 |
| 4 | .138054 | .134847 | .134293 | .134221 | .134299 | .134294 | .134207 |
| 5 | .133390 | .130019 | .129500 | .129427 | .129504 | .129501 | .129414 |
| 8 | .114124 | .111211 | .110686 | .110621 | .110694 | .110684 | .110605 |

The first three residual levels capture most of the improvement against the flat baseline at the same spacing. That comparison also changes the center gain and decoder. The 3-to-27 comparison isolates resolution. The 27-level table approaches the affine target. In 5D its mean excess is $`1.33\times10^{-5}`$ with paired SE $`3.75\times10^{-7}`$. Merging saves storage and raises cost. Refitting recovers a small part of the loss and performs similarly to a direct nine-level fit. The measurements give little reason to overtrain and merge when the final table size is known.

Each policy uses $`2^{16}`$ training points in the joint source-noise space. To evaluate, use 12 independent scrambled Sobol replicates, each with $`2^{17}`$ joint draws. Noise is sampled at standard deviation $`b=1.55`$ through 5D and $`1.35`$ at 8D. Weight the actual squared decoding error by $`b^d\exp[-(1-b^{-2})\|z\|^2/2]`$. The movement term needs no weight. The [independent audit](../runs/structured/audit.json) uses fresh standard Gaussian noise with no importance correction. Error estimates describe integration variability for fixed trained policies. They exclude training uncertainty and distance to the optimum.

## 5. A 16D construction and a 32D check

[Full checkerboard and block trials](../particles/vector/blocks.py) · [16D policy](../particles/vector/cosets.py) · [Scores](../runs/structured/cosets.json)

Repeating a good 2D policy is cheap. Its expected cost per coordinate stays fixed, because both movement and estimation are additive over independent blocks. This also gives a baseline for measuring the benefit of coupling more coordinates.

We tested a family of 32 shifted checkerboards in 16 dimensions. Index the coordinates by the 16 binary vectors $`v\in\{0,1\}^4`$. For each four-bit vector $`b`$ and bit $`e`$, define a shift $`s_{b,e}(v)=((b^\top v+e)\bmod 2)/2`$. Our alphabet is

```math
\Lambda_{16}=\frac{a}{\sqrt{2}}\bigcup_{b,e}\left(D_{16}+s_{b,e}\right),
\quad D_{16}=\{n\in\mathbb Z^{16}:\textstyle\sum_i n_i\text{ is even}\}.
```

This uses first-order Reed–Muller words. Within a shift the minimum unscaled squared distance is 2. Between different shifts at least eight positions differ by a half-integer, also giving squared distance at least 2. The normalized minimum distance is therefore $`a`$. We can find the nearest site by just 32 parity repairs and distance comparisons, and Bob sums the 32 sets of unnormalized weights and first moments before dividing. The half shifts couple all 16 coordinates.

As a geometric check, the 480 shortest checkerboard neighbors and $`30\times128`$ half-shift neighbors give 4,320 nearest neighbors, matching the [Barnes–Wall lattice catalogue](https://www.math.rwth-aachen.de/~Gabriele.Nebe/LATTICES/BW16.html). The formula above fully specifies the experiment. The neighbor count alone does not identify a lattice.

| Common standard-noise samples | 16D cost ± SE | 32D cost ± SE |
|---|---:|---:|
| Independent 2D triangular blocks | .152078 ± .000236 | .152441 ± .000184 |
| One full $`D_d`$ checkerboard | .129317 ± .000384 | .135524 ± .000304 |
| Independent $`E_8`$ blocks | .110878 ± .000282 | .110796 ± .000219 |
| 16D shifted checkerboard blocks | **.093144 ± .000367** | **.092931 ± .000222** |

Every column uses the same 12 independent source-noise scrambles of $`2^{14}`$ pairs for each method. These are direct simulations of 16D and 32D observations. A full $`D_d`$ chooses spacing and gains using a separate $`2^{14}`$-point training sample. The shifted 16D model uses $`2^{13}`$ training points with noise proposal scale 1.25. We fit $`a=9.6`$, $`c=0.996688`$ and $`\beta=0.036196`$. An independent check with 12 fresh importance-weighted replicates of $`2^{14}`$ draws gives **0.093216 ± 0.000075** per coordinate in 16D. The 32D policy repeats the same 16D policy twice, so the difference between the two measured means reflects integration noise. The trials offer no evidence of a further gain from 32-way coupling.

### How far from optimal?

A simple dimension-independent benchmark is the [information bound in Grover, Park and Sahai](https://arxiv.org/pdf/1003.0514). Write $`r^2=\mathbb E\|S-X\|^2/d`$. The RMS signal amplitude per coordinate is at most $`5+r`$. The Gaussian channel capacity bound combined with Gaussian rate-distortion forces the RMS error of any estimate of $`X`$ to be at least $`5/\sqrt{1+(5+r)^2}`$. Using Bob's estimate as an estimate of $`X`$ and applying the triangle inequality yields

```math
J_d^\star\ge \inf_{r\ge0}\left[0.04r^2+
\left(\frac{5}{\sqrt{1+(5+r)^2}}-r\right)_+^2\right].
```

The right side evaluates numerically to about 0.02760. This deliberately simple benchmark leaves a wide gap even at 16D. It is neither a tight finite-block converse nor a claim to the strongest known lower bound. [Grover, Wagner and Sahai, Fig. 3](https://arxiv.org/pdf/1306.5018#page=16) report a much smaller numerical ratio for their asymptotic bounds. Those bounds address the large-block limit.

### Research implications

The key comparison is the **geometry at a fixed budget**. Staggering nine sites helps more than moving a square start locally. The full checkerboard gets worse from 16 to 32 in these runs, while the richer 16D construction improves substantially over repeated 8D blocks. Extra dimension alone does not ensure a better design.

The [learning experiments](learning.md) test shared higher-degree maps and codebook updates. The [hierarchical decoder](hierarchy.md) exploits the binary structure to reuse calculations across shifts. Choosing a different local gain for each symmetry class remains open here.

## Reproduce

Use the [repository setup](README.md#reproduce), then run from the root. The block audit depends on saved outputs from the sweep. All scripts write local files.

```sh
python -m particles.experiments.planar
python -m particles.vector.sweep
python -m particles.vector.blocks
python -m particles.vector.cosets
python scripts/lattices.py
python -m pytest -q
```

To load a frozen 5D sender and decoder, use the following snippet. Arrays have one observation per row.

```python
import json
from pathlib import Path
import numpy as np
from particles.vector.structured import Policy

data = json.loads(Path("runs/structured/d5.json").read_text())
p = Policy(**data["stages"]["affine"]["policy"])
rng = np.random.default_rng(123)
x = 5 * rng.standard_normal((1024, 5))
s = p.send(x)
estimate = p.decode(s + rng.standard_normal(s.shape))
```
