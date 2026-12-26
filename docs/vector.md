# Vector particles and their limits

[Home](README.md) · [Three methods and switching surfaces](comparison.md) · [Scalar search](scalar.md) · [Implementation](../particles/vector/free.py)

This experiment isolates two operations on a finite alphabet. Does moving the cell walls help? What happens when we add one site? The [lattice study](lattices.md) tests shared structure and the [larger sweep](results.md) evaluates policies through 64D.

The finite-alphabet equations work in every finite dimension. This repository tests a small version in two and three dimensions. The initialization supplies a lattice. The solver moves the sites off that lattice, adjusts the assignment regions and tests one local split. It has no vector group merger, repeated adaptation loop or affine compressor yet.

![Two-dimensional power diagrams from the saved run](figures/vector-cells.png)

In the last panel, the central cell separates into two parts. The two signals are only $`0.125`$ apart. The inset enlarges the signals. The background boundaries are computed by evaluating the actual sender on a plotting grid.

## The vector update

Let $`X\sim N(0,\sigma^2 I_d)`$ and $`Z\sim N(0,I_d)`$ be independent. Let $`K=k^2`$. Report cost per coordinate so that running a scalar policy independently in each coordinate gives its scalar cost. For sites $`s_i\in\mathbb R^d`$ and additive offsets $`t_i`$, use

```math
i(x)=\arg\min_i\bigl(\lVert x-s_i\rVert^2+t_i\bigr),\qquad f(x)=s_{i(x)}.
```

Offsets are in units of squared distance. Adding the same constant to every offset changes nothing. This map gives optimal transport to the masses it actually induces. To see why, compare to any other assignment with the same masses. The integral of the offset is identical, so pointwise minimization also minimizes total movement. Prescribing masses beforehand would require solving for offsets that realize them.

Write $`w_i=P(i(X)=i)`$, $`m_i=\mathbb E[X\mid i(X)=i]`$ and $`Q=\sum_i w_i\delta_{s_i}`$. Conditional on letter $`i`$,

```math
h_Q(y)=\frac{\sum_j s_j w_j e^{-\lVert y-s_j\rVert^2/2}}{\sum_j w_j e^{-\lVert y-s_j\rVert^2/2}},
\quad e_i=s_i-h_Q(s_i+Z),\quad R_i=\mathbb E\lVert e_i\rVert^2.
```

The derivative for moving a letter with its membership fixed uses $`D_i=\mathbb E[2e_i+Z\lVert e_i\rVert^2]`$. The corrected site and assignment equations of [Zhu, §6](https://arxiv.org/pdf/2609.18992v2#page=64) motivate simultaneous proposals

```math
s_i^+=s_i+\eta\left(m_i-s_i-\frac{D_i}{2K}\right),
\qquad t_i^+=t_i+\eta\left(\frac{R_i}{K}-t_i\right).
```

This is a damped fixed-point step. It does not differentiate the hard assignments of a finite point cloud. Reassign the inputs, recompute all masses and Bob, and accept only a decrease in the training quadrature. An empty cell rejects the trial.

```mermaid
flowchart LR
    A["Lattice seed"] --> B["Power assignment"]
    B --> C["Masses, means and posterior"]
    C --> D["Propose sites and offsets"]
    D --> E{"Cheaper trial?"}
    E -->|Yes, within budget| B
    E -->|No| F["Halve step and retry"]
    F -->|Attempts remain| D
    F -->|Stop| G["Test a split"]
    E -->|Last accepted step| G
    G --> H["Freeze both policies and validate"]
```

```text
Start at spacing 6, all offsets zero
For up to 14 steps
    Compute corrected site and offset directions
    Try η = 0.32 / 2^j for j = 0,...,6
    Accept the first valid decrease, otherwise stop
Find the cell with largest leading eigenvalue of unnormalized input scatter
Choose its leading unit eigenvector u and centroid m
For δ in {0.25, 0.125, 0.0625, 0.03125, 0.015625}
    Replace one site s by s ± δu
    Give the children offsets t ± 2δ uᵀ(m − s)
    Reassign every input and score with refreshed Bob
Keep the cheapest of the parent policy and these trials
Freeze sites, offsets and decoder priors, then evaluate on independent scrambles
```

The offset choice makes the child bisector pass through $`m`$. Other cells may also change. For a proposed local matrix analogue of the scalar slope, the frozen risk Hessian is

```math
H_i=\mathbb E[2I+2(e_i Z^\top+Z e_i^\top)+\lVert e_i\rVert^2(ZZ^\top-I)].
```

At a regular branch, $`D_x f=2K(2KI+H_i)^{-1}`$. Fitting such local affine maps would change the conditional signal law, requiring a new decoder. Global transport consistency would also require checking how neighboring branches meet. The reported runs use flat cells.

## Why splitting can help even at a stationary codebook

Consider any nondegenerate cell of mass $`w`$ and mean $`m`$. Partition it into two positive-mass groups with different conditional means $`m_A,m_B`$. On group $`g`$ send $`s+\epsilon v_g`$ with $`v_g=m_g-m`$. Keep all assignments and the old decoder fixed. The weighted conditional mean of $`v_g`$ is zero. Therefore the first-order change in frozen estimation cost vanishes, while the movement derivative of the total per-coordinate objective is

```math
\frac{2Kw}{d}\mathbb E[(s-X)^\top v_g\mid\text{cell}]
=-\frac{2Kw}{d}\mathbb E[\lVert v_g\rVert^2\mid\text{cell}]\lt 0.
```

For a finite Gaussian-channel alphabet the frozen risk is smooth. A sufficiently small positive split therefore improves the policy. Reoptimizing transport for the resulting masses and updating Bob can only help. This explains why a finite flat alphabet cannot be globally optimal for the continuous Gaussian source with $`K\gt 0`$ and unlimited letters. The implemented symmetric split and global reassignment differ from this proof. They still require a cost check. This argument says nothing about the number of jumps of a continuous-branch optimum.

## Paired ablation

Classical parameters $`k=0.2,\ \sigma=5`$. Each number is the mean per-coordinate cost across eight held-out scrambles. The spacing baseline and the two move variants independently start from the seed. Only the split row continues the power-cell run.

| Sender | 2D | 3D |
|---|---:|---:|
| Triangular or face-centered cubic seed at spacing 6 | 0.19341663 | 0.20678120 |
| Best training spacing on a grid, 6.75 or 7.25 | 0.15951724 | 0.15152039 |
| Move sites, keep offsets zero | 0.15839056 | 0.15129254 |
| Move sites and offsets | 0.15837317 | 0.15129966 |
| Then allow one extra site | **0.15803387** | **0.15118745** |
| Letters before → after split | 19 → 20 | 79 → 80 |

Subtract paired costs within each scramble before computing standard errors. Positive numbers favor the second method in the pair.

| Reduction in mean cost ± one paired standard error | 2D | 3D |
|---|---:|---:|
| Tuned spacing → moving sites and offsets | 0.00114407 ± 0.00003591 | 0.00022073 ± 0.00004507 |
| Moving sites alone → moving sites and offsets | 0.00001739 ± 0.00000152 | −0.00000712 ± 0.00000190 |
| Moving sites and offsets → one more site | 0.00033930 ± 0.00000178 | 0.00011221 ± 0.00000073 |

The offset correction has mixed results. The split improves both runs using extra capacity. The zero-offset control tests one choice made in Zhu's published vector experiments, using our own optimizer and seeds. These comparisons do not establish superiority over another implementation. The final costs have individual standard errors of 0.00009815 and 0.00019850 respectively. The [scalar export](../runs/precision/k0.20-from35999-n360/refined-affine.json) used independently would cost about 0.16692231 per coordinate. Neither this comparison nor these error estimates certify a vector optimum.

### Evaluation protocol

* The triangular seed uses $`(i+j/2,\sqrt{3}j/2)`$. The FCC seed uses integer triples of even sum divided by $`\sqrt{2}`$. Keep squared radii at most $`5.01`$ before scaling. The spacing search tests $`6,6.25,\ldots,8`$ and discards empty cells.
* Training uses $`2^{15}`$ scrambled Sobol Gaussian source points with seed 11 and $`2^9`$ noise points with seed 12 plus their negatives. The Gaussian noise proposal has standard deviation $`a=1.65`$. Its likelihood ratio is $`a^d\exp[-(1-a^{-2})\lVert z\rVert^2/2]`$. Weight by this ratio divided by the number of samples.
* Validation freezes **both** policies, including the training priors inside Bob. Each replicate uses $`2^{16}`$ new source points and $`2^{10}`$ new noise draws plus negatives. Seeds are $`100+j`$ and $`200+j`$ for $`j=0,\ldots,7`$. Integrate noise conditional on each letter and weight by fresh input frequencies. The error bars describe quadrature variability for one trained policy. They exclude variation across training starts.
* [2D output](../runs/vector/d2.json) and [3D output](../runs/vector/d3.json) contain sites, offsets, priors, training paths and per-replicate triples of movement, estimation and total cost. The [2D path](../runs/vector/path2.json) and [3D path](../runs/vector/path3.json) contain every accepted state of the free-site experiment, including the last split.

```sh
python scripts/experiments.py paths
python scripts/vector_cells.py
```

## Why a flat global alphabet cannot scale indefinitely

For $`n`$ sites, $`N`$ source points and $`L`$ noise points per letter, this dense implementation spends $`O(Nnd)`$ on assignment and $`O(Ln^2d)`$ on decoding per trial. Its distance tables need $`O(Nn+Ln^2)`$ entries, in addition to vector data.

There is a statistical limit too. Let $`D=\mathbb E\lVert X-S\rVert^2/d`$. With natural logarithms, $`I(X;S)\le H(S)\le\log n`$. Also $`h(X\mid S)=h(X-S\mid S)\le h(X-S)\le(d/2)\log(2\pi eD)`$ by Gaussian maximum entropy. Subtract from $`h(X)`$ to obtain

```math
\log n\ge\frac d2\log\frac{\sigma^2}{D},\qquad
J_d\ge K D\ge K\sigma^2 n^{-2/d}.
```

At the classical parameters $`K\sigma^2=1`$. Reaching a per-coordinate cost at most $`0.16`$ requires at least $`2.5^d`$ letters, already more than 9,500 for $`d=10`$. This lower bound applies only to a flat finite alphabet. It is weak for the unrestricted problem.

A scalable baseline follows immediately. Repeat the 3D policy on independent triples. Its expected cost per coordinate is unchanged in dimensions divisible by three. Evaluation work grows linearly in the number of blocks even though the implicit alphabet grows exponentially. The [block experiments](results.md#choosing-blocks-by-validation-cost) compare a menu of widths using estimated validation costs.
