# Adaptive transport particles for Witsenhausen control

Scalar experiments, 26 December 2026. [Illustrated report](output/pdf/particle-solver.pdf) · [Offline replay](docs/replay.html) · [Step metrics](runs/trajectory.csv) · [Verification](runs/reproduction.json)

## Reading guide

1. [Compare Zhang, Zhu and this solver](docs/comparison.md) for the equations, pseudocode and a worked example of a switching surface.
2. [Follow the scalar algorithm](docs/algorithm.md) from the transport reduction through adaptive splitting and compression.
3. [Inspect the ablation](docs/ablation.md) for matched starts, eight support controls, flat and affine exports, and failures.
4. [Explore the vector pilot](docs/vector.md) for 2D and 3D policies, held-out estimates and a dimension-dependent alphabet bound.
5. [Compare lattice and particle controllers](docs/lattices.md) from 1D to 5D, with 8D, 16D and 32D extensions. Includes matched 9-site and 25-site controls, local table compression and an independent evaluation.
6. [Learn the signal law and Bob’s decoder](docs/learning.md) with paired polynomial tests and a data-driven 16D codebook.
7. [Use the two-level 16D algorithm](docs/hierarchy.md) to reuse partial searches for both Alice and Bob. Includes a comparison of exact inference and greedy pruning.

## Choosing a method

For a scalar controller, use the adaptive search and affine export below. For the classical 16D experiment, start with the [structured binary codebook](docs/learning.md) and use [hierarchical inference](docs/hierarchy.md). A local affine map is sufficient for the tested cases. Cubic and quintic transports remain available as controls.

![Codebook learning and expansion](docs/figures/learning.png)

## Scalar solver

The optimized variable is the law $Q$ of the post-control signal $S$. The source stays Gaussian. An atom carries the exact Gaussian mass of its input interval. The search never imports a fitted controller or a target cost. Only the evaluation and plotting scripts use external reference values.

![Signal distributions and observation probabilities](docs/figures/signal-law.png)

## Four outputs with different meanings

1. [Atomic controllers](runs/atomic) send a constant per cell. [Site and cut descent](particles/move.py) alternates with [cluster merging and particle splitting](particles/adapt.py). The movement term uses the monotone coupling. With sites held fixed, the cut updates change the masses. The search tests two odd configurations.
2. [Tangent controllers](runs/tangent) keep the same boundaries and add a local slope computed from the frozen estimation risk. No retraining is involved.
3. [Flat compression](runs/compact-flat) greedily merges adjacent cells, frees slots and resplits under a fixed count, then rebalances and reoptimizes. [Operation logs](runs/compression) report this flat experiment only.
4. [Affine compression](runs/compact-affine) starts separately from the dense particles, retains local covariances, and merges by the increase in weighted regression error. [Cut refinement](runs/refined-affine) takes six sweeps over neighboring blocks. Each sweep minimizes a quadratic proxy. The final exported sender is piecewise affine. All reference scores recompute Bob for the actual exported sender. See [compression code](particles/compress.py).

### Results under local evaluator 1.1.0

Each selected compressed affine table individually tied first in the feed dated 18 December 2026. No official submission or leaderboard record. The larger count is the number of particles used to train the law. The smaller count is the number of affine pieces that remain at inference.

| k | Dense particles | Final pieces | Score | Controller |
|---:|---:|---:|---:|---|
| 0.1 | 4,095 | 159 | 0.0523196190950649 | [File](runs/refined-affine/k0.10-from4095-n80.json) |
| 0.2 | 35,999 | 143 | 0.1669223100956484 | [File](runs/refined-affine/k0.20-from35999-n72.json) |
| 0.3 | 4,095 | 719 | 0.3148453266910299 | [File](runs/refined-affine/k0.30-from4095-n360.json) |
| 0.4 | 9,216 | 720 | 0.47767095473161225 | [File](runs/refined-affine/k0.40-from9216-n360.json) |
| 0.5 | 9,216 | 720 | 0.6409911853411046 | [File](runs/refined-affine/k0.50-from9216-n360.json) |

The budgets were selected after testing. For example, 4,096 starting particles at k = 0.4 gave [rank 3](runs/scores/refined-affine-k0.40-from4096-n360.json) after compression to 720 pieces. Increasing to 9,216 starting particles fixed this. No claim of minimality follows. At k = 0.2 the purely atomic 35,999-level output [ranks fourth](runs/scores/atomic-k0.20-n18000.json). A separate [large-scale diagnostic](runs/scale.json) goes beyond the board's size limits.

## Vector experiments

The [lattice study](docs/lattices.md) compares freely moved planar sites with a scalable approach that shares a local controller across a lattice. At the classical parameters, estimated per-coordinate costs are 0.15196 in 2D, 0.14427 in 3D, 0.13421 in 4D, 0.12941 in 5D and 0.11061 in 8D. A 16D construction with 32 shifted checkerboards reaches about 0.09322. Repeating it twice gives a 32D controller with the same expected cost per coordinate. These are numerical estimates for particular policies. [Reproduce the vector runs](docs/lattices.md#reproduce) or inspect the [saved policies](runs/structured).

![Dimension and local particle controls](docs/figures/dimension-sweep.png)

### Earlier free-site pilot

The [vector implementation](particles/vector.py) estimates moments of power cells, moves sites and offsets, then tries one split. The final estimated costs per coordinate are 0.158034 in 2D and 0.151187 in 3D at $k=0.2$, $\sigma=5$. [The controls](docs/vector.md) show mixed effects from the offset correction. The lattice seeds, numerical integration and limited adaptation make these exploratory results.

![Two-dimensional input cells](docs/figures/vector-cells.png)

## Reproduce

From this directory, with Python 3.11 or later, install NumPy, SciPy and pytest. Versions in the saved experiment appear in [the manifest](runs/reproduction.json). The following commands write local files.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,report]'
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q
python -m particles --k 0.2 --half 360 18000
python -m particles.compress runs/atomic/k0.20-n18000.json --half 72 80 128 360
python -m particles.ablation
python -m particles.controls
python -m particles.scale
python -m particles.vector
python scripts/switches.py
python scripts/vector_cells.py
```

`--half` counts nonnegative sites, including the origin if present. The total is twice this count minus one for the centered case, or twice the count for a jump at zero. At up to 360 nonnegative sites the solver stores every accepted state of the selected run. The logs contain positive-half sites, cuts and probabilities. Reflect the sites to recover both sides and double the stored mass at zero.

To rerun the scalar experiments and compare the controllers with the saved outputs, obtain the [reference evaluator](https://github.com/hassanmunif/witsenhausen-leaderboard) separately. Only use trusted code. The scorer imports Python from that checkout. This is an offline reproduction with a saved board snapshot after the feed is fetched. Use the snapshot whose SHA-256 appears in the manifest. A newer feed can change rankings.

```sh
git clone https://github.com/hassanmunif/witsenhausen-leaderboard.git ../board
git -C ../board checkout faae1f6064ba054ff140603b98857d5dcb8b21f0
curl -fsSL https://witsenhausen.org/api/leaderboard.json -o ../feed.json
python scripts/rerun.py ../board ../feed.json
python scripts/replay.py
python scripts/figures.py
python scripts/report.py
```

`scripts/rerun.py` creates a fresh temporary directory, reoptimizes the dense laws, recompresses the outputs, compares saved bytes, and reruns eight selected evaluations. Matching hashes require the same numerical environment. [Score files](runs/scores) include the reference result, numerical error estimate, record holder, candidate hash, and tolerance. `scripts/score.py` can rescore individual exports. The optional browser regression uses Playwright and Chromium.

## Numerical details

The fixed-mass site derivative is divided by particle mass in the transport metric. The full solver also adjusts interval boundaries. It accelerates both using a tridiagonal approximation to the frozen-decoder Hessian and a limited-memory quasi-Newton correction. It is a discrete search, with no convergence proof for a Wasserstein flow.

The posterior is computed from the known Gaussian channel. [Energy evaluation](particles/energy.py) uses direct sums for small systems. From 48 nonnegative sites onward it accelerates the sums by locally interpolating *Gaussian kernels* on a uniform grid and convolving in real space. This introduces a quadrature approximation. No polynomial is fitted to the sender during the optimization. A separate direct summation checks the final atomic cost, including the largest experiment. The kernel grid, stopping thresholds, group cutoff of one noise standard deviation, odd symmetry and initial close pairs are numerical choices.

The trajectories use the exact one-dimensional quantile formula for $W_2(Q_t,Q_{t-1})$ on the union of the two sets of cuts. Accepted steps are not equally spaced in wall time. The plotted gap uses [Valafar's reported classical enclosure](https://github.com/Aram-Valafar/witsenhausen-counterexample) as a reference. We did not rebuild its Lean verification. Other primary references are [Wu and Verdú](https://www.stat.yale.edu/~yw562/reprints/wasswitz.cdc11.pdf), [Zhu](https://arxiv.org/abs/2609.18992), and [Astra and Zhang](https://github.com/kzhang66/kzhang66.github.io/tree/master/assets/Witsenhausen-Counterexample). We make no novelty claim for the particle equations or the use of local affine approximation.

### Reproduce the learning and hierarchy experiments

Run these commands from the repository root after installing the dependencies above. The saved lattice policies are the starting point. The scripts regenerate the reports and plot locally.

```sh
python -m particles.refit
python -m particles.codebooks
python -m particles.orbits
python scripts/learning.py
python -m particles.hierarchy
```
