# Adaptive transport particles for Witsenhausen control

Alice moves a Gaussian state. Bob sees the new state through noise and tries to cancel it. A good move makes the signal easier to estimate without moving it too far. This solver learns where to put probability mass, then decides how much local variation to retain.

**[Algorithm and derivation](algorithm.md)** · **[Experiment report](results.md)** · [All 207 runs](../runs/regimes/results.csv) · [Offline replay](replay.html) · [Setup](#reproduce)

![Cost across dimensions at the five benchmark prices](figures/benchmark.png)

## Reading guide

| Question | Where to look |
|---|---|
| How does optimal transport determine Alice’s map? | [Unified algorithm](algorithm.md) and [scalar derivation](scalar.md) |
| Which refinements pay off? | [Scalar ablations](ablation.md), [step metrics](../runs/trajectory.csv) and [five exported controllers](results.md#scalar-leaderboard) |
| How do the equations relate to Zhu and Zhang? | [Method comparison and switching surfaces](comparison.md) |
| When do free particles give way to shared structure? | [Vector pilot](vector.md), [lattice experiments](lattices.md) and [learning the codebook](learning.md) |
| How do we evaluate larger blocks? | [Hierarchical inference](hierarchy.md) and [block selection](algorithm.md#large-vectors) |
| Does refitting recover a linear controller? | [Linear optimality](algorithm.md#linear-optimality) and [recovery experiment](results.md#linear-recovery) |

## Reproduce

From the repository root, with Python 3.11 or later, install NumPy, SciPy and pytest. Versions in the saved experiment appear in [the manifest](../runs/reproduction.json). For a quick check, stop after the tests. The later commands regenerate local files.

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
```

For the 23-setting sweep, run the commands below after installing the package and checking out the evaluator. The vector sweep also runs on its own. Composition uses both sets of saved runs. To rebuild just the CSV and figures from this checkout, run the final command alone.

```sh
python -m particles.benchmark
python scripts/scalar_regimes.py ../board
python -m particles.compose
python scripts/check_composition.py
python scripts/regime_report.py
```

`scripts/rerun.py` creates a fresh temporary directory, reoptimizes the dense laws, recompresses the outputs, compares saved bytes, and reruns eight selected evaluations. Matching hashes require the same numerical environment. [Score files](../runs/scores) include the reference result, numerical error estimate, record holder, candidate hash, and tolerance. `scripts/score.py` can rescore individual exports. The optional browser regression uses Playwright and Chromium.

## Numerical details

The fixed-mass site derivative is divided by particle mass in the transport metric. The full solver also adjusts interval boundaries. It accelerates both using a tridiagonal approximation to the frozen-decoder Hessian and a limited-memory quasi-Newton correction. It is a discrete search, with no convergence proof for a Wasserstein flow.

The posterior is computed from the known Gaussian channel. [Energy evaluation](../particles/energy.py) uses direct sums for small systems. From 48 nonnegative sites onward it accelerates the sums by locally interpolating *Gaussian kernels* on a uniform grid and convolving in real space. This introduces a quadrature approximation. No polynomial is fitted to the sender during the optimization. A separate direct summation checks the final atomic cost, including the largest experiment. The kernel grid, stopping thresholds, group cutoff of one noise standard deviation, odd symmetry and initial close pairs are numerical choices.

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
