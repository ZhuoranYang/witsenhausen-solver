# Run archive

[How the solver works](../docs/algorithm.md) · [Result tables](../docs/results.md) · [Reproduce a run](../docs/README.md#reproduce)

Start with the [classical scalar run](precision/k0.20-n360), the [free 2D particles](vector/d2) or the [2D triangular lattice](regimes/d2/01). Open `steps.csv` for the numerical path and `objective.png` for the curves. Each table below links the log and plot to the original result.

| Experiment | Records | What changed? |
|---|---:|---|
| [From particles to local lines](lift/README.md) | Five exports and 15 controls | Recheck earlier precision, isolate branch choices and certify a receiver reversal |
| [Greedy and dynamic programming](segmentation/README.md) | 28 starts | Matched allocation, refitting, wall time and occasional exact mesh checks |
| [Automatic budget growth](growth/README.md) | 29 stages | Five known-source settings with separate tests for Alice’s response and total cost |
| [Free scalar particles](free/README.md) | 52 | Five prices, five budgets, three mesh checks and 24 empirical fits |
| [Seven or nine signals](menu/README.md) | 192 | Paired fits, full search paths and deployment checks on a finite scalar problem |
| [Radial tail switches](tails/README.md) | 28 | Interval checks of explicit nonlinear policies for all remaining matches |
| [Without the linear solution](blind/README.md) | 207 | Direct and composed costs, compared with linear after training |
| [Refined scalar controllers](refined/README.md) | 5 | Continuous branch refinement, local affine export and score checks |
| [Scalar precision](precision/README.md) | 37 | 13 two-start searches, 12 compression runs, 11 ablations and one scaling run |
| [Direct sweep](regimes/README.md) | 207 | 23 settings in 1D, 2D, 3D, 4D, 5D, 8D, 16D, 32D and 64D |
| [Free particles and checks](vector/README.md) | 12 | Two moving constellations and ten independent checks of structured controllers |
| [Lattice designs](structured/README.md) | 20 | Six lattice fits, a shifted lattice, eight dimension checks and five planar starts |
| [Learned policies](law/README.md) | 9 | Six polynomial fits, two codebook experiments and a hierarchical decoder comparison |
| [Compositions](regimes/composition/README.md) | 24 | 23 dimension profiles covering 1,449 block choices and one paired simulation |

## Reading a path

![Atomic search from both starts, with a magnified view of late changes](precision/k0.20-n360/objective.png)

Each scalar start has its own counter. The first few merges account for most of the improvement. The right panel shows how later splits still lower cost. Its reference is the minimum observed **on that path**. It tells us nothing about the distance to the unknown optimum.

[Every update](precision/k0.20-n360/steps.csv) · [Sites, masses and cuts of the selected start](precision/k0.20-n360/trace.json) · [Full controller transcript](logs/controllers.log)

![2D training trials and independent evaluation](regimes/d2/01/objective.png)

In 2D the solver tries several spacings, then tunes gain and slope. Trial costs can rise. The staircase keeps the best training cost so far. Validation chooses the decoder. Only then do eight fresh batches measure its cost. The [step log](regimes/d2/01/steps.csv) separates these phases. The [result](regimes/d2/01/result.json) also contains the seed, fitted policy and integration standard error.

## What the logs contain

- `series` identifies the start, candidate or evaluation phase. `step` starts at zero within each series. `action` and `details` describe the operation and its parameters.
- `objective` is the value at that step. Cost is per coordinate. When available, `movement` and `estimation` sum to the cost. Blank entries mean that the component was not recorded. `sites` includes reflections.
- Scalar paths include the initial state and every accepted update. The dense runs keep scalar metrics at every step. Full particle arrays are available for the five 360-budget winners and the two free-site pilots. The [precision transcript](logs/precision.log) includes proposal counts, stopping reasons and rejected steps.
- The compression curves follow the flat law. The affine export uses a local proxy and gets a fresh cost evaluation separately. Individual heap operations and line-search rejections are not optimizer iterates. Codebook losses and derived block comparisons have their own labels.
- Direct 32D and 64D evaluations reuse the 16D fit. Their plots show batch estimates. No optimization took place at those dimensions.

## New runs

Run `python scripts/experiments.py demo` from the repository root after [setup](../docs/README.md#reproduce). Each invocation gets a separate timestamped folder under `runs/local/`. Local reruns stay out of Git by default. The checked-in tables represent the reference experiments. Rebuild the tables of links and curves with `python -m scripts.archive`.

[Demo transcript](logs/demo.log) · [Free-site transcript](logs/paths.log) · [Precision checksums](precision/reproduction.json) · [Direct costs in CSV](regimes/results.csv)
