# Witsenhausen’s counterexample with transport particles

**How much should you change a signal to make it easier for someone else to read?** Alice sees a Gaussian state and can move it at a cost. Bob sees the new state through noise. His job is to cancel the new state as accurately as possible. They agree on both rules in advance.

Suppose Alice rounds nearby values to the same number. Bob can usually tell which number she sent, even with noise. But rounding too aggressively costs Alice more. The solver searches for groups of values that Bob can distinguish, then lets Alice keep a little variation inside each group.

[Mathematical guide](algorithm.md) · [Code map](../particles/README.md) · [Run archive](../runs/README.md) · [Blind fits](blind.md) · [All experiments](results.md) · [Compare methods](comparison.md) · [Run the demo](#reproduce)

![One trial from input through Alice, the noisy channel and Bob, followed by a cost-driven update for each dimension](figures/flow.svg)

[When is scalar dynamic programming worth running?](segmentation.md) · [Timings and verified costs](../runs/segmentation/README.md)

[From 110 signals to high-precision controllers](../runs/lift/README.md) · [Why Bob must change too](lift.md)

## What did we find?

In the classical problem the input has standard deviation 5, the noise has standard deviation 1 and the movement price is k = 0.2. We report **cost per coordinate**. Lower is better. Moving from one to two dimensions lets Alice and Bob coordinate pairs of values.

| Controller | Movement cost | Bob’s error | Total | Integration SE |
|---|---:|---:|---:|---:|
| Linear, small-gain solution | 0.918258 | 0.041742 | **0.960000** | analytic |
| [1D · refined lines](../runs/refined/k0.20_s5/zhuoran-yang-transport-particles.json) | 0.134835410350 | 0.032086899745 | **0.166922310095541** | quadrature |
| [2D · triangular lattice](../runs/regimes/d2/01/result.json) | 0.1242525490 | 0.0276592526 | **0.151911801591** | 0.00023582 |
| [3D · checkerboard lattice](../runs/regimes/d3/01/result.json) | 0.1199312677 | 0.0244240953 | **0.144355362980** | 0.00031903 |

Applying the scalar controller twice would still cost 0.166922 per coordinate. The joint 2D policy lowers that cost by about **9%**. Both movement and estimation improve. The 2D and 3D numbers are costs of specific controllers. The minimum possible cost in each dimension remains unknown.

**Integration standard error (SE)** measures how much the estimated average cost would vary if we repeated the numerical integration with the same controller. Freeze Alice and Bob. Estimate their average cost eight times using independent scrambles of the integration points. The standard error (SE) is the sample standard deviation of those eight estimates divided by the square root of eight. In the [2D run](../runs/regimes/d2/01/result.json), the estimates range from 0.151020 to 0.153006. Their average is 0.151912 with SE 0.000236. The SE does not bound how much a better controller could save. [Calculate it in Python](algorithm.md#what-integration-se-measures), [see the eight test estimates](../runs/logs/demo.log) or [compare independent simulations](results.md#checking-the-vector-costs).

### Read the controllers

![Alice’s scalar staircase and Bob’s smooth estimate alongside first-coordinate output maps for triangular and checkerboard codes](figures/controllers.png)

**Read down each column.** Alice’s scalar rule jumps between nearly flat stretches. Bob averages the plausible signals near each switch, so his curve is smooth. In 2D, each hexagon groups nearby inputs around one center. Color shows the first output coordinate. Neighboring cells can share a color when they differ mainly in the second coordinate. The 3D column cuts through a full three-dimensional controller.

### Explore the 2D controller

![Two mesh surfaces for Alice and two for Bob, each showing one output coordinate over the input plane](figures/mesh.png)

The two inputs lie on the floor of each plot. The height shows one output. Read the two rows at the same point to recover the full vector. On the left, each hexagonal patch is one of Alice’s cells. Moving one unit inside a cell moves her signal by about 0.034 units. Crossing a wall can change the signal abruptly. On the right, Bob has to average competing explanations of a noisy observation. His surface bends smoothly near those walls.

[Download the interactive mesh](mesh.html) and open it locally. Drag any surface to rotate all four, or select **From above** to inspect the cells. The plot clips Alice’s exact affine patches at the edges of the viewing window. Bob’s surface uses an 81 × 81 grid of model estimates.

## How should Alice spend a particle budget?

Give Alice 14 signals at the classical parameters. The original adaptive search costs 0.168596. Reallocating signals against Bob's response and refitting lowers the cost to **0.167410**. The new step uses additional computation. Each location can move freely, and the cap counts both signs.

![Signal reallocation and savings across particle caps with the known prior](../runs/free/objective.png)

Run `python -m particles --budget 14` after installation. [Follow a round](free.md) · [Check the guarantees](free-bounds.md) · [See all 52 fits](../runs/free/README.md)

### Watch the particle budget grow

Alice and Bob know the Gaussian prior in advance. With `python -m particles --budget 896 --response-tol 1e-5` the solver doubles the cap until the estimated improvement available to Alice alone falls below the requested tolerance or the limit is reached. The classical run stopped at **112 signals**. The total gap compared with the external optimum is a separate calculation.

![How the unilateral improvement falls as the cap grows, and the classical total gap](../runs/growth/progress.png)

[What Alice knows, one round and the cost bounds](growth.md) · [Results for all five prices](../runs/growth/README.md)

## Search longer, add signals or collect data?

[Work through a small example](menu.md) where we can compute the best cost on two different signal menus. Both optimal controllers use three signals. Adding two allowed positions changes which three Alice chooses, lowering the best cost from **0.193040 to 0.168335**. The source and sensor in this experiment are discrete.

![The search gap closes, the signal positions change and the rule for switching menus learns from samples](../runs/menu/objective.png)

[Compare 192 paired fits](../runs/menu/README.md) · [Run the search](../particles/scalar/menu.py) · [Check a proposed switch](../particles/scalar/menu_bounds.py)

## How the algorithm learns

A **particle** is a possible signal. Its weight is the probability that Alice sends it. For a given collection of particles and weights, optimal transport tells Alice how to assign inputs with the least movement. Bob averages the possible signals, weighting each by how well it explains his noisy observation. We can now score a proposed change to the particles.

### Move, merge and split

![Animation of the six stages of a scalar particle run, with the measured signal map, decoder and cost](figures/particle-flow.gif)

The animation uses 32 snapshots from the [recorded 719-site run](../runs/precision/k0.20-n360/trace.json). The blue segments are Alice’s signal levels. The orange curve is Bob’s posterior mean. The step counter skips intermediate updates. The horizontal window shows the center of the map, while the tail panel shows what happens outside it.

![Before and after cartoons of the first merge and one split in the same run](figures/merge-split.png)

**Why do both?** Merging separates groups that noise makes hard to distinguish. Splitting later gives Alice finer control inside each remaining group. At step 82 two new letters differ by only 0.107. Bob can treat them almost alike while Alice saves a little movement. [Follow the same operations in Python](algorithm.md#change-the-number-of-particles).

![Real accepted iterates in 1D, 2D and 3D with the training cost at each step](figures/particle-paths.png)

The scalar run begins with too many nearby groups. Five merges leave five sites that are easier to distinguish. Later updates add sites in the tails and split cells to recover detail. In the vector experiments, sites move and their cell boundaries shift. A final split adds a second signal inside the central cell. The red rings locate that split.

| Finite particle experiment | Start → finish | What changed? | Final cost |
|---|---|---|---:|
| [1D · 362 updates](../runs/precision/k0.20-n360/trace.json) | 31 → 719 sites | Merge groups, extend tails, split and redistribute | 0.166922494 |
| [2D · 10 updates](../runs/vector/path2.json) | 19 → 20 sites | Nine moves and a split | 0.158034 |
| [3D · 15 updates](../runs/vector/path3.json) | 79 → 80 sites | Fourteen moves and a split | 0.151187 |

The rightmost curves show training costs. The table uses independent scalar integration and held-out vector estimates. These runs isolate how an alphabet changes. The higher-accuracy policies in the first table use separate fits. [Explore the scalar replay](replay.html) by opening the downloaded HTML file locally.

### Share structure across cells

A separate vector search uses a regular grid of centers. It varies the distance between centers, how far to move each center, and how much of Alice’s original displacement to keep. A few shared parameters describe a controller with infinitely many cells.

![Trial maps for the two lattice searches with the best objective tracked over all 15 trials](figures/lattice-paths.png)

Both classical fits chose trial 4. The later gain and slope trials did not lower the training cost. The final comparison also tried recalibrating Bob and falling back to a linear pair. The original lattice decoder won in both cases.

## Does the pattern hold at other prices?

| k at σ = 5 | Linear optimal? | Best linear | 1D refined | 2D ± SE | 3D ± SE |
|---:|:---:|---:|---:|---:|---:|
| 0.1 | No | 0.247518702310645 | 0.052319619095064 | 0.047030229453 ± 0.00009597 | 0.044101392039 ± 0.00009322 |
| 0.2 | No | 0.960000000000000 | 0.166922310095541 | 0.151911801591 ± 0.00023582 | 0.144355362980 ± 0.00031903 |
| 0.3 | No | 0.960900080431513 | 0.314845326690990 | 0.289826168882 ± 0.00038506 | 0.277339798917 ± 0.00029893 |
| 0.4 | No | 0.961187185540393 | 0.477670954731568 | 0.444534413637 ± 0.00067244 | 0.428670224839 ± 0.00044444 |
| 0.5 | No | 0.961315854358875 | 0.640991185340857 | 0.602444633086 ± 0.00093146 | 0.583868042516 ± 0.00127453 |

All five prices lie below the [linear optimality threshold](algorithm.md#linear-optimality). The **1D** column uses our [refined exports](../runs/refined/README.md) scored locally with evaluator 1.1.0. All five would tie for first under the saved record rule. The [smaller fixed-budget scalar run](../runs/blind/README.md#1d) is a separate experiment.

The **2D and 3D** means use eight held-out scrambles. Extra digits identify the saved results. The integration SE and [independent checks](results.md#checking-the-vector-costs) show the numerical uncertainty. The figure below uses the original fixed-budget sweep across dimensions.

![Fixed-budget results at five movement prices through dimension 64](figures/benchmark.png)

## Can particles recover linear control on their own?

We withheld the optimal linear controller and the theorem label during training. In 1D, fitting each cell’s slope and intercept independently recovered the optimal sender to within **10⁻⁹ RMS** in all ten linear-optimal settings. This check precedes any global merge.

The full algorithm also tries a learned one-cell merge. It matched the linear cost in **90 of 90** evaluations where linear is optimal. In the other 117 evaluations the direct fit beat linear 78 times, matched it 36 times and lost three times. Allowing smaller learned blocks raised the count to 89 improvements with 28 matches. The 32D and 64D direct evaluations reuse 16D fits.

A [separate tail experiment](tails.md) gives an explicit nonlinear policy beating the best linear cost in **all 28 remaining matches**. It uses the exact linear gains and changes the rule on a rare event. The guaranteed savings are too small to resolve in the table. [Policies and verification](../runs/tails/README.md)

![Both fits match linear in 90 of 90 linear-optimal cases. Where linear is suboptimal, direct fits beat it in 78 of 117 cases and block selection in 89 of 117.](../runs/blind/comparison.png)

[All 207 comparisons with theorem labels](../runs/blind/README.md) · [What the algorithm learned and where it failed](blind.md) · [Full precision CSV](../runs/blind/results.csv)

## Reproduce

From the repository root with Python 3.11 or newer, install the package once and run the classical example.

```sh
python -m pip install -e '.[test,report]'
python scripts/experiments.py demo
```

The demo fits the small scalar search and both classical lattice policies from scratch. It prints the linear reference, three scalar approximations and two vector costs. It leaves the saved results alone. The other experiments run independently with the data included here. Choose the question you want to check.

| Question | Run from the repository root |
|---|---|
| Can I fit all regimes without the optimal linear gain? | `python scripts/experiments.py blind` |
| Can I regenerate the five higher-precision scalar controllers? | `python scripts/experiments.py refined` |
| Can I recreate the five original scalar controllers and verify their coefficients? | `python scripts/experiments.py controllers` |
| Can I redraw these figures from the saved data? | `python scripts/experiments.py figures` |
| Do the 2D and 3D particles follow the same paths? | `python scripts/experiments.py paths` |
| Do fresh samples support all ten vector estimates? | `python scripts/experiments.py check` |
| What happens at all 23 settings and in larger dimensions? | `python scripts/experiments.py sweep` |
| Can I reproduce the large scalar runs at all five prices? | `python scripts/experiments.py precision` |
| Do the mathematical and numerical checks pass? | `python -m pytest -q` |

The full runs refresh their corresponding local artifacts. The precision check compares exact file hashes and is sensitive to the [numerical environment](../runs/precision/reproduction.json). The figures can be rebuilt without rerunning the searches. For the run plots and the comparison with linear control, use `python -m scripts.archive`. Redraw the tail search with `python -m scripts.tails --plot`. The shared [palette](../particles/records/palette.py) pairs colors with symbols or direct labels. In the comparison grid, ✓ marks a match to the known optimum and ↓ marks a lower cost than linear. An = marks a tie where a better policy exists. An ↑ marks higher cost. The tolerance for a match is 10⁻¹² per coordinate.

### Follow a run

```sh
python scripts/experiments.py demo --every 1 --log tmp/my-demo.log
```

Every named experiment saves its terminal log in a new timestamped folder under `runs/local/`. The demo saves the three fitted policies, their objective plots and `steps.csv` files there. The other numerical jobs retain their corresponding outputs. Use `--log` for a second copy of the transcript. The default shows every accepted move. Use `--every 10` for shorter text. The CSV still includes every accepted update.

For a custom scalar run, try `python -m particles --k 0.2 0.3 --half 96 360`. Each price and budget gets a separate folder inside one timestamped session. The `report` extra enables plots. Use `--trace-limit` to set the largest half-budget for saving full arrays of sites and cuts. The default is 360.

Browse the [reference runs](../runs/README.md) by experiment. Each entry links the data, step log and objective plot. Rebuild those indexes and plots from disk with `python -m scripts.archive`.

Step numbers restart for each initialization. A positive gain means the cost went down. A zero at the displayed precision can occur near convergence. The solver counts reflected sites on both sides of zero. Merge indices and split sizes refer to the stored half.

| Recorded run | What to look for |
|---|---|
| [Classical demo](../runs/logs/demo.log) | Watch the two scalar starts compete, then compare all lattice trials and held-out estimates. |
| [Five scalar controllers](../runs/logs/controllers.log) | Follow each merge, tail insertion and split through compression, cut refinement and a new posterior evaluation. Each MATCH line checks the actual exported coefficients. |
| [Free particles in 2D and 3D](../runs/logs/paths.log) | Compare fixed and moving cell walls, then inspect the five candidate displacements before the split. |

Rebuild the animation and cartoons with `python -m scripts.particle_movie --latex` using TeX Live and `dvipng`. Omit `--latex` to use Matplotlib’s built-in equation renderer. Rebuild the interactive mesh with `python -m scripts.mesh`. The optional [browser check](../scripts/check_mesh.py) uses Playwright and Chrome or Chromium to refresh its static preview.

## Further reading

| Topic | Guide |
|---|---|
| Derive the objective, the posterior and the linear threshold | [Unified derivation](algorithm.md) |
| Learn why a split helps and which steps matter | [Scalar method](scalar.md), [ablations](ablation.md) and [vector particles](vector.md) |
| Relate the updates to Zhu and Zhang | [Equations and switching surfaces](comparison.md) |
| Scale to larger problems | [Lattices](lattices.md), [learned codebooks](learning.md) and [two-level decoding](hierarchy.md) |
| Inspect uncertainty, failures and block selection | [Experiment report](results.md) |
