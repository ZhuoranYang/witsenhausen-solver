# Witsenhausen’s counterexample with transport particles

**How much should you change a signal to make it easier for someone else to read?** Alice sees a Gaussian state and can move it at a cost. Bob sees the new state through noise. His job is to cancel the new state as accurately as possible. They agree on both rules in advance.

Suppose Alice rounds nearby values to the same number. Bob can usually tell which number she sent, even with noise. But rounding too aggressively costs Alice more. The solver searches for groups of values that Bob can distinguish, then lets Alice keep a little variation inside each group.

[Mathematical guide](algorithm.md) · [Code map](../particles/README.md) · [Run archive](../runs/README.md) · [All experiments](results.md) · [Compare methods](comparison.md) · [Run the demo](#reproduce)

![One trial from input through Alice, the noisy channel and Bob, followed by a cost-driven update for each dimension](figures/flow.svg)

## What did we find?

In the classical problem the input has standard deviation 5, the noise has standard deviation 1 and the movement price is k = 0.2. We report **cost per coordinate**. Lower is better. Moving from one to two dimensions lets Alice and Bob coordinate pairs of values.

| Controller | Movement cost | Bob’s error | Total | Integration SE |
|---|---:|---:|---:|---:|
| Linear, small-gain solution | 0.918258 | 0.041742 | **0.960000** | analytic |
| [1D · local lines](../runs/precision/k0.20-from35999-n72/refined-affine.json) | 0.134835 | 0.032087 | **0.166922** | quadrature |
| [2D · triangular lattice](../runs/regimes/d2/01/result.json) | 0.124253 | 0.027659 | **0.151912** | 0.000236 |
| [3D · checkerboard lattice](../runs/regimes/d3/01/result.json) | 0.119931 | 0.024424 | **0.144355** | 0.000319 |

Applying the scalar controller twice would still cost 0.166922 per coordinate. The joint 2D policy lowers that cost by about **9%**. Both movement and estimation improve. The 2D and 3D numbers are costs of specific controllers. The minimum possible cost in each dimension remains unknown.

**Integration standard error (SE)** measures how much the estimated average cost would vary if we repeated the numerical integration with the same controller. Freeze Alice and Bob. Estimate their average cost eight times using independent scrambles of the integration points. The standard error (SE) is the sample standard deviation of those eight estimates divided by the square root of eight. In the [2D run](../runs/regimes/d2/01/result.json), the estimates range from 0.151020 to 0.153006. Their average is 0.151912 with SE 0.000236. The SE does not bound how much a better controller could save. [Calculate it in Python](algorithm.md#what-integration-se-measures), [see the eight test estimates](../runs/logs/demo.log) or [compare independent simulations](results.md#checking-the-vector-costs).

### Read the controllers

![Alice’s scalar staircase and Bob’s smooth estimate alongside first-coordinate output maps for triangular and checkerboard codes](figures/controllers.png)

**Read down each column.** Alice’s scalar rule jumps between nearly flat stretches. Bob averages the plausible signals near each switch, so his curve is smooth. In 2D, each hexagon groups nearby inputs around one center. Color shows the first output coordinate. Neighboring cells can share a color when they differ mainly in the second coordinate. The 3D column cuts through a full three-dimensional controller.

### Explore the 2D controller

![Two mesh surfaces for Alice and two for Bob, each showing one output coordinate over the input plane](figures/mesh.png)

The two inputs lie on the floor of each plot. The height shows one output. Read the two rows at the same point to recover the full vector. On the left, each hexagonal patch is one of Alice’s cells. Moving one unit inside a cell moves her signal by about 0.034 units. Crossing a wall can change the signal abruptly. On the right, Bob has to average competing explanations of a noisy observation. His surface bends smoothly near those walls.

[Download the interactive mesh](mesh.html) and open it locally. Drag any surface to rotate all four, or select **From above** to inspect the cells. The plot clips Alice’s exact affine patches at the edges of the viewing window. Bob’s surface uses an 81 × 81 grid of model estimates.

## How the algorithm learns

A **particle** is a possible signal. Its weight is the probability that Alice sends it. For a given collection of particles and weights, optimal transport tells Alice how to assign inputs with the least movement. Bob averages the possible signals, weighting each by how well it explains his noisy observation. We can now score a proposed change to the particles.

### Move, merge and split

![Animation of the six stages of a scalar particle run, with the measured signal map, decoder and cost](figures/particle-flow.gif)

The animation uses 32 snapshots from the [recorded 719-site run](../runs/precision/k0.20-n360/trace.json). The green segments are Alice’s signal levels. The orange curve is Bob’s posterior mean. The step counter skips intermediate updates. The horizontal window shows the center of the map, while the tail panel shows what happens outside it.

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

| k at σ = 5 | 1D | 2D | 3D |
|---:|---:|---:|---:|
| 0.1 | 0.052320 | 0.047030 | 0.044101 |
| 0.2 | 0.166922 | 0.151912 | 0.144355 |
| 0.3 | 0.314845 | 0.289826 | 0.277340 |
| 0.4 | 0.477671 | 0.444534 | 0.428670 |
| 0.5 | 0.640991 | 0.602445 | 0.583868 |

These are the original [fixed-budget sweep](../runs/regimes/results.csv) estimates. [Independent numerical checks](results.md#checking-the-vector-costs) show how much the last digits vary.

![Fixed-budget results at five movement prices through dimension 64](figures/benchmark.png)

Across 23 settings and nine dimensions, the solver picked the explicit linear pair in **90 of 90** tests where linear control is optimal. Outside that region it beat linear in **78 of 117** tests. The 39 misses matter. A finite search can prefer a linear fallback even when a better nonlinear rule exists. The 32D and 64D runs repeat a 16D policy.

## Reproduce

From the repository root with Python 3.11 or newer, install the package once and run the classical example.

```sh
python -m pip install -e '.[test,report]'
python scripts/experiments.py demo
```

The demo fits the small scalar search and both classical lattice policies from scratch. It prints the linear reference, three scalar approximations and two vector costs. It leaves the saved results alone. The other experiments run independently with the data included here. Choose the question you want to check.

| Question | Run from the repository root |
|---|---|
| Can I recreate the five selected scalar controllers and verify their coefficients? | `python scripts/experiments.py controllers` |
| Can I redraw these figures from the saved data? | `python scripts/experiments.py figures` |
| Do the 2D and 3D particles follow the same paths? | `python scripts/experiments.py paths` |
| Do fresh samples support all ten vector estimates? | `python scripts/experiments.py check` |
| What happens at all 23 settings and in larger dimensions? | `python scripts/experiments.py sweep` |
| Can I reproduce the large scalar runs at all five prices? | `python scripts/experiments.py precision` |
| Do the mathematical and numerical checks pass? | `python -m pytest -q` |

The full runs refresh their corresponding local artifacts. The precision check compares exact file hashes and is sensitive to the [numerical environment](../runs/precision/reproduction.json). The figures can be rebuilt without rerunning the searches.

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
