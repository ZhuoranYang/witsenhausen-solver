# Solver map

[Derivation and executable examples](../docs/algorithm.md) · [Run an experiment](../docs/README.md#reproduce) · [Browse paths and costs](../runs/README.md)

[Exact scalar allocation and greedy approximations](../docs/segmentation.md) · [Implementation](scalar/segmentation.py) · [Joint polish](scalar/joint.py)

[Branch discovery](scalar/lift.py) · [Adaptive receiver bounds](scalar/receiver_bounds.py) · [Why refitting matters](../docs/lift.md)

| If you want to… | Start with | Follow the computation |
|---|---|---|
| Grow the particle cap | [Automatic stopping](scalar/growth.py) and [stage logs](experiments/growth.py) | [Independent cost checker](scalar/verify.py) and [results](../runs/growth/README.md) |
| Fit and compress free particles | [Two-stage fit](scalar/free.py) and [response](scalar/response.py) | [Cells](scalar/transport.py), [guarantees](scalar/bounds.py) and [runs](../runs/free/README.md) |
| Separate search, representation and learning | [Ordered search](scalar/menu.py) and [switch rule](scalar/menu_bounds.py) | [Runnable example](../docs/menu.md) and [experiment](experiments/menu.py) |
| Verify the 28 tail improvements | [Search and interval bound](vector/tails.py) | [Experiment](../scripts/tails.py) and [derivation](../docs/tails.md) |
| Learn without a linear benchmark | [`experiments/blind.py`](experiments/blind.py) | [Independent local fits](scalar/polish.py) and [shared merge](merge.py) |
| Refine the five scalar fits | [`experiments/precision.py`](experiments/precision.py) | [Branch and switch updates](scalar/branches.py) |
| Trace one scalar update | [`scalar/adapt.py`](scalar/adapt.py) · `solve` | [Gaussian law](scalar/model.py) → [posterior and gradients](scalar/energy.py) → [joint site and cut motion](scalar/move.py) |
| Build and check a scalar controller | [`scalar/export.py`](scalar/export.py) · `run` | [Merge and refit](scalar/compress.py) → [independent integration](scalar/quadrature.py) |
| Move individual sites in 2D or 3D | [`vector/free.py`](vector/free.py) · `pilot` | Compare fixed walls, moving walls and a split |
| Fit a lattice policy | [`vector/benchmark.py`](vector/benchmark.py) · `fit_vector` | [Sender and decoder](vector/structured.py) → [hierarchy](vector/hierarchy.py) → [block selection](vector/compose.py) |
| Change the vector policy class | [`vector/sweep.py`](vector/sweep.py) | [Block checks](vector/blocks.py), [shifted lattices](vector/cosets.py), [polynomials](vector/law.py), [learned codebooks](vector/codebooks.py), [orbit updates](vector/orbits.py) |
| Compare design choices | [`experiments/`](experiments) | [Scalar ablations](experiments/ablation.py), [factorial controls](experiments/controls.py), [scale](experiments/scale.py), [planar seeds](experiments/planar.py), [decoder refits](experiments/refit.py) |

[`regimes.py`](regimes.py) defines the common settings and linear comparator. [`records/progress.py`](records/progress.py) handles terminal output. [`records/history.py`](records/history.py) records objectives independently of terminal verbosity. [`records/storage.py`](records/storage.py) writes JSON.

Older scripts that imported `particles.adapt` or `particles.vector.pilot` should use `from particles.scalar.adapt import solve` and `from particles.vector.free import pilot`. The scalar command `python -m particles` and the named experiments keep their entry points.

The [runner](../scripts/experiments.py) coordinates experiments. The [archive builder](../scripts/archive) reads results and calls the [chart renderer](records/charts.py). You can import the numerical routines without importing a plotting library.
