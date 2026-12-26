# Free particles and independent checks

[Run archive](../README.md) · [Solver guide](../../docs/algorithm.md)

The 2D and 3D free-site pilots compare moving cell walls with holding them fixed. The Gaussian checks evaluate different controllers from the structured sweep.

## Free sites

The data link opens the snapshots. The step log also includes the spacing grid, fixed-wall control and all independent batches.

| Run | Record | History | Objective |
|---|---|---|---|
| [2D policies](d2.json) | [Data](path2.json) | [Steps](d2/steps.csv) | [Plot](d2/objective.png) |
| [3D policies](d3.json) | [Data](path3.json) | [Steps](d3/steps.csv) | [Plot](d3/objective.png) |

## Independent checks

Each policy is frozen. The two samplers use different batch counts.

| Run | Record | History | Objective |
|---|---|---|---|
| 2D · k = 0.1 | [Data](gaussian-check.json) | [Steps](check-d2-k0.1/steps.csv) | [Plot](check-d2-k0.1/objective.png) |
| 2D · k = 0.2 | [Data](gaussian-check.json) | [Steps](check-d2-k0.2/steps.csv) | [Plot](check-d2-k0.2/objective.png) |
| 2D · k = 0.3 | [Data](gaussian-check.json) | [Steps](check-d2-k0.3/steps.csv) | [Plot](check-d2-k0.3/objective.png) |
| 2D · k = 0.4 | [Data](gaussian-check.json) | [Steps](check-d2-k0.4/steps.csv) | [Plot](check-d2-k0.4/objective.png) |
| 2D · k = 0.5 | [Data](gaussian-check.json) | [Steps](check-d2-k0.5/steps.csv) | [Plot](check-d2-k0.5/objective.png) |
| 3D · k = 0.1 | [Data](gaussian-check.json) | [Steps](check-d3-k0.1/steps.csv) | [Plot](check-d3-k0.1/objective.png) |
| 3D · k = 0.2 | [Data](gaussian-check.json) | [Steps](check-d3-k0.2/steps.csv) | [Plot](check-d3-k0.2/objective.png) |
| 3D · k = 0.3 | [Data](gaussian-check.json) | [Steps](check-d3-k0.3/steps.csv) | [Plot](check-d3-k0.3/objective.png) |
| 3D · k = 0.4 | [Data](gaussian-check.json) | [Steps](check-d3-k0.4/steps.csv) | [Plot](check-d3-k0.4/objective.png) |
| 3D · k = 0.5 | [Data](gaussian-check.json) | [Steps](check-d3-k0.5/steps.csv) | [Plot](check-d3-k0.5/objective.png) |
