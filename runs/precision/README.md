# Scalar precision

[Run archive](../README.md) · [Solver guide](../../docs/algorithm.md)

Every search uses σ = 5. Each CSV includes every accepted change, even when the console skips moves. The right panel measures progress relative to the best value on that same path. It is **not a bound on suboptimality**.

## Adaptive search

The budget counts nonnegative sites. Each folder contains the atomic and tangent controllers and their shared search. The 360-site folders also include full snapshots of the selected start.

| Run | Record | History | Objective |
|---|---|---|---|
| k = 0.1 · budget 360 | [Data](k0.10-n360/summary.json) | [Steps](k0.10-n360/steps.csv) | [Plot](k0.10-n360/objective.png) |
| k = 0.1 · budget 2,048 | [Data](k0.10-n2048/summary.json) | [Steps](k0.10-n2048/steps.csv) | [Plot](k0.10-n2048/objective.png) |
| k = 0.2 · budget 360 | [Data](k0.20-n360/summary.json) | [Steps](k0.20-n360/steps.csv) | [Plot](k0.20-n360/objective.png) |
| k = 0.2 · budget 2,048 | [Data](k0.20-n2048/summary.json) | [Steps](k0.20-n2048/steps.csv) | [Plot](k0.20-n2048/objective.png) |
| k = 0.2 · budget 18,000 | [Data](k0.20-n18000/summary.json) | [Steps](k0.20-n18000/steps.csv) | [Plot](k0.20-n18000/objective.png) |
| k = 0.3 · budget 360 | [Data](k0.30-n360/summary.json) | [Steps](k0.30-n360/steps.csv) | [Plot](k0.30-n360/objective.png) |
| k = 0.3 · budget 2,048 | [Data](k0.30-n2048/summary.json) | [Steps](k0.30-n2048/steps.csv) | [Plot](k0.30-n2048/objective.png) |
| k = 0.4 · budget 360 | [Data](k0.40-n360/summary.json) | [Steps](k0.40-n360/steps.csv) | [Plot](k0.40-n360/objective.png) |
| k = 0.4 · budget 2,048 | [Data](k0.40-n2048/summary.json) | [Steps](k0.40-n2048/steps.csv) | [Plot](k0.40-n2048/objective.png) |
| k = 0.4 · budget 4,608 | [Data](k0.40-n4608/summary.json) | [Steps](k0.40-n4608/steps.csv) | [Plot](k0.40-n4608/objective.png) |
| k = 0.5 · budget 360 | [Data](k0.50-n360/summary.json) | [Steps](k0.50-n360/steps.csv) | [Plot](k0.50-n360/objective.png) |
| k = 0.5 · budget 2,048 | [Data](k0.50-n2048/summary.json) | [Steps](k0.50-n2048/steps.csv) | [Plot](k0.50-n2048/objective.png) |
| k = 0.5 · budget 4,608 | [Data](k0.50-n4608/summary.json) | [Steps](k0.50-n4608/steps.csv) | [Plot](k0.50-n4608/objective.png) |

## Compression

The path starts after the initial compression. It follows the flat controller through accepted resplits, redistribution and relaxation. Affine exports use a separate least-squares proxy. Their coefficients share the same folder. See the [rescored exports](reproduction.json).

| Run | Record | History | Objective |
|---|---|---|---|
| k0.10 · 4,095 → 719 sites | [Data](k0.10-from4095-n360/compression.json) | [Steps](k0.10-from4095-n360/steps.csv) | [Plot](k0.10-from4095-n360/objective.png) |
| k0.10 · 4,095 → 159 sites | [Data](k0.10-from4095-n80/compression.json) | [Steps](k0.10-from4095-n80/steps.csv) | [Plot](k0.10-from4095-n80/objective.png) |
| k0.20 · 35,999 → 255 sites | [Data](k0.20-from35999-n128/compression.json) | [Steps](k0.20-from35999-n128/steps.csv) | [Plot](k0.20-from35999-n128/objective.png) |
| k0.20 · 35,999 → 719 sites | [Data](k0.20-from35999-n360/compression.json) | [Steps](k0.20-from35999-n360/steps.csv) | [Plot](k0.20-from35999-n360/objective.png) |
| k0.20 · 35,999 → 143 sites | [Data](k0.20-from35999-n72/compression.json) | [Steps](k0.20-from35999-n72/steps.csv) | [Plot](k0.20-from35999-n72/objective.png) |
| k0.20 · 35,999 → 159 sites | [Data](k0.20-from35999-n80/compression.json) | [Steps](k0.20-from35999-n80/steps.csv) | [Plot](k0.20-from35999-n80/objective.png) |
| k0.20 · 4,095 → 719 sites | [Data](k0.20-from4095-n360/compression.json) | [Steps](k0.20-from4095-n360/steps.csv) | [Plot](k0.20-from4095-n360/objective.png) |
| k0.30 · 4,095 → 719 sites | [Data](k0.30-from4095-n360/compression.json) | [Steps](k0.30-from4095-n360/steps.csv) | [Plot](k0.30-from4095-n360/objective.png) |
| k0.40 · 4,096 → 720 sites | [Data](k0.40-from4096-n360/compression.json) | [Steps](k0.40-from4096-n360/steps.csv) | [Plot](k0.40-from4096-n360/objective.png) |
| k0.40 · 9,216 → 720 sites | [Data](k0.40-from9216-n360/compression.json) | [Steps](k0.40-from9216-n360/steps.csv) | [Plot](k0.40-from9216-n360/objective.png) |
| k0.50 · 4,096 → 720 sites | [Data](k0.50-from4096-n360/compression.json) | [Steps](k0.50-from4096-n360/steps.csv) | [Plot](k0.50-from4096-n360/objective.png) |
| k0.50 · 9,216 → 720 sites | [Data](k0.50-from9216-n360/compression.json) | [Steps](k0.50-from9216-n360/steps.csv) | [Plot](k0.50-from9216-n360/objective.png) |

## Ablations and scale

The index is the zero-based position in the linked data. The scaling run grows one path to over one million sites.

| Run | Record | History | Objective |
|---|---|---|---|
| ablation-0 · crowded on, merge off | [Data](ablation.json) | [Steps](ablation-0/steps.csv) | [Plot](ablation-0/objective.png) |
| ablation-1 · crowded on, merge on | [Data](ablation.json) | [Steps](ablation-1/steps.csv) | [Plot](ablation-1/objective.png) |
| ablation-2 · crowded off, merge on | [Data](ablation.json) | [Steps](ablation-2/steps.csv) | [Plot](ablation-2/objective.png) |
| control-0 · adaptive off, rebalance off, grow tail off | [Data](controls.json) | [Steps](control-0/steps.csv) | [Plot](control-0/objective.png) |
| control-1 · adaptive off, rebalance off, grow tail on | [Data](controls.json) | [Steps](control-1/steps.csv) | [Plot](control-1/objective.png) |
| control-2 · adaptive off, rebalance on, grow tail off | [Data](controls.json) | [Steps](control-2/steps.csv) | [Plot](control-2/objective.png) |
| control-3 · adaptive off, rebalance on, grow tail on | [Data](controls.json) | [Steps](control-3/steps.csv) | [Plot](control-3/objective.png) |
| control-4 · adaptive on, rebalance off, grow tail off | [Data](controls.json) | [Steps](control-4/steps.csv) | [Plot](control-4/objective.png) |
| control-5 · adaptive on, rebalance off, grow tail on | [Data](controls.json) | [Steps](control-5/steps.csv) | [Plot](control-5/objective.png) |
| control-6 · adaptive on, rebalance on, grow tail off | [Data](controls.json) | [Steps](control-6/steps.csv) | [Plot](control-6/objective.png) |
| control-7 · adaptive on, rebalance on, grow tail on | [Data](controls.json) | [Steps](control-7/steps.csv) | [Plot](control-7/objective.png) |
| scale · increasing budget | [Data](scale.json) | [Steps](scale/steps.csv) | [Plot](scale/objective.png) |
