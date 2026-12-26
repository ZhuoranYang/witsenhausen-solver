# Direct evaluations

[Run archive](../README.md) · [Solver guide](../../docs/algorithm.md)

[All 207 estimates](results.csv) · [Block compositions](composition/README.md)

Select a dimension, then a setting. The raw data record includes the final choice, the linear comparator and the inputs to the comparison.

[1D](#1d) · [2D](#2d) · [3D](#3d) · [4D](#4d) · [5D](#5d) · [8D](#8d) · [16D](#16d) · [32D](#32d) · [64D](#64d)

## 1D

Both atomic starts, followed by a separate comparison of exports with the linear rule in the data file.

| Run | Record | History | Objective |
|---|---|---|---|
| 00 · k = 0.1, σ = 5 · tangent 0.05231962 | [Data](scalar/00/result.json) | [Steps](scalar/00/steps.csv) | [Plot](scalar/00/objective.png) |
| 01 · k = 0.2, σ = 5 · tangent 0.16692231 | [Data](scalar/01/result.json) | [Steps](scalar/01/steps.csv) | [Plot](scalar/01/objective.png) |
| 02 · k = 0.3, σ = 5 · tangent 0.31484533 | [Data](scalar/02/result.json) | [Steps](scalar/02/steps.csv) | [Plot](scalar/02/objective.png) |
| 03 · k = 0.4, σ = 5 · tangent 0.47767096 | [Data](scalar/03/result.json) | [Steps](scalar/03/steps.csv) | [Plot](scalar/03/objective.png) |
| 04 · k = 0.5, σ = 5 · tangent 0.64099121 | [Data](scalar/04/result.json) | [Steps](scalar/04/steps.csv) | [Plot](scalar/04/objective.png) |
| 05 · k = 0.6, σ = 5 · tangent 0.91070041 | [Data](scalar/05/result.json) | [Steps](scalar/05/steps.csv) | [Plot](scalar/05/objective.png) |
| 06 · k = 0.75, σ = 5 · linear 0.96144047 | [Data](scalar/06/result.json) | [Steps](scalar/06/steps.csv) | [Plot](scalar/06/objective.png) |
| 07 · k = 1, σ = 5 · linear 0.96148352 | [Data](scalar/07/result.json) | [Steps](scalar/07/steps.csv) | [Plot](scalar/07/objective.png) |
| 08 · k = 1.5, σ = 5 · linear 0.96151410 | [Data](scalar/08/result.json) | [Steps](scalar/08/steps.csv) | [Plot](scalar/08/objective.png) |
| 09 · k = 1.97, σ = 5 · linear 0.96152435 | [Data](scalar/09/result.json) | [Steps](scalar/09/steps.csv) | [Plot](scalar/09/objective.png) |
| 10 · k = 1.98019, σ = 5 · linear 0.96152449 | [Data](scalar/10/result.json) | [Steps](scalar/10/steps.csv) | [Plot](scalar/10/objective.png) |
| 11 · k = 2, σ = 5 · linear 0.96152477 | [Data](scalar/11/result.json) | [Steps](scalar/11/steps.csv) | [Plot](scalar/11/objective.png) |
| 12 · k = 3, σ = 5 · linear 0.96153238 | [Data](scalar/12/result.json) | [Steps](scalar/12/steps.csv) | [Plot](scalar/12/objective.png) |
| 13 · k = 0.2, σ = 0.25 · linear 0.00240384 | [Data](scalar/13/result.json) | [Steps](scalar/13/steps.csv) | [Plot](scalar/13/objective.png) |
| 14 · k = 0.2, σ = 0.5 · linear 0.00961525 | [Data](scalar/14/result.json) | [Steps](scalar/14/steps.csv) | [Plot](scalar/14/objective.png) |
| 15 · k = 1, σ = 0.5 · linear 0.12083399 | [Data](scalar/15/result.json) | [Steps](scalar/15/steps.csv) | [Plot](scalar/15/objective.png) |
| 16 · k = 0.2, σ = 1 · tangent 0.03845901 | [Data](scalar/16/result.json) | [Steps](scalar/16/steps.csv) | [Plot](scalar/16/objective.png) |
| 17 · k = 1.56644, σ = 1 · linear 0.47166219 | [Data](scalar/17/result.json) | [Steps](scalar/17/steps.csv) | [Plot](scalar/17/objective.png) |
| 18 · k = 2, σ = 1 · linear 0.48333597 | [Data](scalar/18/result.json) | [Steps](scalar/18/steps.csv) | [Plot](scalar/18/objective.png) |
| 19 · k = 0.2, σ = 2 · tangent 0.12488899 | [Data](scalar/19/result.json) | [Steps](scalar/19/steps.csv) | [Plot](scalar/19/objective.png) |
| 20 · k = 2, σ = 2 · linear 0.79836368 | [Data](scalar/20/result.json) | [Steps](scalar/20/steps.csv) | [Plot](scalar/20/objective.png) |
| 21 · k = 0.2, σ = 10 · tangent 0.17091233 | [Data](scalar/21/result.json) | [Steps](scalar/21/steps.csv) | [Plot](scalar/21/objective.png) |
| 22 · k = 2, σ = 10 · linear 0.99009877 | [Data](scalar/22/result.json) | [Steps](scalar/22/steps.csv) | [Plot](scalar/22/objective.png) |

## 2D

Training trials and independent test batches. The CSV also includes every validation batch.

| Run | Record | History | Objective |
|---|---|---|---|
| 00 · k = 0.1, σ = 5 · refit 0.04703023 | [Data](d2/00/result.json) | [Steps](d2/00/steps.csv) | [Plot](d2/00/objective.png) |
| 01 · k = 0.2, σ = 5 · raw 0.15191180 | [Data](d2/01/result.json) | [Steps](d2/01/steps.csv) | [Plot](d2/01/objective.png) |
| 02 · k = 0.3, σ = 5 · refit 0.28982617 | [Data](d2/02/result.json) | [Steps](d2/02/steps.csv) | [Plot](d2/02/objective.png) |
| 03 · k = 0.4, σ = 5 · refit 0.44453441 | [Data](d2/03/result.json) | [Steps](d2/03/steps.csv) | [Plot](d2/03/objective.png) |
| 04 · k = 0.5, σ = 5 · raw 0.60244463 | [Data](d2/04/result.json) | [Steps](d2/04/steps.csv) | [Plot](d2/04/objective.png) |
| 05 · k = 0.6, σ = 5 · refit 0.75565088 | [Data](d2/05/result.json) | [Steps](d2/05/steps.csv) | [Plot](d2/05/objective.png) |
| 06 · k = 0.75, σ = 5 · raw 0.94493572 | [Data](d2/06/result.json) | [Steps](d2/06/steps.csv) | [Plot](d2/06/objective.png) |
| 07 · k = 1, σ = 5 · linear 0.96148352 | [Data](d2/07/result.json) | [Steps](d2/07/steps.csv) | [Plot](d2/07/objective.png) |
| 08 · k = 1.5, σ = 5 · linear 0.96151410 | [Data](d2/08/result.json) | [Steps](d2/08/steps.csv) | [Plot](d2/08/objective.png) |
| 09 · k = 1.97, σ = 5 · linear 0.96152435 | [Data](d2/09/result.json) | [Steps](d2/09/steps.csv) | [Plot](d2/09/objective.png) |
| 10 · k = 1.98019, σ = 5 · linear 0.96152449 | [Data](d2/10/result.json) | [Steps](d2/10/steps.csv) | [Plot](d2/10/objective.png) |
| 11 · k = 2, σ = 5 · linear 0.96152477 | [Data](d2/11/result.json) | [Steps](d2/11/steps.csv) | [Plot](d2/11/objective.png) |
| 12 · k = 3, σ = 5 · linear 0.96153238 | [Data](d2/12/result.json) | [Steps](d2/12/steps.csv) | [Plot](d2/12/objective.png) |
| 13 · k = 0.2, σ = 0.25 · linear 0.00240384 | [Data](d2/13/result.json) | [Steps](d2/13/steps.csv) | [Plot](d2/13/objective.png) |
| 14 · k = 0.2, σ = 0.5 · linear 0.00961525 | [Data](d2/14/result.json) | [Steps](d2/14/steps.csv) | [Plot](d2/14/objective.png) |
| 15 · k = 1, σ = 0.5 · linear 0.12083399 | [Data](d2/15/result.json) | [Steps](d2/15/steps.csv) | [Plot](d2/15/objective.png) |
| 16 · k = 0.2, σ = 1 · linear 0.03845934 | [Data](d2/16/result.json) | [Steps](d2/16/steps.csv) | [Plot](d2/16/objective.png) |
| 17 · k = 1.56644, σ = 1 · linear 0.47166219 | [Data](d2/17/result.json) | [Steps](d2/17/steps.csv) | [Plot](d2/17/objective.png) |
| 18 · k = 2, σ = 1 · linear 0.48333597 | [Data](d2/18/result.json) | [Steps](d2/18/steps.csv) | [Plot](d2/18/objective.png) |
| 19 · k = 0.2, σ = 2 · refit 0.12029120 | [Data](d2/19/result.json) | [Steps](d2/19/steps.csv) | [Plot](d2/19/objective.png) |
| 20 · k = 2, σ = 2 · linear 0.79836368 | [Data](d2/20/result.json) | [Steps](d2/20/steps.csv) | [Plot](d2/20/objective.png) |
| 21 · k = 0.2, σ = 10 · raw 0.15579392 | [Data](d2/21/result.json) | [Steps](d2/21/steps.csv) | [Plot](d2/21/objective.png) |
| 22 · k = 2, σ = 10 · linear 0.99009877 | [Data](d2/22/result.json) | [Steps](d2/22/steps.csv) | [Plot](d2/22/objective.png) |

## 3D

Training trials and independent test batches. The CSV also includes every validation batch.

| Run | Record | History | Objective |
|---|---|---|---|
| 00 · k = 0.1, σ = 5 · refit 0.04410139 | [Data](d3/00/result.json) | [Steps](d3/00/steps.csv) | [Plot](d3/00/objective.png) |
| 01 · k = 0.2, σ = 5 · raw 0.14435536 | [Data](d3/01/result.json) | [Steps](d3/01/steps.csv) | [Plot](d3/01/objective.png) |
| 02 · k = 0.3, σ = 5 · raw 0.27733980 | [Data](d3/02/result.json) | [Steps](d3/02/steps.csv) | [Plot](d3/02/objective.png) |
| 03 · k = 0.4, σ = 5 · raw 0.42867022 | [Data](d3/03/result.json) | [Steps](d3/03/steps.csv) | [Plot](d3/03/objective.png) |
| 04 · k = 0.5, σ = 5 · refit 0.58386804 | [Data](d3/04/result.json) | [Steps](d3/04/steps.csv) | [Plot](d3/04/objective.png) |
| 05 · k = 0.6, σ = 5 · refit 0.73573684 | [Data](d3/05/result.json) | [Steps](d3/05/steps.csv) | [Plot](d3/05/objective.png) |
| 06 · k = 0.75, σ = 5 · raw 0.92677328 | [Data](d3/06/result.json) | [Steps](d3/06/steps.csv) | [Plot](d3/06/objective.png) |
| 07 · k = 1, σ = 5 · linear 0.96148352 | [Data](d3/07/result.json) | [Steps](d3/07/steps.csv) | [Plot](d3/07/objective.png) |
| 08 · k = 1.5, σ = 5 · linear 0.96151410 | [Data](d3/08/result.json) | [Steps](d3/08/steps.csv) | [Plot](d3/08/objective.png) |
| 09 · k = 1.97, σ = 5 · linear 0.96152435 | [Data](d3/09/result.json) | [Steps](d3/09/steps.csv) | [Plot](d3/09/objective.png) |
| 10 · k = 1.98019, σ = 5 · linear 0.96152449 | [Data](d3/10/result.json) | [Steps](d3/10/steps.csv) | [Plot](d3/10/objective.png) |
| 11 · k = 2, σ = 5 · linear 0.96152477 | [Data](d3/11/result.json) | [Steps](d3/11/steps.csv) | [Plot](d3/11/objective.png) |
| 12 · k = 3, σ = 5 · linear 0.96153238 | [Data](d3/12/result.json) | [Steps](d3/12/steps.csv) | [Plot](d3/12/objective.png) |
| 13 · k = 0.2, σ = 0.25 · linear 0.00240384 | [Data](d3/13/result.json) | [Steps](d3/13/steps.csv) | [Plot](d3/13/objective.png) |
| 14 · k = 0.2, σ = 0.5 · linear 0.00961525 | [Data](d3/14/result.json) | [Steps](d3/14/steps.csv) | [Plot](d3/14/objective.png) |
| 15 · k = 1, σ = 0.5 · linear 0.12083399 | [Data](d3/15/result.json) | [Steps](d3/15/steps.csv) | [Plot](d3/15/objective.png) |
| 16 · k = 0.2, σ = 1 · linear 0.03845934 | [Data](d3/16/result.json) | [Steps](d3/16/steps.csv) | [Plot](d3/16/objective.png) |
| 17 · k = 1.56644, σ = 1 · linear 0.47166219 | [Data](d3/17/result.json) | [Steps](d3/17/steps.csv) | [Plot](d3/17/objective.png) |
| 18 · k = 2, σ = 1 · linear 0.48333597 | [Data](d3/18/result.json) | [Steps](d3/18/steps.csv) | [Plot](d3/18/objective.png) |
| 19 · k = 0.2, σ = 2 · refit 0.11681029 | [Data](d3/19/result.json) | [Steps](d3/19/steps.csv) | [Plot](d3/19/objective.png) |
| 20 · k = 2, σ = 2 · linear 0.79836368 | [Data](d3/20/result.json) | [Steps](d3/20/steps.csv) | [Plot](d3/20/objective.png) |
| 21 · k = 0.2, σ = 10 · raw 0.14768248 | [Data](d3/21/result.json) | [Steps](d3/21/steps.csv) | [Plot](d3/21/objective.png) |
| 22 · k = 2, σ = 10 · linear 0.99009877 | [Data](d3/22/result.json) | [Steps](d3/22/steps.csv) | [Plot](d3/22/objective.png) |

## 4D

Training trials and independent test batches. The CSV also includes every validation batch.

| Run | Record | History | Objective |
|---|---|---|---|
| 00 · k = 0.1, σ = 5 · raw 0.04072788 | [Data](d4/00/result.json) | [Steps](d4/00/steps.csv) | [Plot](d4/00/objective.png) |
| 01 · k = 0.2, σ = 5 · raw 0.13434212 | [Data](d4/01/result.json) | [Steps](d4/01/steps.csv) | [Plot](d4/01/objective.png) |
| 02 · k = 0.3, σ = 5 · refit 0.26004187 | [Data](d4/02/result.json) | [Steps](d4/02/steps.csv) | [Plot](d4/02/objective.png) |
| 03 · k = 0.4, σ = 5 · raw 0.40400468 | [Data](d4/03/result.json) | [Steps](d4/03/steps.csv) | [Plot](d4/03/objective.png) |
| 04 · k = 0.5, σ = 5 · raw 0.55590429 | [Data](d4/04/result.json) | [Steps](d4/04/steps.csv) | [Plot](d4/04/objective.png) |
| 05 · k = 0.6, σ = 5 · raw 0.70575527 | [Data](d4/05/result.json) | [Steps](d4/05/steps.csv) | [Plot](d4/05/objective.png) |
| 06 · k = 0.75, σ = 5 · raw 0.90449426 | [Data](d4/06/result.json) | [Steps](d4/06/steps.csv) | [Plot](d4/06/objective.png) |
| 07 · k = 1, σ = 5 · linear 0.96148352 | [Data](d4/07/result.json) | [Steps](d4/07/steps.csv) | [Plot](d4/07/objective.png) |
| 08 · k = 1.5, σ = 5 · linear 0.96151410 | [Data](d4/08/result.json) | [Steps](d4/08/steps.csv) | [Plot](d4/08/objective.png) |
| 09 · k = 1.97, σ = 5 · linear 0.96152435 | [Data](d4/09/result.json) | [Steps](d4/09/steps.csv) | [Plot](d4/09/objective.png) |
| 10 · k = 1.98019, σ = 5 · linear 0.96152449 | [Data](d4/10/result.json) | [Steps](d4/10/steps.csv) | [Plot](d4/10/objective.png) |
| 11 · k = 2, σ = 5 · linear 0.96152477 | [Data](d4/11/result.json) | [Steps](d4/11/steps.csv) | [Plot](d4/11/objective.png) |
| 12 · k = 3, σ = 5 · linear 0.96153238 | [Data](d4/12/result.json) | [Steps](d4/12/steps.csv) | [Plot](d4/12/objective.png) |
| 13 · k = 0.2, σ = 0.25 · linear 0.00240384 | [Data](d4/13/result.json) | [Steps](d4/13/steps.csv) | [Plot](d4/13/objective.png) |
| 14 · k = 0.2, σ = 0.5 · linear 0.00961525 | [Data](d4/14/result.json) | [Steps](d4/14/steps.csv) | [Plot](d4/14/objective.png) |
| 15 · k = 1, σ = 0.5 · linear 0.12083399 | [Data](d4/15/result.json) | [Steps](d4/15/steps.csv) | [Plot](d4/15/objective.png) |
| 16 · k = 0.2, σ = 1 · linear 0.03845934 | [Data](d4/16/result.json) | [Steps](d4/16/steps.csv) | [Plot](d4/16/objective.png) |
| 17 · k = 1.56644, σ = 1 · linear 0.47166219 | [Data](d4/17/result.json) | [Steps](d4/17/steps.csv) | [Plot](d4/17/objective.png) |
| 18 · k = 2, σ = 1 · linear 0.48333597 | [Data](d4/18/result.json) | [Steps](d4/18/steps.csv) | [Plot](d4/18/objective.png) |
| 19 · k = 0.2, σ = 2 · refit 0.11235166 | [Data](d4/19/result.json) | [Steps](d4/19/steps.csv) | [Plot](d4/19/objective.png) |
| 20 · k = 2, σ = 2 · linear 0.79836368 | [Data](d4/20/result.json) | [Steps](d4/20/steps.csv) | [Plot](d4/20/objective.png) |
| 21 · k = 0.2, σ = 10 · refit 0.13766987 | [Data](d4/21/result.json) | [Steps](d4/21/steps.csv) | [Plot](d4/21/objective.png) |
| 22 · k = 2, σ = 10 · linear 0.99009877 | [Data](d4/22/result.json) | [Steps](d4/22/steps.csv) | [Plot](d4/22/objective.png) |

## 5D

Training trials and independent test batches. The CSV also includes every validation batch.

| Run | Record | History | Objective |
|---|---|---|---|
| 00 · k = 0.1, σ = 5 · raw 0.03896245 | [Data](d5/00/result.json) | [Steps](d5/00/steps.csv) | [Plot](d5/00/objective.png) |
| 01 · k = 0.2, σ = 5 · raw 0.12961366 | [Data](d5/01/result.json) | [Steps](d5/01/steps.csv) | [Plot](d5/01/objective.png) |
| 02 · k = 0.3, σ = 5 · raw 0.25185484 | [Data](d5/02/result.json) | [Steps](d5/02/steps.csv) | [Plot](d5/02/objective.png) |
| 03 · k = 0.4, σ = 5 · refit 0.39360811 | [Data](d5/03/result.json) | [Steps](d5/03/steps.csv) | [Plot](d5/03/objective.png) |
| 04 · k = 0.5, σ = 5 · raw 0.54335819 | [Data](d5/04/result.json) | [Steps](d5/04/steps.csv) | [Plot](d5/04/objective.png) |
| 05 · k = 0.6, σ = 5 · raw 0.69398967 | [Data](d5/05/result.json) | [Steps](d5/05/steps.csv) | [Plot](d5/05/objective.png) |
| 06 · k = 0.75, σ = 5 · raw 0.89011206 | [Data](d5/06/result.json) | [Steps](d5/06/steps.csv) | [Plot](d5/06/objective.png) |
| 07 · k = 1, σ = 5 · linear 0.96148352 | [Data](d5/07/result.json) | [Steps](d5/07/steps.csv) | [Plot](d5/07/objective.png) |
| 08 · k = 1.5, σ = 5 · linear 0.96151410 | [Data](d5/08/result.json) | [Steps](d5/08/steps.csv) | [Plot](d5/08/objective.png) |
| 09 · k = 1.97, σ = 5 · linear 0.96152435 | [Data](d5/09/result.json) | [Steps](d5/09/steps.csv) | [Plot](d5/09/objective.png) |
| 10 · k = 1.98019, σ = 5 · linear 0.96152449 | [Data](d5/10/result.json) | [Steps](d5/10/steps.csv) | [Plot](d5/10/objective.png) |
| 11 · k = 2, σ = 5 · linear 0.96152477 | [Data](d5/11/result.json) | [Steps](d5/11/steps.csv) | [Plot](d5/11/objective.png) |
| 12 · k = 3, σ = 5 · linear 0.96153238 | [Data](d5/12/result.json) | [Steps](d5/12/steps.csv) | [Plot](d5/12/objective.png) |
| 13 · k = 0.2, σ = 0.25 · linear 0.00240384 | [Data](d5/13/result.json) | [Steps](d5/13/steps.csv) | [Plot](d5/13/objective.png) |
| 14 · k = 0.2, σ = 0.5 · linear 0.00961525 | [Data](d5/14/result.json) | [Steps](d5/14/steps.csv) | [Plot](d5/14/objective.png) |
| 15 · k = 1, σ = 0.5 · linear 0.12083399 | [Data](d5/15/result.json) | [Steps](d5/15/steps.csv) | [Plot](d5/15/objective.png) |
| 16 · k = 0.2, σ = 1 · linear 0.03845934 | [Data](d5/16/result.json) | [Steps](d5/16/steps.csv) | [Plot](d5/16/objective.png) |
| 17 · k = 1.56644, σ = 1 · linear 0.47166219 | [Data](d5/17/result.json) | [Steps](d5/17/steps.csv) | [Plot](d5/17/objective.png) |
| 18 · k = 2, σ = 1 · linear 0.48333597 | [Data](d5/18/result.json) | [Steps](d5/18/steps.csv) | [Plot](d5/18/objective.png) |
| 19 · k = 0.2, σ = 2 · refit 0.10971533 | [Data](d5/19/result.json) | [Steps](d5/19/steps.csv) | [Plot](d5/19/objective.png) |
| 20 · k = 2, σ = 2 · linear 0.79836368 | [Data](d5/20/result.json) | [Steps](d5/20/steps.csv) | [Plot](d5/20/objective.png) |
| 21 · k = 0.2, σ = 10 · raw 0.13244489 | [Data](d5/21/result.json) | [Steps](d5/21/steps.csv) | [Plot](d5/21/objective.png) |
| 22 · k = 2, σ = 10 · linear 0.99009877 | [Data](d5/22/result.json) | [Steps](d5/22/steps.csv) | [Plot](d5/22/objective.png) |

## 8D

Training trials and independent test batches. The CSV also includes every validation batch.

| Run | Record | History | Objective |
|---|---|---|---|
| 00 · k = 0.1, σ = 5 · raw 0.03257035 | [Data](d8/00/result.json) | [Steps](d8/00/steps.csv) | [Plot](d8/00/objective.png) |
| 01 · k = 0.2, σ = 5 · raw 0.11088329 | [Data](d8/01/result.json) | [Steps](d8/01/steps.csv) | [Plot](d8/01/objective.png) |
| 02 · k = 0.3, σ = 5 · raw 0.21840304 | [Data](d8/02/result.json) | [Steps](d8/02/steps.csv) | [Plot](d8/02/objective.png) |
| 03 · k = 0.4, σ = 5 · raw 0.34576389 | [Data](d8/03/result.json) | [Steps](d8/03/steps.csv) | [Plot](d8/03/objective.png) |
| 04 · k = 0.5, σ = 5 · raw 0.48467075 | [Data](d8/04/result.json) | [Steps](d8/04/steps.csv) | [Plot](d8/04/objective.png) |
| 05 · k = 0.6, σ = 5 · raw 0.62527132 | [Data](d8/05/result.json) | [Steps](d8/05/steps.csv) | [Plot](d8/05/objective.png) |
| 06 · k = 0.75, σ = 5 · raw 0.82335921 | [Data](d8/06/result.json) | [Steps](d8/06/steps.csv) | [Plot](d8/06/objective.png) |
| 07 · k = 1, σ = 5 · linear 0.96148352 | [Data](d8/07/result.json) | [Steps](d8/07/steps.csv) | [Plot](d8/07/objective.png) |
| 08 · k = 1.5, σ = 5 · linear 0.96151410 | [Data](d8/08/result.json) | [Steps](d8/08/steps.csv) | [Plot](d8/08/objective.png) |
| 09 · k = 1.97, σ = 5 · linear 0.96152435 | [Data](d8/09/result.json) | [Steps](d8/09/steps.csv) | [Plot](d8/09/objective.png) |
| 10 · k = 1.98019, σ = 5 · linear 0.96152449 | [Data](d8/10/result.json) | [Steps](d8/10/steps.csv) | [Plot](d8/10/objective.png) |
| 11 · k = 2, σ = 5 · linear 0.96152477 | [Data](d8/11/result.json) | [Steps](d8/11/steps.csv) | [Plot](d8/11/objective.png) |
| 12 · k = 3, σ = 5 · linear 0.96153238 | [Data](d8/12/result.json) | [Steps](d8/12/steps.csv) | [Plot](d8/12/objective.png) |
| 13 · k = 0.2, σ = 0.25 · linear 0.00240384 | [Data](d8/13/result.json) | [Steps](d8/13/steps.csv) | [Plot](d8/13/objective.png) |
| 14 · k = 0.2, σ = 0.5 · linear 0.00961525 | [Data](d8/14/result.json) | [Steps](d8/14/steps.csv) | [Plot](d8/14/objective.png) |
| 15 · k = 1, σ = 0.5 · linear 0.12083399 | [Data](d8/15/result.json) | [Steps](d8/15/steps.csv) | [Plot](d8/15/objective.png) |
| 16 · k = 0.2, σ = 1 · linear 0.03845934 | [Data](d8/16/result.json) | [Steps](d8/16/steps.csv) | [Plot](d8/16/objective.png) |
| 17 · k = 1.56644, σ = 1 · linear 0.47166219 | [Data](d8/17/result.json) | [Steps](d8/17/steps.csv) | [Plot](d8/17/objective.png) |
| 18 · k = 2, σ = 1 · linear 0.48333597 | [Data](d8/18/result.json) | [Steps](d8/18/steps.csv) | [Plot](d8/18/objective.png) |
| 19 · k = 0.2, σ = 2 · refit 0.11325254 | [Data](d8/19/result.json) | [Steps](d8/19/steps.csv) | [Plot](d8/19/objective.png) |
| 20 · k = 2, σ = 2 · linear 0.79836368 | [Data](d8/20/result.json) | [Steps](d8/20/steps.csv) | [Plot](d8/20/objective.png) |
| 21 · k = 0.2, σ = 10 · refit 0.11451113 | [Data](d8/21/result.json) | [Steps](d8/21/steps.csv) | [Plot](d8/21/objective.png) |
| 22 · k = 2, σ = 10 · linear 0.99009877 | [Data](d8/22/result.json) | [Steps](d8/22/steps.csv) | [Plot](d8/22/objective.png) |

## 16D

Training trials and independent test batches. The CSV also includes every validation batch.

| Run | Record | History | Objective |
|---|---|---|---|
| 00 · k = 0.1, σ = 5 · raw 0.02664494 | [Data](d16/00/result.json) | [Steps](d16/00/steps.csv) | [Plot](d16/00/objective.png) |
| 01 · k = 0.2, σ = 5 · raw 0.09328860 | [Data](d16/01/result.json) | [Steps](d16/01/steps.csv) | [Plot](d16/01/objective.png) |
| 02 · k = 0.3, σ = 5 · raw 0.18752408 | [Data](d16/02/result.json) | [Steps](d16/02/steps.csv) | [Plot](d16/02/objective.png) |
| 03 · k = 0.4, σ = 5 · raw 0.30179265 | [Data](d16/03/result.json) | [Steps](d16/03/steps.csv) | [Plot](d16/03/objective.png) |
| 04 · k = 0.5, σ = 5 · raw 0.42697214 | [Data](d16/04/result.json) | [Steps](d16/04/steps.csv) | [Plot](d16/04/objective.png) |
| 05 · k = 0.6, σ = 5 · raw 0.55925805 | [Data](d16/05/result.json) | [Steps](d16/05/steps.csv) | [Plot](d16/05/objective.png) |
| 06 · k = 0.75, σ = 5 · refit 0.75074826 | [Data](d16/06/result.json) | [Steps](d16/06/steps.csv) | [Plot](d16/06/objective.png) |
| 07 · k = 1, σ = 5 · linear 0.96148352 | [Data](d16/07/result.json) | [Steps](d16/07/steps.csv) | [Plot](d16/07/objective.png) |
| 08 · k = 1.5, σ = 5 · linear 0.96151410 | [Data](d16/08/result.json) | [Steps](d16/08/steps.csv) | [Plot](d16/08/objective.png) |
| 09 · k = 1.97, σ = 5 · linear 0.96152435 | [Data](d16/09/result.json) | [Steps](d16/09/steps.csv) | [Plot](d16/09/objective.png) |
| 10 · k = 1.98019, σ = 5 · linear 0.96152449 | [Data](d16/10/result.json) | [Steps](d16/10/steps.csv) | [Plot](d16/10/objective.png) |
| 11 · k = 2, σ = 5 · linear 0.96152477 | [Data](d16/11/result.json) | [Steps](d16/11/steps.csv) | [Plot](d16/11/objective.png) |
| 12 · k = 3, σ = 5 · linear 0.96153238 | [Data](d16/12/result.json) | [Steps](d16/12/steps.csv) | [Plot](d16/12/objective.png) |
| 13 · k = 0.2, σ = 0.25 · linear 0.00240384 | [Data](d16/13/result.json) | [Steps](d16/13/steps.csv) | [Plot](d16/13/objective.png) |
| 14 · k = 0.2, σ = 0.5 · linear 0.00961525 | [Data](d16/14/result.json) | [Steps](d16/14/steps.csv) | [Plot](d16/14/objective.png) |
| 15 · k = 1, σ = 0.5 · linear 0.12083399 | [Data](d16/15/result.json) | [Steps](d16/15/steps.csv) | [Plot](d16/15/objective.png) |
| 16 · k = 0.2, σ = 1 · linear 0.03845934 | [Data](d16/16/result.json) | [Steps](d16/16/steps.csv) | [Plot](d16/16/objective.png) |
| 17 · k = 1.56644, σ = 1 · linear 0.47166219 | [Data](d16/17/result.json) | [Steps](d16/17/steps.csv) | [Plot](d16/17/objective.png) |
| 18 · k = 2, σ = 1 · linear 0.48333597 | [Data](d16/18/result.json) | [Steps](d16/18/steps.csv) | [Plot](d16/18/objective.png) |
| 19 · k = 0.2, σ = 2 · linear 0.15381054 | [Data](d16/19/result.json) | [Steps](d16/19/steps.csv) | [Plot](d16/19/objective.png) |
| 20 · k = 2, σ = 2 · linear 0.79836368 | [Data](d16/20/result.json) | [Steps](d16/20/steps.csv) | [Plot](d16/20/objective.png) |
| 21 · k = 0.2, σ = 10 · refit 0.09596270 | [Data](d16/21/result.json) | [Steps](d16/21/steps.csv) | [Plot](d16/21/objective.png) |
| 22 · k = 2, σ = 10 · linear 0.99009877 | [Data](d16/22/result.json) | [Steps](d16/22/steps.csv) | [Plot](d16/22/objective.png) |

## 32D

The 16D search supplies the policy. Both panels show independent evaluation in the larger dimension.

| Run | Record | History | Objective |
|---|---|---|---|
| 00 · k = 0.1, σ = 5 · raw 0.02685202 | [Data](d32/00/result.json) | [Steps](d32/00/steps.csv) | [Plot](d32/00/objective.png) |
| 01 · k = 0.2, σ = 5 · raw 0.09332541 | [Data](d32/01/result.json) | [Steps](d32/01/steps.csv) | [Plot](d32/01/objective.png) |
| 02 · k = 0.3, σ = 5 · raw 0.18776784 | [Data](d32/02/result.json) | [Steps](d32/02/steps.csv) | [Plot](d32/02/objective.png) |
| 03 · k = 0.4, σ = 5 · raw 0.30153761 | [Data](d32/03/result.json) | [Steps](d32/03/steps.csv) | [Plot](d32/03/objective.png) |
| 04 · k = 0.5, σ = 5 · raw 0.42671359 | [Data](d32/04/result.json) | [Steps](d32/04/steps.csv) | [Plot](d32/04/objective.png) |
| 05 · k = 0.6, σ = 5 · raw 0.55927712 | [Data](d32/05/result.json) | [Steps](d32/05/steps.csv) | [Plot](d32/05/objective.png) |
| 06 · k = 0.75, σ = 5 · refit 0.74908820 | [Data](d32/06/result.json) | [Steps](d32/06/steps.csv) | [Plot](d32/06/objective.png) |
| 07 · k = 1, σ = 5 · linear 0.96148352 | [Data](d32/07/result.json) | [Steps](d32/07/steps.csv) | [Plot](d32/07/objective.png) |
| 08 · k = 1.5, σ = 5 · linear 0.96151410 | [Data](d32/08/result.json) | [Steps](d32/08/steps.csv) | [Plot](d32/08/objective.png) |
| 09 · k = 1.97, σ = 5 · linear 0.96152435 | [Data](d32/09/result.json) | [Steps](d32/09/steps.csv) | [Plot](d32/09/objective.png) |
| 10 · k = 1.98019, σ = 5 · linear 0.96152449 | [Data](d32/10/result.json) | [Steps](d32/10/steps.csv) | [Plot](d32/10/objective.png) |
| 11 · k = 2, σ = 5 · linear 0.96152477 | [Data](d32/11/result.json) | [Steps](d32/11/steps.csv) | [Plot](d32/11/objective.png) |
| 12 · k = 3, σ = 5 · linear 0.96153238 | [Data](d32/12/result.json) | [Steps](d32/12/steps.csv) | [Plot](d32/12/objective.png) |
| 13 · k = 0.2, σ = 0.25 · linear 0.00240384 | [Data](d32/13/result.json) | [Steps](d32/13/steps.csv) | [Plot](d32/13/objective.png) |
| 14 · k = 0.2, σ = 0.5 · linear 0.00961525 | [Data](d32/14/result.json) | [Steps](d32/14/steps.csv) | [Plot](d32/14/objective.png) |
| 15 · k = 1, σ = 0.5 · linear 0.12083399 | [Data](d32/15/result.json) | [Steps](d32/15/steps.csv) | [Plot](d32/15/objective.png) |
| 16 · k = 0.2, σ = 1 · linear 0.03845934 | [Data](d32/16/result.json) | [Steps](d32/16/steps.csv) | [Plot](d32/16/objective.png) |
| 17 · k = 1.56644, σ = 1 · linear 0.47166219 | [Data](d32/17/result.json) | [Steps](d32/17/steps.csv) | [Plot](d32/17/objective.png) |
| 18 · k = 2, σ = 1 · linear 0.48333597 | [Data](d32/18/result.json) | [Steps](d32/18/steps.csv) | [Plot](d32/18/objective.png) |
| 19 · k = 0.2, σ = 2 · linear 0.15381054 | [Data](d32/19/result.json) | [Steps](d32/19/steps.csv) | [Plot](d32/19/objective.png) |
| 20 · k = 2, σ = 2 · linear 0.79836368 | [Data](d32/20/result.json) | [Steps](d32/20/steps.csv) | [Plot](d32/20/objective.png) |
| 21 · k = 0.2, σ = 10 · refit 0.09554787 | [Data](d32/21/result.json) | [Steps](d32/21/steps.csv) | [Plot](d32/21/objective.png) |
| 22 · k = 2, σ = 10 · linear 0.99009877 | [Data](d32/22/result.json) | [Steps](d32/22/steps.csv) | [Plot](d32/22/objective.png) |

## 64D

The 16D search supplies the policy. Both panels show independent evaluation in the larger dimension.

| Run | Record | History | Objective |
|---|---|---|---|
| 00 · k = 0.1, σ = 5 · raw 0.02669337 | [Data](d64/00/result.json) | [Steps](d64/00/steps.csv) | [Plot](d64/00/objective.png) |
| 01 · k = 0.2, σ = 5 · raw 0.09331308 | [Data](d64/01/result.json) | [Steps](d64/01/steps.csv) | [Plot](d64/01/objective.png) |
| 02 · k = 0.3, σ = 5 · raw 0.18796260 | [Data](d64/02/result.json) | [Steps](d64/02/steps.csv) | [Plot](d64/02/objective.png) |
| 03 · k = 0.4, σ = 5 · raw 0.30195671 | [Data](d64/03/result.json) | [Steps](d64/03/steps.csv) | [Plot](d64/03/objective.png) |
| 04 · k = 0.5, σ = 5 · raw 0.42727607 | [Data](d64/04/result.json) | [Steps](d64/04/steps.csv) | [Plot](d64/04/objective.png) |
| 05 · k = 0.6, σ = 5 · raw 0.55856319 | [Data](d64/05/result.json) | [Steps](d64/05/steps.csv) | [Plot](d64/05/objective.png) |
| 06 · k = 0.75, σ = 5 · refit 0.74873898 | [Data](d64/06/result.json) | [Steps](d64/06/steps.csv) | [Plot](d64/06/objective.png) |
| 07 · k = 1, σ = 5 · linear 0.96148352 | [Data](d64/07/result.json) | [Steps](d64/07/steps.csv) | [Plot](d64/07/objective.png) |
| 08 · k = 1.5, σ = 5 · linear 0.96151410 | [Data](d64/08/result.json) | [Steps](d64/08/steps.csv) | [Plot](d64/08/objective.png) |
| 09 · k = 1.97, σ = 5 · linear 0.96152435 | [Data](d64/09/result.json) | [Steps](d64/09/steps.csv) | [Plot](d64/09/objective.png) |
| 10 · k = 1.98019, σ = 5 · linear 0.96152449 | [Data](d64/10/result.json) | [Steps](d64/10/steps.csv) | [Plot](d64/10/objective.png) |
| 11 · k = 2, σ = 5 · linear 0.96152477 | [Data](d64/11/result.json) | [Steps](d64/11/steps.csv) | [Plot](d64/11/objective.png) |
| 12 · k = 3, σ = 5 · linear 0.96153238 | [Data](d64/12/result.json) | [Steps](d64/12/steps.csv) | [Plot](d64/12/objective.png) |
| 13 · k = 0.2, σ = 0.25 · linear 0.00240384 | [Data](d64/13/result.json) | [Steps](d64/13/steps.csv) | [Plot](d64/13/objective.png) |
| 14 · k = 0.2, σ = 0.5 · linear 0.00961525 | [Data](d64/14/result.json) | [Steps](d64/14/steps.csv) | [Plot](d64/14/objective.png) |
| 15 · k = 1, σ = 0.5 · linear 0.12083399 | [Data](d64/15/result.json) | [Steps](d64/15/steps.csv) | [Plot](d64/15/objective.png) |
| 16 · k = 0.2, σ = 1 · linear 0.03845934 | [Data](d64/16/result.json) | [Steps](d64/16/steps.csv) | [Plot](d64/16/objective.png) |
| 17 · k = 1.56644, σ = 1 · linear 0.47166219 | [Data](d64/17/result.json) | [Steps](d64/17/steps.csv) | [Plot](d64/17/objective.png) |
| 18 · k = 2, σ = 1 · linear 0.48333597 | [Data](d64/18/result.json) | [Steps](d64/18/steps.csv) | [Plot](d64/18/objective.png) |
| 19 · k = 0.2, σ = 2 · linear 0.15381054 | [Data](d64/19/result.json) | [Steps](d64/19/steps.csv) | [Plot](d64/19/objective.png) |
| 20 · k = 2, σ = 2 · linear 0.79836368 | [Data](d64/20/result.json) | [Steps](d64/20/steps.csv) | [Plot](d64/20/objective.png) |
| 21 · k = 0.2, σ = 10 · refit 0.09600874 | [Data](d64/21/result.json) | [Steps](d64/21/steps.csv) | [Plot](d64/21/objective.png) |
| 22 · k = 2, σ = 10 · linear 0.99009877 | [Data](d64/22/result.json) | [Steps](d64/22/steps.csv) | [Plot](d64/22/objective.png) |
