# Learning without the linear solution

[Method and interpretation](../../docs/blind.md) · [Full numerical results](results.csv) · [Run archive](../README.md)

Each row compares per-coordinate costs. **Yes** means linear is globally optimal. **No** means a strictly better nonlinear policy exists. The theorem label and optimal gain enter only after fitting.

[1D](#1d) · [2D](#2d) · [3D](#3d) · [4D](#4d) · [5D](#5d) · [8D](#8d) · [16D](#16d) · [32D](#32d) · [64D](#64d)

![Both fits match linear in 90 of 90 linear-optimal cases. Where linear is suboptimal, direct fits beat it in 78 of 117 cases and block selection in 89 of 117.](comparison.png)

The direct columns use the indicated dimension, with repeated 16D controllers at 32D and 64D. The block column permits smaller fitted policies. SE describes integration uncertainty for the direct estimate. A dash denotes quadrature or an analytic evaluation. The CSV adds block widths and SE, scalar grid checks, the pre-merge cost and local-fit errors. Displayed digits identify the numerical output. Differences below the integration uncertainty are unresolved.

## 1D

| k | σ | Linear optimal? | Linear J | Direct J | SE | Fit | Block J | Run |
|---:|---:|:---:|---:|---:|---:|---|---:|---|
| 0.1 | 5 | No | 0.247518702310645 | 0.052319619096226 | — | local | 0.052319619096226 | [data](d1/00/result.json) [log](d1/00/steps.csv) [plot](d1/00/objective.png) |
| 0.2 | 5 | No | 0.960000000000000 | 0.166922310198514 | — | local | 0.166922310198514 | [data](d1/01/result.json) [log](d1/01/steps.csv) [plot](d1/01/objective.png) |
| 0.3 | 5 | No | 0.960900080431513 | 0.314845327246969 | — | local | 0.314845327246969 | [data](d1/02/result.json) [log](d1/02/steps.csv) [plot](d1/02/objective.png) |
| 0.4 | 5 | No | 0.961187185540393 | 0.477670963453195 | — | local | 0.477670963453195 | [data](d1/03/result.json) [log](d1/03/steps.csv) [plot](d1/03/objective.png) |
| 0.5 | 5 | No | 0.961315854358875 | 0.640991208756559 | — | local | 0.640991208756559 | [data](d1/04/result.json) [log](d1/04/steps.csv) [plot](d1/04/objective.png) |
| 0.6 | 5 | No | 0.961384688564052 | 0.823319918432756 | — | local | 0.823319918432756 | [data](d1/05/result.json) [log](d1/05/steps.csv) [plot](d1/05/objective.png) |
| 0.75 | 5 | No | 0.961440467907527 | 0.961440467907527 | — | one cell | 0.961440467907527 | [data](d1/06/result.json) [log](d1/06/steps.csv) [plot](d1/06/objective.png) |
| 1 | 5 | No | 0.961483522331046 | 0.961483522331046 | — | one cell | 0.961483522331046 | [data](d1/07/result.json) [log](d1/07/steps.csv) [plot](d1/07/objective.png) |
| 1.5 | 5 | No | 0.961514101487189 | 0.961514101487190 | — | one cell | 0.961514101487190 | [data](d1/08/result.json) [log](d1/08/steps.csv) [plot](d1/08/objective.png) |
| 1.97 | 5 | No | 0.961524349628413 | 0.961524349628413 | — | one cell | 0.961524349628413 | [data](d1/09/result.json) [log](d1/09/steps.csv) [plot](d1/09/objective.png) |
| 1.980192395 (critical) | 5 | Yes | 0.961524494683354 | 0.961524494683354 | — | one cell | 0.961524494683354 | [data](d1/10/result.json) [log](d1/10/steps.csv) [plot](d1/10/objective.png) |
| 2 | 5 | Yes | 0.961524770253688 | 0.961524770253689 | — | one cell | 0.961524770253689 | [data](d1/11/result.json) [log](d1/11/steps.csv) [plot](d1/11/objective.png) |
| 3 | 5 | Yes | 0.961532380085335 | 0.961532380085335 | — | one cell | 0.961532380085335 | [data](d1/12/result.json) [log](d1/12/steps.csv) [plot](d1/12/objective.png) |
| 0.2 | 0.25 | Yes | 0.002403837603554 | 0.002403837603554 | — | one cell | 0.002403837603554 | [data](d1/13/result.json) [log](d1/13/steps.csv) [plot](d1/13/objective.png) |
| 0.2 | 0.5 | Yes | 0.009615247702537 | 0.009615247702537 | — | one cell | 0.009615247702537 | [data](d1/14/result.json) [log](d1/14/steps.csv) [plot](d1/14/objective.png) |
| 1 | 0.5 | Yes | 0.120833992706517 | 0.120833992706517 | — | one cell | 0.120833992706517 | [data](d1/15/result.json) [log](d1/15/steps.csv) [plot](d1/15/objective.png) |
| 0.2 | 1 | No | 0.038459340893242 | 0.038459011637049 | — | local | 0.038459011637049 | [data](d1/16/result.json) [log](d1/16/steps.csv) [plot](d1/16/objective.png) |
| 1.566440868 (critical) | 1 | Yes | 0.471662187944271 | 0.471662187944271 | — | one cell | 0.471662187944271 | [data](d1/17/result.json) [log](d1/17/steps.csv) [plot](d1/17/objective.png) |
| 2 | 1 | Yes | 0.483335970826070 | 0.483335970826070 | — | one cell | 0.483335970826070 | [data](d1/18/result.json) [log](d1/18/steps.csv) [plot](d1/18/objective.png) |
| 0.2 | 2 | No | 0.153810536697420 | 0.124888992211415 | — | local | 0.124888992211415 | [data](d1/19/result.json) [log](d1/19/steps.csv) [plot](d1/19/objective.png) |
| 2 | 2 | Yes | 0.798363677323021 | 0.798363677323021 | — | one cell | 0.798363677323021 | [data](d1/20/result.json) [log](d1/20/steps.csv) [plot](d1/20/objective.png) |
| 0.2 | 10 | No | 0.990074809242578 | 0.170912327669914 | — | local | 0.170912327669914 | [data](d1/21/result.json) [log](d1/21/steps.csv) [plot](d1/21/objective.png) |
| 2 | 10 | Yes | 0.990098769638472 | 0.990098769638472 | — | one cell | 0.990098769638472 | [data](d1/22/result.json) [log](d1/22/steps.csv) [plot](d1/22/objective.png) |

## 2D

| k | σ | Linear optimal? | Linear J | Direct J | SE | Fit | Block J | Run |
|---:|---:|:---:|---:|---:|---:|---|---:|---|
| 0.1 | 5 | No | 0.247518702310645 | 0.047030229453059 | 9.60e-05 | refit | 0.047030229453059 | [data](d2/00/result.json) [log](d2/00/steps.csv) [plot](d2/00/objective.png) |
| 0.2 | 5 | No | 0.960000000000000 | 0.151911801590730 | 2.36e-04 | raw | 0.151911801590730 | [data](d2/01/result.json) [log](d2/01/steps.csv) [plot](d2/01/objective.png) |
| 0.3 | 5 | No | 0.960900080431513 | 0.289826168882395 | 3.85e-04 | refit | 0.289826168882395 | [data](d2/02/result.json) [log](d2/02/steps.csv) [plot](d2/02/objective.png) |
| 0.4 | 5 | No | 0.961187185540393 | 0.444534413636859 | 6.72e-04 | refit | 0.444534413636859 | [data](d2/03/result.json) [log](d2/03/steps.csv) [plot](d2/03/objective.png) |
| 0.5 | 5 | No | 0.961315854358875 | 0.602444633085869 | 9.31e-04 | raw | 0.602444633085869 | [data](d2/04/result.json) [log](d2/04/steps.csv) [plot](d2/04/objective.png) |
| 0.6 | 5 | No | 0.961384688564052 | 0.755650882308087 | 6.35e-04 | refit | 0.755650882308086 | [data](d2/05/result.json) [log](d2/05/steps.csv) [plot](d2/05/objective.png) |
| 0.75 | 5 | No | 0.961440467907527 | 0.944935720496180 | 1.40e-03 | raw | 0.944935720496180 | [data](d2/06/result.json) [log](d2/06/steps.csv) [plot](d2/06/objective.png) |
| 1 | 5 | No | 0.961483522331046 | 0.961483522331046 | — | one cell | 0.961483522331046 | [data](d2/07/result.json) [log](d2/07/steps.csv) [plot](d2/07/objective.png) |
| 1.5 | 5 | No | 0.961514101487189 | 0.961514101487189 | — | one cell | 0.961514101487190 | [data](d2/08/result.json) [log](d2/08/steps.csv) [plot](d2/08/objective.png) |
| 1.97 | 5 | No | 0.961524349628413 | 0.961524349628413 | — | one cell | 0.961524349628413 | [data](d2/09/result.json) [log](d2/09/steps.csv) [plot](d2/09/objective.png) |
| 1.980192395 (critical) | 5 | Yes | 0.961524494683354 | 0.961524494683354 | — | one cell | 0.961524494683354 | [data](d2/10/result.json) [log](d2/10/steps.csv) [plot](d2/10/objective.png) |
| 2 | 5 | Yes | 0.961524770253688 | 0.961524770253688 | — | one cell | 0.961524770253689 | [data](d2/11/result.json) [log](d2/11/steps.csv) [plot](d2/11/objective.png) |
| 3 | 5 | Yes | 0.961532380085335 | 0.961532380085335 | — | one cell | 0.961532380085335 | [data](d2/12/result.json) [log](d2/12/steps.csv) [plot](d2/12/objective.png) |
| 0.2 | 0.25 | Yes | 0.002403837603554 | 0.002403837603554 | — | one cell | 0.002403837603554 | [data](d2/13/result.json) [log](d2/13/steps.csv) [plot](d2/13/objective.png) |
| 0.2 | 0.5 | Yes | 0.009615247702537 | 0.009615247702537 | — | one cell | 0.009615247702537 | [data](d2/14/result.json) [log](d2/14/steps.csv) [plot](d2/14/objective.png) |
| 1 | 0.5 | Yes | 0.120833992706517 | 0.120833992706517 | — | one cell | 0.120833992706517 | [data](d2/15/result.json) [log](d2/15/steps.csv) [plot](d2/15/objective.png) |
| 0.2 | 1 | No | 0.038459340893242 | 0.038459340893242 | — | one cell | 0.038459011637049 | [data](d2/16/result.json) [log](d2/16/steps.csv) [plot](d2/16/objective.png) |
| 1.566440868 (critical) | 1 | Yes | 0.471662187944271 | 0.471662187944271 | — | one cell | 0.471662187944271 | [data](d2/17/result.json) [log](d2/17/steps.csv) [plot](d2/17/objective.png) |
| 2 | 1 | Yes | 0.483335970826070 | 0.483335970826070 | — | one cell | 0.483335970826070 | [data](d2/18/result.json) [log](d2/18/steps.csv) [plot](d2/18/objective.png) |
| 0.2 | 2 | No | 0.153810536697420 | 0.120291199564285 | 1.80e-04 | refit | 0.120291199564285 | [data](d2/19/result.json) [log](d2/19/steps.csv) [plot](d2/19/objective.png) |
| 2 | 2 | Yes | 0.798363677323021 | 0.798363677323021 | — | one cell | 0.798363677323021 | [data](d2/20/result.json) [log](d2/20/steps.csv) [plot](d2/20/objective.png) |
| 0.2 | 10 | No | 0.990074809242578 | 0.155793920022544 | 9.59e-05 | raw | 0.155793920022544 | [data](d2/21/result.json) [log](d2/21/steps.csv) [plot](d2/21/objective.png) |
| 2 | 10 | Yes | 0.990098769638472 | 0.990098769638472 | — | one cell | 0.990098769638472 | [data](d2/22/result.json) [log](d2/22/steps.csv) [plot](d2/22/objective.png) |

## 3D

| k | σ | Linear optimal? | Linear J | Direct J | SE | Fit | Block J | Run |
|---:|---:|:---:|---:|---:|---:|---|---:|---|
| 0.1 | 5 | No | 0.247518702310645 | 0.044101392038972 | 9.32e-05 | refit | 0.044101392038972 | [data](d3/00/result.json) [log](d3/00/steps.csv) [plot](d3/00/objective.png) |
| 0.2 | 5 | No | 0.960000000000000 | 0.144355362980046 | 3.19e-04 | raw | 0.144355362980046 | [data](d3/01/result.json) [log](d3/01/steps.csv) [plot](d3/01/objective.png) |
| 0.3 | 5 | No | 0.960900080431513 | 0.277339798917490 | 2.99e-04 | raw | 0.277339798917490 | [data](d3/02/result.json) [log](d3/02/steps.csv) [plot](d3/02/objective.png) |
| 0.4 | 5 | No | 0.961187185540393 | 0.428670224839499 | 4.44e-04 | raw | 0.428670224839499 | [data](d3/03/result.json) [log](d3/03/steps.csv) [plot](d3/03/objective.png) |
| 0.5 | 5 | No | 0.961315854358875 | 0.583868042516463 | 1.27e-03 | refit | 0.583868042516463 | [data](d3/04/result.json) [log](d3/04/steps.csv) [plot](d3/04/objective.png) |
| 0.6 | 5 | No | 0.961384688564052 | 0.735736840484404 | 1.19e-03 | refit | 0.735736840484404 | [data](d3/05/result.json) [log](d3/05/steps.csv) [plot](d3/05/objective.png) |
| 0.75 | 5 | No | 0.961440467907527 | 0.926773282659170 | 2.33e-03 | raw | 0.926773282659170 | [data](d3/06/result.json) [log](d3/06/steps.csv) [plot](d3/06/objective.png) |
| 1 | 5 | No | 0.961483522331046 | 0.961483522331046 | — | one cell | 0.961483522331046 | [data](d3/07/result.json) [log](d3/07/steps.csv) [plot](d3/07/objective.png) |
| 1.5 | 5 | No | 0.961514101487189 | 0.961514101487189 | — | one cell | 0.961514101487190 | [data](d3/08/result.json) [log](d3/08/steps.csv) [plot](d3/08/objective.png) |
| 1.97 | 5 | No | 0.961524349628413 | 0.961524349628413 | — | one cell | 0.961524349628413 | [data](d3/09/result.json) [log](d3/09/steps.csv) [plot](d3/09/objective.png) |
| 1.980192395 (critical) | 5 | Yes | 0.961524494683354 | 0.961524494683354 | — | one cell | 0.961524494683354 | [data](d3/10/result.json) [log](d3/10/steps.csv) [plot](d3/10/objective.png) |
| 2 | 5 | Yes | 0.961524770253688 | 0.961524770253688 | — | one cell | 0.961524770253689 | [data](d3/11/result.json) [log](d3/11/steps.csv) [plot](d3/11/objective.png) |
| 3 | 5 | Yes | 0.961532380085335 | 0.961532380085335 | — | one cell | 0.961532380085335 | [data](d3/12/result.json) [log](d3/12/steps.csv) [plot](d3/12/objective.png) |
| 0.2 | 0.25 | Yes | 0.002403837603554 | 0.002403837603554 | — | one cell | 0.002403837603554 | [data](d3/13/result.json) [log](d3/13/steps.csv) [plot](d3/13/objective.png) |
| 0.2 | 0.5 | Yes | 0.009615247702537 | 0.009615247702537 | — | one cell | 0.009615247702537 | [data](d3/14/result.json) [log](d3/14/steps.csv) [plot](d3/14/objective.png) |
| 1 | 0.5 | Yes | 0.120833992706517 | 0.120833992706517 | — | one cell | 0.120833992706517 | [data](d3/15/result.json) [log](d3/15/steps.csv) [plot](d3/15/objective.png) |
| 0.2 | 1 | No | 0.038459340893242 | 0.038459340893242 | — | one cell | 0.038459011637049 | [data](d3/16/result.json) [log](d3/16/steps.csv) [plot](d3/16/objective.png) |
| 1.566440868 (critical) | 1 | Yes | 0.471662187944271 | 0.471662187944271 | — | one cell | 0.471662187944271 | [data](d3/17/result.json) [log](d3/17/steps.csv) [plot](d3/17/objective.png) |
| 2 | 1 | Yes | 0.483335970826070 | 0.483335970826070 | — | one cell | 0.483335970826070 | [data](d3/18/result.json) [log](d3/18/steps.csv) [plot](d3/18/objective.png) |
| 0.2 | 2 | No | 0.153810536697420 | 0.116810286218621 | 2.76e-04 | refit | 0.116810286218621 | [data](d3/19/result.json) [log](d3/19/steps.csv) [plot](d3/19/objective.png) |
| 2 | 2 | Yes | 0.798363677323021 | 0.798363677323021 | — | one cell | 0.798363677323021 | [data](d3/20/result.json) [log](d3/20/steps.csv) [plot](d3/20/objective.png) |
| 0.2 | 10 | No | 0.990074809242578 | 0.147682480458749 | 2.26e-04 | raw | 0.147682480458749 | [data](d3/21/result.json) [log](d3/21/steps.csv) [plot](d3/21/objective.png) |
| 2 | 10 | Yes | 0.990098769638472 | 0.990098769638472 | — | one cell | 0.990098769638472 | [data](d3/22/result.json) [log](d3/22/steps.csv) [plot](d3/22/objective.png) |

## 4D

| k | σ | Linear optimal? | Linear J | Direct J | SE | Fit | Block J | Run |
|---:|---:|:---:|---:|---:|---:|---|---:|---|
| 0.1 | 5 | No | 0.247518702310645 | 0.040727884173125 | 7.19e-05 | raw | 0.040727884173125 | [data](d4/00/result.json) [log](d4/00/steps.csv) [plot](d4/00/objective.png) |
| 0.2 | 5 | No | 0.960000000000000 | 0.134342118929781 | 1.97e-04 | raw | 0.134342118929781 | [data](d4/01/result.json) [log](d4/01/steps.csv) [plot](d4/01/objective.png) |
| 0.3 | 5 | No | 0.960900080431513 | 0.260041871379700 | 1.63e-04 | refit | 0.260041871379700 | [data](d4/02/result.json) [log](d4/02/steps.csv) [plot](d4/02/objective.png) |
| 0.4 | 5 | No | 0.961187185540393 | 0.404004676906846 | 3.41e-04 | raw | 0.404004676906846 | [data](d4/03/result.json) [log](d4/03/steps.csv) [plot](d4/03/objective.png) |
| 0.5 | 5 | No | 0.961315854358875 | 0.555904285125681 | 5.14e-04 | raw | 0.555904285125681 | [data](d4/04/result.json) [log](d4/04/steps.csv) [plot](d4/04/objective.png) |
| 0.6 | 5 | No | 0.961384688564052 | 0.705755266789434 | 5.42e-04 | raw | 0.705755266789434 | [data](d4/05/result.json) [log](d4/05/steps.csv) [plot](d4/05/objective.png) |
| 0.75 | 5 | No | 0.961440467907527 | 0.904494261249939 | 2.47e-03 | raw | 0.904494261249939 | [data](d4/06/result.json) [log](d4/06/steps.csv) [plot](d4/06/objective.png) |
| 1 | 5 | No | 0.961483522331046 | 0.961483522331046 | — | one cell | 0.961483522331046 | [data](d4/07/result.json) [log](d4/07/steps.csv) [plot](d4/07/objective.png) |
| 1.5 | 5 | No | 0.961514101487189 | 0.961514101487189 | — | one cell | 0.961514101487190 | [data](d4/08/result.json) [log](d4/08/steps.csv) [plot](d4/08/objective.png) |
| 1.97 | 5 | No | 0.961524349628413 | 0.961524349628413 | — | one cell | 0.961524349628413 | [data](d4/09/result.json) [log](d4/09/steps.csv) [plot](d4/09/objective.png) |
| 1.980192395 (critical) | 5 | Yes | 0.961524494683354 | 0.961524494683354 | — | one cell | 0.961524494683354 | [data](d4/10/result.json) [log](d4/10/steps.csv) [plot](d4/10/objective.png) |
| 2 | 5 | Yes | 0.961524770253688 | 0.961524770253688 | — | one cell | 0.961524770253689 | [data](d4/11/result.json) [log](d4/11/steps.csv) [plot](d4/11/objective.png) |
| 3 | 5 | Yes | 0.961532380085335 | 0.961532380085335 | — | one cell | 0.961532380085335 | [data](d4/12/result.json) [log](d4/12/steps.csv) [plot](d4/12/objective.png) |
| 0.2 | 0.25 | Yes | 0.002403837603554 | 0.002403837603554 | — | one cell | 0.002403837603554 | [data](d4/13/result.json) [log](d4/13/steps.csv) [plot](d4/13/objective.png) |
| 0.2 | 0.5 | Yes | 0.009615247702537 | 0.009615247702537 | — | one cell | 0.009615247702537 | [data](d4/14/result.json) [log](d4/14/steps.csv) [plot](d4/14/objective.png) |
| 1 | 0.5 | Yes | 0.120833992706517 | 0.120833992706517 | — | one cell | 0.120833992706517 | [data](d4/15/result.json) [log](d4/15/steps.csv) [plot](d4/15/objective.png) |
| 0.2 | 1 | No | 0.038459340893242 | 0.038459340893242 | — | one cell | 0.038459011637049 | [data](d4/16/result.json) [log](d4/16/steps.csv) [plot](d4/16/objective.png) |
| 1.566440868 (critical) | 1 | Yes | 0.471662187944271 | 0.471662187944271 | — | one cell | 0.471662187944271 | [data](d4/17/result.json) [log](d4/17/steps.csv) [plot](d4/17/objective.png) |
| 2 | 1 | Yes | 0.483335970826070 | 0.483335970826070 | — | one cell | 0.483335970826070 | [data](d4/18/result.json) [log](d4/18/steps.csv) [plot](d4/18/objective.png) |
| 0.2 | 2 | No | 0.153810536697420 | 0.112351655239520 | 3.26e-04 | refit | 0.112351655239520 | [data](d4/19/result.json) [log](d4/19/steps.csv) [plot](d4/19/objective.png) |
| 2 | 2 | Yes | 0.798363677323021 | 0.798363677323021 | — | one cell | 0.798363677323021 | [data](d4/20/result.json) [log](d4/20/steps.csv) [plot](d4/20/objective.png) |
| 0.2 | 10 | No | 0.990074809242578 | 0.137669866118503 | 1.81e-04 | refit | 0.137669866118503 | [data](d4/21/result.json) [log](d4/21/steps.csv) [plot](d4/21/objective.png) |
| 2 | 10 | Yes | 0.990098769638472 | 0.990098769638472 | — | one cell | 0.990098769638472 | [data](d4/22/result.json) [log](d4/22/steps.csv) [plot](d4/22/objective.png) |

## 5D

| k | σ | Linear optimal? | Linear J | Direct J | SE | Fit | Block J | Run |
|---:|---:|:---:|---:|---:|---:|---|---:|---|
| 0.1 | 5 | No | 0.247518702310645 | 0.038962445575000 | 5.80e-05 | raw | 0.038962445575000 | [data](d5/00/result.json) [log](d5/00/steps.csv) [plot](d5/00/objective.png) |
| 0.2 | 5 | No | 0.960000000000000 | 0.129613662388234 | 2.05e-04 | raw | 0.129613662388234 | [data](d5/01/result.json) [log](d5/01/steps.csv) [plot](d5/01/objective.png) |
| 0.3 | 5 | No | 0.960900080431513 | 0.251854838078863 | 5.06e-04 | raw | 0.251854838078863 | [data](d5/02/result.json) [log](d5/02/steps.csv) [plot](d5/02/objective.png) |
| 0.4 | 5 | No | 0.961187185540393 | 0.393608108738771 | 5.22e-04 | refit | 0.393608108738771 | [data](d5/03/result.json) [log](d5/03/steps.csv) [plot](d5/03/objective.png) |
| 0.5 | 5 | No | 0.961315854358875 | 0.543358186829900 | 8.76e-04 | raw | 0.543358186829900 | [data](d5/04/result.json) [log](d5/04/steps.csv) [plot](d5/04/objective.png) |
| 0.6 | 5 | No | 0.961384688564052 | 0.693989669619464 | 8.37e-04 | raw | 0.693989669619464 | [data](d5/05/result.json) [log](d5/05/steps.csv) [plot](d5/05/objective.png) |
| 0.75 | 5 | No | 0.961440467907527 | 0.890112063384277 | 1.18e-03 | raw | 0.890112063384277 | [data](d5/06/result.json) [log](d5/06/steps.csv) [plot](d5/06/objective.png) |
| 1 | 5 | No | 0.961483522331046 | 0.961483522331046 | — | one cell | 0.961483522331046 | [data](d5/07/result.json) [log](d5/07/steps.csv) [plot](d5/07/objective.png) |
| 1.5 | 5 | No | 0.961514101487189 | 0.961514101487189 | — | one cell | 0.961514101487190 | [data](d5/08/result.json) [log](d5/08/steps.csv) [plot](d5/08/objective.png) |
| 1.97 | 5 | No | 0.961524349628413 | 0.961524349628413 | — | one cell | 0.961524349628413 | [data](d5/09/result.json) [log](d5/09/steps.csv) [plot](d5/09/objective.png) |
| 1.980192395 (critical) | 5 | Yes | 0.961524494683354 | 0.961524494683354 | — | one cell | 0.961524494683354 | [data](d5/10/result.json) [log](d5/10/steps.csv) [plot](d5/10/objective.png) |
| 2 | 5 | Yes | 0.961524770253688 | 0.961524770253688 | — | one cell | 0.961524770253689 | [data](d5/11/result.json) [log](d5/11/steps.csv) [plot](d5/11/objective.png) |
| 3 | 5 | Yes | 0.961532380085335 | 0.961532380085335 | — | one cell | 0.961532380085335 | [data](d5/12/result.json) [log](d5/12/steps.csv) [plot](d5/12/objective.png) |
| 0.2 | 0.25 | Yes | 0.002403837603554 | 0.002403837603554 | — | one cell | 0.002403837603554 | [data](d5/13/result.json) [log](d5/13/steps.csv) [plot](d5/13/objective.png) |
| 0.2 | 0.5 | Yes | 0.009615247702537 | 0.009615247702537 | — | one cell | 0.009615247702537 | [data](d5/14/result.json) [log](d5/14/steps.csv) [plot](d5/14/objective.png) |
| 1 | 0.5 | Yes | 0.120833992706517 | 0.120833992706517 | — | one cell | 0.120833992706517 | [data](d5/15/result.json) [log](d5/15/steps.csv) [plot](d5/15/objective.png) |
| 0.2 | 1 | No | 0.038459340893242 | 0.038459340893242 | — | one cell | 0.038459011637049 | [data](d5/16/result.json) [log](d5/16/steps.csv) [plot](d5/16/objective.png) |
| 1.566440868 (critical) | 1 | Yes | 0.471662187944271 | 0.471662187944271 | — | one cell | 0.471662187944271 | [data](d5/17/result.json) [log](d5/17/steps.csv) [plot](d5/17/objective.png) |
| 2 | 1 | Yes | 0.483335970826070 | 0.483335970826070 | — | one cell | 0.483335970826070 | [data](d5/18/result.json) [log](d5/18/steps.csv) [plot](d5/18/objective.png) |
| 0.2 | 2 | No | 0.153810536697420 | 0.109715328021969 | 1.89e-04 | refit | 0.109715328021969 | [data](d5/19/result.json) [log](d5/19/steps.csv) [plot](d5/19/objective.png) |
| 2 | 2 | Yes | 0.798363677323021 | 0.798363677323021 | — | one cell | 0.798363677323021 | [data](d5/20/result.json) [log](d5/20/steps.csv) [plot](d5/20/objective.png) |
| 0.2 | 10 | No | 0.990074809242578 | 0.132444893061651 | 2.21e-04 | raw | 0.132444893061651 | [data](d5/21/result.json) [log](d5/21/steps.csv) [plot](d5/21/objective.png) |
| 2 | 10 | Yes | 0.990098769638472 | 0.990098769638472 | — | one cell | 0.990098769638472 | [data](d5/22/result.json) [log](d5/22/steps.csv) [plot](d5/22/objective.png) |

## 8D

| k | σ | Linear optimal? | Linear J | Direct J | SE | Fit | Block J | Run |
|---:|---:|:---:|---:|---:|---:|---|---:|---|
| 0.1 | 5 | No | 0.247518702310645 | 0.032570346323567 | 4.72e-05 | raw | 0.032570346323567 | [data](d8/00/result.json) [log](d8/00/steps.csv) [plot](d8/00/objective.png) |
| 0.2 | 5 | No | 0.960000000000000 | 0.110883291984745 | 1.34e-04 | raw | 0.110883291984745 | [data](d8/01/result.json) [log](d8/01/steps.csv) [plot](d8/01/objective.png) |
| 0.3 | 5 | No | 0.960900080431513 | 0.218403044164171 | 2.56e-04 | raw | 0.218403044164171 | [data](d8/02/result.json) [log](d8/02/steps.csv) [plot](d8/02/objective.png) |
| 0.4 | 5 | No | 0.961187185540393 | 0.345763889942348 | 3.84e-04 | raw | 0.345763889942348 | [data](d8/03/result.json) [log](d8/03/steps.csv) [plot](d8/03/objective.png) |
| 0.5 | 5 | No | 0.961315854358875 | 0.484670750734846 | 6.17e-04 | raw | 0.484670750734846 | [data](d8/04/result.json) [log](d8/04/steps.csv) [plot](d8/04/objective.png) |
| 0.6 | 5 | No | 0.961384688564052 | 0.625271316125115 | 1.02e-03 | raw | 0.625271316125115 | [data](d8/05/result.json) [log](d8/05/steps.csv) [plot](d8/05/objective.png) |
| 0.75 | 5 | No | 0.961440467907527 | 0.823359211947991 | 1.36e-03 | raw | 0.823359211947992 | [data](d8/06/result.json) [log](d8/06/steps.csv) [plot](d8/06/objective.png) |
| 1 | 5 | No | 0.961483522331046 | 0.961483522331046 | — | one cell | 0.961483522331046 | [data](d8/07/result.json) [log](d8/07/steps.csv) [plot](d8/07/objective.png) |
| 1.5 | 5 | No | 0.961514101487189 | 0.961514101487189 | — | one cell | 0.961514101487189 | [data](d8/08/result.json) [log](d8/08/steps.csv) [plot](d8/08/objective.png) |
| 1.97 | 5 | No | 0.961524349628413 | 0.961524349628413 | — | one cell | 0.961524349628413 | [data](d8/09/result.json) [log](d8/09/steps.csv) [plot](d8/09/objective.png) |
| 1.980192395 (critical) | 5 | Yes | 0.961524494683354 | 0.961524494683354 | — | one cell | 0.961524494683354 | [data](d8/10/result.json) [log](d8/10/steps.csv) [plot](d8/10/objective.png) |
| 2 | 5 | Yes | 0.961524770253688 | 0.961524770253688 | — | one cell | 0.961524770253689 | [data](d8/11/result.json) [log](d8/11/steps.csv) [plot](d8/11/objective.png) |
| 3 | 5 | Yes | 0.961532380085335 | 0.961532380085335 | — | one cell | 0.961532380085335 | [data](d8/12/result.json) [log](d8/12/steps.csv) [plot](d8/12/objective.png) |
| 0.2 | 0.25 | Yes | 0.002403837603554 | 0.002403837603554 | — | one cell | 0.002403837603554 | [data](d8/13/result.json) [log](d8/13/steps.csv) [plot](d8/13/objective.png) |
| 0.2 | 0.5 | Yes | 0.009615247702537 | 0.009615247702537 | — | one cell | 0.009615247702537 | [data](d8/14/result.json) [log](d8/14/steps.csv) [plot](d8/14/objective.png) |
| 1 | 0.5 | Yes | 0.120833992706517 | 0.120833992706517 | — | one cell | 0.120833992706517 | [data](d8/15/result.json) [log](d8/15/steps.csv) [plot](d8/15/objective.png) |
| 0.2 | 1 | No | 0.038459340893242 | 0.038459340893242 | — | one cell | 0.038459011637049 | [data](d8/16/result.json) [log](d8/16/steps.csv) [plot](d8/16/objective.png) |
| 1.566440868 (critical) | 1 | Yes | 0.471662187944271 | 0.471662187944271 | — | one cell | 0.471662187944271 | [data](d8/17/result.json) [log](d8/17/steps.csv) [plot](d8/17/objective.png) |
| 2 | 1 | Yes | 0.483335970826070 | 0.483335970826070 | — | one cell | 0.483335970826070 | [data](d8/18/result.json) [log](d8/18/steps.csv) [plot](d8/18/objective.png) |
| 0.2 | 2 | No | 0.153810536697420 | 0.113252540931380 | 3.28e-04 | refit | 0.112375937345713 | [data](d8/19/result.json) [log](d8/19/steps.csv) [plot](d8/19/objective.png) |
| 2 | 2 | Yes | 0.798363677323021 | 0.798363677323021 | — | one cell | 0.798363677323021 | [data](d8/20/result.json) [log](d8/20/steps.csv) [plot](d8/20/objective.png) |
| 0.2 | 10 | No | 0.990074809242578 | 0.114511132379242 | 1.14e-04 | refit | 0.114511132379242 | [data](d8/21/result.json) [log](d8/21/steps.csv) [plot](d8/21/objective.png) |
| 2 | 10 | Yes | 0.990098769638472 | 0.990098769638472 | — | one cell | 0.990098769638472 | [data](d8/22/result.json) [log](d8/22/steps.csv) [plot](d8/22/objective.png) |

## 16D

| k | σ | Linear optimal? | Linear J | Direct J | SE | Fit | Block J | Run |
|---:|---:|:---:|---:|---:|---:|---|---:|---|
| 0.1 | 5 | No | 0.247518702310645 | 0.026644943395671 | 4.98e-05 | raw | 0.026644943395671 | [data](d16/00/result.json) [log](d16/00/steps.csv) [plot](d16/00/objective.png) |
| 0.2 | 5 | No | 0.960000000000000 | 0.093288600885703 | 9.66e-05 | raw | 0.093288600885703 | [data](d16/01/result.json) [log](d16/01/steps.csv) [plot](d16/01/objective.png) |
| 0.3 | 5 | No | 0.960900080431513 | 0.187524077541043 | 2.86e-04 | raw | 0.187524077541043 | [data](d16/02/result.json) [log](d16/02/steps.csv) [plot](d16/02/objective.png) |
| 0.4 | 5 | No | 0.961187185540393 | 0.301792653105545 | 3.79e-04 | raw | 0.301792653105545 | [data](d16/03/result.json) [log](d16/03/steps.csv) [plot](d16/03/objective.png) |
| 0.5 | 5 | No | 0.961315854358875 | 0.426972137184455 | 2.92e-04 | raw | 0.426972137184455 | [data](d16/04/result.json) [log](d16/04/steps.csv) [plot](d16/04/objective.png) |
| 0.6 | 5 | No | 0.961384688564052 | 0.559258050600314 | 6.54e-04 | raw | 0.559258050600314 | [data](d16/05/result.json) [log](d16/05/steps.csv) [plot](d16/05/objective.png) |
| 0.75 | 5 | No | 0.961440467907527 | 0.750748255852569 | 1.71e-03 | refit | 0.750748255852569 | [data](d16/06/result.json) [log](d16/06/steps.csv) [plot](d16/06/objective.png) |
| 1 | 5 | No | 0.961483522331046 | 0.961483522331046 | — | one cell | 0.961483522331046 | [data](d16/07/result.json) [log](d16/07/steps.csv) [plot](d16/07/objective.png) |
| 1.5 | 5 | No | 0.961514101487189 | 0.961514101487189 | — | one cell | 0.961514101487189 | [data](d16/08/result.json) [log](d16/08/steps.csv) [plot](d16/08/objective.png) |
| 1.97 | 5 | No | 0.961524349628413 | 0.961524349628413 | — | one cell | 0.961524349628413 | [data](d16/09/result.json) [log](d16/09/steps.csv) [plot](d16/09/objective.png) |
| 1.980192395 (critical) | 5 | Yes | 0.961524494683354 | 0.961524494683354 | — | one cell | 0.961524494683354 | [data](d16/10/result.json) [log](d16/10/steps.csv) [plot](d16/10/objective.png) |
| 2 | 5 | Yes | 0.961524770253688 | 0.961524770253688 | — | one cell | 0.961524770253689 | [data](d16/11/result.json) [log](d16/11/steps.csv) [plot](d16/11/objective.png) |
| 3 | 5 | Yes | 0.961532380085335 | 0.961532380085335 | — | one cell | 0.961532380085335 | [data](d16/12/result.json) [log](d16/12/steps.csv) [plot](d16/12/objective.png) |
| 0.2 | 0.25 | Yes | 0.002403837603554 | 0.002403837603554 | — | one cell | 0.002403837603554 | [data](d16/13/result.json) [log](d16/13/steps.csv) [plot](d16/13/objective.png) |
| 0.2 | 0.5 | Yes | 0.009615247702537 | 0.009615247702537 | — | one cell | 0.009615247702537 | [data](d16/14/result.json) [log](d16/14/steps.csv) [plot](d16/14/objective.png) |
| 1 | 0.5 | Yes | 0.120833992706517 | 0.120833992706517 | — | one cell | 0.120833992706517 | [data](d16/15/result.json) [log](d16/15/steps.csv) [plot](d16/15/objective.png) |
| 0.2 | 1 | No | 0.038459340893242 | 0.038459340893242 | — | one cell | 0.038459011637049 | [data](d16/16/result.json) [log](d16/16/steps.csv) [plot](d16/16/objective.png) |
| 1.566440868 (critical) | 1 | Yes | 0.471662187944271 | 0.471662187944271 | — | one cell | 0.471662187944271 | [data](d16/17/result.json) [log](d16/17/steps.csv) [plot](d16/17/objective.png) |
| 2 | 1 | Yes | 0.483335970826070 | 0.483335970826070 | — | one cell | 0.483335970826070 | [data](d16/18/result.json) [log](d16/18/steps.csv) [plot](d16/18/objective.png) |
| 0.2 | 2 | No | 0.153810536697420 | 0.210129437500262 | 1.21e-03 | raw | 0.110663682033809 | [data](d16/19/result.json) [log](d16/19/steps.csv) [plot](d16/19/objective.png) |
| 2 | 2 | Yes | 0.798363677323021 | 0.798363677323021 | — | one cell | 0.798363677323021 | [data](d16/20/result.json) [log](d16/20/steps.csv) [plot](d16/20/objective.png) |
| 0.2 | 10 | No | 0.990074809242578 | 0.095962699514224 | 1.96e-04 | refit | 0.095962699514224 | [data](d16/21/result.json) [log](d16/21/steps.csv) [plot](d16/21/objective.png) |
| 2 | 10 | Yes | 0.990098769638472 | 0.990098769638472 | — | one cell | 0.990098769638472 | [data](d16/22/result.json) [log](d16/22/steps.csv) [plot](d16/22/objective.png) |

## 32D

| k | σ | Linear optimal? | Linear J | Direct J | SE | Fit | Block J | Run |
|---:|---:|:---:|---:|---:|---:|---|---:|---|
| 0.1 | 5 | No | 0.247518702310645 | 0.026852017583962 | 5.95e-05 | raw | 0.026644943395671 | [data](d32/00/result.json) [log](d32/00/steps.csv) [plot](d32/00/objective.png) |
| 0.2 | 5 | No | 0.960000000000000 | 0.093325413128380 | 8.08e-05 | raw | 0.093288600885703 | [data](d32/01/result.json) [log](d32/01/steps.csv) [plot](d32/01/objective.png) |
| 0.3 | 5 | No | 0.960900080431513 | 0.187767839720309 | 1.85e-04 | raw | 0.187524077541043 | [data](d32/02/result.json) [log](d32/02/steps.csv) [plot](d32/02/objective.png) |
| 0.4 | 5 | No | 0.961187185540393 | 0.301537608644121 | 4.04e-04 | raw | 0.301792653105545 | [data](d32/03/result.json) [log](d32/03/steps.csv) [plot](d32/03/objective.png) |
| 0.5 | 5 | No | 0.961315854358875 | 0.426713585942274 | 4.86e-04 | raw | 0.426972137184455 | [data](d32/04/result.json) [log](d32/04/steps.csv) [plot](d32/04/objective.png) |
| 0.6 | 5 | No | 0.961384688564052 | 0.559277124598343 | 7.31e-04 | raw | 0.559258050600314 | [data](d32/05/result.json) [log](d32/05/steps.csv) [plot](d32/05/objective.png) |
| 0.75 | 5 | No | 0.961440467907527 | 0.749088197070733 | 1.07e-03 | refit | 0.750748255852569 | [data](d32/06/result.json) [log](d32/06/steps.csv) [plot](d32/06/objective.png) |
| 1 | 5 | No | 0.961483522331046 | 0.961483522331046 | — | one cell | 0.961483522331046 | [data](d32/07/result.json) [log](d32/07/steps.csv) [plot](d32/07/objective.png) |
| 1.5 | 5 | No | 0.961514101487189 | 0.961514101487189 | — | one cell | 0.961514101487189 | [data](d32/08/result.json) [log](d32/08/steps.csv) [plot](d32/08/objective.png) |
| 1.97 | 5 | No | 0.961524349628413 | 0.961524349628413 | — | one cell | 0.961524349628413 | [data](d32/09/result.json) [log](d32/09/steps.csv) [plot](d32/09/objective.png) |
| 1.980192395 (critical) | 5 | Yes | 0.961524494683354 | 0.961524494683354 | — | one cell | 0.961524494683354 | [data](d32/10/result.json) [log](d32/10/steps.csv) [plot](d32/10/objective.png) |
| 2 | 5 | Yes | 0.961524770253688 | 0.961524770253688 | — | one cell | 0.961524770253689 | [data](d32/11/result.json) [log](d32/11/steps.csv) [plot](d32/11/objective.png) |
| 3 | 5 | Yes | 0.961532380085335 | 0.961532380085335 | — | one cell | 0.961532380085335 | [data](d32/12/result.json) [log](d32/12/steps.csv) [plot](d32/12/objective.png) |
| 0.2 | 0.25 | Yes | 0.002403837603554 | 0.002403837603554 | — | one cell | 0.002403837603554 | [data](d32/13/result.json) [log](d32/13/steps.csv) [plot](d32/13/objective.png) |
| 0.2 | 0.5 | Yes | 0.009615247702537 | 0.009615247702537 | — | one cell | 0.009615247702537 | [data](d32/14/result.json) [log](d32/14/steps.csv) [plot](d32/14/objective.png) |
| 1 | 0.5 | Yes | 0.120833992706517 | 0.120833992706517 | — | one cell | 0.120833992706517 | [data](d32/15/result.json) [log](d32/15/steps.csv) [plot](d32/15/objective.png) |
| 0.2 | 1 | No | 0.038459340893242 | 0.038459340893242 | — | one cell | 0.038459011637049 | [data](d32/16/result.json) [log](d32/16/steps.csv) [plot](d32/16/objective.png) |
| 1.566440868 (critical) | 1 | Yes | 0.471662187944271 | 0.471662187944271 | — | one cell | 0.471662187944271 | [data](d32/17/result.json) [log](d32/17/steps.csv) [plot](d32/17/objective.png) |
| 2 | 1 | Yes | 0.483335970826070 | 0.483335970826070 | — | one cell | 0.483335970826070 | [data](d32/18/result.json) [log](d32/18/steps.csv) [plot](d32/18/objective.png) |
| 0.2 | 2 | No | 0.153810536697420 | 0.209424389602384 | 8.95e-04 | raw | 0.110376319993363 | [data](d32/19/result.json) [log](d32/19/steps.csv) [plot](d32/19/objective.png) |
| 2 | 2 | Yes | 0.798363677323021 | 0.798363677323021 | — | one cell | 0.798363677323021 | [data](d32/20/result.json) [log](d32/20/steps.csv) [plot](d32/20/objective.png) |
| 0.2 | 10 | No | 0.990074809242578 | 0.095547874175465 | 1.11e-04 | refit | 0.095962699514224 | [data](d32/21/result.json) [log](d32/21/steps.csv) [plot](d32/21/objective.png) |
| 2 | 10 | Yes | 0.990098769638472 | 0.990098769638472 | — | one cell | 0.990098769638472 | [data](d32/22/result.json) [log](d32/22/steps.csv) [plot](d32/22/objective.png) |

## 64D

| k | σ | Linear optimal? | Linear J | Direct J | SE | Fit | Block J | Run |
|---:|---:|:---:|---:|---:|---:|---|---:|---|
| 0.1 | 5 | No | 0.247518702310645 | 0.026693371441555 | 4.95e-05 | raw | 0.026644943395671 | [data](d64/00/result.json) [log](d64/00/steps.csv) [plot](d64/00/objective.png) |
| 0.2 | 5 | No | 0.960000000000000 | 0.093313075118858 | 1.09e-04 | raw | 0.093288600885703 | [data](d64/01/result.json) [log](d64/01/steps.csv) [plot](d64/01/objective.png) |
| 0.3 | 5 | No | 0.960900080431513 | 0.187962598516757 | 1.77e-04 | raw | 0.187524077541043 | [data](d64/02/result.json) [log](d64/02/steps.csv) [plot](d64/02/objective.png) |
| 0.4 | 5 | No | 0.961187185540393 | 0.301956709477682 | 3.40e-04 | raw | 0.301792653105545 | [data](d64/03/result.json) [log](d64/03/steps.csv) [plot](d64/03/objective.png) |
| 0.5 | 5 | No | 0.961315854358875 | 0.427276067318636 | 6.04e-04 | raw | 0.426972137184455 | [data](d64/04/result.json) [log](d64/04/steps.csv) [plot](d64/04/objective.png) |
| 0.6 | 5 | No | 0.961384688564052 | 0.558563191891257 | 4.68e-04 | raw | 0.559258050600314 | [data](d64/05/result.json) [log](d64/05/steps.csv) [plot](d64/05/objective.png) |
| 0.75 | 5 | No | 0.961440467907527 | 0.748738977703432 | 1.28e-03 | refit | 0.750748255852569 | [data](d64/06/result.json) [log](d64/06/steps.csv) [plot](d64/06/objective.png) |
| 1 | 5 | No | 0.961483522331046 | 0.961483522331046 | — | one cell | 0.961483522331046 | [data](d64/07/result.json) [log](d64/07/steps.csv) [plot](d64/07/objective.png) |
| 1.5 | 5 | No | 0.961514101487189 | 0.961514101487189 | — | one cell | 0.961514101487189 | [data](d64/08/result.json) [log](d64/08/steps.csv) [plot](d64/08/objective.png) |
| 1.97 | 5 | No | 0.961524349628413 | 0.961524349628413 | — | one cell | 0.961524349628413 | [data](d64/09/result.json) [log](d64/09/steps.csv) [plot](d64/09/objective.png) |
| 1.980192395 (critical) | 5 | Yes | 0.961524494683354 | 0.961524494683354 | — | one cell | 0.961524494683354 | [data](d64/10/result.json) [log](d64/10/steps.csv) [plot](d64/10/objective.png) |
| 2 | 5 | Yes | 0.961524770253688 | 0.961524770253688 | — | one cell | 0.961524770253688 | [data](d64/11/result.json) [log](d64/11/steps.csv) [plot](d64/11/objective.png) |
| 3 | 5 | Yes | 0.961532380085335 | 0.961532380085335 | — | one cell | 0.961532380085335 | [data](d64/12/result.json) [log](d64/12/steps.csv) [plot](d64/12/objective.png) |
| 0.2 | 0.25 | Yes | 0.002403837603554 | 0.002403837603554 | — | one cell | 0.002403837603554 | [data](d64/13/result.json) [log](d64/13/steps.csv) [plot](d64/13/objective.png) |
| 0.2 | 0.5 | Yes | 0.009615247702537 | 0.009615247702537 | — | one cell | 0.009615247702537 | [data](d64/14/result.json) [log](d64/14/steps.csv) [plot](d64/14/objective.png) |
| 1 | 0.5 | Yes | 0.120833992706517 | 0.120833992706517 | — | one cell | 0.120833992706517 | [data](d64/15/result.json) [log](d64/15/steps.csv) [plot](d64/15/objective.png) |
| 0.2 | 1 | No | 0.038459340893242 | 0.038459340893242 | — | one cell | 0.038459011637049 | [data](d64/16/result.json) [log](d64/16/steps.csv) [plot](d64/16/objective.png) |
| 1.566440868 (critical) | 1 | Yes | 0.471662187944271 | 0.471662187944271 | — | one cell | 0.471662187944271 | [data](d64/17/result.json) [log](d64/17/steps.csv) [plot](d64/17/objective.png) |
| 2 | 1 | Yes | 0.483335970826070 | 0.483335970826070 | — | one cell | 0.483335970826070 | [data](d64/18/result.json) [log](d64/18/steps.csv) [plot](d64/18/objective.png) |
| 0.2 | 2 | No | 0.153810536697420 | 0.210580056548366 | 1.04e-03 | raw | 0.109880098473066 | [data](d64/19/result.json) [log](d64/19/steps.csv) [plot](d64/19/objective.png) |
| 2 | 2 | Yes | 0.798363677323021 | 0.798363677323021 | — | one cell | 0.798363677323021 | [data](d64/20/result.json) [log](d64/20/steps.csv) [plot](d64/20/objective.png) |
| 0.2 | 10 | No | 0.990074809242578 | 0.096008735141152 | 1.21e-04 | refit | 0.095962699514224 | [data](d64/21/result.json) [log](d64/21/steps.csv) [plot](d64/21/objective.png) |
| 2 | 10 | Yes | 0.990098769638472 | 0.990098769638472 | — | one cell | 0.990098769638472 | [data](d64/22/result.json) [log](d64/22/steps.csv) [plot](d64/22/objective.png) |
