# Where do particles help?

[Algorithm](algorithm.md) · [Reproduction commands](README.md#reproduce) · [Direct results in CSV](../runs/regimes/results.csv) · [Block comparisons](../runs/regimes/composition.json)

At the classical setting $`k=0.2,\ \sigma=5`$, a linear pair costs **0.96** per coordinate. Our scalar controller costs about **0.16692**. A joint 16D controller reaches an estimated **0.09329** per coordinate. Reusing it four times extends the policy to 64 dimensions at the same expected cost per coordinate.

We ran two scalar experiments. The first spends more computation to see how accurately a large collection of particles can be compressed. The second fixes the search budget so we can study the successes and failures of one procedure across 23 parameter settings.

**New experiments.** The [blind fit](blind.md) measures recovery without access to the optimal linear controller. Its [207 comparisons](../runs/blind/README.md) include losses. The [refined exports](../runs/refined/README.md) start from the five scalar fits below. The rest of this page preserves the original experiments, which allowed an analytic fallback.

## Scalar precision

Start with a dense discrete law, fit local lines and merge adjacent pieces. The table reports the cost of the resulting sender after computing a new posterior for Bob. The last column measures the difference between two integration grids. It is a diagnostic, not a rigorous error bound.

| $`k`$ | Training sites | Affine pieces | Cost per coordinate | Grid difference |
|---:|---:|---:|---:|---:|
| 0.1 | 4,095 | [159](../runs/precision/k0.10-from4095-n80/refined-affine.json) | 0.052319619095065 | 1.71e−11 |
| 0.2 | 35,999 | [143](../runs/precision/k0.20-from35999-n72/refined-affine.json) | 0.166922310095648 | 4.24e−12 |
| 0.3 | 4,095 | [719](../runs/precision/k0.30-from4095-n360/refined-affine.json) | 0.314845326691030 | 5.90e−13 |
| 0.4 | 9,216 | [720](../runs/precision/k0.40-from9216-n360/refined-affine.json) | 0.477670954731612 | 1.79e−14 |
| 0.5 | 9,216 | [720](../runs/precision/k0.50-from9216-n360/refined-affine.json) | 0.640991185341105 | 7.77e−16 |

These are selected budgets. The [complete search log](../runs/logs/controllers.log) records both initializations and the final coefficient checks. The [precision run](../scripts/rerun.py) regenerated 92 files byte for byte and evaluated eight exported controllers. See the [raw numerical checks](../runs/precision/reproduction.json) and [ablation](ablation.md).

### How the scalar check works

The [local evaluator](../particles/scalar/quadrature.py) splits the input at every cut, integrates the Gaussian source on each interval and reflects the positive half. For each observation it evaluates the Gaussian likelihoods of the resulting signals and computes their weighted mean. The residual variance is integrated directly around that mean to avoid subtracting two large second moments.

The two runs use 8 and 12 Gauss–Legendre nodes per panel, with observation steps 0.125 and 0.0625. Input tails are truncated at 12 source standard deviations. The observation window extends 12 noise standard deviations beyond the outermost quadrature signal. The finer grid supplies the cost. The selection allowance is the larger of the grid difference and 128 times machine epsilon times the cost. These choices are intended for the tabulated controllers. Neither grid comparison nor rounding establishes a certified optimum.

## Direct dimensional sweep

![Five prices and nine dimensions with a separate indication of repeated blocks](figures/benchmark.png)

All nine dimensions used the same 23 parameter settings. The 32D and 64D tests apply the fitted 16D policy to two and four independent blocks and evaluate fresh joint draws. They measure deployment, with no additional joint optimization. Earlier [lattice experiments](lattices.md) used different searches and integration draws.

| Dimension | 1 | 2 | 3 | 4 | 5 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical cost | 0.166922 | 0.151912 | 0.144355 | 0.134342 | 0.129614 | 0.110883 | 0.093289 | 0.093325 | 0.093313 |
| Integration SE | quadrature | 0.000236 | 0.000319 | 0.000197 | 0.000205 | 0.000134 | 0.000097 | 0.000081 | 0.000109 |

## Checking the vector costs

We froze Alice and Bob, then evaluated every 2D and 3D policy at the five prices again without widening the noise distribution. Each entry is cost ± one estimated integration standard error. The original run used scrambled Sobol integration with importance weights. The second used 128 batches of 32,768 independent Gaussian pairs. The third used 16 fresh Sobol scrambles of 131,072 pairs each.

| Dimension | $`k`$ | Original test | Direct Gaussian simulation | Fresh Sobol |
|---:|---:|---:|---:|---:|
| 2 | 0.1 | 0.047030 ± 0.000096 | 0.046972 ± 0.000156 | 0.047115 ± 0.000065 |
| 2 | 0.2 | 0.151912 ± 0.000236 | 0.151592 ± 0.000257 | 0.152101 ± 0.000134 |
| 2 | 0.3 | 0.289826 ± 0.000385 | 0.290394 ± 0.000387 | 0.290050 ± 0.000255 |
| 2 | 0.4 | 0.444534 ± 0.000672 | 0.444712 ± 0.000449 | 0.444964 ± 0.000235 |
| 2 | 0.5 | 0.602445 ± 0.000931 | 0.604201 ± 0.000510 | 0.603272 ± 0.000186 |
| 3 | 0.1 | 0.044101 ± 0.000093 | 0.044270 ± 0.000121 | 0.044258 ± 0.000072 |
| 3 | 0.2 | 0.144355 ± 0.000319 | 0.144499 ± 0.000248 | 0.144329 ± 0.000130 |
| 3 | 0.3 | 0.277340 ± 0.000299 | 0.277189 ± 0.000343 | 0.277331 ± 0.000234 |
| 3 | 0.4 | 0.428670 ± 0.000444 | 0.427269 ± 0.000384 | 0.427949 ± 0.000280 |
| 3 | 0.5 | 0.583868 ± 0.001275 | 0.583614 ± 0.000495 | 0.584539 ± 0.000263 |

The largest original versus Gaussian discrepancy was 2.39 combined standard errors in 3D at $`k=0.4`$. The fresh Sobol estimate falls between the two. For this policy the evidence supports a cost around 0.428. The last digits vary between integrations. The ordering of 1D, 2D and 3D stays the same for every price under all three evaluations. [Batch values](../runs/vector/gaussian-check.json) and [simulation code](../scripts/check_low_dimensions.py) are available.

## All 23 settings

Each row gives the exact linear benchmark rounded for display, the selected scalar and 16D costs, and how many of the nine direct tests beat linear numerically. $`k_*`$ denotes the [critical price](algorithm.md#linear-optimality) for that row. The optimality column states whether linear control is globally optimal. A “No” means a nonlinear policy can strictly improve on linear.

| Index | $`k`$ | $`\sigma`$ | Linear optimal? | Linear | 1D | 16D | Wins / 9 |
|---:|---:|---:|:---:|---:|---:|---:|---:|
| 00 | 0.1 | 5 | No | 0.24751870 | 0.05231962 | 0.02664494 | 9 |
| 01 | 0.2 | 5 | No | 0.96000000 | 0.16692231 | 0.09328860 | 9 |
| 02 | 0.3 | 5 | No | 0.96090008 | 0.31484533 | 0.18752408 | 9 |
| 03 | 0.4 | 5 | No | 0.96118719 | 0.47767096 | 0.30179265 | 9 |
| 04 | 0.5 | 5 | No | 0.96131585 | 0.64099121 | 0.42697214 | 9 |
| 05 | 0.6 | 5 | No | 0.96138469 | 0.91070041 | 0.55925805 | 9 |
| 06 | 0.75 | 5 | No | 0.96144047 | 0.96144047 | 0.75074826 | 8 |
| 07 | 1 | 5 | No | 0.96148352 | 0.96148352 | 0.96148352 | 0 |
| 08 | 1.5 | 5 | No | 0.96151410 | 0.96151410 | 0.96151410 | 0 |
| 09 | 1.97 | 5 | No | 0.96152435 | 0.96152435 | 0.96152435 | 0 |
| 10 | k∗ | 5 | Yes | 0.96152449 | 0.96152449 | 0.96152449 | 0 |
| 11 | 2 | 5 | Yes | 0.96152477 | 0.96152477 | 0.96152477 | 0 |
| 12 | 3 | 5 | Yes | 0.96153238 | 0.96153238 | 0.96153238 | 0 |
| 13 | 0.2 | 0.25 | Yes | 0.00240384 | 0.00240384 | 0.00240384 | 0 |
| 14 | 0.2 | 0.5 | Yes | 0.00961525 | 0.00961525 | 0.00961525 | 0 |
| 15 | 1 | 0.5 | Yes | 0.12083399 | 0.12083399 | 0.12083399 | 0 |
| 16 | 0.2 | 1 | No | 0.03845934 | 0.03845901 | 0.03845934 | 1 |
| 17 | k∗ | 1 | Yes | 0.47166219 | 0.47166219 | 0.47166219 | 0 |
| 18 | 2 | 1 | Yes | 0.48333597 | 0.48333597 | 0.48333597 | 0 |
| 19 | 0.2 | 2 | No | 0.15381054 | 0.12488899 | 0.15381054 | 6 |
| 20 | 2 | 2 | Yes | 0.79836368 | 0.79836368 | 0.79836368 | 0 |
| 21 | 0.2 | 10 | No | 0.99007481 | 0.17091233 | 0.09596270 | 9 |
| 22 | 2 | 10 | Yes | 0.99009877 | 0.99009877 | 0.99009877 | 0 |

Below the critical curve, **78 of 117** direct tests improved on linear and **39** returned the linear fallback. Of the 78 wins, nine came from scalar tangent exports, 47 from the initial vector decoder and 22 from its calibrated version. At index 16, tangent and compressed costs agreed to floating-point precision. The code takes the first minimum. A win by a calibrated policy does not establish that calibration itself had a significant effect.

At $`k=0.75,\ \sigma=5`$ the scalar run missed an improvement. Even 2D reached 0.94494 compared with 0.96144 for linear. At $`k=1,1.5,1.97`$ and $`\sigma=5`$ every dimension missed. The [scalar theorem](https://arxiv.org/pdf/2610.25853v2#page=3) still implies a nonlinear improvement. Resolving a small improvement confined to rare inputs is a natural next experiment. The sweep does not establish the shape or size of the missing improvement.

## Linear recovery

All five initial prices lie below $`k_*(5)\approx1.9801924`$. To test recovery we added settings on and above the boundary and included $`\sigma\le0.5`$. The selector chose the analytic linear pair in **90 of 90** such tests. It compares costs without consulting the theorem label. Refitting alone gives a different answer.

![Scalar error before selection for each of the ten linear settings](figures/recovery.png)

- **Scalar sender.** At $`k=2,\ \sigma=5`$, atomic root mean square error relative to the optimal line was 0.04271. Affine compression reduced it to 0.000391. The compressed cost still exceeded linear by $`5.75\times10^{-7}`$. At $`k=0.2,\ \sigma=0.25`$ the error after compression was about $`4.57\times10^{-10}`$.
- **Vector decoder.** Calibration lowered estimated risk in 64 of 80 linear-region evaluations. It left the sender unchanged, with root mean square discrepancy from the optimal linear sender between 0.101 and 0.538 per coordinate.
- **Restricted linear iteration.** Starting from the measured signal power, alternating two linear best responses recovered Alice’s analytic gain within $`2.5\times10^{-15}`$ in these 90 records. The repeated 32D and 64D tests share the 16D fit. This diagnostic imposes linearity.

The practical safeguard is to keep the linear pair available. The measurements give no evidence that a finite collection of unconstrained particles automatically recovers it exactly.

## Choosing blocks by validation cost

We applied the [block selector](algorithm.md#large-vectors) to each dimension from 2 through 64, giving **1,449 derived estimates**. The partition was chosen using validation prices. Only after fixing it did we aggregate the held-out costs by coordinate count. Shared blocks reuse the same estimates, so counting more copies creates no additional independent observations.

At $`k=0.2,\ \sigma=2`$, the 5D code costs about 0.10972 per coordinate. The direct 16D family could not beat linear. Allowing several smaller codes lets us keep most of the 5D gain.

| Options at $`d=16`$ | Selected widths | Cost | Integration SE |
|---|---|---:|---:|
| Direct 16D or linear | linear | 0.15381054 | analytic |
| Vector blocks and linear coordinates | 2 + 4 + 5 + 5 | 0.11169639 | 0.000157 |
| Also allow atomic coordinates | 1 + 5 + 5 + 5 | 0.11066371 | 0.000177 |

We checked the two mixed policies again on [262,144 fresh Gaussian vectors](../runs/regimes/check_composition.json). Both policies saw the same source and noise draws. The costs were 0.112112 and 0.111186 respectively. The saving was **0.000926 with paired SE 0.000158**, estimated from 32 independent batches. This independent check supports the direction of the improvement for this setting.

The scalar option improved 172 of the 1,449 estimated costs by more than $`10^{-12}`$. None worsened by that amount. Among the 819 below-threshold comparisons, the number beating linear rose from 567 to 630. At $`k=0.2,\ \sigma=1`$ every vector-only search chose linear. The [atomic scalar rule](../runs/regimes/scalar/16/result.json) costs 0.0384591251 versus 0.0384593409 for linear, so applying it independently improves all 63 dimensions. These are related comparisons on the same data. The extension was motivated by the first sweep and should be tested again on new settings.

## How the numbers were obtained

| Stage | Protocol |
|---|---|
| Scalar sweep | Two odd starts, up to 96 nonnegative sites. Cap distant insertions at six before batch refinement. Try atomic, local tangent and up to 32 nonnegative affine pieces after six cut sweeps. Compare the lowest local cost plus its numerical allowance with linear. |
| Vector fit | 4,096 scrambled Sobol training draws. Search seven spacings followed by two rounds of coordinate moves in gain and slope. Fit Bob on 8,192 fresh draws. |
| Vector validation | Four new scrambles of 4,096 draws each. Pick the lower mean of the original and calibrated decoder. Require mean plus two estimated standard errors to beat linear. |
| Vector test | Eight new scrambles. Each has 8,192 joint draws through 16D, 4,096 at 32D and 2,048 at 64D. We sometimes widen the noise proposal and weight errors by the target-to-proposal density ratio within each block. |
| Uncertainty | Integration SE is the sample standard deviation of the eight scramble means divided by $`\sqrt8`$. It excludes training and model-selection uncertainty. A zero for an analytic or quadrature score indicates no sampling component. |

In the [CSV](../runs/regimes/results.csv), `raw` and `refit` mean atomic and compressed costs in 1D, original and calibrated decoder costs in vectors. The `tangent` column applies only to 1D. Sender errors compare those candidate maps with the stored minimizing linear gain, before selection. `scalar_error` belongs to the best numerical scalar candidate even if the exact linear rule wins. `test_se` describes the selected vector score. `paired_se` measures uncertainty in the difference between decoders evaluated on the same inputs. `source` links each row to its raw record relative to the CSV directory. For repeated policies, the record’s top-level dimension is the fitted width and `test.d` is the deployed dimension.

The [scalar sweep](../scripts/scalar_regimes.py), [vector search](../particles/vector/benchmark.py), [block comparison](../particles/vector/compose.py) and [figure script](../scripts/regime_report.py) reproduce these tables and plots from the [setup instructions](README.md#reproduce). All nonanalytic costs are numerical estimates for feasible controllers. This study supplies no new certified lower bound or global nonlinear optimality proof.
