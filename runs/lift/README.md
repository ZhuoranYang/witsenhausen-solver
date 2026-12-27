# Do better particles preserve high-precision controller costs?

**Yes, on all five saved benchmark cases.** We regenerated the earlier exports from their saved affine seeds and got byte-identical files. We then started from scratch with a 110-signal budget, tried greedy merges and dynamic programming (DP), and used the resulting groups to initialize continuous branch fits. Both pipelines used the same final piece budgets. The new search reads no previous controller, target score or ranking.

![Classical controller and its center branch before and after refinement](classical.png)

## Independent numerical comparison

We used the same evaluator 1.1.0 and December 18, 2026 snapshot in both checks. All ten evaluations tied the record under that snapshot's rule. Differences between the two runs were smaller than the reported integration errors. The largest absolute change was $`1.95\times10^{-16}`$ rounded up. This comparison says nothing about current standings. No controller was submitted in this experiment.

| Price | Pieces | Previous score | New score | New error estimate |
|---:|---:|---:|---:|---:|
| 0.1 | 399 | 0.05231961909506426 | [0.05231961909506425](k0.10_s5/zhuoran-yang-transport-particles.json) | 3.71e−15 |
| 0.2 | 839 | 0.16692231009554100 | [0.16692231009554082](k0.20_s5/zhuoran-yang-transport-particles.json) | 1.72e−14 |
| 0.3 | 1,759 | 0.31484532669099030 | [0.31484532669099030](k0.30_s5/zhuoran-yang-transport-particles.json) | 4.69e−14 |
| 0.4 | 3,000 | 0.47767095473156840 | [0.47767095473156845](k0.40_s5/zhuoran-yang-transport-particles.json) | 9.30e−14 |
| 0.5 | 4,200 | 0.64099118534085660 | [0.64099118534085680](k0.50_s5/zhuoran-yang-transport-particles.json) | 1.48e−13 |

[Previous verification](../refined/verification.json) · [New verification with hashes](verification.json) · [Algorithm and bounds](../../docs/lift.md)

## Which steps mattered?

Start with the [adaptive particle initializer](../../particles/scalar/adapt.py). Try two greedy rounds and one [DP round](../../docs/segmentation.md). Group consecutive sites separated by gaps of at most one noise scale. Reflect the group midranges to make an odd proposal. Also try the midpoints between consecutive levels. These two proposals let us compare sending zero near the origin with jumping across zero. Extrapolate outer spacings by a factor of 1.05 while the next estimated switch lies inside the working window. The threshold, extrapolation and window are heuristics for these five cases.

The [branch solver](../../particles/scalar/branches.py) solves the stationarity and switching equations jointly with Bob's posterior. We compare both converged candidates on pilot exports with 160 pieces per half-line, then reproject the winner at full resolution. The final affine score must improve the particle score. In the history files each solver evaluation can include a rejected trial.

| Price | 110-signal cost | Winning origin | Particle stages | Center evaluations | Jump evaluations | Fitted cuts |
|---:|---:|---|---|---|---|---|
| 0.1 | 0.052320149938 | center | [Path](k0.10_s5/particles.json) | [Center](k0.10_s5/center/evaluations.csv) | [Jump](k0.10_s5/jump/evaluations.csv) | [Fit](k0.10_s5/result.json) |
| 0.2 | 0.166930258207 | center | [Path](k0.20_s5/particles.json) | [Center](k0.20_s5/center/evaluations.csv) | [Jump](k0.20_s5/jump/evaluations.csv) | [Fit](k0.20_s5/result.json) |
| 0.3 | 0.314881322749 | center | [Path](k0.30_s5/particles.json) | [Center](k0.30_s5/center/evaluations.csv) | [Jump](k0.30_s5/jump/evaluations.csv) | [Fit](k0.30_s5/result.json) |
| 0.4 | 0.477779096880 | jump | [Path](k0.40_s5/particles.json) | [Center](k0.40_s5/center/evaluations.csv) | [Jump](k0.40_s5/jump/evaluations.csv) | [Fit](k0.40_s5/result.json) |
| 0.5 | 0.641236276266 | jump | [Path](k0.50_s5/particles.json) | [Center](k0.50_s5/center/evaluations.csv) | [Jump](k0.50_s5/jump/evaluations.csv) | [Fit](k0.50_s5/result.json) |

[Local ablations](ablation.csv) use the same local quadrature as the full fits. They were excluded from model selection.

- Starting branch refinement directly from the adaptive initialization matched all five final costs within $`10^{-14}`$. DP improves [fixed-budget allocation](../segmentation/README.md). We found no additional final precision attributable to DP after the branch fit.
- With no tail extension the cost rose by approximately 5.20e−9, 6.66e−11, 3.36e−7 and 1.68e−9 for the first four settings. Neither start converged at 0.5.
- Starting from seven equally spaced levels with spacing six, then using the same exploration and projection, matched four final costs. Neither start converged at 0.1. This is one initialization control.
- At 0.3 and 0.5 the alternative origin proposal won. Forcing the particle grouping to determine the final origin behavior would have excluded those winners.

## Why a frozen comparison can be misleading

![The cost of the competing controller as Bob changes, with a close-up of the last two percent](reversal.png)

At $`k=0.5`$ compare two **28-signal** policies from the same [allocation experiment](../segmentation/pairs.jsonl). A is `fine-greedy` and B is `fine-dp`, both after polishing. Their labels describe how the policies were found.

| Alice | Bob fitted to A | Bob fitted to B |
|---|---:|---:|
| A | 0.64495484697981244 | 1.13385010852966344 |
| B | 1.13710397745043106 | **0.64490267272285921** |

These entries are upper endpoints of [intervals](witness.csv) of width $`10^{-17}`$. Switching Alice alone is costly. The joint switch saves more than $`5.2174\times10^{-5}`$. A second [observation-bin calculation](observation.csv) distinguishes the two fitted costs using 1,024 bins per policy. The [full export decomposition](transfer.csv) measures the same effect numerically for the five continuous fits. Only the finite-policy example has interval verification here.

## Reproduction

Install the repository with the `report` and `tails` extras. From its root run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m scripts.lift
python -m scripts.lift_ablation
python -m scripts.lift_decomposition
python -m scripts.lift_witness
python -m scripts.lift_figures
```

Replaying the older refinement uses `python -m particles.experiments.precision`. The two optional reference checks require a trusted local [evaluator checkout](../../docs/lift.md#reference-evaluation) and the saved feed whose SHA-256 is in the verification files. The scorer imports Python from that checkout.

```sh
python scripts/verify_refined.py "$EVALUATOR" "$FEED" --folder runs/refined
python scripts/verify_refined.py "$EVALUATOR" "$FEED" --folder runs/lift
```
