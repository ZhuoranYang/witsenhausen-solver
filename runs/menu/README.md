# Should Alice get two more signals?

[Read the derivation](../../docs/menu.md) · [Full search paths](paths.csv) · [Counts and decisions](selection.csv) · [Run log](run.log) · [Experiment code](../../particles/experiments/menu.py)

![Search, signal assignments and deployment costs](objective.png)

Alice sees one of nine equally likely inputs. She may use seven even integers from −6 through 6. We also train an expanded menu with −8 and 8. Bob observes a bin of the noisy signal. Both controllers learn from the same counts. The guarded rule switches to nine only if the paired cost change is negative throughout a 95% confidence region for the source probabilities.

## Deployment cost

Each row averages 32 fits. For every fit we sum over the known source probabilities and all 114 observation bins with the trained receiver frozen. Seeds 0 through 31 are reused across sample sizes. The columns are paired within each row.

| Training draws | Seven | Nine | Guarded | Switches | Mean regret bound |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.2200091370 | 0.1942529209 | 0.2200091370 | 0/32 | 0.3877780979 |
| 64 | 0.1941560875 | 0.1772363169 | 0.1941560875 | 0/32 | 0.2517444108 |
| 256 | 0.1932645718 | 0.1716827292 | 0.1932645718 | 0/32 | 0.1501667013 |
| 1,024 | 0.1930830714 | 0.1697630379 | 0.1925952233 | 1/32 | 0.0878279762 |
| 4,096 | 0.1930506625 | 0.1689061272 | 0.1712230802 | 29/32 | 0.0339832423 |
| 16,384 | 0.1930433326 | 0.1683354292 | 0.1683354292 | 32/32 | 0.0163627027 |

Always using nine sites gave the best average here. The guarded rule made 62 switches and none raised true cost on this sample. At 256 draws it declined all 32 proposals, giving up an average saving of 0.021582. This illustrates the cost of demanding evidence before switching.

The final column averages **per-fit upper bounds** on regret relative to the best nine-site pair. Coverage applies to each fixed sample size and fit. The average is descriptive. For 16,384 draws the mean realized gap is roughly 0.000000113 while the mean bound is 0.01636. These conservative bounds cannot resolve very small errors.

## What changed?

- **Search.** Using the population weights, the seven-site search finds the optimal controller at width two. Width three closes the bracket. On nine sites the corresponding widths are three and four. Exhaustive enumeration agrees within $10^{-10}$.
- **Representation.** The population values are 0.193040122462 and 0.168335316360. With seven sites the signals used are −6, 0 and 6. With nine, they are −8, 0 and 8. At input 3 the proposed signal changes from 6 to 0.
- **Learning.** With only 16 draws, assigning unseen inputs to the cheapest signal against the trained Bob lowered the mean seven-site cost from 0.2554141271 to 0.2200091370. This edit leaves training cost unchanged.

## Replay

From the repository root, use a local output directory to preserve this snapshot.

```sh
python -m pip install -e '.[report,test]'
python -m particles.experiments.menu
python -m scripts.menu_figure runs/local/menu
python -m pytest -q tests/test_menu.py
```

`paths.csv` has one row per training width for both menus. Join with `selection.csv` on `n,seed`. The `trial` and `labels` columns are zero-based signal indices in input order. They describe the proposed assignment and best deployed assignment, respectively. To reconstruct Bob, call `model.fit(counts / counts.sum(), labels)`. The `gap` column bounds the remaining training error. The three audit terms sum to `total`, the measured population regret relative to nine sites. The `worst_change` column compares the two final pairs across the confidence region. All costs are floating-point estimates for this finite model.
