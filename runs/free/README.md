# Continuous scalar fits with a total particle budget

[Walkthrough](../../docs/free.md) · [Theory and limitations](../../docs/free-bounds.md) · [Table](summary.csv) · [All iterates and trained pairs](trace.jsonl) · [Log](run.log)

![Signal allocation and costs saved for the known prior](objective.png)

## Does the additional pass help?

We run the original adaptive solver from both central topologies under the same total cap and score the better start. The new method then removes the symmetry constraint, compresses Alice's response to the current Bob and competes with continuous local moves. We allow four rounds, with 16 local polishing passes per proposal. Every accepted round preserves or lowers training cost by construction. The extra computation lowered cost by more than $10^{-10}$ in all 25 population settings. This comparison fixes the cap and gives the new method more compute.

| Price at σ = 5 | 7 sites | 14 | 28 | 56 | 110 |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.052501149 | 0.052359357 | 0.052328379 | 0.052321846 | 0.052320190 |
| 0.2 | 0.169478361 | 0.167410038 | 0.167052043 | 0.166953394 | 0.166930612 |
| 0.3 | 0.326640839 | 0.317448255 | 0.315472866 | 0.315000471 | 0.314882756 |
| 0.4 | 0.512598865 | 0.485563328 | 0.479390681 | 0.478075100 | 0.477782385 |
| 0.5 | 0.720713064 | 0.659143378 | 0.645039871 | 0.641973519 | 0.641240228 |

These are numerical costs for piecewise constant senders. The [scalar precision work](../precision/README.md) also evaluates a separate within-cell affine reconstruction.

### Classical case

| Total cap | Best initial cost | After deployment |
|---:|---:|---:|
| 7 | 0.171368266328 | 0.169478361352 |
| 14 | 0.168595945212 | 0.167410038256 |
| 28 | 0.167104266488 | 0.167052042660 |
| 56 | 0.166957354662 | 0.166953394365 |
| 110 | 0.166930725662 | 0.166930612488 |

At price 0.1 and 0.2 the better 110-cap starting controller used 109 sites. Compression and moving alone both kept the incumbent. Allowing a single unpaired split saved about $4.93\times10^{-9}$ and $1.13\times10^{-7}$ respectively. The other 50 runs matched the earlier sweep.

**Mesh sensitivity.** At 28 sites the classical costs for spacings 0.02, 0.01, 0.005 and 0.0025 were 0.16706111332, 0.16705200463, 0.16705204266 and 0.16704700953. The working mesh affects merge order. The displayed digits allow replay of these particular policies. They do not measure uncertainty in the optimum.

## Which proposal won?

![Alice’s fine response and the race between alternative first-round edits](rounds.png)

At price 0.2 and 28 sites, the full log records 2,795 occupied mesh cells, 2,767 merges, and four refitted costs in round one. Compression won, then moving won three times. Across all 25 Gaussian fits there were 58 move wins, 40 compression wins and two single splits. [Walk through the calculation](../../docs/growth.md). The [interval table](intervals.csv) checks all 52 saved pairs under the true Gaussian distribution, plus the final classical pair from [automatic growth](../growth/README.md).

## Training on samples

![A separate data experiment showing the empirical CDF and deployment scores](learning.png)

At price 0.2 with 28 sites, draw independent Gaussian samples for each of six seeds and reuse their prefixes across sizes. Alice uses her learned power cells and Bob keeps his trained prior. We integrate those **same** policies against the known Gaussian population. The ceiling uses the Wasserstein distance to this known source, so it is an audit quantity.

| Draws | Mean training | Mean population | Mean transfer ceiling |
|---:|---:|---:|---:|
| 256 | 0.15967189 | 0.16808500 | 0.24758073 |
| 1,024 | 0.16516017 | 0.16725801 | 0.21355846 |
| 4,096 | 0.16604294 | 0.16713038 | 0.18884523 |
| 16,384 | 0.16613403 | 0.16706566 | 0.17973698 |

The mean population costs decrease in this sweep. Six fits per size give a descriptive comparison. Neither monotonic improvement with sample size nor a sharp statistical rate follows from this table.

## Reproduce and inspect

```sh
python -m pip install -e '.[report,test]'
python -m particles.experiments.free --quick
python -m particles.experiments.free
python -m scripts.free_figure
python -m pytest -q tests/test_free.py
```

The two experiment commands write to `runs/local/free` by default. The second replaces that local preview with the full study. The plot command reads this archived folder. Each `run` key joins the CSV to one JSON line. The record holds the selected adaptive start, each subsequent iterate with its gain decomposition, Alice's final sites and cuts, and Bob's sites and probabilities. Raw rejected proposals and the inner iterations of the initialization are omitted. The replay test reintegrates each saved pair using half the observation spacing.
