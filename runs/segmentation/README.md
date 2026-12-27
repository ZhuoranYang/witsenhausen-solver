# How often should we solve the allocation problem exactly?

The [algorithm and proof](../../docs/segmentation.md) allow greedy updates between dynamic programming (DP) rounds. These experiments separate three questions. Does DP improve the frozen allocation? Does the improvement survive refitting Bob? Is it worth another call when greedy has already run?

## Same starts, same polish

We used the first 25 Gaussian starts from [free particles](../free/trace.jsonl) and three larger [growth starts](../growth/README.md). The source has standard deviation 5 and the noise has standard deviation 1. The three larger cases informed the grid choices. These are paired numerical comparisons, with no claim of an independent test set. Count differences within $`10^{-10}`$ as ties.

| Comparison, lower cost wins | DP lower | Tie | Greedy lower |
|---|---:|---:|---:|
| Grouping loss on the same fine grids | 28 | 0 | 0 |
| After 16 frozen refinements | 24 | 4 | 0 |
| After joint polish and Bob refit | 18 | 9 | 1 |
| After up to two greedy rounds, DP versus one more greedy round | 12 | 15 | 1 |

![Five prices and five budgets, showing cost saved by DP over greedy before and after greedy updates](comparison.png)

The figure shows the 25 fixed starts. The counts also include the three growth starts. A final DP call improved 16 of 28 pre-check incumbents. The last row controls for the additional call. For example, at $`k=0.3,N=112`$, a third greedy step recovers essentially the entire gain. At $`k=0.3,N=224`$, DP saves a further $`8.60\times10^{-8}`$.

**Why keep both proposals?** At $`k=0.1,N=110`$ the first fine DP allocation is better before polishing. After polishing greedy wins by $`3.63\times10^{-10}`$, confirmed by [interval evaluation](intervals.csv). At $`k=0.4,N=14`$ the polished archived policy beats both one-shot proposals by about $`5.14\times10^{-4}`$. Different starts and round order change which local solution is reached.

## Time from the same saved initial policy

Median over three repetitions with rotated method order on a shared machine, with numerical library thread counts set to one. Times include mesh setup, search, polishing and scoring. Initialization, reading files and interval evaluation are excluded. Each legacy call runs the original `fit` with up to four internal rounds, deploys Alice, and refits Bob. Each of the new methods runs one allocation and refinement with incumbent protection.

| $`k`$ | Cap | Legacy first output | Greedy first output | DP first output |
|---:|---:|---:|---:|---:|
| 0.2 | 112 | 0.791 s | 0.309 s | 0.738 s |
| 0.3 | 112 | 0.894 s | 0.305 s | 0.645 s |
| 0.3 | 224 | 1.184 s | 0.362 s | 1.202 s |

We repeated each method from its own accepted output until the gain was at most $`10^{-13}`$ or a call crossed three seconds. Only completed calls within the budget count. These are median numerical costs. Timings can vary with machine load.

| $`k`$ | Cap | Legacy at 3 s | Greedy at 3 s | DP at 3 s |
|---:|---:|---:|---:|---:|
| 0.2 | 112 | 0.166930304993 | 0.166929985710 | **0.166929972755** |
| 0.3 | 112 | 0.314881015694 | **0.314880117594** | **0.314880117594** |
| 0.3 | 224 | 0.314854330100 | 0.314854090832 | **0.314854004829** |

## One DP after cheap rounds

Each number below is the upper endpoint of an interval of width $`10^{-17}`$ for the **achieved policy cost**. The [full endpoints](audit_intervals.csv) use Arb and recompute Bob from the saved cuts under the Gaussian law. This verifies the performance of these pairs. It does not certify the numerical optimizer, the deployment of a different prior, or the distance to the joint optimum.

| Cap | $`k=0.2`$ | $`k=0.3`$ |
|---:|---:|---:|
| 7 | 0.16940212040745829 | — |
| 14 | 0.16740868407885650 | — |
| 28 | 0.16704359961438645 | — |
| 56 | 0.16695225373090067 | — |
| 110 | 0.16693025820696876 | — |
| 112 | 0.16692997275548669 | 0.31488011759438040 |
| 224 | — | 0.31485400482923534 |

## Reading the data

[Seven paths per start](scores.csv) · [Final sites and cuts](pairs.jsonl) · [Time trace](timing.csv) · [Hybrid costs](audit.csv) · [Hybrid iterates](audit.jsonl) · [Extra greedy control](control.csv) · [Selected policy intervals](intervals.csv).

- `greedy` and `dp` use occupied power cells on the original signal grid of spacing 0.005. After polishing, the original-grid DP won 13, tied 10 and lost 5 against greedy.
- `uniform` uses a separate source mesh with interval width 0.025. `fine-greedy` and `fine-dp` both use source spacing 0.0125 on $`[-35,35]`$ with two exterior cells. Their signal menu has spacing 0.001 on $`[-45,45]`$, sampled from the same risk spline. No banded pass is used.
- `initial` and `archive` apply joint polish directly to the saved starting and final Alice policies. The latter benefited from a previous search. Both use fresh posterior means.
- `grouping_loss` measures excess over the elementary-cell oracle. `frozen` scores the refined sites against the starting Bob, `refitted` changes Bob, and `polished` also moves sites and cuts for up to 90 quasi-Newton steps. These columns describe proposals. The timed and hybrid loops additionally compare the raw reassignment and the incumbent.
- `compression_sec` excludes setup and includes the initial site polish. `elapsed_sec` includes refinement and scoring with the mesh already built. Use [timing.csv](timing.csv) for end-to-end comparisons from a saved start.

## Reproduce

Run from the repository root. The optional `tails` extra provides python-flint and `report` provides plotting.

```sh
python -m pip install -e '.[tails,report]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m scripts.compare_segments
python -m scripts.segment_audit
python -m scripts.segment_time
python -m scripts.segment_intervals
python -m scripts.segment_plot
```
