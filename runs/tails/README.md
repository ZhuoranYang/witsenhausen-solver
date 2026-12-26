# A nonlinear policy for each remaining match

[Proof and code](../../docs/tails.md) · [28 policies](results.csv) · [Every trial](steps.csv) · [Search plot](objective.png) · [Original blind experiment](../blind/README.md)

We selected the 28 rows marked `match` after block selection where the theorem predicts a strict improvement. Each row has σ = 5. The new experiment uses the exact linear optimum and a prescribed radial family. The original blind experiment is unchanged.

Read `T,B,C` as exact decimals. For a row with exponent e, the per-coordinate cost of that policy is strictly less than the best linear cost minus 10 to the power e. The exponent rounds a **lower bound on the saving** down. It says nothing about how large the true optimal saving could be.

| Price | Dimensions tested | Sender radius T | Guaranteed saving in 1D | Guaranteed saving in 64D |
|---|---|---:|---:|---:|
| 0.75 | 1 | 71 | > 10⁻⁴⁸ | already improved in the blind run |
| 1 | 1–5, 8, 16, 32, 64 | 113–168 | > 10⁻¹¹⁴ | > 10⁻¹⁹⁷ |
| 1.5 | 1–5, 8, 16, 32, 64 | 347–390 | > 10⁻¹⁰⁴⁹ | > 10⁻¹²⁵⁰ |
| 1.97 | 1–5, 8, 16, 32, 64 | 34,470–34,476 | > 10⁻¹⁰³²⁰⁴¹³ | > 10⁻¹⁰³²³⁸¹⁰ |

![Search for a positive margin at each setting](objective.png)

Each point shows the largest margin G of nine trials at one T. The horizontal axis counts radii in the order tested. The log records each trial's signed G as `objective`. Larger is better. For positive margins, `log_gain` is the base-10 logarithm of the per-coordinate lower bound pG/d. We maximize that bound over all successful probes. The bisection is a heuristic and assumes no proven monotonicity. Recompute the proof from the decimal thresholds in `results.csv`, since the plot and logs round quantities for display.

From the project root, run the following to verify the stored policies and then repeat the search.

```bash
python -m pip install -e '.[tails,report]'
python -m scripts.tails --check
python -m scripts.tails
```
