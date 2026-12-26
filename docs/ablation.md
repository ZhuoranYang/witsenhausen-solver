# Scalar ablations

[Home](README.md) · [Algorithm](scalar.md) · [Vector controls](vector.md) · [Raw traces](../runs/precision)

Which operations actually account for the performance? The largest observed effect in the difficult initialization comes from removing groups. Once the solver finds separated groups, fitting local slopes matters more than the precise rule used to prioritize local splits.

All scalar controls below use $`k=0.2,\ \sigma=5`$ unless specified. The first two experiments use direct mixture integration for the final flat policy. For each export we recompute Bob for the sender actually deployed. These are deterministic runs at fixed output counts. They do not equalize wall time or establish average effects across initializations.

## 1. Can a poor initial alphabet recover?

Fix the centered configuration, 360 stored sites and 719 final letters. The deliberately crowded start has 31 letters and initial cost 0.96957048.

| Start | Group removal allowed | Accepted merges | Distant births | Movement | Estimation | Final cost |
|---|---|---:|---:|---:|---:|---:|
| Crowded | No | 0 | 3 | 0.00496140 | 0.94165215 | 0.9466135510 |
| Crowded | Yes | 5 | 3 | 0.13483576 | 0.03208673 | 0.1669224939 |
| Origin only | Yes | 0 | 5 | 0.13483576 | 0.03208673 | 0.1669224939 |

Without removal, the crowded start stays close to the source and Bob incurs almost all the cost. The single-letter run reaches the same quality without a single accepted merge. This is evidence for a recovery mechanism under crowding. It does not show that merging is necessary.

[Run script](../particles/experiments/ablation.py) · [Full numbers and operation counts](../runs/precision/ablation.json) · [Selected trajectory](../runs/precision/k0.20-n360/trace.json)

## 2. Which support changes matter?

Run all eight combinations from the same crowded centered start with group removal enabled. Every trial finishes with 719 letters. With distant births disabled there are three final groups on the nonnegative half. With births enabled there are six.

| Split priority | Final redistribution enabled | No distant births | Distant births enabled |
|---|---|---:|---:|
| Source only | No | 0.167397802495 | 0.166922503251 |
| Source and curvature | No | 0.167397802495 | 0.166922508793 |
| Source only | Yes | 0.167397794630 | 0.166922493908 |
| Source and curvature | Yes | 0.167397794630 | 0.166922493908 |

Source-only priority drops $`\alpha_i^{1/3}`$ from the ranking of local split candidates. Both variants use curvature for child displacement and descent. If enabled, final redistribution uses curvature in both variants. This isolates split priority, leaving the other uses unchanged.

Distant births reduce cost by about $`4.75\times10^{-4}`$ under all four settings. With births enabled, final redistribution saves about $`0.9`$ to $`1.5\times10^{-8}`$. Curvature ranking alone is slightly worse here before redistribution, and effectively tied afterward. There is no evidence in this test for keeping it on performance grounds alone.

[Factorial run script](../particles/experiments/controls.py) · [All eight results](../runs/precision/controls.json)

## 3. Can we recycle slots at capacity?

Start with 35,999 letters, compress to 719 flat letters, and keep the output count fixed. The [accepted operation log](../runs/precision/k0.20-from35999-n360/compression.json) records the following sequential changes.

| Last operation | Cost |
|---|---:|
| Greedy compression | 0.166922522198955 |
| Recycle 60 stored slots | 0.166922520025262 |
| Recycle 60 again | 0.166922519959599 |
| Redistribute slots across groups | 0.166922493909285 |
| Relax locations and boundaries | 0.166922493907673 |

Redistribution accounts for most of this recovery. Direct 719-letter training in experiment 1 reaches the same final value. These sequential changes are path-dependent.

## 4. Is the accuracy coming from particles or lines?

Keep the dense training law fixed and vary the exported representation. With only 143 pieces, the affine fit retains much more detail than a flat approximation.

| Training sites | Export | Pieces | Cost |
|---:|---|---:|---:|
| 719 | [Flat](../runs/precision/k0.20-n360/atomic.json) | 719 | 0.166922493908 |
| 719 | [Local slopes on the same intervals](../runs/precision/k0.20-n360/tangent.json) | 719 | 0.166922310097 |
| 4,095 | [Flat](../runs/precision/k0.20-n2048/atomic.json) | 4,095 | 0.166922315744 |
| 35,999 | [Flat](../runs/precision/k0.20-n18000/atomic.json) | 35,999 | 0.166922310169 |
| 35,999 | [Compressed flat](../runs/precision/k0.20-from35999-n72/compact-flat.json) | 143 | 0.166927114226 |
| 35,999 | [Compressed affine](../runs/precision/k0.20-from35999-n72/compact-affine.json) | 143 | 0.166922310096 |
| 35,999 | [Affine with cut refinement](../runs/precision/k0.20-from35999-n72/refined-affine.json) | 143 | 0.166922310096 |

Local slopes explain most of the improvement at this resolution. Moving the final cuts changes the reported cost by less than the difference between integration grids. The experiments do not reliably resolve that last change. See [scalar precision](results.md#scalar-precision).

![Cost versus flat alphabet size](figures/scale.png)

## Reproduction

After [setup](README.md#reproduce), run `python scripts/experiments.py precision`. It reoptimizes the five scalar settings, checks the saved artifacts and evaluates eight selected exports. The [manifest](../runs/precision/reproduction.json) lists the files and measured values.
