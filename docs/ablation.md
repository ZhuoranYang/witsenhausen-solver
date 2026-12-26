# Scalar ablations

[Home](../README.md) · [Algorithm](algorithm.md) · [Vector controls](vector.md) · [Raw traces](../runs/trace)

Which operations actually account for the performance? The largest observed effect in the difficult initialization comes from removing groups. Once the solver finds separated groups, fitting local slopes matters more than the precise rule used to prioritize local splits.

All scalar controls below use $k=0.2,\ \sigma=5$ unless specified. The first two experiments use direct mixture integration for the final flat policy. The export table uses the external reference evaluator locally. These are deterministic runs at fixed output counts. They do not equalize wall time or establish average effects across initializations.

## 1. Can a poor initial alphabet recover?

Fix the centered configuration, 360 stored sites and 719 final letters. The deliberately crowded start has 31 letters and initial cost 0.96957048.

| Start | Group removal allowed | Accepted merges | Distant births | Movement | Estimation | Final cost |
|---|---|---:|---:|---:|---:|---:|
| Crowded | No | 0 | 3 | 0.00496140 | 0.94165215 | 0.9466135510 |
| Crowded | Yes | 5 | 3 | 0.13483576 | 0.03208673 | 0.1669224939 |
| Origin only | Yes | 0 | 5 | 0.13483576 | 0.03208673 | 0.1669224939 |

Without removal, the crowded start stays close to the source and Bob incurs almost all the cost. The single-letter run reaches the same quality without a single accepted merge. This is evidence for a recovery mechanism under crowding. It does not show that merging is necessary.

[Run script](../particles/ablation.py) · [Full numbers and operation counts](../runs/ablation.json) · [Selected trajectory](../runs/trace/k0.20-n360.json)

## 2. Which support changes matter?

Run all eight combinations from the same crowded centered start with group removal enabled. Every trial finishes with 719 letters. With distant births disabled there are three final groups on the nonnegative half. With births enabled there are six.

| Split priority | Final redistribution enabled | No distant births | Distant births enabled |
|---|---|---:|---:|
| Source only | No | 0.167397802495 | 0.166922503251 |
| Source and curvature | No | 0.167397802495 | 0.166922508793 |
| Source only | Yes | 0.167397794630 | 0.166922493908 |
| Source and curvature | Yes | 0.167397794630 | 0.166922493908 |

Source-only priority drops $\alpha_i^{1/3}$ from the ranking of local split candidates. Both variants use curvature for child displacement and descent. If enabled, final redistribution uses curvature in both variants. This isolates split priority, leaving the other uses unchanged.

Distant births reduce cost by about $4.75\times10^{-4}$ under all four settings. With births enabled, final redistribution saves about $0.9$ to $1.5\times10^{-8}$. Curvature ranking alone is slightly worse here before redistribution, and effectively tied afterward. There is no evidence in this test for keeping it on performance grounds alone.

[Factorial run script](../particles/controls.py) · [All eight results](../runs/controls.json)

## 3. Can we recycle slots at capacity?

Start with 35,999 letters, compress to 719 flat letters, and keep the output count fixed. The [accepted operation log](../runs/compression/k0.20-from35999-n360.json) records the following sequential changes.

| Last operation | Cost |
|---|---:|
| Greedy compression | 0.166922522198955 |
| Recycle 60 stored slots | 0.166922520025262 |
| Recycle 60 again | 0.166922519959599 |
| Redistribute slots across groups | 0.166922493909285 |
| Relax locations and boundaries | 0.166922493907673 |

Redistribution accounts for most of this recovery. Direct 719-letter training in experiment 1 reaches the same final value. These sequential changes are path-dependent.

## 4. Is the accuracy coming from particles or lines?

Each [score file](../runs/scores) contains the controller hash, error estimate, feed date, record comparison and locally simulated rank. Each candidate enters the frozen feed separately.

| Training letters | Export | Pieces | Local score | Local rank |
|---:|---|---:|---:|---:|
| 719 | [Flat](../runs/scores/atomic-k0.20-n360.json) | 719 | 0.166922493907673 | 6 |
| 719 | [Tangent on identical cuts](../runs/scores/tangent-k0.20-n360.json) | 719 | 0.16692231009688047 | 4 |
| 4,095 | [Flat](../runs/scores/atomic-k0.20-n2048.json) | 4,095 | 0.16692231574372635 | 5 |
| 4,095 | [Tangent on identical cuts](../runs/scores/tangent-k0.20-n2048.json) | 4,095 | 0.16692231009554742 | 1, tied |
| 35,999 | [Flat](../runs/scores/atomic-k0.20-n18000.json) | 35,999 | 0.16692231016860984 | 4 |
| 35,999 | [Compressed flat](../runs/scores/compact-flat-k0.20-from35999-n72.json) | 143 | 0.1669271142259805 | 6 |
| 35,999 | [Compressed affine](../runs/scores/compact-affine-k0.20-from35999-n72.json) | 143 | 0.16692231009570452 | 3 |
| 35,999 | [Affine with cut refinement](../runs/scores/refined-affine-k0.20-from35999-n72.json) | 143 | 0.1669223100956484 | 1, tied |
| 35,999 | [Affine with cut refinement](../runs/scores/refined-affine-k0.20-from35999-n360.json) | 719 | 0.1669223100955411 | 1, tied |

Adding local slopes to the same 719 cuts accounts for almost all the observed gap to the reference. At 143 pieces, refinement lowers the reported value by about $5.61\times10^{-14}$. That small change happens to cross the simulated tie threshold. The refined score is still $1.073\times10^{-13}$ **above** the reference 0.1669223100955411. Its comparison margin is $1.230\times10^{-13}$, including the feed tolerance and both numerical error estimates.

For $k=0.4$ the same 720-piece budget produced [rank 3 from 4,096 letters](../runs/scores/refined-affine-k0.40-from4096-n360.json) and [a first-place tie from 9,216](../runs/scores/refined-affine-k0.40-from9216-n360.json). The [five selected exports](../README.md) were chosen after testing. No strict record or global lower bound follows.

![Cost versus flat alphabet size](figures/scale.png)

## Reproduction

From the project root, follow the [setup instructions](../README.md#reproduce). The commands below regenerate the controls and classical exports. The scorer takes a separate checkout and a feed snapshot.

```sh
python -m particles.ablation
python -m particles.controls
python -m particles --k 0.2 --half 360 2048 18000
python -m particles.compress runs/atomic/k0.20-n18000.json --half 72 360
python scripts/score.py ../board ../feed.json \
    runs/atomic/k0.20-n*.json runs/tangent/k0.20-n360.json \
    runs/tangent/k0.20-n2048.json runs/compact-flat/k0.20-from35999-n72.json \
    runs/compact-affine/k0.20-from35999-n72.json \
    runs/refined-affine/k0.20-from35999-n72.json \
    runs/refined-affine/k0.20-from35999-n360.json
```

The [reproduction manifest](../runs/reproduction.json) records hashes for 92 regenerated files and eight rescored candidates. The full rerun also compares the three top-level scalar experiment JSON files. The remaining saved scores are available for separate rescoring.
