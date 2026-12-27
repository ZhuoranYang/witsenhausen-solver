# How many signals does Alice use?

[Algorithm, worked round and interval derivation](../../docs/growth.md) · [Fixed caps and sample runs](../free/README.md) · [Growth rule](../../particles/scalar/growth.py)

All five runs use the **known** Gaussian prior with standard deviation 5. No training samples or external reference costs enter this solver. We start at a cap of seven. The stop test asks how much more Alice might save if Bob kept his current decoder and she could use any real signal.

![Numerical gap with Bob frozen for the five prices and the classical total cost gap against the paper bound](progress.png)

| Price | Stages | Final signals | Cost | Numerical upper endpoint for Alice's gap | Path |
|---:|---:|---:|---:|---:|---|
| 0.1 | 3 | 28 | 0.052328378711 | 9.9052e−6 | [CSV](k0.10/stages.csv) · [log](k0.10/run.log) |
| 0.2 | 5 | 112 | 0.166930304997 | 9.2507e−6 | [CSV](k0.20/stages.csv) · [log](k0.20/run.log) |
| 0.3 | 6 | 224 | 0.314854330180 | 9.3308e−6 | [CSV](k0.30/stages.csv) · [log](k0.30/run.log) |
| 0.4 | 7 | 448 | 0.477677465325 | 7.9727e−6 | [CSV](k0.40/stages.csv) · [log](k0.40/run.log) |
| 0.5 | 8 | 896 | 0.640994973954 | 5.3155e−6 | [CSV](k0.50/stages.csv) · [log](k0.50/run.log) |

All five reached the target of 0.00001. These are the first passing caps on the doubling schedule. Smaller intermediate counts could also pass. A first sweep limited to 224 stopped at the limit for the two largest prices. We repeated those settings with a ceiling of 896.

At each increase the previous deployed pair remains eligible. We compare a new fit starting from that pair against an independent restart. Of 24 increases, continuation won at price 0.3 with 56 sites and at price 0.5 with 112 sites. Restarts won the remaining 22. Maintaining both options costs more computation.

Each `cap-*.json` records candidate costs, the winning path, and both deployment rules. For example, inspect [the final classical pair](k0.20/cap-112.json). For this pair the [independent interval calculation](../free/intervals.csv) encloses the cost between 0.16693030499715969 and 0.16693030499715970. The right panel uses [the comparison with Zhang and Astra, Theorem 6.1](../../docs/growth.md#what-can-be-quantified-at-fixed-n). Its sharp lower bound is an external paper result with additional assumptions in the Lean verification. The stopping test uses only a numerical unilateral gap.

## Reproduce

```sh
python -m pip install -e '.[report,test,tails]'
python -m particles --budget 896 --k 0.2 --response-tol 1e-5
python -m particles.experiments.growth
python -m scripts.free_intervals
python -m scripts.free_figure
python -m scripts.growth_figures
python -m pytest -q tests
```

The first solver command creates a local session. The sweep writes all five settings under `runs/local/growth`. The verifier reads archived pairs and writes `runs/local/intervals.csv`. The figure scripts rebuild images from the archives. Supply `--free runs/local/free --growth runs/local/growth` to the verifier to check newly generated runs in the default experiment folders.
