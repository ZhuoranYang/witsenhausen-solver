# High-precision scalar exports

[How the refinement works](../../docs/blind.md#refining-the-five-scalar-controllers) · [Run archive](../README.md) · [Reference verification](verification.json)

All five settings use σ = 5 and admit a strict improvement over linear control. Costs here use the local fine grid. The verification file stores the separate reference scores and tie decisions.

| k | Pieces | Local J | Grid difference | Controller | History | Objective |
|---:|---:|---:|---:|---|---|---|
| 0.1 | 399 | 0.052319619095064 | 2.08e-17 | [JSON](k0.10_s5/zhuoran-yang-transport-particles.json) | [Steps](k0.10_s5/steps.csv) | [Plot](k0.10_s5/objective.png) |
| 0.2 | 839 | 0.166922310095541 | 2.78e-17 | [JSON](k0.20_s5/zhuoran-yang-transport-particles.json) | [Steps](k0.20_s5/steps.csv) | [Plot](k0.20_s5/objective.png) |
| 0.3 | 1,759 | 0.314845326690990 | 1.11e-16 | [JSON](k0.30_s5/zhuoran-yang-transport-particles.json) | [Steps](k0.30_s5/steps.csv) | [Plot](k0.30_s5/objective.png) |
| 0.4 | 3,000 | 0.477670954731569 | 5.55e-17 | [JSON](k0.40_s5/zhuoran-yang-transport-particles.json) | [Steps](k0.40_s5/steps.csv) | [Plot](k0.40_s5/objective.png) |
| 0.5 | 4,200 | 0.640991185340857 | 1.11e-16 | [JSON](k0.50_s5/zhuoran-yang-transport-particles.json) | [Steps](k0.50_s5/steps.csv) | [Plot](k0.50_s5/objective.png) |
