# Two smaller searches for one 16D decision

[Learning experiments](learning.md) · [Code](../particles/vector/hierarchy.py) · [Raw timing and cost records](../runs/law/hierarchy.json) · [Tests](../tests/test_hierarchy.py)

**Round 3.** The 16D codebook has enough structure to split both the nearest-point search and the conditional-mean calculation in half. A small shared index keeps the two halves coupled. The exact implementation gives the same decision costs as the full calculation up to numerical precision. Pruning that index too early can be expensive.

## Which high-dimensional problem are we trying to fix?

| Bottleneck | Established approach | What it changes here |
|---|---|---|
| Too many independent parameters | [Product quantization, Jégou, Douze and Schmid](https://pubmed.ncbi.nlm.nih.gov/21088323/) and [additive quantization, Babenko and Lempitsky](https://www.cv-foundation.org/openaccess/content_cvpr_2014/html/Babenko_Additive_Quantization_for_2014_CVPR_paper.html) | Small shared codebooks represent many possible combinations. Separately encoding blocks can miss gains from joint control |
| Too many searches | [Tree-structured vector quantization](https://arxiv.org/abs/1104.4607) and [recursive decoding of Reed–Muller codes](https://arxiv.org/abs/1703.05303) | Use a tree or factorization to avoid repeated work. A greedy traversal may miss the best leaf |
| Too many potential transport pairs | [Schmitzer's multiscale OT algorithm](https://arxiv.org/abs/1510.05466) | Solve at coarse resolution and refine candidate neighborhoods. Useful when both marginals are given and a coupling must be found |
| Collapse of importance weights | [Rebeschini and van Handel on local particle filters](https://arxiv.org/abs/1301.6585) | Local approximation can be effective under spatial mixing assumptions. Their filtering guarantee does not apply automatically to this signaling problem |

Our particles represent actions or families of actions. A more efficient lookup does not remove the need for many distinct signals. Here we exploit repeated structure instead of fitting independent parameters to every signal. The derivation below is for the particular 16D alphabet recovered in [Round 2](learning.md). It is not a general high-dimensional complexity theorem.

## One shared decision

Index the 16 coordinates by four-bit words $`(v,t)`$ with $`v`$ a three-bit vector and $`t=0,1`$. Each binary shift is an affine function over bits. Its two halves have the form

```math
(b^\top v \bmod 2)\oplus e_L,\qquad
(b^\top v \bmod 2)\oplus e_R.
```

The same three-bit slope $`b`$ occurs on both sides. Each half can independently complement its bits through $`e_L`$ or $`e_R`$. This yields $`8\times2\times2=32`$ shifts. Divide each bit by two, add an integer vector of even coordinate sum, then multiply by $`a/\sqrt 2`$ to get a site. Even total parity means the two halves have **matching** parity $`p`$.

```mermaid
flowchart TD
    A["16 input coordinates"] --> L["First eight"]
    A --> R["Last eight"]
    L --> B["Left table indexed by slope and parity"]
    R --> C["Right table indexed by slope and parity"]
    B --> D["Join only matching entries"]
    C --> D
    D --> E["Alice minimizes the sum of distances"]
    D --> F["Bob sums products of weights and moments"]
```

### Alice combines distances

Let $`D_L(b,p)`$ be the least squared distance of the left half to an allowed half-site with slope $`b`$ and integer parity $`p`$, allowing either complement. Round each coordinate, correcting parity at the cheapest position when needed. Construct $`D_R`$ the same way. Then

```math
\min_{q\in\mathcal C}\|x-q\|^2=\min_{b,p}\left[D_L(b,p)+D_R(b,p)\right].
```

The identity follows from conditional independence of the two feasible sets given $`(b,p)`$ and additivity of squared distance. Once the best pair is chosen, recover the site and apply the usual affine residual. Ties on a boundary can have several minimizing sites.

### Bob combines likelihoods

Keep the [same approximate Gaussian posterior model](lattices.md) and integer truncation as the flat decoder. For a fixed $`(b,p)`$ let $`W_L`$ be the sum of all left weights, and $`M_L`$ the sum of left offsets from the posterior target multiplied by their weights. Define $`W_R,M_R`$ similarly. Both complement choices are summed. The offset of the full posterior mean from the target is

```math
\frac{\sum_{b,p}(M_L W_R,\; W_L M_R)}{\sum_{b,p}W_L W_R}.
```

The code caches the two possible shifts of each coordinate. Each half accumulates even and odd weights and first moments, then the two tables are combined. All compatible contributions enter Bob's estimate. This exactly reorganizes the chosen decoder. It does not show that the decoder equals the true conditional mean for the transmitted law.

## Results

Median of seven alternating-order calls after a warm-up on one batch of 4,096 vectors, using single-thread numerical libraries on the development machine. Timings include the implementation's caching and vectorization. Other hardware and batch sizes will differ.

| Operation | Flat enumeration | Hierarchical | Speedup | Largest absolute output difference |
|---|---:|---:|---:|---:|
| Alice nearest sites | 21.90 ms | 7.54 ms | 2.91× | 0 |
| Bob decoder | 176.57 ms | 30.30 ms | 5.83× | $`5.33\times10^{-15}`$ |

**What if Alice commits early?** Rank the eight possible slopes by the smaller left-half parity cost. Retain the first $`k`$ slopes before matching to the right. Keep Bob's full decoder fixed. The code caches both tables for this diagnostic. These rows measure accuracy loss, without claiming a runtime advantage from pruning.

| Slopes retained | Same site as full search | Movement | Estimation | Cost ± one SE |
|---:|---:|---:|---:|---:|
| 1 | 46.35% | .090409 | .011452 | .101861 ± .000090 |
| 2 | 64.80% | .086438 | .011325 | .097764 ± .000051 |
| 4 | 84.45% | .083683 | .011240 | .094922 ± .000081 |
| 8 | 100% | .082106 | .011189 | **.093295 ± .000093** |

Each row uses the same 12 held-out scrambles of $`2^{13}`$ source-noise samples. The unpruned version preserves nearest assignment and the associated optimal-transport argument. Pruning can change the law and adds movement. Retaining all eight shared slopes is the simplest reliable option here. The tradeoff is specific to this structured alphabet. Arbitrary learned shifts need not share half-patterns.

## Run the accelerated policy

```python
from particles.vector.hierarchy import HierarchicalPolicy
from particles.vector.law import baseline

policy = HierarchicalPolicy(**baseline(16).spec())
# x and z are arrays with 16 columns
signal = policy.send(x)
estimate = policy.decode(signal + z)
```

The original serialized policy is sufficient. No retraining is needed. Run `python -m particles.vector.hierarchy` for the timing and pruning experiments and `python -m pytest -q` for the full suite.
