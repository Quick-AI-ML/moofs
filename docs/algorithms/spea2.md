# SPEA2 : Strength Pareto Evolutionary Algorithm 2

A classic elitist multi-objective evolutionary algorithm and the second
standard baseline of the MOFS literature, next to [NSGA-II](nsga2.md). It
differs from NSGA-II only in how solutions are ranked and which ones
survive, so comparing the two isolates the effect of the selection scheme.

## How it works

**Strength and raw fitness.** Each solution $i$ receives a *strength*
$S(i)$, the number of solutions it dominates. Its *raw fitness* is the sum of
the strengths of all solutions that dominate it:

$$
R(i) = \sum_{j \,:\, j \prec i} S(j)
$$

Non-dominated solutions therefore have $R(i) = 0$, and a solution dominated
by strong solutions is penalized more than one dominated by weak ones.

**Density.** To break ties among solutions with the same raw fitness, SPEA2
adds a density term based on the distance $\sigma_i^k$ to the $k$-th nearest
neighbour in objective space, with $k = \lfloor\sqrt{n}\rfloor$ ($n$ = size
of the combined archive and offspring):

$$
F(i) = R(i) + \frac{1}{\sigma_i^k + 2}
$$

The density term lies in $(0, 0.5]$, so non-dominated solutions are exactly
those with $F(i) < 1$.

**Archive truncation.** The next archive keeps all non-dominated solutions.
If there are too few, it is filled with the best dominated ones by $F$. If
there are too many, the solution with the smallest distance to its nearest
neighbour is removed iteratively (ties broken on the second nearest, and so
on). Unlike crowding-distance truncation, this method is guaranteed to keep
the boundary solutions of the front.

**Variation.** Parents are chosen by binary tournament on $F$; offspring are
produced with the same binary operators as NSGA-II (single-point or uniform
crossover with probability `pc`, bit-flip mutation with probability `pm`).

## Usage

```python
from moofs import FeatureSelectionProblem, SPEA2

problem = FeatureSelectionProblem(X, y)
result = SPEA2(problem, pop_size=100, max_evals=300_000, seed=0).run()
```

| Parameter | Default | Description |
|---|---|---|
| `pop_size` | 60 | Archive size N (also the number of offspring per generation) |
| `max_evals` | 20000 | Budget in evaluations |
| `pc` | 0.9 | Crossover probability |
| `pm` | 1/D | Per-gene mutation probability |
| `crossover` | `"single_point"` | `"single_point"` or `"uniform"` |
| `normalize` | `True` | Normalize objectives before computing distances |

## Implementation notes

- **Single archive.** As in PlatEMO, the population and the archive are
  merged: each generation, N offspring are bred from the archive, and the next
  archive is selected from archive + offspring.
- **Normalized distances.** The two feature-selection objectives live on
  different scales (error in %, subset size in number of features), so
  densities and truncation distances are computed on min-max normalized
  objectives by default. Set `normalize=False` to use raw distances, as
  PlatEMO does.

## Reference

E. Zitzler, M. Laumanns, L. Thiele. **SPEA2: Improving the Strength Pareto
Evolutionary Algorithm.** TIK-Report 103, ETH Zurich, 2001.
[DOI: 10.3929/ethz-a-004284029](https://doi.org/10.3929/ethz-a-004284029)
