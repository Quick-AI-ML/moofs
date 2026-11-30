# NSGA-II/SDR : NSGA-II with the Strengthened Dominance Relation

NSGA-II/SDR keeps everything from [NSGA-II](nsga2.md) except the dominance
relation used to sort the population, which is replaced by the
**Strengthened Dominance Relation** (SDR). SDR balances convergence and
diversity better than Pareto dominance, which tends to let the population
concentrate on a small region of the front.

## How it works

Objectives are min-max normalized, and each solution gets a convergence
measure, the sum of its normalized objectives:

$$
\text{Con}(x) = \sum_{m=1}^{M} \bar f_m(x)
$$

Let $\theta_{xy}$ be the angle between the normalized objective vectors of
$x$ and $y$, and $\bar\theta$ an adaptive niche angle (here the mean, over the
population, of the angle from each solution to its nearest neighbour). Then
$x$ SDR-dominates $y$ if and only if

$$
\begin{cases}
\text{Con}(x) < \text{Con}(y) & \text{if } \theta_{xy} \le \bar\theta \\[4pt]
\text{Con}(x) \cdot \dfrac{\theta_{xy}}{\bar\theta} < \text{Con}(y) & \text{otherwise}
\end{cases}
$$

Inside a niche, only the best-converged solution is non-dominated; far apart
solutions are much harder to dominate, which protects diversity. The
population is then sorted into fronts under SDR and truncated by crowding
distance, as in NSGA-II.

## Usage

```python
from moofs import FeatureSelectionProblem, NSGA2SDR

problem = FeatureSelectionProblem(X, y)
result = NSGA2SDR(problem, pop_size=100, max_evals=300_000, seed=0).run()
```

The parameters are the same as for [NSGA-II](nsga2.md).

## Implementation notes

The adaptive niche angle $\bar\theta$ is estimated as the mean nearest-
neighbour angle in the current population. The final front returned by
`run()` is filtered with standard Pareto dominance, so results are directly
comparable with the other algorithms.

## Reference

Y. Tian, R. Cheng, X. Zhang, Y. Su, Y. Jin. **A Strengthened Dominance
Relation Considering Convergence and Diversity for Evolutionary Many-Objective
Optimization.** *IEEE Transactions on Evolutionary Computation*, 23(2),
331-345, 2019. [DOI: 10.1109/TEVC.2018.2866854](https://doi.org/10.1109/TEVC.2018.2866854)
