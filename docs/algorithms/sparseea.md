# SparseEA : Evolutionary Algorithm for Large-Scale Sparse Problems

SparseEA is designed for problems whose best solutions are **sparse**: only
a small fraction of the decision variables are non-zero. This is exactly the
situation in feature selection on high-dimensional data (genomics, text,
spectra), where good subsets use a handful of features among hundreds or
thousands. Generic algorithms such as NSGA-II start from dense random masks
(about half of the features selected) and spend most of their budget
removing useless features; SparseEA starts sparse and stays sparse.

## How it works

**1. Feature scoring.** Before the search, SparseEA evaluates, for each
feature $d$, the solution that selects $d$ alone. The $D$ single-feature
solutions are sorted into non-dominated fronts, and the score of feature
$d$ is the front number of its solution (lower is better). This step costs
exactly $D$ evaluations of the budget.

**2. Sparse initialisation.** Each initial mask selects
$\lceil \text{rand} \cdot D \rceil$ features, each chosen by a binary
tournament on the scores, so good features are more likely to be picked.

**3. Score-guided variation.** Two parents $p$ and $q$ are selected by
binary tournament on (rank, crowding distance). The child starts as a copy of
$p$, then:

- *Crossover*, with probability 1/2: a feature selected in $p$ but not in
  $q$ is switched off, chosen by a tournament that favours the **worse**
  score; otherwise a feature selected in $q$ but not in $p$ is switched on,
  chosen by a tournament that favours the **better** score.
- *Mutation*, with probability 1/2: a selected feature is switched off
  (tournament favouring the worse score); otherwise an unselected feature is
  switched on (tournament favouring the better score).

Each child therefore differs from its first parent by at most two features,
which keeps the search local and sparse.

**4. Environmental selection.** Duplicate masks are removed, then standard
NSGA-II selection (non-dominated sorting, crowding distance) keeps N
solutions.

## Usage

```python
from moofs import FeatureSelectionProblem, SparseEA

problem = FeatureSelectionProblem(X, y)
result = SparseEA(problem, pop_size=100, max_evals=300_000, seed=0).run()
```

| Parameter | Default | Description |
|---|---|---|
| `pop_size` | 60 | Population size N |
| `max_evals` | 20000 | Budget in evaluations, including the D scoring evaluations |
| `scores` | `None` | Precomputed feature scores (lower = better); skips step 1 |

!!! note "Budget"
    Scoring the features consumes `n_features` evaluations, so `max_evals`
    must be at least `n_features + pop_size`. On very wide datasets, pass
    precomputed `scores` (for example a ranking from a filter method) to
    skip this step.

## Implementation notes

For binary feature selection the real-valued part of SparseEA's hybrid
encoding is fixed to ones, as in PlatEMO, so only the binary mask evolves.
Duplicates are detected on the decision vector (mask) rather than on the
objective vector.

## Reference

Y. Tian, X. Zhang, C. Wang, Y. Jin. **An Evolutionary Algorithm for
Large-Scale Sparse Multiobjective Optimization Problems.** *IEEE
Transactions on Evolutionary Computation*, 24(2), 380-393, 2020.
[DOI: 10.1109/TEVC.2019.2918140](https://doi.org/10.1109/TEVC.2019.2918140)
