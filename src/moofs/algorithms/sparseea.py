"""SparseEA (Tian, Zhang, Wang & Jin, 2019) for feature selection.

Reference: Y. Tian, X. Zhang, C. Wang, Y. Jin, "An Evolutionary Algorithm
for Large-Scale Sparse Multiobjective Optimization Problems", IEEE
Transactions on Evolutionary Computation, 24(2), 380-393, 2020.
https://doi.org/10.1109/TEVC.2019.2918140

SparseEA is designed for problems whose Pareto-optimal solutions are sparse,
which is the typical situation in feature selection: good subsets use only a
small fraction of the available features. A solution is the element-wise
product ``dec * mask`` of a real vector and a binary mask. For feature
selection (binary decision variables) ``dec`` is fixed to ones, as in
PlatEMO, so only the mask evolves.

Algorithm
---------
1. **Variable scoring** (D evaluations). For every feature d, the solution
   that selects d alone is evaluated; the score of d is the non-dominated
   front number of that solution among the D single-feature solutions
   (lower = better). Precomputed scores can be supplied with ``scores`` to
   skip this step.
2. **Sparse initialisation.** Each initial mask selects ``ceil(rand * D)``
   features, each picked by a binary tournament on the scores.
3. **Score-guided variation** on two parents p and q (selected by binary
   tournament on non-domination rank and crowding distance). Crossover: with
   probability 1/2, a feature in ``p AND NOT q`` chosen by a tournament
   favouring the *worse* score is switched off; otherwise a feature in
   ``NOT p AND q`` chosen by a tournament favouring the *better* score is
   switched on. Mutation does the same on the child alone (switch off a
   selected feature, or switch on an unselected one).
4. **Environmental selection**: duplicates are removed, then NSGA-II
   selection (rank, then crowding distance) keeps N solutions.
"""

import numpy as np

from ..core.algorithm import Algorithm
from ..core.dominance import environmental_selection, fast_non_dominated_sort
from ..core.operators import binary_tournament, ensure_nonempty


def _score_tournament(candidates, scores, rng, prefer="low"):
    """Pick one index from ``candidates`` by binary tournament on ``scores``."""
    if len(candidates) == 1:
        return candidates[0]
    i, j = rng.choice(candidates, size=2, replace=False)
    if prefer == "low":
        return i if scores[i] <= scores[j] else j
    return i if scores[i] >= scores[j] else j


class SparseEA(Algorithm):
    """SparseEA for binary multi-objective feature selection.

    Parameters
    ----------
    scores : array-like of float, optional
        Feature scores where *lower is better* (e.g. a front number or a
        rank). If None, they are computed as in the paper, which consumes
        ``n_var`` evaluations of the budget.
    """

    name = "SparseEA"

    def __init__(self, problem, pop_size=60, max_evals=20000, scores=None,
                 seed=None, verbose=False):
        super().__init__(problem, pop_size, max_evals, seed, verbose)
        self.scores = None if scores is None else np.asarray(scores, float)
        if self.scores is not None and len(self.scores) != problem.n_var:
            raise ValueError("scores must have one value per feature")

    # -- step 1 -------------------------------------------------------------

    def _variable_scores(self):
        D = self.problem.n_var
        if self.max_evals < D + self.pop_size:
            raise ValueError(
                f"SparseEA needs at least n_var + pop_size = {D + self.pop_size}"
                f" evaluations to score the features (max_evals="
                f"{self.max_evals}); increase max_evals or pass `scores`.")
        singles = [self.evaluate(np.eye(D, dtype=int)[d]) for d in range(D)]
        fast_non_dominated_sort(singles)
        return np.array([s.rank for s in singles], dtype=float)

    # -- step 2 -------------------------------------------------------------

    def _initial_population(self):
        D = self.problem.n_var
        pop = []
        for _ in range(self.pop_size):
            if not self.budget_left():
                break
            x = np.zeros(D, dtype=int)
            n_on = int(np.ceil(self.rng.random() * D)) or 1
            all_idx = np.arange(D)
            for _ in range(n_on):
                x[_score_tournament(all_idx, self.scores, self.rng)] = 1
            pop.append(self.evaluate(ensure_nonempty(x, self.rng)))
        return pop

    # -- step 3 -------------------------------------------------------------

    def _variation(self, p, q):
        rng, sc = self.rng, self.scores
        child = p.copy()
        # Crossover
        if rng.random() < 0.5:
            cand = np.flatnonzero(p & ~q)
            if len(cand):
                child[_score_tournament(cand, sc, rng, prefer="high")] = 0
        else:
            cand = np.flatnonzero(~p & q)
            if len(cand):
                child[_score_tournament(cand, sc, rng, prefer="low")] = 1
        # Mutation
        if rng.random() < 0.5:
            cand = np.flatnonzero(child)
            if len(cand):
                child[_score_tournament(cand, sc, rng, prefer="high")] = 0
        else:
            cand = np.flatnonzero(~child)
            if len(cand):
                child[_score_tournament(cand, sc, rng, prefer="low")] = 1
        return ensure_nonempty(child.astype(int), rng)

    # -- step 4 -------------------------------------------------------------

    def _select(self, population):
        seen, unique = set(), []
        for s in population:
            key = s.x.tobytes()
            if key not in seen:
                seen.add(key)
                unique.append(s)
        return environmental_selection(unique, min(self.pop_size, len(unique)))

    def _run(self):
        if self.scores is None:
            # The single-feature solutions only serve to score the features;
            # as in the paper they do not enter the initial population.
            self.scores = self._variable_scores()
        pop = self._select(self._initial_population())
        gen = 0
        while self.budget_left() and len(pop) >= 2:
            offspring = []
            while len(offspring) < self.pop_size and self.budget_left():
                p = binary_tournament(pop, self.rng).x.astype(bool)
                q = binary_tournament(pop, self.rng).x.astype(bool)
                offspring.append(self.evaluate(self._variation(p, q)))
            pop = self._select(pop + offspring)
            gen += 1
            self.log(f"gen={gen} evals={self.n_evals}")
        return self._result(pop)

