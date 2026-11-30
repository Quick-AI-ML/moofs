"""SPEA2 (Zitzler, Laumanns & Thiele, 2001) with binary encoding for
feature selection.

Reference: E. Zitzler, M. Laumanns, L. Thiele, "SPEA2: Improving the
Strength Pareto Evolutionary Algorithm", TIK-Report 103, ETH Zurich, 2001.
https://doi.org/10.3929/ethz-a-004284029

Implementation notes
--------------------
Follows the PlatEMO formulation, in which the archive and the population
are merged: each generation, N offspring are bred from the archive by binary
tournament on SPEA2 fitness, and the archive of the next generation is
selected from (archive + offspring) by SPEA2 environmental selection.

- Fitness ``F(i) = R(i) + D(i)``: the raw fitness ``R(i)`` sums the strength
  ``S(j)`` (number of solutions ``j`` dominates) over all ``j`` dominating
  ``i``; the density ``D(i) = 1 / (sigma_k + 2)`` uses the distance to the
  k-th nearest neighbour in objective space, with ``k = floor(sqrt(2N))``.
  Non-dominated solutions are exactly those with ``F < 1``.
- Truncation: when there are more than N non-dominated solutions, the one
  with the smallest distance to its nearest neighbour is removed iteratively
  (ties broken on the 2nd, 3rd... nearest distance), which preserves the
  boundary solutions.
- Distances are computed on min-max normalized objectives, because the two
  feature-selection objectives (error in % and subset size) are not on the
  same scale. Pass ``normalize=False`` for raw distances as in PlatEMO.

Default variation operators match the NSGA-II baseline (single-point
crossover with Pc = 0.9, bit-flip mutation with Pm = 1/D) so that the two
algorithms differ only in their selection scheme.
"""

import numpy as np

from ..core.algorithm import Algorithm
from ..core.operators import (
    binary_tournament,
    bitflip_mutation,
    ensure_nonempty,
    single_point_crossover,
    uniform_crossover,
)
from ..core.solution import population_F


def _dominance_matrix(F):
    """``dom[i, j]`` is True iff solution i Pareto-dominates solution j."""
    le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
    return le & lt


def _normalize(F):
    fmin = F.min(axis=0)
    span = F.max(axis=0) - fmin
    span[span == 0] = 1.0
    return (F - fmin) / span


def _pairwise_distances(F):
    diff = F[:, None, :] - F[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))


def spea2_fitness(F, normalize=True):
    """SPEA2 fitness ``R + D`` of an objective matrix (smaller is better).

    Parameters
    ----------
    F : ndarray of shape (n, n_obj)
    normalize : bool, default=True
        Min-max normalize objectives before computing densities.

    Returns
    -------
    ndarray of shape (n,)
    """
    F = np.asarray(F, dtype=float)
    n = len(F)
    dom = _dominance_matrix(F)
    strength = dom.sum(axis=1)
    raw = (dom * strength[:, None]).sum(axis=0)

    dist = _pairwise_distances(_normalize(F) if normalize else F)
    np.fill_diagonal(dist, np.inf)
    dist.sort(axis=1)
    k = int(np.floor(np.sqrt(n)))
    k = min(max(k, 1), n - 1) if n > 1 else 0
    sigma_k = dist[:, k - 1] if n > 1 else np.zeros(n)
    density = 1.0 / (sigma_k + 2.0)
    return raw + density


def _truncate(F, n_keep, normalize=True):
    """Indices kept by SPEA2's iterative nearest-neighbour truncation."""
    keep = np.ones(len(F), dtype=bool)
    dist = _pairwise_distances(_normalize(F) if normalize else F)
    np.fill_diagonal(dist, np.inf)
    while keep.sum() > n_keep:
        idx = np.flatnonzero(keep)
        sub = np.sort(dist[np.ix_(idx, idx)], axis=1)
        # Lexicographic minimum over the sorted neighbour distances.
        order = np.lexsort(sub.T[::-1])
        keep[idx[order[0]]] = False
    return np.flatnonzero(keep)


def spea2_selection(population, n_survive, normalize=True):
    """SPEA2 environmental selection.

    Assigns ``attrs["fitness"]`` to the survivors and returns them.
    """
    F = population_F(population)
    fit = spea2_fitness(F, normalize=normalize)
    nd = np.flatnonzero(fit < 1)
    if len(nd) <= n_survive:
        chosen = np.argsort(fit, kind="stable")[:n_survive]
    else:
        chosen = nd[_truncate(F[nd], n_survive, normalize=normalize)]
    survivors = [population[i] for i in chosen]
    for s, f in zip(survivors, fit[chosen]):
        s.attrs["fitness"] = float(f)
        s.rank = 1 if f < 1 else 2
    return survivors


class SPEA2(Algorithm):
    """SPEA2 for binary multi-objective feature selection.

    Parameters
    ----------
    pc : float, default=0.9
        Crossover probability.
    pm : float, optional
        Per-gene mutation probability; defaults to 1/D.
    crossover : {"single_point", "uniform"}, default="single_point"
    normalize : bool, default=True
        Normalize objectives before computing densities and truncation
        distances (see module notes).
    """

    name = "SPEA2"

    def __init__(self, problem, pop_size=60, max_evals=20000, pc=0.9, pm=None,
                 crossover="single_point", normalize=True, seed=None,
                 verbose=False):
        super().__init__(problem, pop_size, max_evals, seed, verbose)
        if crossover not in ("single_point", "uniform"):
            raise ValueError("crossover must be 'single_point' or 'uniform'")
        self.pc = pc
        self.pm = pm if pm is not None else 1.0 / problem.n_var
        self.normalize = normalize
        self._crossover = (uniform_crossover if crossover == "uniform"
                           else single_point_crossover)

    def _initial_population(self):
        pop = []
        for _ in range(self.pop_size):
            if not self.budget_left():
                break
            x = (self.rng.random(self.problem.n_var) < 0.5).astype(int)
            x = ensure_nonempty(x, self.rng)
            pop.append(self.evaluate(x))
        return pop

    def _run(self):
        archive = spea2_selection(self._initial_population(), self.pop_size,
                                  self.normalize)
        key = lambda s: s.attrs["fitness"]
        gen = 0
        while self.budget_left() and len(archive) >= 2:
            offspring = []
            while len(offspring) < self.pop_size and self.budget_left():
                p1 = binary_tournament(archive, self.rng, key=key)
                p2 = binary_tournament(archive, self.rng, key=key)
                c1, c2 = self._crossover(p1.x, p2.x, self.rng, pc=self.pc)
                for c in (c1, c2):
                    if len(offspring) >= self.pop_size or not self.budget_left():
                        break
                    c = bitflip_mutation(c, self.rng, pm=self.pm)
                    c = ensure_nonempty(c, self.rng)
                    offspring.append(self.evaluate(c))
            archive = spea2_selection(archive + offspring, self.pop_size,
                                      self.normalize)
            gen += 1
            self.log(f"gen={gen} evals={self.n_evals}")
        return self._result(archive)
