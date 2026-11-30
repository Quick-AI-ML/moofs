"""NSGA-II/SDR (Tian et al., 2019) for feature selection.

Reference: Y. Tian, R. Cheng, X. Zhang, Y. Su, Y. Jin, "A Strengthened
Dominance Relation Considering Convergence and Diversity for Evolutionary
Many-Objective Optimization", IEEE Transactions on Evolutionary
Computation, 23(2), 331-345, 2019. https://doi.org/10.1109/TEVC.2018.2866854

NSGA-II/SDR is NSGA-II in which Pareto dominance is replaced by the
Strengthened Dominance Relation (SDR) during environmental selection. SDR
compares two solutions on a convergence measure (sum of normalized
objectives), and only lets a solution dominate another one inside an
adaptive niche angle, which keeps the population both converged and spread.
Mating selection and variation operators are those of NSGA-II.
"""

from ..core.dominance import crowding_distance, sdr_sort
from .nsga2 import NSGA2


class NSGA2SDR(NSGA2):
    """NSGA-II with the Strengthened Dominance Relation (SDR).

    Same parameters as :class:`moofs.NSGA2`.
    """

    name = "NSGA-II/SDR"

    def _sort_population(self, population):
        fronts = sdr_sort(population)
        survivors = []
        for front in fronts:
            crowding_distance(front)
            if len(survivors) + len(front) <= self.pop_size:
                survivors.extend(front)
            else:
                front = sorted(front, key=lambda s: s.crowding, reverse=True)
                survivors.extend(front[: self.pop_size - len(survivors)])
                break
        return survivors
