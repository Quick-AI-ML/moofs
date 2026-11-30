"""moofs — Multi-Objective Optimization for Feature Selection.

A reference library of multi-objective feature-selection algorithms with a
scikit-learn compatible API, Pareto-front visualization, and
PlatEMO-compatible quality indicators.

Algorithms: MOFS-RFGA (Xue, Zhu & Neri, 2023), NSGA-II (Deb et al., 2002),
NSGA-II/SDR (Tian et al., 2019), SPEA2 (Zitzler, Laumanns & Thiele, 2001) and SparseEA (Tian et al., 2019).

Quick start
-----------
>>> from moofs import MOFSSelector
>>> selector = MOFSSelector(algorithm="mofs-rfga", max_evals=2000,
...                         random_state=0)
>>> X_reduced = selector.fit_transform(X, y)

Research-style API
------------------
>>> from moofs import FeatureSelectionProblem, MOFSRFGA
>>> problem = FeatureSelectionProblem(X, y)
>>> result = MOFSRFGA(problem, pop_size=60, max_evals=2000, seed=0).run()
>>> result.F
"""

from .algorithms import ALGORITHMS, MOFSRFGA, NSGA2, NSGA2SDR, SPEA2, SparseEA
from .core import (
    Algorithm,
    FeatureSelectionProblem,
    Problem,
    Result,
    Solution,
)
from .filters import mutual_information, relieff
from .metrics import (
    compare,
    coverage,
    gd,
    hv,
    hv_raw,
    igd,
    merge_reference_front,
    nfs,
    spacing,
)
from .plotting import plot_fronts, plot_pareto_front, plot_selector
from .selection import MOFSSelector

__version__ = "0.2.0"

__all__ = [
    "MOFSSelector",
    "MOFSRFGA", "NSGA2", "NSGA2SDR", "SPEA2", "SparseEA", "ALGORITHMS",
    "Problem", "FeatureSelectionProblem", "Solution", "Algorithm", "Result",
    "relieff", "mutual_information",
    "igd", "gd", "hv", "hv_raw", "coverage", "nfs", "spacing",
    "merge_reference_front", "compare",
    "plot_pareto_front", "plot_fronts", "plot_selector",
    "__version__",
]
