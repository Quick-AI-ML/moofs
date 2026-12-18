# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project adheres to
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Handwritten digits tutorial (`docs/tutorials/digits.md`) with reproducible
  script (`examples/digits_tutorial.py`) and notebook
  (`examples/digits_tutorial.ipynb`).

### Fixed
- Seeded runs now give identical results across NumPy versions. Ties are
  broken with stable sorts (crowding distance, ReliefF neighbours, metrics
  and plots); NumPy's default sort orders ties differently in 1.x and 2.x.
  Seeded results can differ from those of 0.2.0.

## [0.2.0] - 2026-11-29

### Added
- SPEA2 (Zitzler, Laumanns & Thiele, 2001): strength/raw fitness, k-th
  nearest-neighbour density, iterative archive truncation that preserves
  boundary solutions. Distances use normalized objectives by default
  (`normalize=False` for raw distances as in PlatEMO).
- SparseEA (Tian et al., 2020) for sparse, high-dimensional feature
  selection: single-feature scoring, sparse initialisation, score-guided
  crossover and mutation, duplicate removal. Precomputed `scores` can skip
  the scoring step.
- NSGA-II/SDR (Tian et al., 2019): NSGA-II with the Strengthened Dominance
  Relation.
- `MOFSSelector(algorithm=...)` accepts `"spea2"`, `"sparseea"` and
  `"nsga2-sdr"`.
- Documentation pages for the three new algorithms.
- `CITATION.cff` and a BibTeX entry in the README.

### Changed
- Single algorithm registry (`moofs.algorithms.ALGORITHMS`) shared by the
  package and `MOFSSelector`.
- CI now tests Python 3.10 to 3.14.
- Python 3.9 (end of life since October 2025) is no longer supported;
  moofs now requires Python >= 3.10.
- Project URLs point to `github.com/Quick-AI-ML/moofs`.

### Planned
- MOEA/D, NSPSOFS, CMDPSOFS (completes the MOFS-RFGA comparison set).
- Dataset loaders for the 20 UCI benchmarks of the reference paper.
- Numerical validation campaign against published tables.

## [0.1.0] - 2026-08-01

### Added
- MOFS-RFGA (Xue, Zhu & Neri, 2023) with ReliefF-guided initialization,
  3-to-1 crossover and score-guided mutation. Documented `interpretation`
  flag ("figure" default / "pseudocode") for the paper's crossover ambiguity.
- NSGA-II (Deb et al., 2002) with binary encoding for feature selection.
- `MOFSSelector`: scikit-learn compatible selector (fit/transform,
  Pipeline-ready, knee / min_error / min_features strategies).
- `FeatureSelectionProblem`: KNN(k=3) + 3-fold CV protocol with evaluation
  caching.
- Built-in ReliefF filter (`moofs.relieff`).
- PlatEMO-compatible metrics: IGD, normalized HV, set coverage (weak
  dominance), NFS, spacing, reference-front construction, `compare()` table.
- Pareto-front visualization: `plot_pareto_front`, `plot_fronts`,
  `plot_selector`.

### Planned
- SparseEA, NSGA-II/SDR, SPEA2, MOEA/D, NSPSOFS, CMDPSOFS.
- Dataset loaders for the 20 UCI benchmarks of the reference paper.
- Numerical validation campaign against published tables.
