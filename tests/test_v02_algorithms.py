"""Tests for the algorithms added in v0.2: SPEA2 and SparseEA."""

import numpy as np
import pandas as pd
import pytest

from moofs import ALGORITHMS, SPEA2, FeatureSelectionProblem, MOFSSelector, SparseEA
from moofs.algorithms.spea2 import _truncate, spea2_fitness, spea2_selection
from moofs.core.solution import Solution


@pytest.fixture(scope="module")
def toy_data():
    rng = np.random.RandomState(0)
    n, d = 80, 10
    X = pd.DataFrame(rng.rand(n, d), columns=[f"f{i}" for i in range(d)])
    y = pd.Series(((X["f0"] + X["f1"] + 0.3 * X["f2"]) > 1.15).astype(int))
    return X, y


@pytest.fixture(scope="module")
def sparse_data():
    """40 features, only the first 2 are informative."""
    rng = np.random.RandomState(1)
    n, d = 120, 40
    X = pd.DataFrame(rng.rand(n, d), columns=[f"f{i}" for i in range(d)])
    y = pd.Series((X["f0"] + X["f1"] > 1.0).astype(int))
    return X, y


# -- SPEA2 ------------------------------------------------------------------

def test_spea2_raw_fitness_by_hand():
    # a dominates b and c; b dominates c; d is incomparable with everyone.
    F = np.array([[1.0, 1.0],   # a
                  [2.0, 2.0],   # b
                  [3.0, 3.0],   # c
                  [0.0, 5.0]])  # d
    fit = spea2_fitness(F)
    raw = np.floor(fit)
    # S(a)=2, S(b)=1, S(c)=0, S(d)=0 -> R(a)=0, R(b)=S(a)=2, R(c)=S(a)+S(b)=3, R(d)=0
    assert raw.tolist() == [0, 2, 3, 0]
    # density term is strictly in (0, 0.5]
    dens = fit - raw
    assert np.all((dens > 0) & (dens <= 0.5))


def test_spea2_nondominated_have_fitness_below_one():
    rng = np.random.default_rng(0)
    F = rng.random((30, 2))
    fit = spea2_fitness(F)
    from moofs.core.dominance import dominates
    for i in range(len(F)):
        is_nd = not any(dominates(F[j], F[i]) for j in range(len(F)) if j != i)
        assert (fit[i] < 1) == is_nd


def test_spea2_truncation_keeps_extremes_and_removes_crowded():
    # Points on a line; (0.50, 0.50) and (0.51, 0.49) are a crowded pair.
    F = np.array([[0.0, 1.0], [0.25, 0.75], [0.50, 0.50],
                  [0.51, 0.49], [0.75, 0.25], [1.0, 0.0]])
    kept = set(_truncate(F, 5).tolist())
    assert {0, 5} <= kept                 # boundary solutions survive
    assert len(kept & {2, 3}) == 1        # one of the crowded pair is dropped


def test_spea2_selection_fills_with_dominated():
    pop = [Solution(np.array([1]), F) for F in
           ([1.0, 1.0], [2.0, 2.0], [3.0, 3.0])]
    out = spea2_selection(pop, 2)
    assert [s.F.tolist() for s in out] == [[1.0, 1.0], [2.0, 2.0]]
    assert out[0].attrs["fitness"] < 1 <= out[1].attrs["fitness"]


def test_spea2_reproducible_and_budget(toy_data):
    X, y = toy_data
    fronts = []
    for _ in range(2):
        problem = FeatureSelectionProblem(X, y)
        res = SPEA2(problem, pop_size=10, max_evals=70, seed=3).run()
        assert res.n_evals <= 70
        fronts.append(np.sort(res.F, axis=0))
    assert np.allclose(*fronts)


def test_spea2_bad_crossover(toy_data):
    with pytest.raises(ValueError):
        SPEA2(FeatureSelectionProblem(*toy_data), crossover="nope")


# -- SparseEA ---------------------------------------------------------------

def test_sparseea_scores_consume_n_var_evals(toy_data):
    X, y = toy_data
    problem = FeatureSelectionProblem(X, y)
    algo = SparseEA(problem, pop_size=10, max_evals=20, seed=0)
    res = algo.run()
    # 10 single-feature evaluations + 10 initial solutions
    assert res.n_evals == 20
    assert algo.scores.shape == (10,)
    # informative features f0/f1 get better (lower) scores than the noise
    assert algo.scores[[0, 1]].mean() < algo.scores[3:].mean()


def test_sparseea_budget_too_small(toy_data):
    with pytest.raises(ValueError, match="n_var"):
        SparseEA(FeatureSelectionProblem(*toy_data), pop_size=10,
                 max_evals=15).run()


def test_sparseea_precomputed_scores_skip_scoring(toy_data):
    X, y = toy_data
    problem = FeatureSelectionProblem(X, y)
    algo = SparseEA(problem, pop_size=10, max_evals=10, seed=0,
                    scores=np.arange(10))
    assert algo.run().n_evals == 10
    with pytest.raises(ValueError):
        SparseEA(problem, scores=np.arange(3))


def test_sparseea_variation_moves_one_gene_per_step():
    problem = FeatureSelectionProblem(
        pd.DataFrame(np.zeros((6, 8))), pd.Series([0, 1] * 3))
    algo = SparseEA(problem, scores=np.arange(8), seed=0)
    p = np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    q = np.array([0, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    for _ in range(50):
        child = algo._variation(p, q)
        # crossover + mutation change at most two genes relative to p
        assert np.sum(child != p) <= 2
        assert child.sum() >= 1


def test_sparseea_population_has_no_duplicates(toy_data):
    X, y = toy_data
    res = SparseEA(FeatureSelectionProblem(X, y), pop_size=10, max_evals=80,
                   seed=0).run()
    masks = {s.x.tobytes() for s in res.population}
    assert len(masks) == len(res.population)


def test_sparseea_finds_sparse_informative_subset(sparse_data):
    X, y = sparse_data
    res = SparseEA(FeatureSelectionProblem(X, y), pop_size=20, max_evals=400,
                   seed=0).run()
    best = res.front[int(np.argmin(res.F[:, 0]))]
    assert best.x.sum() <= 6
    assert best.x[0] == 1 and best.x[1] == 1


# -- integration ------------------------------------------------------------

def test_registry_contains_v02_algorithms():
    assert {"spea2", "sparseea", "nsga2-sdr"} <= set(ALGORITHMS)


@pytest.mark.parametrize("name", ["spea2", "sparseea", "nsga2-sdr"])
def test_selector_with_new_algorithms(name, toy_data):
    X, y = toy_data
    sel = MOFSSelector(algorithm=name, pop_size=10, max_evals=80,
                       random_state=0).fit(X, y)
    assert sel.support_.sum() >= 1
    assert sel.pareto_front_.shape[1] == 2


# -- NSGA-II/SDR ------------------------------------------------------------

def test_nsga2_sdr_runs(toy_data):
    from moofs import NSGA2SDR
    X, y = toy_data
    r_sdr = NSGA2SDR(FeatureSelectionProblem(X, y), pop_size=10, max_evals=80,
                     seed=0).run()
    assert r_sdr.algorithm == "NSGA-II/SDR"
    assert len(r_sdr.population) == 10 and r_sdr.n_evals <= 80


def test_nsga2_sdr_selection_keeps_pop_size(toy_data):
    from moofs import NSGA2SDR
    X, y = toy_data
    algo = NSGA2SDR(FeatureSelectionProblem(X, y), pop_size=6, seed=1)
    pop = [algo.evaluate((np.random.default_rng(i).random(10) < .5).astype(int)
                         | np.eye(10, dtype=int)[i % 10]) for i in range(15)]
    out = algo._sort_population(pop)
    assert len(out) == 6
    assert all(s.rank >= 1 for s in out)
