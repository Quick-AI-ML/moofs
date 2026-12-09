# Research Workflow

The research API gives direct access to each algorithm and to its full
result. Use it to benchmark methods against each other.

## Define the problem

`FeatureSelectionProblem` scores a feature subset with the standard protocol
of the literature: 3-fold cross-validated error of a 3-nearest-neighbour
classifier, and the number of selected features.

```python
from moofs import FeatureSelectionProblem

problem = FeatureSelectionProblem(X_train, y_train)
```

## Run the algorithms

Every algorithm takes the same arguments and returns a `Result`:

```python
from moofs import FeatureSelectionProblem, MOFSRFGA, NSGA2

r1 = MOFSRFGA(FeatureSelectionProblem(X_train, y_train),
              pop_size=60, max_evals=5000, seed=0).run()
r2 = NSGA2(FeatureSelectionProblem(X_train, y_train),
           pop_size=60, max_evals=5000, seed=0).run()

r1.F         # objective values of the front: [error %, subset size]
r1.n_evals   # evaluations consumed
```

!!! note "Evaluation budget"
    `max_evals` counts objective-function evaluations (maxFEs), the standard
    budget unit of the MOFS literature. Evaluations are cached, and cache
    hits still count, so budgets remain comparable across algorithms.

## Compare the fronts

```python
from moofs import compare, plot_fronts

print(compare({"MOFS-RFGA": r1, "NSGA-II": r2}))
plot_fronts({"MOFS-RFGA": r1, "NSGA-II": r2}, reference=True)
```

`compare` merges the fronts into a reference front and reports IGD,
hypervolume, the number of subsets, the best error and the smallest subset
for each algorithm. The metrics follow the PlatEMO definitions, so values are
comparable with published tables.

## Next steps

- Read each method's page in [Algorithms](../algorithms/mofs_rfga.md).
- See every parameter in the [API reference](../api.md).
