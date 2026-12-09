# Quickstart

This page selects features on the breast cancer dataset shipped with
scikit-learn (569 samples, 30 features) using `MOFSSelector`, the
scikit-learn interface of moofs.

## Load the data

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

data = load_breast_cancer(as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.3, random_state=0)
```

## Select features

`MOFSSelector` runs the multi-objective search in `fit`, keeps the whole
Pareto front, and picks one subset from it for `transform`.

```python
from moofs import MOFSSelector, plot_selector

selector = MOFSSelector(algorithm="mofs-rfga", pop_size=60, max_evals=5000,
                        strategy="knee", random_state=0)
X_train_r = selector.fit_transform(X_train, y_train)
X_test_r = selector.transform(X_test)

print(selector.get_feature_names_out())
print(selector.pareto_front_)      # [error %, subset size] per solution
plot_selector(selector)            # front + highlighted choice
```

## Choose the subset

The `strategy` parameter picks the final subset from the front:

| `strategy` | Picks the subset with |
|---|---|
| `"knee"` (default) | the best normalized trade-off between error and size |
| `"min_error"` | the lowest error |
| `"min_features"` | the fewest features |

The whole front stays available in `selector.pareto_front_` and
`selector.pareto_masks_`, so you can also pick a subset yourself.

## Use it in a pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

pipe = Pipeline([
    ("fs", MOFSSelector(max_evals=5000, random_state=0)),
    ("clf", KNeighborsClassifier(n_neighbors=3)),
]).fit(X_train, y_train)

print(pipe.score(X_test, y_test))
```

## Next steps

- Compare several algorithms in the [Research Workflow](research_workflow.md).
- Follow a complete study in the [Tutorials](../tutorials/index.md).
