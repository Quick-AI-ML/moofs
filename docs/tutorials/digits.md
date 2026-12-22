# Handwritten digits: which pixels matter?

Each image in scikit-learn's handwritten digits dataset is an $8 \times 8$
grayscale grid — 64 pixel features representing 10 classes (`0` through `9`).
Because every feature corresponds to a physical location on the image, we can
run multi-objective feature selection with `moofs` and **draw** the selected
subset directly on the digits.

!!! info "Reproducible code"
    Every number and figure on this page is produced by
    [`examples/digits_tutorial.py`](https://github.com/Quick-AI-ML/moofs/blob/main/examples/digits_tutorial.py)
    and the interactive notebook
    [`examples/digits_tutorial.ipynb`](https://github.com/Quick-AI-ML/moofs/blob/main/examples/digits_tutorial.ipynb).

## 1. Load the data and compute a baseline

We load all 1,797 images, rescale pixel intensities from $[0, 16]$ to $[0, 1]$
(good practice for distance-based classifiers such as 3-NN), and keep a
stratified 30 % test set strictly untouched during feature selection.

```python
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

digits = load_digits(as_frame=True)
X, y = digits.data / 16.0, digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=0
)

baseline = KNeighborsClassifier(n_neighbors=3).fit(X_train, y_train)
print(f"Baseline (all 64 pixels): {baseline.score(X_test, y_test) * 100:.2f}%")
```

On the 540 held-out test digits, a 3-nearest-neighbour classifier using all
**64 pixels** reaches **98.52 %** accuracy.

## 2. Select pixels with `MOFSSelector`

[`MOFSSelector`](../api.md#moofs.selection.MOFSSelector) runs a
multi-objective search during `fit`, keeps the entire Pareto front, and picks
one subset according to `strategy`. Here we use
[MOFS-RFGA](../algorithms/mofs_rfga.md) with a modest budget of 1,000
evaluations so the script runs in about half a minute.

```python
from moofs import MOFSSelector, plot_selector

selector = MOFSSelector(
    algorithm="mofs-rfga",
    pop_size=30,
    max_evals=1000,
    strategy="knee",
    random_state=0,
)
selector.fit(X_train, y_train)
plot_selector(selector)
```

![MOFS-RFGA Pareto front on Handwritten Digits](../assets/digits/selector_front.png)

Because the full Pareto front stays accessible in `selector.pareto_front_` and
`selector.pareto_masks_`, you can inspect all three built-in selection
strategies without re-running the search:

| `strategy` | Pixels kept | CV error (%) | Held-out test accuracy (%) |
|---|---:|---:|---:|
| `"min_features"` | 1 / 64 (-98.4 %) | 79.16 | 17.96 |
| `"knee"` (default) | 7 / 64 (-89.1 %) | 14.48 | 85.00 |
| `"min_error"` | 26 / 64 (-59.4 %) | 1.83 | **98.70** |
| *Baseline (all pixels)* | *64 / 64* | *—* | *98.52* |

Two findings stand out immediately:

- **With only 7 pixels (`"knee"`),** a 3-NN classifier already recognizes
  **85.00 %** of unseen 10-class digits.
- **With 26 pixels (`"min_error"`),** test accuracy reaches **98.70 %** —
  slightly **beating** the 64-pixel baseline while dropping nearly 60 % of the
  image.

## 3. Which pixels actually matter?

Reshaping the boolean masks back to $8 \times 8$ reveals where the
discriminative information lives. We plot the `"knee"` mask (7 pixels), the
`"min_error"` mask (26 pixels), and the selection frequency of each pixel
across the entire Pareto front:

```python
import numpy as np
import matplotlib.pyplot as plt

mean_img = X_train.to_numpy().mean(axis=0).reshape(8, 8)
knee_mask = selector.support_
freq_map = selector.pareto_masks_.mean(axis=0).reshape(8, 8)
```

![Selected pixel masks and front selection frequency](../assets/digits/selected_pixels.png)

Every single selected pixel lies in the interior stroke region. The leftmost
and rightmost columns — almost always blank margin pixels — have a selection
frequency of **0.0** across the entire front.

To see what the classifier actually "sees" with only the 7 `"knee"` pixels, we
mask one test sample per digit (`0` through `9`) and display the 3-NN
predictions:

![Test digits seen through all 64 pixels vs. the 7 selected pixels](../assets/digits/masked_digits.png)

Nine of the ten digits are classified correctly from just 7 pixels. The single
error (`8` predicted as `0`) is visually intuitive: the horizontal center
stroke that distinguishes an `8` from a `0` falls outside those 7 pixels —
explaining why moving further right along the Pareto front (toward 20–26
pixels) closes the gap to 98.70 %.

## 4. Compare all five algorithms

Using the [Research Workflow](../getting_started/research_workflow.md), we run
all five built-in algorithms on the exact same `FeatureSelectionProblem`,
population size (`pop_size=30`), evaluation budget (`max_evals=1000`), and
seed (`seed=0`):

```python
from moofs import (
    FeatureSelectionProblem,
    MOFSRFGA,
    NSGA2,
    NSGA2SDR,
    SPEA2,
    SparseEA,
    compare,
    plot_fronts,
)

algos = {
    "MOFS-RFGA": MOFSRFGA,
    "SparseEA": SparseEA,
    "NSGA-II": NSGA2,
    "NSGA-II/SDR": NSGA2SDR,
    "SPEA2": SPEA2,
}

results = {
    name: cls(
        FeatureSelectionProblem(X_train, y_train, cache=True),
        pop_size=30,
        max_evals=1000,
        seed=0,
    ).run()
    for name, cls in algos.items()
}

print(compare(results))
plot_fronts(results, reference=True)
```

![Overlay of the five Pareto fronts on Handwritten Digits](../assets/digits/algorithm_fronts.png)

### PlatEMO multi-objective indicators

| Algorithm | IGD ↓ | HV ↑ | NFS | Best CV error (%) | Min size |
|---|---:|---:|---:|---:|---:|
| **MOFS-RFGA** | **0.3634** | **0.8478** | 22 | 1.83 | **1** |
| **SparseEA** | 1.3906 | 0.8363 | **24** | 1.75 | **1** |
| **SPEA2** | 7.5586 | 0.7363 | 19 | **1.67** | 8 |
| **NSGA-II/SDR** | 9.9599 | 0.6494 | 14 | 1.99 | 11 |
| **NSGA-II** | 11.2125 | 0.6179 | 18 | **1.67** | 13 |

### Held-out validation (540 unseen digits)

| Algorithm | `knee` pixels | `knee` test acc (%) | `min_error` pixels | `min_error` test acc (%) |
|---|---:|---:|---:|---:|
| **MOFS-RFGA** | 7 | 85.00 | **26** | **98.70** |
| **SparseEA** | 9 | 89.26 | 27 | 98.33 |
| **SPEA2** | 13 | 92.78 | 33 | 97.96 |
| **NSGA-II** | 17 | 92.96 | 33 | 97.59 |
| **NSGA-II/SDR** | 21 | **96.85** | 30 | 96.85 |

!!! note "Why MOFS-RFGA and SparseEA dominate the sparse region"
    [MOFS-RFGA](../algorithms/mofs_rfga.md) uses built-in ReliefF scores to
    guide initialization and variation without spending wrapper evaluations, and
    [SparseEA](../algorithms/sparseea.md) scores each pixel individually before
    searching sparse masks. Under a 1,000-evaluation budget, both reach fronts
    all the way down to 1 pixel, whereas the generic MOEAs
    ([NSGA-II](../algorithms/nsga2.md),
    [NSGA-II/SDR](../algorithms/nsga2_sdr.md), and
    [SPEA2](../algorithms/spea2.md)) never drop below 8–13 pixels.

??? info "Note on SparseEA's evaluation budget"
    `SparseEA` spends $D$ evaluations (64 on Digits) scoring individual
    features before evolving populations, so `max_evals` must satisfy
    `max_evals >= n_features + pop_size` unless precomputed `scores` are
    supplied.

## 5. Package it in a scikit-learn `Pipeline`

Once you know which algorithm and strategy fit your accuracy/compactness
budget, drop `MOFSSelector` straight into a `Pipeline`:

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from moofs import MOFSSelector

pipe = Pipeline([
    ("fs", MOFSSelector(algorithm="mofs-rfga", pop_size=30, max_evals=1000,
                        strategy="min_error", random_state=0)),
    ("clf", KNeighborsClassifier(n_neighbors=3)),
])
pipe.fit(X_train, y_train)
print(f"Held-out accuracy: {pipe.score(X_test, y_test) * 100:.2f}%")
```

This keeps 26 of the 64 pixels and achieves **98.70 %** held-out accuracy in
three lines of pipeline code.

## Next steps

- Inspect the full parameter list of [`MOFSSelector`](../api.md#moofs.selection.MOFSSelector)
  and [`FeatureSelectionProblem`](../api.md#moofs.core.problem.FeatureSelectionProblem).
- Learn how each search method works under [Algorithms](../algorithms/mofs_rfga.md).
- Run the interactive version in
  [`examples/digits_tutorial.ipynb`](https://github.com/Quick-AI-ML/moofs/blob/main/examples/digits_tutorial.ipynb).
