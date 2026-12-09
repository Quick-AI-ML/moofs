# Writing Guide

A quick overview of what you can use in the Markdown pages of this
documentation. Each example shows the source, then the result. For the full
reference, see the [Zensical documentation](https://zensical.org/docs/authoring/markdown/).

## Page title

Every page starts with one first-level heading, which becomes its title.
The title shown in the sidebar comes from `nav` in `mkdocs.yml` when one is
given there.

```markdown
# SPEA2: Strength Pareto Evolutionary Algorithm 2
```

## Admonitions

> See the [documentation](https://zensical.org/docs/authoring/admonitions/).

```markdown
!!! note "Evaluation budget"
    `max_evals` counts objective-function evaluations.

!!! warning
    Results with another classifier are not comparable with published tables.
```

!!! note "Evaluation budget"
    `max_evals` counts objective-function evaluations.

!!! warning
    Results with another classifier are not comparable with published tables.

## Collapsible blocks

```markdown
??? info "Why 3-fold cross-validation?"
    It is the protocol of the reference papers.
```

??? info "Why 3-fold cross-validation?"
    It is the protocol of the reference papers.

## Code blocks

> See the [documentation](https://zensical.org/docs/authoring/code-blocks/).

Give the language after the opening fence to get syntax highlighting. Every
block gets a copy button.

````markdown
```python
from moofs import MOFSSelector
selector = MOFSSelector(algorithm="nsga2", random_state=0)
```
````

```python
from moofs import MOFSSelector
selector = MOFSSelector(algorithm="nsga2", random_state=0)
```

## Content tabs

> See the [documentation](https://zensical.org/docs/authoring/content-tabs/).

````markdown
=== "pip"

    ```sh
    pip install moofs
    ```

=== "uv"

    ```sh
    uv add moofs
    ```
````

=== "pip"

    ```sh
    pip install moofs
    ```

=== "uv"

    ```sh
    uv add moofs
    ```

## Math

Inline math goes between `$...$`, display math between `$$...$$`.

```markdown
The density term is $\frac{1}{\sigma_i^k + 2}$, so

$$
F(i) = R(i) + \frac{1}{\sigma_i^k + 2}
$$
```

The density term is $\frac{1}{\sigma_i^k + 2}$, so

$$
F(i) = R(i) + \frac{1}{\sigma_i^k + 2}
$$

## Tables

```markdown
| Parameter | Default | Description |
|---|---|---|
| `pop_size` | 60 | Population size N |
| `max_evals` | 20000 | Budget in evaluations |
```

| Parameter | Default | Description |
|---|---|---|
| `pop_size` | 60 | Population size N |
| `max_evals` | 20000 | Budget in evaluations |

## Images

Put images in `docs/assets/` and use a path relative to the page:

```markdown
![Pareto fronts of the five algorithms](../assets/tutorial/fronts.png)
```

## Links

Link to other pages with their relative path to the `.md` file, so that the
build can check them:

```markdown
See [NSGA-II](../algorithms/nsga2.md) and the [API reference](../api.md#moofs.selection.MOFSSelector).
```

## API reference

The [API reference](../api.md) is generated from the docstrings by
mkdocstrings. To document an object, write its import path after `:::`:

```markdown
::: moofs.selection.MOFSSelector
```

Docstrings use the [NumPy style](https://numpydoc.readthedocs.io/en/latest/format.html).
