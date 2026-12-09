# Code

## Development setup

```sh
git clone https://github.com/Quick-AI-ML/moofs.git
cd moofs
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The tests must pass before you start, and after every change.

## Repository layout

```
src/moofs/
├── algorithms/    # one module per algorithm
├── core/          # Problem, Solution, Algorithm, dominance, operators
├── filters.py     # ReliefF and mutual-information feature scores
├── metrics.py     # IGD, HV, coverage, compare
├── plotting.py    # Pareto-front plots
└── selection.py   # MOFSSelector (scikit-learn interface)
tests/             # pytest suite
docs/              # this documentation
```

## Adding an algorithm

1. Subclass `moofs.Algorithm` in `src/moofs/algorithms/<name>.py` and
   implement `_run()` returning `self._result(population)`.
2. Use the canonical parameters of the source paper as defaults, and cite
   the paper in the module docstring (authors, venue, year, DOI).
3. If the paper is ambiguous on any point, document the ambiguity and expose
   an explicit flag rather than silently choosing.
4. Register the class in `moofs.ALGORITHMS` and, if applicable, in
   `MOFSSelector`.
5. Add smoke tests in `tests/`: the run completes, the front is mutually
   non-dominated, and seeded runs are reproducible.
6. Add a documentation page under `docs/algorithms/` and list it in the `nav`
   of `mkdocs.yml` (see [Documentation](documentation.md#structure)).

## Pull requests

- One algorithm or fix per pull request.
- `pytest` must pass; keep new tests fast (a few seconds each at most).
- Follow the existing code style: PEP 8 and NumPy-style docstrings. The
  docstrings are rendered in the [API reference](../api.md).
- Add an entry to `CHANGELOG.md` under the next version.
