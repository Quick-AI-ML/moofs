# Installation

moofs is published as a [Python package](https://pypi.org/project/moofs/).
We recommend installing it in a Python _virtual environment_, with `pip` or
with `uv`. Both options install all required dependencies automatically.

## Requirements

| Requirement | Version |
|---|---|
| Python | 3.10 or later (tested on 3.10 to 3.14) |
| NumPy | 1.21 or later |
| pandas | 1.3 or later |
| scikit-learn | 1.0 or later |
| Matplotlib | 3.5 or later |

## Install with pip { data-toc-label="with pip" }

=== ":material-apple: macOS"

    Open a terminal, create a virtual environment, then install moofs into it:

    ```sh
    python3 -m venv .venv
    source .venv/bin/activate
    pip install moofs
    ```

=== ":fontawesome-brands-windows: Windows"

    Open a Command Prompt, create a virtual environment, then install moofs
    into it:

    ```
    python -m venv .venv
    .venv\Scripts\activate
    pip install moofs
    ```

=== ":material-linux: Linux"

    Open a terminal, create a virtual environment, then install moofs into it:

    ```sh
    python3 -m venv .venv
    source .venv/bin/activate
    pip install moofs
    ```

## Install with uv { data-toc-label="with uv" }

If your project is managed with [`uv`](https://docs.astral.sh/uv/), add moofs
as a dependency:

```sh
uv add moofs
```

## Check the installation

```python
import moofs

print(moofs.__version__)
print(sorted(moofs.ALGORITHMS))
# ['mofs-rfga', 'nsga2', 'nsga2-sdr', 'sparseea', 'spea2']
```

## Development install

To work on moofs itself, clone the repository and install it in editable
mode with the test dependencies:

```sh
git clone https://github.com/Quick-AI-ML/moofs.git
cd moofs
pip install -e ".[dev]"
pytest
```

See [Contributing](../contributing/index.md) for the rest of the development
workflow.
