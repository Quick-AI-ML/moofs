---
title: Getting Started
---

# Getting Started with moofs

This section guides you through the essential steps to get moofs up and
running. Whether you want to reduce the features of a dataset inside a
scikit-learn pipeline or benchmark multi-objective algorithms for a paper,
these guides will help you install moofs, run your first search, and read
its results.

## What You'll Find Here

### [Installation](installation.md)

How to install moofs and check that it works:

- **[Requirements](installation.md#requirements)** - Supported Python versions and dependencies
- **[Install with pip](installation.md#install-with-pip)** - The recommended installation, in a virtual environment
- **[Install with uv](installation.md#install-with-uv)** - For projects managed with `uv`
- **[Development install](installation.md#development-install)** - Editable install from source, to contribute

### [Quickstart](quickstart.md)

Select features in a few lines with the scikit-learn interface:

- Fit `MOFSSelector` and transform your data
- Read the Pareto front and the chosen subset
- Choose the subset with the `strategy` parameter
- Use moofs inside a scikit-learn `Pipeline`

### [Research Workflow](research_workflow.md)

Run and compare algorithms with full control over the search:

- Define a `FeatureSelectionProblem`
- Run several algorithms with the same evaluation budget
- Compare their fronts with PlatEMO-compatible metrics
- Plot the fronts on one figure

## Quick Navigation

**New users should follow this path:**

1. Start with **[Installation](installation.md)** to install moofs
2. Follow the **[Quickstart](quickstart.md)** to select your first subset
3. Read the **[Algorithms](../algorithms/mofs_rfga.md)** pages to understand each method
4. Proceed to the **[Tutorials](../tutorials/index.md)** for complete, hands-on studies

**If you are benchmarking algorithms for research:**

1. Read the **[Research Workflow](research_workflow.md)** page
2. Check the evaluation protocol and metrics on the **[Home](../index.md#evaluation-protocol)** page
3. Use the **[API reference](../api.md)** for every parameter

## Prerequisites

Before you begin, you should have:

- Python 3.10 or later
- Basic familiarity with NumPy, pandas and scikit-learn
- A classification dataset as a pandas `DataFrame` (features) and `Series` (labels)

## Support

If you encounter issues during installation or use:

- Check the **[API reference](../api.md)** for the parameters of each function
- Search the [issues](https://github.com/Quick-AI-ML/moofs/issues) on GitHub
- Open a new [issue](https://github.com/Quick-AI-ML/moofs/issues/new) with a minimal example
