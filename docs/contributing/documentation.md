# Documentation

This documentation is built with [Zensical](https://zensical.org/docs/), a
modern static site generator from the team behind Material for MkDocs. The
pages are Markdown files in `docs/`, and the site configuration is
`mkdocs.yml` at the root of the repository.

## Installation

The documentation tools are an optional dependency group of moofs. From the
root of the repository, in your virtual environment:

```sh
pip install -e ".[docs]"
```

This installs Zensical and `mkdocstrings-python`, which generates the
[API reference](../api.md) from the docstrings.

!!! note "Prerequisites"
    You need the development install of moofs (see [Code](code.md)) so that
    the API reference can import the package.

## Preview

Start a local web server to preview the site as you write:

```sh
zensical serve
```

The site is served on [localhost:8000](http://localhost:8000). When you save a
Markdown file, the browser reloads the page automatically.

!!! warning "Preview only"
    The built-in web server is meant for previewing. It is not designed for
    production use.

## Build

Build the static site into the `site/` folder:

```sh
zensical build --clean
```

`--clean` removes the previous build first. The `site/` folder is ignored by
git.

## Structure

```
docs/
├── index.md              # Home
├── getting_started/      # Getting Started section
├── tutorials/            # Tutorials section, one page per tutorial
├── algorithms/           # one page per algorithm
├── contributing/         # this section
├── api.md                # API reference (generated)
├── assets/               # images and figures
└── javascripts/          # MathJax configuration
mkdocs.yml                # site configuration and navigation
```

Each top-level folder is a tab of the site. The pages of a tab appear in the
left sidebar, in the order given by the `nav` section of `mkdocs.yml`.

### Adding a page

1. Create the Markdown file in the right folder, for example
   `docs/tutorials/my_dataset.md`.
2. Add it to `nav` in `mkdocs.yml`:

    ```yaml
    nav:
      - Tutorials:
          - tutorials/index.md
          - Breast cancer: tutorials/breast_cancer.md
          - My dataset: tutorials/my_dataset.md
    ```

3. If the section has an overview page (`index.md`), add the new page to it.
4. Preview with `zensical serve` and check the links.

### Adding a tutorial

A tutorial should be reproducible: put the script that produces its numbers
and figures in `examples/`, link it at the top of the page, and save its
figures under `docs/assets/<tutorial-name>/`.

## Deployment

The site is deployed automatically by GitHub Actions
(`.github/workflows/docs.yml`) on every push to `main`: the workflow builds
the site with Zensical and publishes it to GitHub Pages at
[quick-ai-ml.github.io/moofs](https://quick-ai-ml.github.io/moofs/). There is
nothing to deploy by hand.
