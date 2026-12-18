"""Reproducible script for the Handwritten Digits tutorial.

Runs multi-objective feature selection on scikit-learn's handwritten digits
dataset (1797 samples, 64 pixels, 10 classes), visualizes which pixels of the
8 x 8 image are selected, compares all five moofs algorithms under the same
evaluation budget, and saves the tutorial figures to ``docs/assets/digits/``.

Usage
-----
From the repository root::

    python examples/digits_tutorial.py
"""

from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from moofs import (
    FeatureSelectionProblem,
    MOFSSelector,
    MOFSRFGA,
    NSGA2,
    NSGA2SDR,
    SPEA2,
    SparseEA,
    compare,
    plot_fronts,
    plot_selector,
)

ASSETS_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets" / "digits"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

POP_SIZE = 30
MAX_EVALS = 1000
SEED = 0


def evaluate_subset(X_train, y_train, X_test, y_test, mask):
    """Fit a 3-NN classifier on ``mask`` and return held-out accuracy (%)."""
    clf = KNeighborsClassifier(n_neighbors=3)
    clf.fit(X_train.iloc[:, mask], y_train)
    pred = clf.predict(X_test.iloc[:, mask])
    return accuracy_score(y_test, pred) * 100.0


def main():
    # --- 1. Load data and compute baseline ----------------------------------
    digits = load_digits(as_frame=True)
    X, y = digits.data / 16.0, digits.target  # scale 0..16 pixel intensities to [0, 1]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=SEED
    )
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    all_mask = np.ones(X.shape[1], dtype=bool)
    baseline_acc = evaluate_subset(X_train, y_train, X_test, y_test, all_mask)
    print(f"Dataset: {X.shape[0]} samples x {X.shape[1]} pixels (10 classes)")
    print(f"Split  : {len(X_train)} train / {len(X_test)} test")
    print(f"Baseline 3-NN (all 64 pixels): {baseline_acc:.2f}% test accuracy\n")

    # --- 2. Select pixels with MOFSSelector ---------------------------------
    t0 = time.perf_counter()
    selector = MOFSSelector(
        algorithm="mofs-rfga",
        pop_size=POP_SIZE,
        max_evals=MAX_EVALS,
        strategy="knee",
        random_state=SEED,
    )
    selector.fit(X_train, y_train)
    dt_sel = time.perf_counter() - t0

    print(
        f"MOFSSelector (mofs-rfga) finished in {dt_sel:.2f}s "
        f"({selector.n_evals_} evals, {len(selector.pareto_front_)} front solutions)"
    )

    # Inspect all three built-in selection strategies from the same front
    strategies = {}
    for strat in ("min_features", "knee", "min_error"):
        idx = MOFSSelector._pick(selector.pareto_front_, strat)
        mask = selector.pareto_masks_[idx].astype(bool)
        cv_err, n_pix = selector.pareto_front_[idx]
        test_acc = evaluate_subset(X_train, y_train, X_test, y_test, mask)
        strategies[strat] = (mask, float(cv_err), int(n_pix), test_acc)
        print(
            f"  strategy={strat:12s} | {int(n_pix):2d}/64 pixels "
            f"| CV error={cv_err:5.2f}% | test accuracy={test_acc:5.2f}%"
        )
    print()

    # Figure 1: Pareto front and selected knee point
    ax = plot_selector(selector)
    ax.set_title("MOFS-RFGA Pareto front on Handwritten Digits")
    ax.figure.savefig(
        ASSETS_DIR / "selector_front.png", dpi=150, bbox_inches="tight"
    )
    plt.close(ax.figure)

    # --- 3. Visualize which pixels matter on the 8 x 8 grid -----------------
    mean_img = X_train.to_numpy().mean(axis=0).reshape(8, 8)
    knee_mask = strategies["knee"][0]
    min_err_mask = strategies["min_error"][0]
    freq_map = selector.pareto_masks_.mean(axis=0).reshape(8, 8)

    # Figure 2: Selected pixel masks and front selection frequency
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))

    for ax_i, (title, mask) in zip(
        axes[:2],
        [
            (f"Knee subset ({int(knee_mask.sum())}/64 pixels)", knee_mask),
            (f"Min-error subset ({int(min_err_mask.sum())}/64 pixels)", min_err_mask),
        ],
    ):
        ax_i.imshow(mean_img, cmap="Greys", alpha=0.5)
        sel = mask.reshape(8, 8).astype(float)
        ax_i.imshow(
            np.ma.masked_where(sel == 0, sel),
            cmap="Purples",
            alpha=0.8,
            vmin=0.0,
            vmax=1.2,
        )
        # Draw subtle gridlines so individual pixels are easy to count
        ax_i.set_xticks(np.arange(-0.5, 8, 1), minor=True)
        ax_i.set_yticks(np.arange(-0.5, 8, 1), minor=True)
        ax_i.grid(which="minor", color="white", linewidth=0.8)
        ax_i.set_xticks([])
        ax_i.set_yticks([])
        ax_i.set_title(title, fontsize=10.5)

    im = axes[2].imshow(freq_map, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[2].set_xticks(np.arange(-0.5, 8, 1), minor=True)
    axes[2].set_yticks(np.arange(-0.5, 8, 1), minor=True)
    axes[2].grid(which="minor", color="white", linewidth=0.6, alpha=0.5)
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    axes[2].set_title("Selection frequency on front", fontsize=10.5)
    cbar = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    cbar.set_label("Fraction of front", fontsize=9)

    fig.tight_layout()
    fig.savefig(
        ASSETS_DIR / "selected_pixels.png", dpi=150, bbox_inches="tight"
    )
    plt.close(fig)

    # Figure 3: Concrete digits 0..9 with all 64 pixels vs selected knee pixels
    clf_knee = KNeighborsClassifier(n_neighbors=3).fit(
        X_train.iloc[:, knee_mask], y_train
    )
    fig, axes = plt.subplots(2, 10, figsize=(13, 3.0))
    for digit in range(10):
        sample_idx = int(np.flatnonzero(y_test.to_numpy() == digit)[0])
        img_full = X_test.iloc[sample_idx].to_numpy().reshape(8, 8)
        img_masked = np.where(knee_mask.reshape(8, 8), img_full, np.nan)
        pred = int(clf_knee.predict(X_test.iloc[[sample_idx], knee_mask])[0])

        axes[0, digit].imshow(img_full, cmap="Greys", vmin=0, vmax=1)
        axes[0, digit].set_title(f"{digit}", fontsize=10)
        axes[0, digit].set_xticks([])
        axes[0, digit].set_yticks([])

        axes[1, digit].set_facecolor("#F2F2F2")
        axes[1, digit].imshow(img_masked, cmap="Greys", vmin=0, vmax=1)
        color = "#0F6E56" if pred == digit else "#993C1D"
        axes[1, digit].set_xlabel(f"pred: {pred}", fontsize=8.5, color=color)
        axes[1, digit].set_xticks([])
        axes[1, digit].set_yticks([])

    axes[0, 0].set_ylabel("All 64 px", fontsize=9.5)
    axes[1, 0].set_ylabel(f"{int(knee_mask.sum())} px (knee)", fontsize=9.5)
    fig.suptitle(
        f"Test digits seen through all 64 pixels vs. the {int(knee_mask.sum())} selected pixels",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(
        ASSETS_DIR / "masked_digits.png", dpi=150, bbox_inches="tight"
    )
    plt.close(fig)

    # --- 4. Compare all five algorithms under the same budget ---------------
    algo_classes = {
        "MOFS-RFGA": MOFSRFGA,
        "SparseEA": SparseEA,
        "NSGA-II": NSGA2,
        "NSGA-II/SDR": NSGA2SDR,
        "SPEA2": SPEA2,
    }
    results = {}
    timings = {}
    test_rows = []

    print("Benchmarking all five algorithms (pop_size=30, max_evals=1000):")
    for name, cls in algo_classes.items():
        problem = FeatureSelectionProblem(X_train, y_train, cache=True)
        t0 = time.perf_counter()
        res = cls(
            problem, pop_size=POP_SIZE, max_evals=MAX_EVALS, seed=SEED
        ).run()
        dt = time.perf_counter() - t0
        results[name] = res
        timings[name] = dt

        idx_k = MOFSSelector._pick(res.F, "knee")
        idx_e = MOFSSelector._pick(res.F, "min_error")
        mask_k = np.asarray(res.front[idx_k].x, dtype=bool)
        mask_e = np.asarray(res.front[idx_e].x, dtype=bool)

        acc_k = evaluate_subset(X_train, y_train, X_test, y_test, mask_k)
        acc_e = evaluate_subset(X_train, y_train, X_test, y_test, mask_e)
        test_rows.append({
            "algorithm": name,
            "knee_pixels": int(mask_k.sum()),
            "knee_test_%": round(acc_k, 2),
            "min_err_pixels": int(mask_e.sum()),
            "min_err_test_%": round(acc_e, 2),
            "time_s": round(dt, 2),
        })
        print(
            f"  {name:11s} | {dt:5.1f}s | knee: {int(mask_k.sum()):2d} px -> "
            f"{acc_k:5.2f}% | min_error: {int(mask_e.sum()):2d} px -> {acc_e:5.2f}%"
        )

    print("\nPlatEMO multi-objective metrics (sorted by IGD):")
    table = compare(results)
    table["time_s"] = table["algorithm"].map(timings).round(2)
    print(table.round(4).to_string(index=False))

    print("\nHeld-out test accuracy (540 unseen digits):")
    print(pd.DataFrame(test_rows).to_string(index=False))

    # Figure 4: Overlay of all five Pareto fronts + reference front
    ax2 = plot_fronts(results, reference=True)
    ax2.set_title("Pareto fronts on Handwritten Digits (1,000 evaluations)")
    ax2.figure.savefig(
        ASSETS_DIR / "algorithm_fronts.png", dpi=150, bbox_inches="tight"
    )
    plt.close(ax2.figure)

    # --- 5. Package in a scikit-learn Pipeline ------------------------------
    pipe = Pipeline([
        (
            "fs",
            MOFSSelector(
                algorithm="mofs-rfga",
                pop_size=POP_SIZE,
                max_evals=MAX_EVALS,
                strategy="min_error",
                random_state=SEED,
            ),
        ),
        ("clf", KNeighborsClassifier(n_neighbors=3)),
    ])
    pipe.fit(X_train, y_train)
    pipe_acc = pipe.score(X_test, y_test) * 100.0
    n_selected = int(pipe.named_steps["fs"].support_.sum())
    print(
        f"\nPipeline (strategy='min_error'): {n_selected}/64 pixels -> "
        f"{pipe_acc:.2f}% test accuracy"
    )
    print(f"Saved figures to {ASSETS_DIR}")


if __name__ == "__main__":
    main()
