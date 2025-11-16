from __future__ import annotations
import itertools
from typing import Iterable, Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

# k-fold cross-validation
def _cv_score(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test:  np.ndarray,
    y_test:  np.ndarray,
    clf_kwargs: dict,
    k: int = 10,
    random_state: int = 32,
) -> tuple[float, float, float]:
    kf = KFold(n_splits=k, shuffle=True, random_state=random_state)
    val_scores = []

    for tr_idx, val_idx in kf.split(X_train):
        X_tr, X_val = X_train[tr_idx], X_train[val_idx]
        y_tr, y_val = y_train[tr_idx], y_train[val_idx]

        clf = RandomForestClassifier(**clf_kwargs)
        clf.fit(X_tr, y_tr)
        val_scores.append((clf.predict(X_val) == y_val).mean() * 100)

    # refit on FULL training data and evaluate once on the hold-out test set
    clf_final = RandomForestClassifier(**clf_kwargs)
    clf_final.fit(X_train, y_train)
    test_acc = (clf_final.predict(X_test) == y_test).mean() * 100

    return np.mean(val_scores), np.std(val_scores), test_acc

# Iterate over hyperparams
def grid_search_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test:  np.ndarray,
    y_test:  np.ndarray,
    grid: dict,
    k: int = 10,
    random_state: int = 32,
) -> pd.DataFrame:
    keys, vals = zip(*grid.items())
    rows = []
    for vcomb in itertools.product(*vals):
        kwargs = dict(zip(keys, vcomb))
        mean_val, std_val, test_acc = _cv_score(
            X_train, y_train, X_test, y_test, kwargs, k=k, random_state=random_state
        )
        rows.append({**kwargs, "val_acc": mean_val, "val_std": std_val, "test_acc": test_acc})
    return pd.DataFrame(rows)


# Visualizer
def plot_3D(
    df: pd.DataFrame,
    x: str,
    y: str,
    z: str,
    colour: str = "mean_acc",
    title: str | None = None,
    figsize: Tuple[int, int] = (10, 7),
):
    """
    Static 3-D scatter plot of hyper-parameters vs accuracy using matplotlib.
    """
    fig = plt.figure(figsize=figsize)
    ax  = fig.add_subplot(111, projection="3d")

    p = ax.scatter(
        df[x],
        df[y],
        df[z],
        c=df[colour],
        cmap="viridis",
        s=60,
        edgecolors="k",
        linewidths=0.3,
    )
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_zlabel(z)
    ax.set_title(title or f"{x} × {y} × {z} vs {colour}")
    fig.colorbar(p, ax=ax, shrink=0.6, label=colour)
    return fig