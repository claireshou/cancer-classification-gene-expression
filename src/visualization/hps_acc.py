from __future__ import annotations
import itertools
from typing import Tuple, Sequence, Optional, Dict, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
from matplotlib.path import Path
import matplotlib.patches as patches

# Cross validation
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

    clf_final = RandomForestClassifier(**clf_kwargs)
    clf_final.fit(X_train, y_train)
    test_acc = (clf_final.predict(X_test) == y_test).mean() * 100
    return np.mean(val_scores), np.std(val_scores), test_acc

# Exhaustive grid search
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

# 3D Heatmap
def plot_3D(
    df: pd.DataFrame,
    x: str,
    y: str,
    z: str,
    colour: str = "mean_acc",
    title: str | None = None,
    figsize: Tuple[int, int] = (10, 7),
):
    fig = plt.figure(figsize=figsize)
    ax  = fig.add_subplot(111, projection="3d")
    p = ax.scatter(
        df[x], df[y], df[z], c=df[colour], cmap="plasma",
        s=60, edgecolors="k", linewidths=0.3,
    )
    ax.set_xlabel(x); ax.set_ylabel(y); ax.set_zlabel(z)
    ax.set_title(title or f"{x} × {y} × {z} vs {colour}")
    fig.colorbar(p, ax=ax, shrink=0.6, label=colour)
    return fig

# Parallel Coordinates
def plot_parallel(
    data: pd.DataFrame | np.ndarray,
    cols: Optional[Sequence[str] | Sequence[int]] = None,
    metric: str = "val_acc",
    lw: float = 0.4,
    alpha: float = 0.8,
    noise_amt: float = 0.075,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
    smooth: bool = True,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Parallel-coordinates plot with red→blue gradient and *every* line visible.
    A white halo is drawn behind each coloured stroke to separate overlaps.
    """
    # Data management
    if isinstance(data, pd.DataFrame):
        if cols is None:
            cols = data.columns.to_list()
        y = data[cols].to_numpy()
        acc = data[metric].to_numpy()
    else:
        y = np.asarray(data, dtype=float)
        if cols is not None:
            y = y[:, cols]
        acc = np.asarray(metric)

    _, n_dim = y.shape
    if n_dim < 2:
        raise ValueError("Need at least two dimensions to plot.")

    # Scaling
    y_mins = y.min(axis=0)
    y_maxs = y.max(axis=0)
    y_ranges = y_maxs - y_mins
    y_mins -= 0.05 * y_ranges
    y_maxs += 0.05 * y_ranges
    y_ranges = y_maxs - y_mins

    z = np.zeros_like(y)
    z[:, 0] = y[:, 0]
    z[:, 1:] = (y[:, 1:] - y_mins[1:]) / y_ranges[1:] * y_ranges[0] + y_mins[0]

    # Figure
    if ax is None:
        _, host = plt.subplots(figsize=figsize)
    else:
        host = ax

    axes = [host] + [host.twinx() for _ in range(n_dim - 1)]
    for i, ax_ in enumerate(axes):
        ax_.set_ylim(y_mins[i], y_maxs[i])
        ax_.spines['top'].set_visible(False)
        ax_.spines['bottom'].set_visible(False)
        if ax_ != host:
            ax_.spines['left'].set_visible(False)
            ax_.yaxis.set_ticks_position('right')
            ax_.spines["right"].set_position(("axes", i / (n_dim - 1)))

    host.set_xlim(0, n_dim - 1)
    host.set_xticks(range(n_dim))
    host.set_xticklabels(cols if isinstance(cols, (list, tuple)) else [f"dim{i}" for i in range(n_dim)])
    host.tick_params(axis='x', which='major', pad=7)
    host.spines['right'].set_visible(False)
    host.xaxis.tick_top()
    if title:
        host.set_title(title, fontsize=14)

    # Colour Mapping
    norm = plt.Normalize(acc.min(), acc.max())
    cmap = plt.get_cmap("plasma")
    colours = cmap(norm(acc))

    # Draw lines
    rng = np.random.default_rng(42)    # reproducible tiny jitter
    for row, colour in zip(z, colours):
        # tiny vertical & horizontal noise so identical curves separate
        jit = rng.normal(0, noise_amt, size=row.shape)
        jit[0] = 0
        row = row + jit

        # horizontal micro-shift
        x_base = np.linspace(0, n_dim - 1, n_dim * 3 - 2, endpoint=True) if smooth else np.arange(n_dim)
        x_noise = x_base + rng.normal(0, 0.01, size=x_base.shape)

        if smooth:
            verts = list(zip(x_noise, np.repeat(row, 3)[1:-1]))
            codes = [Path.MOVETO] + [Path.CURVE4] * (len(verts) - 1)
            path = Path(verts, codes)

            # white outline
            # host.add_patch(
            #     patches.PathPatch(path, facecolor='none', lw=lw * 3,
            #                       edgecolor='white', alpha=0.5)
            # )
            # coloured line
            host.add_patch(
                patches.PathPatch(path, facecolor='none', lw=lw,
                                  edgecolor=colour, alpha=alpha)
            )
        else:
            # white outline
            # host.plot(x_noise, row, color='white', lw=lw * 3, alpha=0.6)
            # coloured line
            host.plot(x_noise, row, color=colour, lw=lw, alpha=alpha)

    return host