"""Shared analysis functions for all studies and datasets."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def center_within(df: pd.DataFrame, cols: list[str], by: str | list[str]) -> pd.DataFrame:
    """Center `cols` within the groups defined by `by` (e.g. within each participant).

    Each value minus the mean of its group in that column. Missing values are skipped
    when computing the means and stay missing. Returns a data frame with `cols`,
    aligned with `df.index`.
    """
    return df[cols] - df.groupby(by)[cols].transform("mean")


# ---------------------------------------------------------------------------
# Description
# ---------------------------------------------------------------------------

def describe_ratings(df: pd.DataFrame, cols: list[str], floor: float = 1) -> pd.DataFrame:
    """Mean, SD, median and the percentage of ratings equal to `floor` (the lowest scale value)."""
    return pd.DataFrame({
        "mean": df[cols].mean(),
        "SD": df[cols].std(),
        "median": df[cols].median(),
        f"% = {floor:g}": (df[cols] == floor).mean() * 100,
    })


def plot_distributions(df: pd.DataFrame, cols: list[str], discrete: bool = False,
                       colors: dict | None = None, ncols: int = 4, bins: int = 48,
                       title: str | None = None):
    """One small plot per column, all with the same y axis (% of rows).

    discrete=True: a bar for each distinct value (e.g. a 1–7 rating scale);
    otherwise a histogram with `bins` bins. colors: {column: color}.
    """
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, col in zip(axes.flat, cols):
        color = colors.get(col) if colors else None
        values = df[col].dropna()
        if discrete:
            shares = values.value_counts(normalize=True).sort_index() * 100
            ax.bar(shares.index, shares.values, width=0.8, color=color)
            ax.set_xticks(shares.index)
        else:
            ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)), color=color)
        ax.set_title(col)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    for ax in axes.flat[len(cols):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of ratings")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_correlation_heatmaps(datasets: dict[str, pd.DataFrame], cols: list[str],
                              method: str = "spearman") -> dict[str, pd.DataFrame]:
    """Correlation matrices of `cols`, one heatmap per data set, side by side.

    datasets: {panel title: data frame}. Only the lower triangle is shown; the color scale
    is fixed to -1…1 so panels are comparable. Returns {panel title: correlation matrix}.
    """
    n = len(cols)
    fig, axes = plt.subplots(1, len(datasets), figsize=(0.6 * n * len(datasets) + 1.5, 0.55 * n + 1),
                             squeeze=False)
    corrs = {}
    for ax, (name, data) in zip(axes.flat, datasets.items()):
        corr = data[cols].corr(method=method)
        lower = corr.iloc[1:, :-1]  # without the diagonal: drop the empty first row and last column
        sns.heatmap(lower, mask=np.triu(np.ones_like(lower, dtype=bool), k=1), vmin=-1, vmax=1, center=0,
                    cmap="coolwarm", annot=True, fmt=".2f", annot_kws={"size": 7}, square=True,
                    cbar_kws={"shrink": 0.7}, ax=ax)
        ax.set_title(f"{name}: {method.capitalize()}")
        corrs[name] = corr
    fig.tight_layout()
    plt.show()
    return corrs
