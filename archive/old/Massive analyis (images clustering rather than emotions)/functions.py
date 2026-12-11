"""
Functions for analyzing emotion ratings of images (used in the analysis notebooks).

- data description:     describe_cols, describe_data, describe_missing, get_image_family
- duplicate images:     find_duplicate_images, deduplicate_images
- family-based split:   image_groups (groups of dependent images - the sampling unit)
- scaling:              normalize_data
- plots:                plot_distributions, plot_correlation
- correlations:         find_correlations
- image preview:        parameter images=<image folder> in PCA / UMAP / t-SNE plots
                        (plot_pca_2d, plot_pca_3d, plot_embedding, plot_embedding_pairs,
                        plot_gmm_membership, plot_assignment_instability)
- PCA:                  run_pca, plot_eigenvalues, plot_pca_2d, plot_pca_3d
- UMAP / t-SNE:         run_embedding, plot_embedding
- clustering tendency:  run_vat, plot_vat_ivat, null_comparison, plot_null_comparison,
                        summarize_null_comparison
- cluster colors:       cluster_color, cluster_colors, align_labels
- clustering:           run_clustering, cluster_grid, plot_cluster_metrics, gmm_bic,
                        compare_clusterings, cluster_crosstab, plot_cluster_profiles
- parameter choice:     plot_k_diagnostics, plot_clustree, plot_dendrograms, plot_k_distance,
                        plot_optics_reachability, plot_hdbscan_condensed_tree
- selection rules:      prediction_strength, cluster_sweep, select_k, plot_k_selection,
                        select_density, decide, show_sweep, k_distance_knee, plot_param_slider
- partition agreement:  partition_agreement, plot_agreement_matrices, plot_partition_agreement
- structure & quality:  embed_2d, plot_embedding_pairs, plot_silhouettes, plot_gmm_membership,
                        plot_distance_heatmaps
- partition comparison: plot_contingency, plot_alluvial, plot_cluster_sizes
- profiling:            profile_table, cluster_vs_rest, plot_top_features,
                        plot_cluster_fingerprints, plot_heldout_profiles, cluster_tests
- stability/consensus:  bootstrap_stability, seed_stability, cluster_stability, plot_stability,
                        plot_cluster_stability_bars, coassociation, consensus_clustering,
                        plot_coassociation, core_structure, assignment_instability,
                        image_stability, emotion_stability, plot_assignment_instability
- bipolar dimensions:   check_bipolarity, make_bipolar, plot_pole_pairs, plot_dims
"""
import hashlib
import html
import io
import json
import re
import threading
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from string import Template
from types import SimpleNamespace
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly
import plotly.express as px
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs_version
from plotly.subplots import make_subplots
from IPython.display import HTML, display
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, OPTICS, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (silhouette_score, silhouette_samples, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score, adjusted_mutual_info_score)

SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
CORR_NAMES = {"spearman": "Spearman", "pearson": "Pearson", "kendall": "Kendall"}


# ---------------------------------------------------------------------------
# Data description
# ---------------------------------------------------------------------------

def _resolve_cols(data, cols):
    # helper (used by the other functions): all numeric columns by default
    return list(cols) if cols is not None else data.select_dtypes("number").columns.tolist()


def describe_cols(data):
    """All columns of `data` and their data types (+ number of columns of each type)."""
    types = data.dtypes.astype(str)
    print("Number of columns by type:")
    print(types.value_counts().to_string())
    return types.rename_axis("column").to_frame("dtype")


def describe_data(data, cols=None):
    """Type, min, max, mean and standard deviation of each column."""
    cols = _resolve_cols(data, cols)
    return pd.DataFrame({
        "dtype": data[cols].dtypes,
        "min": data[cols].min(),
        "max": data[cols].max(),
        "mean": data[cols].mean(),
        "std": data[cols].std(),
    })


def describe_missing(data, cols=None):
    """Number and percentage of missing values in each column."""
    cols = _resolve_cols(data, cols)
    missing = pd.DataFrame({
        "missing": data[cols].isna().sum(),
        # mean of a True/False mask = fraction of missing values
        "percent": (data[cols].isna().mean() * 100).round(2),
    }).sort_values("missing", ascending=False)
    print(f"Total missing: {int(missing['missing'].sum())}")
    return missing


def get_image_family(index):
    """
    Image "family" = the original + its AI versions, e.g. 2190.jpg, 2190_midj.jpg,
    2190_midj_af.jpg, 2190_ai_age1.jpg -> "2190".

    Images from one family have very similar ratings, so they are not independent
    observations (important for p-values and cluster analysis).
    """
    names = pd.Series(index, index=index).str.replace(r"\.jpg$", "", regex=True)
    # cut everything from "_midj" / "_ai" onwards (with any further suffix: _af, _age1, ...)
    return names.str.replace(r"_(midj|ai)(_.*)?$", "", regex=True).rename("family")


# ---------------------------------------------------------------------------
# Duplicate images
#
# Some files in the image folder are the same image under different names (e.g. versions
# _ai_age2 / _midj_euna that are copies of _midj). Their ratings are ratings of one stimulus, so
# before the analysis we merge them into a single row (deduplicate_images).
# ---------------------------------------------------------------------------

def _dhash(path, size=8):
    # perceptual hash: greyscale image (size+1)×size -> size² bits "is the pixel brighter
    # than its right neighbor"; robust to changes in resolution and compression
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=float)
    return (a[:, 1:] > a[:, :-1]).ravel()


def find_duplicate_images(names, images, method="md5", max_dhash=5):
    """
    Groups of identical images among the files `names` in the folder `images`.

    method: "md5"   - only byte-for-byte identical files (default);
            "dhash" - visually identical images: groups joined via pairs with dHash distance
                      <= max_dhash (A ≈ B and B ≈ C -> one group A, B, C; also catches the same
                      content saved with different compression).
    Names missing from the folder are skipped (they cannot be compared).
    Returns a list of groups (sorted lists of names, each group >= 2 images) and a Series of
    file MD5s.
    """
    from scipy.sparse.csgraph import connected_components
    root = Path(images)
    files = sorted(n for n in names if (root / n).is_file())
    md5 = pd.Series({f: hashlib.md5((root / f).read_bytes()).hexdigest() for f in files})
    if method == "md5":
        same = md5.to_numpy()[:, None] == md5.to_numpy()[None, :]
    elif method == "dhash":
        H = np.array([_dhash(root / f) for f in files])
        same = (H[:, None, :] != H[None, :, :]).sum(axis=2) <= max_dhash
    else:
        raise ValueError(f"Unknown method: {method} (available: 'dhash', 'md5')")
    _, comp = connected_components(same, directed=False)
    groups = [sorted(g) for g in pd.Series(files).groupby(comp).agg(list) if len(g) > 1]
    return groups, md5


def _letters(s):
    # lowercase letters only: "attachmentlove_new_7" and "attachment_love" -> comparable
    return re.sub(r"[^a-z]", "", s.lower())


def _merge_rows(sub, rep):
    """
    One row from several rows of the same image (ratings from different people):
    n - sum; *_mean and other float columns - mean weighted by the number of ratings n;
    *_std - pooled SD of all ratings; the rest (flags, text) - from row `rep`.
    """
    n = sub["n"].astype(float)
    out = sub.loc[rep].copy()
    out["n"] = sub["n"].sum()

    def wmean(col):
        ok = sub[col].notna()
        return np.average(sub.loc[ok, col], weights=n[ok]) if ok.any() else np.nan

    for col in sub.columns:
        if col == "n" or not pd.api.types.is_float_dtype(sub[col]):
            continue
        mean_col = col[:-len("_std")] + "_mean"
        if col.endswith("_std") and mean_col in sub.columns:
            # variance of all ratings = (within-image variance + differences of means) / (N − 1)
            ok = sub[col].notna() & sub[mean_col].notna()
            if not ok.any():
                out[col] = np.nan
                continue
            m, s, k = sub.loc[ok, mean_col], sub.loc[ok, col], n[ok]
            M = np.average(m, weights=k)
            out[col] = np.sqrt((((k - 1) * s ** 2).sum() + (k * (m - M) ** 2).sum()) / (k.sum() - 1))
        else:
            out[col] = wmean(col)
    return out


# ways of choosing the target emotion of a duplicate group -> label in the report
DEDUP_LABELS = {"single": "single emotion", "manual": "manual", "majority": "majority",
                "filename": "file name", "unresolved": "not merged"}


def _choose_emotion(files, emotions, rules, manual):
    """
    Target emotion of a duplicate group: (emotion or None, key of the choice method).

    The rules (`rules`) are applied in order and narrow down the list of candidates (initially:
    the emotions present in the group): "manual" - an entry in `manual` decides immediately;
    "majority" - the most frequent emotions remain; "filename" - the emotions written in the
    group's file names remain (when none is written, candidates are unchanged). The decision is
    made by the rule after which one candidate remains; if more remain after all rules ->
    (None, "unresolved").
    """
    counts = emotions.value_counts()
    if len(counts) == 1:
        return counts.index[0], "single"
    candidates = counts.index.tolist()
    for rule in rules:
        if rule == "manual":
            chosen = next((manual[f] for f in files if f in manual), None)
            if chosen is not None:
                return chosen, "manual"
            continue
        if rule == "majority":
            c = counts[candidates]
            candidates = c.index[c == c.max()].tolist()
        elif rule == "filename":
            named = [e for e in candidates
                     if any(_letters(e) in _letters(Path(f).stem) for f in files)]
            candidates = named or candidates
        else:
            raise ValueError(f"Unknown rule: {rule} (available: 'manual', 'majority', "
                             f"'filename')")
        if len(candidates) == 1:
            return candidates[0], rule
    return None, "unresolved"


def deduplicate_images(data, images, emotion_col="target_emotion", only_identical_bytes=True,
                       max_dhash=5, rules=("manual", "majority", "filename"), manual=None,
                       unresolved="error",
                       show=("manual", "majority", "filename", "unresolved"), verbose=True):
    """
    Merges rows of `data` (index = image names) that are the same image (find_duplicate_images)
    into one row: ratings combined by _merge_rows, row name = the shortest image name
    with the chosen target emotion.

    only_identical_bytes: True (default) = merge only byte-for-byte identical files (MD5);
                          False = visually identical images (dHash <= max_dhash; also covers
                          byte-identical files).
    rules: ways of choosing the target emotion when the images in a group differ - applied in
           order (_choose_emotion), any subset and order:
             "manual"   - manual = {name of any image in the group: emotion},
             "majority" - the most frequent emotion in the group (e.g. 2 of 3 images = disgust
                          -> disgust),
             "filename" - the emotion written in the file names (e.g. "attachmentlove_new_7_..." ->
                          attachment_love).
           Default: manual entry, then majority, on a tie the file name.
    unresolved: a group the rules do not resolve: "error" = error listing such groups
                (with a suggested `manual` entry), "keep" = the group stays unmerged.
    show: which choice methods to show in the summary table (verbose): a subset of
          "single" (the group's images had one emotion), "manual", "majority", "filename",
          "unresolved"; None = no table.

    Returns an object with fields: data (deduplicated), groups (report: one group = one row),
    n_removed (how many rows were removed).
    """
    manual = manual or {}
    if unresolved not in ("error", "keep"):
        raise ValueError(f"unresolved: 'error' or 'keep', not {unresolved!r}")
    unknown = set(show or ()) - set(DEDUP_LABELS)
    if unknown:
        raise ValueError(f"Unknown show values: {sorted(unknown)} "
                         f"(available: {list(DEDUP_LABELS)})")
    groups, md5 = find_duplicate_images(data.index, images,
                                        method="md5" if only_identical_bytes else "dhash",
                                        max_dhash=max_dhash)

    merged, report, failed = {}, [], []
    for files in groups:
        sub = data.loc[files]
        chosen, how = _choose_emotion(files, sub[emotion_col], rules, manual)
        row = {"kept image": None, "merged images": files, "n images": len(files),
               "emotions before": ", ".join(f"{f}: {sub.at[f, emotion_col]}" for f in files),
               "chosen emotion": chosen, "choice method": DEDUP_LABELS[how],
               "identical bytes": md5[files].nunique() == 1}
        if chosen is None:
            failed.append((files, sub[emotion_col].unique().tolist()))
            report.append(row)
            continue
        # keep the shortest name among images with the chosen emotion (usually the "base" version)
        candidates = [f for f in files if sub.at[f, emotion_col] == chosen] or files
        rep = min(candidates, key=lambda f: (len(f), f))
        merged_row = _merge_rows(sub, rep)
        merged_row[emotion_col] = chosen
        merged[rep] = merged_row
        row["kept image"] = rep
        report.append(row)

    if failed and unresolved == "error":
        lines = "\n".join(f"  {files} -> emotions: {emos}" for files, emos in failed)
        raise ValueError(
            f"Rules {list(rules)} do not resolve the target emotion for groups:\n{lines}\n"
            f"Give the choice in manual (and add 'manual' to rules), e.g. "
            f"manual={{{failed[0][0][0]!r}: {failed[0][1][0]!r}}}, or unresolved='keep'.")

    dropped = [f for g in groups for f in g if g[0] not in {fs[0] for fs, _ in failed}]
    out = pd.concat([data.drop(index=dropped),
                     pd.DataFrame(merged.values(), index=list(merged.keys()))])
    # row order as in `data`, column types unchanged (concat of rows from Series gives object)
    out = out.loc[[i for i in data.index if i in out.index]].astype(data.dtypes.to_dict())
    out.index.name = data.index.name

    report = pd.DataFrame(report, columns=["kept image", "merged images", "n images",
                                           "emotions before", "chosen emotion", "choice method",
                                           "identical bytes"])
    n_removed = len(data) - len(out)
    if verbose:
        kind = "identical bytes" if only_identical_bytes else f"dHash <= {max_dhash}"
        n_missing = sum(not (Path(images) / n).is_file() for n in data.index)
        print(f"Duplicate groups ({kind}): {len(groups)}, images in them: "
              f"{sum(len(g) for g in groups)}; merged {len(dropped)} images into {len(merged)} "
              f"rows (removed {n_removed})")
        if failed:
            print(f"Not merged (rules {list(rules)} do not resolve): {len(failed)} groups")
        print(f"Images: {len(data)} -> {len(out)}"
              + (f" ({n_missing} images without a file in the folder were not compared"
                 f" - kept unchanged)"
                 if n_missing else ""))
        if len(report):
            print("Target emotion choice method:",
                  report["choice method"].value_counts().to_dict())
        if show:
            shown = report[report["choice method"].isin([DEDUP_LABELS[s] for s in show])]
            if len(shown):
                with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
                    display(shown.assign(**{"merged images":
                                            shown["merged images"].str.join(", ")}))
            else:
                print(f"No groups with choice method: {', '.join(DEDUP_LABELS[s] for s in show)}")
    return SimpleNamespace(data=out, groups=report, n_removed=n_removed)


def image_groups(index, images=None):
    """
    Groups of dependent images - the sampling unit for family-based splitting.

    Images from one family (the original + its AI versions, get_image_family) have almost the
    same ratings, so they are not independent observations. In every random draw (split into
    halves, subsampling, null model) the whole group must go to the same place - otherwise an
    image's "sibling" in the other half inflates the agreement. Group = family, where:
    - the family name ignores case and characters other than letters / digits (inconsistent
      spelling of the same family: animal_carcass_5 / animalcarcass5 -> one group),
    - images = image folder -> families that have a byte-for-byte identical file
      (e.g. craving_new_12 = craving_new_4_midj_euna) are merged into one group.
    Clustering still works on individual images - groups are used only for sampling.
    Returns a Series: image -> group number.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    index = pd.Index(index)
    fam = get_image_family(index).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    codes = pd.factorize(fam)[0]
    n = len(index)
    # graph: image - its family (nodes n + family code) and image - identical file
    rows, cols = list(range(n)), list(codes + n)
    if images is not None:
        pos = {name: i for i, name in enumerate(index)}
        for g in find_duplicate_images(index, images, method="md5")[0]:
            rows += [pos[g[0]]] * (len(g) - 1)
            cols += [pos[f] for f in g[1:]]
    size = n + codes.max() + 1
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(size, size))
    _, comp = connected_components(graph, directed=False)
    return pd.Series(pd.factorize(comp[:n])[0], index=index, name="group")


def _group_sample(groups, rng, frac=0.5, replace=False):
    """
    Positions of images from the drawn groups: frac of the groups (without replacement) or as
    many groups as there are (replace=True, group bootstrap). Images from one group always together.
    """
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if replace:
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        members = {g: np.flatnonzero(groups == g) for g in uniq}
        return np.concatenate([members[g] for g in chosen])
    chosen = rng.choice(uniq, size=int(round(frac * len(uniq))), replace=False)
    return np.flatnonzero(np.isin(groups, chosen))


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------

def normalize_data(data, cols=None, scaling="standard", return_scaler=False):
    """
    Scaling of columns `cols` (all numeric ones by default).

    scaling: "standard" (z-score), "minmax" (range 0–1), "robust" (median / IQR)
             or any object with fit_transform, e.g. StandardScaler(with_std=False).
    Other columns stay unchanged. Missing values (NaN) are ignored when fitting
    the scaler and stay NaN in the result.

    Returns a copy of `data` (and the fitted scaler when return_scaler=True).
    """
    cols = _resolve_cols(data, cols)
    # name -> new scaler from SCALERS; ready-made scaler object -> used as is
    scaler = SCALERS[scaling]() if isinstance(scaling, str) else scaling

    out = data.copy()
    # the scaler returns an ndarray -> wrap it in a DataFrame to keep the index and column names
    # (assigning a DataFrame replaces the columns, so e.g. int correctly becomes float)
    out[cols] = pd.DataFrame(scaler.fit_transform(data[cols]), index=data.index, columns=cols)
    return (out, scaler) if return_scaler else out


# ---------------------------------------------------------------------------
# Distribution and correlation plots
# ---------------------------------------------------------------------------

def plot_distributions(data, cols=None, ncols=3, bins=30, kde=True, stat="density",
                       sharex=False, sharey=True, colors=None, title=None):
    """Histogram (+ KDE) for each column. colors: {column: color}."""
    cols = _resolve_cols(data, cols)
    nrows = int(np.ceil(len(cols) / ncols))

    # squeeze=False -> axes always 2D (also with 1 row), flatten -> flat list of axes
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows),
                             squeeze=False, sharex=sharex, sharey=sharey)
    axes = axes.flatten()

    for ax, col in zip(axes, cols):
        color = colors.get(col) if colors else None
        sns.histplot(data[col], kde=kde, stat=stat, bins=bins, color=color, ax=ax)
        ax.set_title(col)
        ax.set_xlabel("")

    # the grid may have more cells than columns -> hide the empty plots
    for ax in axes[len(cols):]:
        ax.set_visible(False)

    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_correlation(data, cols=None, method="spearman", annot=True, fmt=".2f",
                     cmap="coolwarm", figsize=None, title=None):
    """Heatmap of the correlation matrix (spearman / pearson / kendall). Returns the matrix."""
    cols = _resolve_cols(data, cols)
    corr = data[cols].corr(method=method)

    # size grows with the number of columns, with a minimum size for small matrices
    n = len(cols)
    if figsize is None:
        figsize = (max(4, 1 + 0.6 * n), max(3.5, 0.8 + 0.5 * n))

    plt.figure(figsize=figsize)
    # vmin/vmax = ±1 -> colors comparable across plots, 0 always in the middle of the scale
    sns.heatmap(corr, annot=annot, fmt=fmt, cmap=cmap, vmin=-1, vmax=1,
                square=True, cbar_kws={"shrink": 0.8})
    plt.title(title or f"{CORR_NAMES.get(method, method)} correlation matrix")
    plt.tight_layout()
    plt.show()
    return corr


# ---------------------------------------------------------------------------
# Correlations with significance
# ---------------------------------------------------------------------------

CORR_TESTS = {"spearman": stats.spearmanr, "pearson": stats.pearsonr, "kendall": stats.kendalltau}


def _adjust_pvalues(p, method):
    """Multiple-comparison correction of p-values: "holm", "bonferroni", "fdr_bh" or None."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    if method is None or m == 0:
        return p

    # sort ascending, correct, and at the end return to the original order
    order = np.argsort(p)
    ranked = p[order]
    if method == "bonferroni":
        adj = ranked * m
    elif method == "holm":
        # the k-th smallest p (k from 0) multiplied by (m − k); maximum.accumulate ensures
        # that adjusted p does not decrease (step-down procedure)
        adj = np.maximum.accumulate((m - np.arange(m)) * ranked)
    elif method == "fdr_bh":
        # Benjamini-Hochberg: p · m / rank; minimum computed from the end -> monotonicity
        adj = ranked * m / np.arange(1, m + 1)
        adj = np.minimum.accumulate(adj[::-1])[::-1]
    else:
        raise ValueError(f"Unknown correction: {method}")

    out = np.empty(m)
    out[order] = np.minimum(adj, 1)
    return out


def _corr_ci(r, n, method, level=0.95):
    """
    Confidence interval for r via the Fisher transformation z = atanh(r).

    Standard error of z: pearson 1/√(n−3); spearman √((1 + r²/2)/(n−3)) (Bonett & Wright, 2000);
    kendall √(0.437/(n−4)) (Fieller et al., 1957).
    """
    se = {"pearson": np.sqrt(1 / (n - 3)),
          "spearman": np.sqrt((1 + r ** 2 / 2) / (n - 3)),
          "kendall": np.sqrt(0.437 / (n - 4))}[method]
    z_crit = stats.norm.ppf(0.5 + level / 2)  # 1.96 for 95%
    # clip -> atanh(±1) = ±inf; after tanh it returns to ±1 anyway
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    return np.tanh(z - z_crit * se), np.tanh(z + z_crit * se)


def find_correlations(data, cols=None, method="spearman", threshold=0.5, p_adjust="holm",
                      alpha=0.05, ci_level=0.95):
    """
    Correlations of all column pairs; returns pairs with |r| >= threshold (both directions:
    + and −).

    method: "spearman" / "pearson" / "kendall".
    p_adjust: multiple-comparison correction - "holm" (default), "bonferroni",
              "fdr_bh" (Benjamini-Hochberg) or None. Computed over ALL tested
              pairs, not only those above the threshold.
    alpha: significance level for the "significant" column.
    threshold=0 -> all pairs.

    Result columns: variable 1, variable 2, n, r, confidence interval, p, p adjusted, significant.
    A thesis usually reports: r, confidence interval, n (or df = n − 2) and p
    (with many tests - adjusted, with the correction's name), e.g. ρ(941) = 0.88, 95% CI [0.86, 0.89], p < .001.
    """
    cols = _resolve_cols(data, cols)
    test = CORR_TESTS[method]

    rows = []
    # combinations -> each pair once, without pairs (a, a) and without repeats (a, b) / (b, a)
    for a, b in combinations(cols, 2):
        # missing values removed separately for each pair (pairwise), so n may differ between pairs
        sub = data[[a, b]].dropna()
        n = len(sub)
        r, p = test(sub[a], sub[b])
        lo, hi = _corr_ci(r, n, method, ci_level)
        rows.append({"variable 1": a, "variable 2": b, "n": n, "r": r,
                     "CI low": lo, "CI high": hi, "p": p})
    res = pd.DataFrame(rows)

    # correction BEFORE filtering: number of tests = number of all pairs
    res["p adjusted"] = _adjust_pvalues(res["p"], p_adjust)
    res["significant"] = res["p adjusted"] < alpha
    # format for the thesis (APA): no leading zero, very small p as "< .001"
    # (with strong correlations and n ~ 1000, p can be below float precision, i.e. 0.0)
    res["p (report)"] = res["p adjusted"].map(
        lambda v: "< .001" if v < 0.001 else f"{v:.3f}".lstrip("0"))

    print(f"Tested pairs: {len(res)}, correction: {p_adjust or 'none'}, "
          f"|r| >= {threshold}: {int((res['r'].abs() >= threshold).sum())}")

    # filter by absolute value and sort from the strongest
    res = res[res["r"].abs() >= threshold]
    return res.sort_values("r", key=abs, ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Image preview on plots (PCA / UMAP / t-SNE)
#
# Every point of a plot has [image name, HTML description] in customdata, so hovering over it
# always shows its details. Without `images` the description is shown by the regular plotly
# tooltip. With images=<image folder> the plot is displayed as HTML with a custom tooltip:
# image thumbnail + the same description. Thumbnails are served by a local HTTP server in a
# kernel thread, so they do not end up in the notebook (the file does not grow); after a kernel
# restart the thumbnails come back once any cell with such a plot is run again.
# ---------------------------------------------------------------------------

THUMB_SIZE = 320  # longer side of the tooltip thumbnail [px]
HOVER_TEMPLATE = "%{customdata[1]}<extra></extra>"

# {image folder: server address}; globals().get -> the dict survives %autoreload
# (reload re-executes the module in the same globals), so the server does not start twice
_IMAGE_SERVERS = globals().get("_IMAGE_SERVERS", {})


def _fmt_value(v):
    # value for the tooltip: non-integers with 2 decimal places, missing values as "–"
    if pd.api.types.is_scalar(v) and pd.isna(v):
        return "–"
    if isinstance(v, (float, np.floating)):
        return f"{v:.2f}"
    return html.escape(str(v))


def _hover_info(df, cols):
    """
    customdata of the points: array (rows of `df` × 2) = [image name (index), HTML description].
    Description = bold name + "column: value" for each of `cols`.
    """
    names = df.index.astype(str)
    tips = pd.Series([f"<b>{html.escape(n)}</b>" for n in names], index=df.index)
    for c in cols:
        # integer columns (also Int64 with missing values) without decimal places
        s = df[c].astype(object) if pd.api.types.is_integer_dtype(df[c]) else df[c]
        tips += f"<br>{html.escape(str(c))}: " + s.map(_fmt_value)
    return np.column_stack([names, tips])


def _thumbnail(path, size):
    # JPEG thumbnail (longer side `size`); exif_transpose -> phone photos are not sideways
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


class _ImageServer(ThreadingHTTPServer):
    daemon_threads = True
    # no SO_REUSEADDR: on Windows it lets two kernels take the same port
    allow_reuse_address = False


def _image_server(images, thumb_size=THUMB_SIZE):
    """
    Starts (once per folder) a local HTTP server: /img/<name> -> thumbnail of an image
    from the folder `images` (file name, e.g. "0147_midj.jpg", or just the name without extension),
    /plotly.min.js -> plotly.js from the plotly package (works without internet).
    Returns the server address, e.g. "http://127.0.0.1:23456".
    """
    root = Path(images).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {root}")
    if root in _IMAGE_SERVERS:
        return _IMAGE_SERVERS[root]

    plotly_js = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    files, thumbs = {}, {}

    def find(name):
        # serve only files located in `root` (the name from the URL is not a path);
        # unknown name -> rescan the folder (new images may have been added)
        if name not in files:
            for p in root.iterdir():
                if p.is_file():
                    files[p.name] = p
                    files.setdefault(p.stem, p)
        return files.get(name)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            try:
                if path == "/plotly.min.js":
                    body, ctype = plotly_js.read_bytes(), "text/javascript"
                elif path.startswith("/img/") and (file := find(path[5:])) is not None:
                    if file not in thumbs:
                        thumbs[file] = _thumbnail(file, thumb_size)
                    body, ctype = thumbs[file], "image/jpeg"
                else:
                    raise FileNotFoundError(path)
            except OSError:  # missing file or a file PIL cannot open
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass  # no log entry for every request in the cell output

    # fixed port per folder: after a kernel restart the same address, so earlier plots
    # in the notebook have thumbnails again; port taken (e.g. by another notebook) -> any free one
    port = 20000 + zlib.crc32(str(root).encode()) % 20000
    try:
        server = _ImageServer(("127.0.0.1", port), Handler)
    except OSError:
        server = _ImageServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _IMAGE_SERVERS[root] = f"http://127.0.0.1:{server.server_address[1]}"
    return _IMAGE_SERVERS[root]


# Plot + custom tooltip (image thumbnail above the point description). plotly.js is loaded once
# per notebook: from the image server, or from the CDN when the kernel is not running. With
# require.js (classic Jupyter) plotly.js would not set window.Plotly, so `define` is hidden
# while it loads.
_TOOLTIP_HTML = Template("""
<div id="$uid" style="position:relative; display:inline-block">
  <div class="plot"></div>
  <div class="tip" style="position:absolute; display:none; z-index:1000; pointer-events:none;
       background:#fff; color:#222; border:1px solid #aaa; border-radius:4px; padding:6px;
       font:12px/1.4 sans-serif; box-shadow:0 2px 8px rgba(0,0,0,.3); max-width:${box}px">
    <img style="display:none; max-width:${thumb}px; max-height:${thumb}px; margin-bottom:4px">
    <div class="msg" style="display:none; color:#888; font-style:italic; margin-bottom:4px"></div>
    <div class="txt"></div>
  </div>
</div>
<script>
(function () {
  var root = document.getElementById("$uid"), box = root.querySelector(".plot");
  var tip = root.querySelector(".tip"), img = tip.querySelector("img");
  var msg = tip.querySelector(".msg"), txt = tip.querySelector(".txt");
  var fig = $fig, base = $base, mouse = {x: 0, y: 0};

  function load(src) {
    return new Promise(function (ok, fail) {
      var s = document.createElement("script");
      s.src = src; s.onload = ok; s.onerror = fail;
      document.head.appendChild(s);
    });
  }
  if (!window._plotlyReady) {
    window._plotlyReady = window.Plotly ? Promise.resolve() : (function () {
      var amd = window.define;
      window.define = undefined;
      return load(base + "/plotly.min.js")
        .catch(function () { return load($cdn); })
        .finally(function () { window.define = amd; })
        .catch(function (e) { window._plotlyReady = null; throw e; });
    })();
  }

  function place() {
    // next to the cursor, but within the plot (the output cell may clip what sticks out)
    var r = root.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
    var x = mouse.x - r.left + 16, y = mouse.y - r.top + 16;
    if (x + w > r.width) x = mouse.x - r.left - w - 16;
    if (y + h > r.height) y = r.height - h;
    tip.style.left = Math.max(0, x) + "px";
    tip.style.top = Math.max(0, y) + "px";
  }
  function note(text) {
    msg.textContent = text;
    msg.style.display = text ? "block" : "none";
  }
  img.onload = function () { img.style.display = "block"; note(""); place(); };
  img.onerror = function () { img.style.display = "none"; note("image file missing"); place(); };

  window._plotlyReady.then(function () {
    return Plotly.newPlot(box, fig.data, fig.layout, {responsive: true});
  }).then(function (gd) {
    gd.addEventListener("mousemove", function (e) {
      mouse = {x: e.clientX, y: e.clientY};
      if (tip.style.display === "block") place();
    });
    gd.on("plotly_hover", function (e) {
      var p = e.points[0];
      var cd = p.customdata !== undefined ? p.customdata : (p.data.customdata || [])[p.pointNumber];
      if (!cd) { tip.style.display = "none"; return; }  // element without an image (e.g. a bar)
      // p.text = description depending on the slider step (e.g. cluster at the selected k)
      txt.innerHTML = cd[1] + (p.text ? "<br>" + p.text : "");
      var src = base + "/img/" + encodeURIComponent(cd[0]);
      if (img.getAttribute("src") !== src) {
        img.style.display = "none";
        note("loading image...");
        img.src = src;
      }
      tip.style.display = "block";
      place();
    });
    gd.on("plotly_unhover", function () { tip.style.display = "none"; });
  }).catch(function () {
    box.textContent = "Failed to load plotly.js (kernel not running, no internet) - " +
                      "run the cell again.";
  });
})();
</script>
""")


def _show(fig, images=None):
    """
    Displays a plotly figure. images=None -> plain fig.show() (details in the plotly tooltip);
    image folder -> HTML with a tooltip that also contains the image thumbnail.
    Points with an image = traces with customdata from _hover_info; other traces (e.g. summary
    bars) keep the regular tooltip.
    """
    if images is None:
        fig.show()
        return
    base = _image_server(images)
    # copy: the figure returned by the plotting functions keeps the regular tooltip;
    # hoverinfo="none" hides the plotly tooltip, but hover events still work
    fig = go.Figure(fig)
    fig.for_each_trace(lambda t: t.update(hoverinfo="none", hovertemplate=None),
                       selector=lambda t: t.customdata is not None)
    display(HTML(_TOOLTIP_HTML.substitute(
        uid=f"img-plot-{uuid.uuid4().hex}",
        # "</" in JSON would close the <script> tag
        fig=fig.to_json().replace("</", "<\\/"),
        base=json.dumps(base),
        cdn=json.dumps(f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"),
        thumb=THUMB_SIZE, box=THUMB_SIZE + 12)))


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

def _prepare_X(data, cols):
    # PCA / UMAP / t-SNE do not accept NaN -> drop rows with missing values
    # (the index is kept so that meta_cols can be attached later)
    X = data[cols].dropna()
    if len(X) < len(data):
        print(f"Skipped {len(data) - len(X)} rows with missing values.")
    return X


def _attach_meta(scores, data, meta_cols):
    # attaches descriptive columns (e.g. target_emotion) only for rows that survived dropna
    if meta_cols is None:
        return scores
    meta_cols = [meta_cols] if isinstance(meta_cols, str) else list(meta_cols)
    return scores.join(data.loc[scores.index, meta_cols])


def run_pca(data, cols, meta_cols=None, n_components=3, verbose=True):
    """
    PCA on the columns `cols` (no scaling - if needed, run normalize_data first).

    meta_cols: columns from `data` attached to the results (for coloring / hover).
    n_components: number of components or a fraction of variance (e.g. 0.9).

    Returns an object with fields: scores, loadings, explained, eigenvalues, pca,
    X (input data as ndarray), features (the same as a DataFrame with the index).
    """
    X = _prepare_X(data, cols)
    X_in = X.to_numpy()

    pca = PCA(n_components=n_components)
    Z = pca.fit_transform(X_in)
    # with n_components as a fraction of variance the number of PCs is known only after fitting
    pcs = [f"PC{i + 1}" for i in range(Z.shape[1])]

    scores = _attach_meta(pd.DataFrame(Z, columns=pcs, index=X.index), data, meta_cols)

    # components_ has shape (PC × variables) -> transpose: rows = variables, columns = PC
    loadings = pd.DataFrame(pca.components_.T, index=list(cols), columns=pcs)
    explained = pd.Series(pca.explained_variance_ratio_, index=pcs)
    eigenvalues = pd.Series(pca.explained_variance_, index=pcs)

    if verbose:
        print("Eigenvalues:", np.round(eigenvalues.values, 3))
        print("Explained variance:", np.round(explained.values, 3))
        print(f"Sum ({len(pcs)} PC):", round(explained.sum(), 3))

    return SimpleNamespace(scores=scores, loadings=loadings, explained=explained,
                           eigenvalues=eigenvalues, pca=pca, X=X_in, features=X)


def _is_standardized(X, tol=0.05):
    # data after z-score: every column has mean ≈ 0 and variance ≈ 1
    return np.allclose(X.mean(axis=0), 0, atol=tol) and np.allclose(X.var(axis=0), 1, atol=tol)


def plot_eigenvalues(res, all_components=True, cumulative=True, kaiser=None,
                     color="#4C72B0", figsize=(8, 4.5), title="Eigenvalues (scree plot)"):
    """
    Scree plot: eigenvalues of successive components (+ cumulative variance).

    all_components: True = all components (PCA recomputed on the same
                    data), False = only those from run_pca.
    kaiser: line λ = 1 (Kaiser criterion); None = only when the data are standardized.
    """
    pca = PCA().fit(res.X) if all_components else res.pca
    eig = pca.explained_variance_
    cum = np.cumsum(pca.explained_variance_ratio_)
    x = np.arange(1, len(eig) + 1)

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(x, eig, color=color, alpha=0.8, label="eigenvalue")
    ax.plot(x, eig, "o-", color="black", lw=1)
    ax.set_xticks(x, [f"PC{i}" for i in x])
    ax.set_ylabel("eigenvalue (λ)")

    # the Kaiser criterion only makes sense for standardized data (mean variance = 1)
    if kaiser is None:
        kaiser = _is_standardized(res.X)
    if kaiser:
        ax.axhline(1, ls="--", color="red", lw=1, label="Kaiser (λ = 1)")

    handles, labels = ax.get_legend_handles_labels()
    if cumulative:
        # second Y axis (right) in percent; legends of both axes are merged into one
        ax2 = ax.twinx()
        ax2.plot(x, cum * 100, "s--", color="gray", label="cumulative variance")
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("cumulative variance [%]")
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2

    ax.legend(handles, labels, loc="center right")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()
    return pd.DataFrame({"eigenvalue": eig, "explained": pca.explained_variance_ratio_,
                         "cumulative": cum}, index=[f"PC{i}" for i in x])


def _velicer_map(R):
    # Velicer's MAP test (revised: squared partial correlations, O'Connor 2000).
    # Average squared partial correlation after removing the first m components, m = 0..p-2;
    # the number of components = m at the minimum
    p = R.shape[0]
    vals, vecs = np.linalg.eigh(R)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    loadings = vecs * np.sqrt(np.clip(vals, 0, None))
    off = ~np.eye(p, dtype=bool)
    avg = [np.mean(R[off] ** 2)]
    for m in range(1, p - 1):
        C = R - loadings[:, :m] @ loadings[:, :m].T
        d = np.sqrt(np.diag(C))
        avg.append(np.mean((C / np.outer(d, d))[off] ** 2))
    return int(np.argmin(avg))


def pca_n_components(data, cols, n_sim=500, percentile=95, random_state=0, plot=True,
                     title="How many components to keep"):
    """
    Number of principal components to keep: the usual criteria side by side.

    PCA is computed on the data AS GIVEN - standardize them first (normalize_data, z-score)
    for PCA on the correlation matrix (every variable has the same weight).

    - parallel analysis (Horn, 1965) - the recommended criterion: keep the leading components
      whose eigenvalue exceeds the `percentile` of the eigenvalues of n_sim datasets in which
      every column is permuted independently (each variable keeps its distribution, the
      correlations between them are destroyed). A component counts only when it explains more
      than the same component of data WITHOUT any correlation structure;
    - Kaiser (eigenvalue > 1): only for standardized data; known to overestimate;
    - Velicer's MAP (revised, O'Connor 2000): the minimum average squared partial correlation;
      computed on the correlation matrix, so it does not depend on scaling;
    - scree elbow and 70 / 80 / 90% of variance: rules of thumb.

    plot: scree plot with the parallel analysis threshold (+ Kaiser line, cumulative variance).
    Returns an object with fields: n (number of components by parallel analysis),
    criteria (Series: criterion -> number of components), table (row = component: eigenvalue,
    explained, cumulative, PA threshold, above PA).
    """
    X = _prepare_X(data, cols).to_numpy()
    n_obs, p = X.shape
    Xc = X - X.mean(axis=0)
    eig = np.sort(np.linalg.eigvalsh(np.cov(Xc, rowvar=False)))[::-1]
    explained = eig / eig.sum()
    cum = np.cumsum(explained)

    rng = np.random.default_rng(random_state)
    sims = np.empty((n_sim, p))
    for s in range(n_sim):
        P = np.column_stack([rng.permutation(Xc[:, j]) for j in range(p)])
        sims[s] = np.sort(np.linalg.eigvalsh(np.cov(P, rowvar=False)))[::-1]
    threshold = np.percentile(sims, percentile, axis=0)
    above = eig > threshold
    # leading components only: counting stops at the first one below the threshold
    n_pa = int(np.argmin(above)) if not above.all() else p

    standardized = _is_standardized(X)
    criteria = {f"parallel analysis ({percentile}th perc.)": n_pa}
    if standardized:
        criteria["Kaiser (eigenvalue > 1)"] = int((eig > 1).sum())
    criteria["Velicer MAP"] = _velicer_map(np.corrcoef(X, rowvar=False))
    criteria["scree elbow"] = int(_elbow(np.arange(1, p + 1), eig)) + 1
    for share in (0.7, 0.8, 0.9):
        criteria[f"{share:.0%} of variance"] = int(np.argmax(cum >= share)) + 1
    criteria = pd.Series(criteria, name="components")

    pcs = [f"PC{i}" for i in range(1, p + 1)]
    table = pd.DataFrame({"eigenvalue": eig, "explained": explained, "cumulative": cum,
                          "PA threshold": threshold, "above PA": above}, index=pcs)

    if plot:
        x = np.arange(1, p + 1)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        kept = np.arange(p) < n_pa
        ax.bar(x, eig, color=np.where(kept, "#4C72B0", "#b8c4d6"), label="eigenvalue")
        ax.plot(x, eig, "o-", color="black", lw=1)
        ax.plot(x, threshold, "s--", color="#e34948", ms=4,
                label=f"parallel analysis: {percentile}th perc. of random data")
        if standardized:
            ax.axhline(1, ls=":", color="#444444", lw=1, label="Kaiser (λ = 1)")
        ax.set_xticks(x, pcs)
        ax.set_ylabel("eigenvalue (λ)")
        ax2 = ax.twinx()
        ax2.plot(x, cum * 100, "^--", color="gray", ms=4, label="cumulative variance")
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("cumulative variance [%]")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8)
        ax.set_title(f"{title}: parallel analysis -> {n_pa} component(s) (dark bars)")
        plt.tight_layout()
        plt.show()
    return SimpleNamespace(n=n_pa, criteria=criteria, table=table)


def prepare_for_pca_plots(res, dims, color, colors, order, discrete, hover_cols, title,
                          opacity, marker_size, width, height, continuous_scale,
                          detailed_features=False, images=None):
    """
    Shared part of plot_pca_2d / plot_pca_3d / plot_embedding: colors, legend, hover
    and the plotly figure. `res` = result of run_pca or run_embedding.
    """
    df_plot = res.scores

    feature_cols = []
    if detailed_features:
        # values of the features PCA was computed on (same rows as scores, joined on the index);
        # skip columns that are already in scores (e.g. when a feature was also in meta_cols)
        features = res.features.drop(columns=res.scores.columns, errors="ignore")
        feature_cols = features.columns.tolist()
        df_plot = df_plot.join(features)

    # hover: image name (index), coordinates, color column, hover_cols and (with
    # detailed_features) feature values; dict.fromkeys removes duplicates, keeping the order
    hover = [c for c in dict.fromkeys([*dims, color, *(hover_cols or []), *feature_cols])
             if c is not None]
    info = _hover_info(df_plot, hover)
    df_plot = df_plot.reset_index(drop=True)
    df_plot["_image"], df_plot["_tip"] = info[:, 0], info[:, 1]

    kwargs = {}
    if color is not None:
        s = df_plot[color]
        if discrete is None:  # auto: numbers -> continuous scale, the rest -> categories
            discrete = not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
        if discrete:
            # plotly treats numbers as a continuous scale -> converting to text forces categories
            df_plot[color] = s.astype(str) if pd.api.types.is_numeric_dtype(s) else s
            # legend order: `order`, then the keys of `colors`; missing values at the end
            order = list(order or (colors.keys() if colors else []))
            present = df_plot[color].dropna().unique().tolist()
            kwargs["category_orders"] = {color: [v for v in order if v in present] +
                                                [v for v in present if v not in order]}
            if colors:
                kwargs["color_discrete_map"] = colors
        else:
            kwargs["color_continuous_scale"] = continuous_scale

    # PCA: axis labels with % of explained variance, e.g. "PC1 (74.4%)";
    # UMAP / t-SNE have no such measure -> axis names only
    explained = getattr(res, "explained", None)
    labels = {d: f"{d} ({explained[d]:.1%})" for d in dims} if explained is not None else {}
    # 2 dimensions -> x, y; 3 dimensions -> x, y, z
    axes = dict(zip(["x", "y", "z"], dims))
    scatter = px.scatter_3d if len(dims) == 3 else px.scatter

    fig = scatter(df_plot, **axes, color=color, custom_data=["_image", "_tip"], labels=labels,
                  title=title, opacity=opacity, width=width, height=height, **kwargs)
    fig.update_traces(marker=dict(size=marker_size), hovertemplate=HOVER_TEMPLATE)
    _show(fig, images)
    return fig


def plot_pca_2d(res, dims=("PC1", "PC2"), color=None, colors=None, order=None,
                discrete=None, hover_cols=None, title="PCA 2D", opacity=0.7,
                marker_size=7, width=900, height=650, continuous_scale="Viridis",
                detailed_features=False, images=None):
    """
    2D PCA plot from run_pca results.

    color: column of res.scores used for coloring (e.g. "target_emotion").
    colors: {value: color}; key order = legend order (unless `order` is given).
    discrete: force categories (True) / continuous scale (False); None = auto.
    detailed_features: True = the tooltip also shows the values of all features used in PCA
                       (as they were passed to run_pca, i.e. after any scaling).
    images: folder with images (e.g. "LAI-GAI/media/images") -> the tooltip also shows a
            thumbnail of the image (file named after the res.scores index); None = text only.
    """
    return prepare_for_pca_plots(res, dims, color, colors, order, discrete, hover_cols, title,
                                 opacity, marker_size, width, height, continuous_scale,
                                 detailed_features, images)


def plot_pca_3d(res, dims=("PC1", "PC2", "PC3"), color=None, colors=None, order=None,
                discrete=None, hover_cols=None, title="PCA 3D", opacity=0.7,
                marker_size=4, width=900, height=750, continuous_scale="Viridis",
                detailed_features=False, images=None):
    """3D PCA plot from run_pca results. Parameters as in plot_pca_2d."""
    return prepare_for_pca_plots(res, dims, color, colors, order, discrete, hover_cols, title,
                                 opacity, marker_size, width, height, continuous_scale,
                                 detailed_features, images)


# ---------------------------------------------------------------------------
# UMAP / t-SNE
# ---------------------------------------------------------------------------

EMBEDDING_NAMES = {"umap": "UMAP", "tsne": "tSNE"}


def run_embedding(data, cols, method="umap", meta_cols=None, n_components=2,
                  random_state=42, **params):
    """
    Nonlinear projection of the columns `cols` into 2 or 3 dimensions: UMAP or t-SNE.

    The data are not scaled - if the columns have different scales, run normalize_data first.

    method: "umap" or "tsne".
    meta_cols: columns from `data` attached to the results (for coloring / hover).
    random_state: random seed; both methods are stochastic, so without a fixed seed
                  every run gives a different point layout.
    **params: passed to UMAP / TSNE, the most important ones:
        UMAP:  n_neighbors (default 15) - how many neighbors to consider: few = local
               structure (small clusters), many = global structure;
               min_dist (0.1) - how tightly points may be packed: small = compact clusters;
               metric ("euclidean").
        t-SNE: perplexity (30) - roughly the "effective number of neighbors", must be < n rows;
               max_iter (1000), metric ("euclidean").

    Returns an object with fields: scores, model, X, features, method.

    Interpretation: both methods mainly preserve the NEIGHBOURHOOD of points. Distances between
    clusters and cluster sizes (especially in t-SNE) have no quantitative meaning,
    and the axes have no interpretation (unlike PCs in PCA).
    """
    X = _prepare_X(data, cols)
    X_in = X.to_numpy()

    if method == "umap":
        # import inside the function: umap-learn takes a few seconds to load (numba),
        # and the rest of the module works without it
        import umap
        params = {"n_neighbors": 15, "min_dist": 0.1, **params}
        # a fixed seed forces UMAP to use 1 thread; passing n_jobs=1 explicitly removes the warning
        if random_state is not None:
            params.setdefault("n_jobs", 1)
        model = umap.UMAP(n_components=n_components, random_state=random_state, **params)
    elif method == "tsne":
        # init="pca" -> start from the PCA layout: more stable and better preserves global structure
        params = {"perplexity": 30, "init": "pca", **params}
        model = TSNE(n_components=n_components, random_state=random_state, **params)
    else:
        raise ValueError(f"Unknown method: {method} (available: 'umap', 'tsne')")

    Z = model.fit_transform(X_in)
    names = [f"{EMBEDDING_NAMES[method]}{i + 1}" for i in range(Z.shape[1])]
    scores = _attach_meta(pd.DataFrame(Z, columns=names, index=X.index), data, meta_cols)

    return SimpleNamespace(scores=scores, model=model, X=X_in, features=X, method=method)


def plot_embedding(res, dims=None, color=None, colors=None, order=None, discrete=None,
                   hover_cols=None, title=None, opacity=0.7, marker_size=None, width=900,
                   height=None, continuous_scale="Viridis", detailed_features=False,
                   images=None):
    """
    2D / 3D plot from run_embedding results (UMAP / t-SNE).

    dims: axis names, e.g. ("UMAP1", "UMAP2"); None = all components from run_embedding
          (2 -> 2D plot, 3 -> 3D plot).
    Other parameters as in plot_pca_2d (color, colors, order, discrete, hover_cols,
    detailed_features, images).
    """
    # component names = scores columns prefixed with the method (UMAP1, UMAP2, ... / tSNE1, ...)
    prefix = EMBEDDING_NAMES[res.method]
    dims = list(dims or [c for c in res.scores.columns if c.startswith(prefix)])
    is_3d = len(dims) == 3

    # default sizes as in plot_pca_2d / plot_pca_3d
    marker_size = marker_size or (4 if is_3d else 7)
    height = height or (750 if is_3d else 650)
    title = title or f"{prefix} {'3D' if is_3d else '2D'}"

    return prepare_for_pca_plots(res, dims, color, colors, order, discrete, hover_cols, title,
                                 opacity, marker_size, width, height, continuous_scale,
                                 detailed_features, images)


# ---------------------------------------------------------------------------
# Clustering tendency: VAT, iVAT and comparison of K-Means with a null model
#
# Question: do the images form distinct groups, or rather a continuous continuum?
# VAT / iVAT show it as an image, null_comparison - numerically, relative to data
# "without clusters" (null model). The data are not scaled - use normalize_data if needed.
# ---------------------------------------------------------------------------

def vat(D):
    """
    VAT - Visual Assessment of cluster Tendency (Bezdek & Hathaway, 2002).

    Reorders the rows / columns of the distance matrix D so that similar points
    lie next to each other. Clusters then appear as dark squares on the diagonal.

    Returns: D_vat (reordered matrix), order (the permutation applied).
    """
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    # start from one of the two most distant points (edge of the cloud)
    start = np.unravel_index(np.argmax(D), D.shape)[0]

    order = np.empty(n, dtype=int)
    order[0] = start
    visited = np.zeros(n, dtype=bool)
    visited[start] = True
    # min_dist[i] = distance of point i to the nearest point already added to the order
    min_dist = D[start].copy()

    # Prim's algorithm (minimum spanning tree): at each step add the
    # unvisited point closest to the set of visited points
    for t in range(1, n):
        candidate = np.where(visited, np.inf, min_dist)
        j = int(np.argmin(candidate))
        order[t] = j
        visited[j] = True
        min_dist = np.minimum(min_dist, D[j])

    # np.ix_ -> the same permutation for rows and columns
    return D[np.ix_(order, order)], order


def ivat(D_vat):
    """
    iVAT - improved VAT (Havens & Bezdek, 2012), recursive O(n²) version.

    Input: matrix after vat(). Each distance is replaced by the "minimax" distance: the smallest
    possible LONGEST single hop on a path between two points. Points connected by a
    chain of close neighbors are then "close", even if they lie far apart in a straight line,
    so the squares on the diagonal are sharper (also for elongated clusters).
    """
    D_vat = np.asarray(D_vat, dtype=float)
    n = D_vat.shape[0]
    D_star = np.zeros_like(D_vat)

    for r in range(1, n):
        # nearest earlier point in the VAT order = its parent in the spanning tree
        j = int(np.argmin(D_vat[r, :r]))
        hop = D_vat[r, j]
        # the path from r to every earlier c goes through j:
        # longest hop = max(hop r -> j, longest hop on the path j -> c)
        D_star[r, :r] = np.maximum(hop, D_star[j, :r])
        D_star[r, j] = hop
        D_star[:r, r] = D_star[r, :r]  # symmetry

    return D_star


def run_vat(data, cols=None, metric="euclidean", max_points=3000, random_state=0):
    """
    Distance matrix + VAT + iVAT for the columns `cols` (default: all numeric columns).

    metric: distance measure for scipy pdist ("euclidean", "cityblock", "cosine", ...).
    max_points: with more rows a subsample is drawn (an n × n matrix
                takes memory growing with n²; 3000 points ≈ 70 MB).

    Returns an object with fields: D_vat, D_ivat, order, index (row names in VAT order).
    """
    X = _prepare_X(data, cols if cols is not None else _resolve_cols(data, None))
    if len(X) > max_points:
        rng = np.random.default_rng(random_state)
        X = X.iloc[np.sort(rng.choice(len(X), size=max_points, replace=False))]
        print(f"Subsample: {max_points} of {len(data)} rows.")

    # pdist computes the distance of each pair once, squareform expands it to a full n × n matrix
    D = squareform(pdist(X.to_numpy(), metric=metric))
    D_vat, order = vat(D)
    # index in VAT order -> we know which image is in which row of the picture
    return SimpleNamespace(D_vat=D_vat, D_ivat=ivat(D_vat), order=order, index=X.index[order])


def plot_vat_ivat(res, labels=None, colors=None, order=None, title="", cmap="gray",
                  figsize=(13, 6.5)):
    """
    VAT and iVAT images side by side (dark = similar). Cluster = dark square on the diagonal.

    labels: Series with a label for each row (e.g. df["target_emotion"]) -> above the images
            a color strip in the same order as the VAT rows. Lets you check whether
            the dark squares coincide with the categories.
    colors: {label: color}, order: order of labels in the legend.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    strip = None
    if labels is not None:
        # labels in VAT order (aligned on the index, not on position)
        lab = labels.reindex(res.index)
        levels = list(order or (colors.keys() if colors else lab.dropna().unique()))
        if colors is None:
            palette = sns.color_palette("tab20", len(levels))
            colors = dict(zip(levels, palette))
        # a single row of RGB pixels; labels without a color (and missing values) in gray
        strip = np.array([[to_rgb(colors.get(v, "#cccccc")) for v in lab]])

    for ax, M, name in zip(axes, [res.D_vat, res.D_ivat], ["VAT", "iVAT"]):
        ax.imshow(M, cmap=cmap, interpolation="nearest")
        ax.set_title(f"{name} {title}".strip(), pad=30 if strip is not None else 6)
        ax.set_xticks([])
        ax.set_yticks([])
        if strip is not None:
            # narrow axis attached above the image, same width -> strip exactly above the columns
            top = make_axes_locatable(ax).append_axes("top", size="4%", pad=0.05)
            top.imshow(strip, aspect="auto", interpolation="nearest")
            top.set_axis_off()

    if strip is not None:
        present = set(lab.dropna())
        handles = [Patch(color=colors[v], label=v) for v in levels if v in present and v in colors]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.tight_layout()
    plt.show()


# --- null models: data "without clusters" with the same basic properties as X ---

def null_gaussian(X, rng):
    """Normal distribution with the same mean and covariance (a single correlated "cloud")."""
    return rng.multivariate_normal(X.mean(axis=0), np.cov(X, rowvar=False), size=len(X))


def null_pca_permute(X, rng):
    """Permutation of coordinates in PCA space: preserves the distribution of each component
    and linear correlations, destroys the rest of the structure (including clusters)."""
    mu = X.mean(axis=0)
    Xc = X - mu
    # SVD: rows of Vt = component directions; Z = coordinates of points along these directions
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt.T
    return null_permute(Z, rng) @ Vt + mu


def null_pca_uniform(X, rng):
    """Uniform distribution in the box defined by the PCA axes
    (reference from the gap statistic, Tibshirani et al., 2001). Conservative."""
    mu = X.mean(axis=0)
    Xc = X - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt.T
    Zn = rng.uniform(Z.min(axis=0), Z.max(axis=0), size=Z.shape)
    return Zn @ Vt + mu


def null_uniform_box(X, rng):
    """Uniform distribution within the min-max range of each feature. Destroys correlations ->
    with correlated features it falsely detects clusters."""
    return rng.uniform(X.min(axis=0), X.max(axis=0), size=X.shape)


def null_permute(X, rng):
    """Independent shuffle of each column: preserves feature distributions, destroys
    correlations -> with correlated features it falsely detects clusters."""
    Xn = X.copy()
    for c in range(X.shape[1]):
        Xn[:, c] = rng.permutation(Xn[:, c])
    return Xn


def null_gaussian_family(X, rng, groups):
    """
    Null model with groups of dependent images (image_groups): data without clusters, but with
    the same family "lumps" as the real data. Family centers are drawn from a single normal
    cloud (mean + covariance of family centers), images = family center + a deviation
    with the within-family covariance; family sizes as in the data. Without this, K-Means on
    the real data gains from the mere similarity of AI versions to each other, while the null
    model (independent images) lacks it -> the advantage over null is inflated.
    Approximation: the covariance of the centers also includes part of the within-family spread.
    """
    _, inv = np.unique(groups, return_inverse=True)
    means = np.array([X[inv == g].mean(axis=0) for g in range(inv.max() + 1)])
    within = X - means[inv]
    centers = rng.multivariate_normal(X.mean(axis=0), np.cov(means, rowvar=False),
                                      size=len(means))
    noise = rng.multivariate_normal(np.zeros(X.shape[1]), np.cov(within, rowvar=False),
                                    size=len(X))
    return centers[inv] + noise


NULLS = {
    "gaussian": null_gaussian,
    "pca_permute": null_pca_permute,
    "pca_uniform": null_pca_uniform,
    "uniform_box": null_uniform_box,
    "permute": null_permute,
}


def _kmeans_scores(X, k, random_state, sil_sample):
    # silhouette: how well points fit their own cluster vs the nearest other one (−1..1);
    # inertia: sum of squared distances to cluster centers (for the gap statistic)
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
    sil = silhouette_score(X, km.labels_, sample_size=min(sil_sample, len(X)),
                           random_state=random_state)
    return sil, km.inertia_


def null_comparison(data, cols=None, k_range=range(2, 11), null="gaussian", n_null=20,
                    sil_sample=3000, random_state=0, groups=None):
    """
    K-Means on the real data vs on n_null datasets from the null model (without clusters).

    Silhouette alone is not enough: K-Means always partitions something, and an elongated cloud
    without clusters also gives a reasonable silhouette. What matters is how much better the
    real data do than data without clusters with the same basic properties.

    null: "gaussian" (default) and "pca_permute" - preserve feature correlations, appropriate for
          correlated scales; "pca_uniform" - conservative; "uniform_box" and "permute"
          destroy correlations, so with correlated features they give false "clusters";
          "gaussian_family" - like "gaussian", but with groups of dependent images (requires
          `groups`, null_gaussian_family) - appropriate when images of one family are not
          independent.
    k_range: must start at 2 (k = 1 is added automatically for the gap statistic).
    n_null: number of null datasets; the smallest possible p = 1 / (n_null + 1).
    groups: Series image -> group (image_groups), only for null="gaussian_family".

    Returns an object with fields:
        table: per k - sil_real, sil_null_mean, sil_null_std, sil_z, sil_p, gap, gap_se
        gap_best_k: k indicated by Tibshirani's rule (1 = no cluster structure), null.
    """
    if list(k_range)[0] != 2:
        raise ValueError("k_range must start at 2 (e.g. range(2, 11)).")
    Xdf = _prepare_X(data, cols if cols is not None else _resolve_cols(data, None))
    X = Xdf.to_numpy()
    rng = np.random.default_rng(random_state)
    if null == "gaussian_family":
        if groups is None:
            raise ValueError('null="gaussian_family" requires groups (image_groups).')
        g = groups.reindex(Xdf.index).to_numpy()
        make_null = lambda A, r: null_gaussian_family(A, r, g)
    else:
        make_null = NULLS[null]
    ks = list(k_range)

    # null datasets are drawn once and reused for every k (comparison on the same data)
    null_sets = [make_null(X, rng) for _ in range(n_null)]

    # gap statistic: Gap(k) = mean log(W) on null data − log(W) on the real data,
    # W = within-cluster sum of squares. k = 1 ("no clusters"): W = sum of squares around the mean
    log_w1 = lambda A: np.log(((A - A.mean(axis=0)) ** 2).sum())
    log_w1_null = np.array([log_w1(Xn) for Xn in null_sets])
    # standard error as in Tibshirani: sd · √(1 + 1/B)
    gaps = [log_w1_null.mean() - log_w1(X)]
    gap_ses = [log_w1_null.std() * np.sqrt(1 + 1 / n_null)]

    rows = []
    for k in ks:
        sil_r, inert_r = _kmeans_scores(X, k, random_state, sil_sample)
        scores = [_kmeans_scores(Xn, k, random_state + b + 1, sil_sample)
                  for b, Xn in enumerate(null_sets)]
        sils = np.array([s for s, _ in scores])
        log_w = np.log([w for _, w in scores])

        gaps.append(log_w.mean() - np.log(inert_r))
        gap_ses.append(log_w.std() * np.sqrt(1 + 1 / n_null))
        rows.append({
            "k": k,
            "sil_real": sil_r,
            "sil_null_mean": sils.mean(),
            "sil_null_std": sils.std(ddof=1),
            # by how many null SDs the real silhouette exceeds the null mean
            "sil_z": (sil_r - sils.mean()) / (sils.std(ddof=1) + 1e-12),
            # empirical p: fraction of null datasets at least as good as the data
            # (+1 in numerator and denominator -> p is never 0)
            "sil_p": (1 + (sils >= sil_r).sum()) / (n_null + 1),
            "gap": gaps[-1],
            "gap_se": gap_ses[-1],
        })

    table = pd.DataFrame(rows).set_index("k")
    gap_best_k, gap_no_stop = gap_rule(gaps[0], table)
    return SimpleNamespace(table=table, null=null, n_null=n_null, gap_best_k=gap_best_k,
                           gap_no_stop=gap_no_stop, gap_k1=float(gaps[0]))


def gap_rule(gap_k1, table, exclude_k=()):
    """
    Tibshirani's rule: the smallest k for which Gap(k) >= Gap(k+1) − se(k+1).
    k = 1 is at the start of the list, so the rule can indicate "no clusters".
    exclude_k: k values that cannot be selected (e.g. the trivial k = 2); they still serve as
    the "k + 1" neighbour of the preceding k. k = 1 is never excluded.
    Returns (k, no_stop). no_stop = True: no k satisfies the rule, i.e. gap keeps growing to the
    end of the range; the last k is returned, but it is NOT an optimum.
    """
    gk = [1] + list(table.index)
    gaps = [gap_k1] + list(table["gap"])
    ses = [np.nan] + list(table["gap_se"])
    for i in range(len(gk) - 1):
        if gk[i] != 1 and gk[i] in exclude_k:
            continue
        if gaps[i] >= gaps[i + 1] - ses[i + 1]:
            return int(gk[i]), False
    return int(gk[-1]), True


def plot_null_comparison(res, title="", exclude_k=()):
    """
    Silhouette: data vs null model band, z-score and the gap statistic.
    exclude_k: k values shown with a gray band (excluded from selection); the gap rule skips them.
    """
    t = res.table
    k = t.index
    excl = [x for x in exclude_k if x in k]
    gap_k, no_stop = gap_rule(res.gap_k1, t, excl)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax in axes:
        _shade_excluded(ax, excl, list(k))

    ax = axes[0]
    m, s = t["sil_null_mean"], t["sil_null_std"]
    # ±2 SD band: the range containing typical results for data without clusters
    ax.fill_between(k, m - 2 * s, m + 2 * s, alpha=0.3, label="null ±2 SD")
    ax.plot(k, m, "--", label=f"null: mean ({res.null})")
    ax.plot(k, t["sil_real"], "o-", label="data")
    ax.set_xlabel("k")
    ax.set_ylabel("silhouette")
    ax.legend()
    ax.set_title("Silhouette: data vs null")

    ax = axes[1]
    ax.bar(k, t["sil_z"])
    ax.axhline(2, color="red", ls="--", lw=1, label="z = 2")
    ax.set_xlabel("k")
    ax.set_ylabel("z")
    ax.legend()
    ax.set_title("How much the data exceed the null")

    ax = axes[2]
    ax.errorbar(k, t["gap"], yerr=t["gap_se"], fmt="o-", capsize=3)
    gap_label = "gap rule: no stop" if no_stop else f"gap rule: k = {gap_k}"
    ax.axvline(gap_k, color="green", ls=":", label=gap_label)
    ax.set_xlabel("k")
    ax.set_ylabel("gap")
    ax.legend()
    ax.set_title("Gap statistic")

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def summarize_null_comparison(res, z_threshold=2.0, exclude_k=()):
    """
    Short text verdict + results table.
    exclude_k: k values left out when pointing to the best k (gap rule, largest advantage);
    they stay in the table and on the plots.
    """
    t = res.table
    excl = [k for k in exclude_k if k in t.index]
    print(f"Null: {res.null} ({res.n_null} datasets; smallest possible p = "
          f"{1 / (res.n_null + 1):.3f})" + (f"; k excluded from selection: {excl}" if excl else ""))
    gap_k, no_stop = gap_rule(res.gap_k1, t, exclude_k)
    if no_stop:
        print(f"Gap rule: no stop - gap keeps growing to the end of the range (k = {t.index[-1]}), "
              f"so it does not indicate a number of clusters.")
    else:
        print(f"Gap rule (with k = 1): k = {gap_k}")
    # silhouette advantage over the null mean
    diff = (t["sil_real"] - t["sil_null_mean"]).drop(index=excl)
    if t["sil_z"].max() < z_threshold or gap_k == 1:
        print("-> The data are NOT clearly better than the null model: the partition into clusters "
              "is probably arbitrary.")
    else:
        # k chosen by the size of the advantage, not by z: z grows artificially when
        # the spread of null results happens to be small
        print(f"-> The data are better than the null model; the largest silhouette advantage "
              f"at k = {diff.idxmax()} (+{diff.max():.3f})"
              + (f", k ∉ {excl}." if excl else "."))
    return t


# ---------------------------------------------------------------------------
# Clustering
#
# All functions take a DataFrame + a list of columns (the data are NOT scaled -
# call normalize_data first if needed). Cluster labels are a Series indexed like the
# data (image names); -1 = noise (density-based methods only).
# ---------------------------------------------------------------------------

def _relabel_by_size(labels):
    # number clusters from the largest (0) to the smallest; noise (-1) unchanged.
    # Methods number clusters arbitrarily; this way tables and plots are easier to compare
    sizes = labels[labels != -1].value_counts()
    mapping = {old: new for new, old in enumerate(sizes.index)}
    mapping[-1] = -1
    return labels.map(mapping)


# --- consistent cluster colors ---
# Cluster number -> always the same color, in all plots and algorithms. So that the same
# number denotes the same group of images, partitions are matched to a common reference
# partition (align_labels / align_to parameter). Palette: 8 colors checked for
# color-blindness; noise (-1) in gray.
CLUSTER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                  "#e87ba4", "#008300", "#6250d6", "#e34948"]
# clusters 8+ (rare) - lighter colors, so that they stand out from the 8 main ones
CLUSTER_COLORS_EXTRA = ["#9edae5", "#c5b0d5", "#c49c94", "#dbdb8d", "#aec7e8", "#ffbb78"]
NOISE_COLOR = "#c8c8c8"


def cluster_color(c):
    """Color of cluster number c (-1 = noise)."""
    c = int(c)
    if c < 0:
        return NOISE_COLOR
    if c < len(CLUSTER_COLORS):
        return CLUSTER_COLORS[c]
    return CLUSTER_COLORS_EXTRA[(c - len(CLUSTER_COLORS)) % len(CLUSTER_COLORS_EXTRA)]


def cluster_colors(labels):
    """{cluster number: color} for all clusters in `labels` (for legends)."""
    return {c: cluster_color(c) for c in sorted(pd.unique(labels))}


def _cluster_name(c, n=None):
    # cluster label in legends / axes
    name = "noise" if c == -1 else f"cluster {c}"
    return f"{name} (n={n})" if n is not None else name


def align_labels(labels, anchor):
    """
    Renumbers the clusters of `labels` so that they match the reference partition `anchor`.

    Hungarian algorithm: a 1:1 matching of clusters that maximizes the number of shared
    images. A cluster matched to cluster c of `anchor` gets number c (and hence its
    color). Unmatched clusters (when `labels` has more clusters) get the next free numbers,
    from the largest. Noise (-1) unchanged. The partition itself does not change - only the numbers.
    """
    common = labels.index.intersection(anchor.index)
    own = labels[labels != -1].value_counts().index.tolist()  # from the largest
    ref = sorted(set(anchor[common]) - {-1})
    # table: rows = clusters of labels, columns = clusters of anchor, number of shared images
    C = pd.crosstab(labels[common], anchor[common]).reindex(index=own, columns=ref, fill_value=0)
    rows, cols = linear_sum_assignment(-C.to_numpy())
    mapping = {own[r]: ref[c] for r, c in zip(rows, cols) if C.iat[r, c] > 0}
    next_id = max(set(anchor) | {-1}) + 1
    for c in own:
        if c not in mapping:
            mapping[c] = next_id
            next_id += 1
    mapping[-1] = -1
    return labels.map(mapping)


def run_clustering(data, cols, method="kmeans", n_clusters=None, random_state=0, align_to=None,
                   **params):
    """
    A single clustering of the columns `cols`.

    method:
      "kmeans"        K-Means - the baseline; spherical clusters of similar size.
      "kmedoids"      K-Medoids (FasterPAM) - the cluster center is an actual image
                      (medoid), less sensitive to outliers than K-Means.
      "gmm"           Gaussian mixture; covariance_type: "full" (arbitrary
                      ellipses), "diag" (axis-aligned ellipses), "tied" (the same shape for
                      all), "spherical" (spheres of different sizes).
      "agglomerative" hierarchical; linkage: "ward" (minimal variance increase, compact
                      clusters), "average" (mean distance), "complete" (maximum distance).
      "hdbscan"       density-based, chooses the number of clusters itself and marks noise;
                      min_cluster_size (default 15), min_samples.
      "dbscan"        density-based with a fixed radius eps (choice: plot_k_distance); min_samples.
      "optics"        like DBSCAN, but without a single eps (varying densities); min_samples, xi.
    n_clusters: number of clusters (kmeans, kmedoids, gmm, agglomerative).
    align_to: reference partition (Series of labels) -> cluster numbers matched to it
              (align_labels), so the same group has the same number and color in all
              methods. None = numbering from the largest cluster.
    **params: additional model parameters (e.g. linkage="average", covariance_type="diag").

    Returns an object with fields: labels (Series; -1 = noise), model, method, name (short
    description for tables and legends), label_map ({cluster number in the model: number in
    labels}, e.g. for the GMM predict_proba columns).
    """
    X = _prepare_X(data, cols).to_numpy()
    index = data[cols].dropna().index

    if method == "kmeans":
        model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state, **params)
    elif method == "kmedoids":
        # local import: the library is needed only here; metric="euclidean", because by default
        # kmedoids expects a precomputed distance matrix ("precomputed")
        import kmedoids
        params = {"metric": "euclidean", "method": "fasterpam", **params}
        model = kmedoids.KMedoids(n_clusters, random_state=random_state, **params)
    elif method == "gmm":
        # n_init=5 -> 5 starts, the best one is chosen (EM easily gets stuck in a local optimum)
        params = {"covariance_type": "full", "n_init": 5, **params}
        model = GaussianMixture(n_components=n_clusters, random_state=random_state, **params)
    elif method == "agglomerative":
        params = {"linkage": "ward", **params}
        model = AgglomerativeClustering(n_clusters=n_clusters, **params)
    elif method == "hdbscan":
        # copy=True: HDBSCAN does not overwrite the input data (and no sklearn 1.9 warning)
        params = {"min_cluster_size": 15, "copy": True, **params}
        model = HDBSCAN(**params)
    elif method == "dbscan":
        model = DBSCAN(**params)
    elif method == "optics":
        model = OPTICS(**params)
    else:
        raise ValueError(f"Unknown method: {method}")

    # GMM and sklearn models have fit_predict; kmedoids returns labels in labels_
    raw = model.fit_predict(X) if hasattr(model, "fit_predict") else model.fit(X).labels_
    labels = _relabel_by_size(pd.Series(raw, index=index, name="cluster"))
    if align_to is not None:
        labels = align_labels(labels, align_to)
    label_map = {int(r): int(l) for r, l in zip(raw, labels.to_numpy())}

    # description: method + variant + k or the most important parameter of density-based methods
    variant = params.get("linkage") or (params.get("covariance_type") if method == "gmm" else None)
    detail = (f"k={n_clusters}" if n_clusters is not None
              else ", ".join(f"{p}={params[p]}" for p in ("min_cluster_size", "eps", "min_samples", "xi")
                             if p in params))
    name = " ".join(filter(None, [method, variant])) + (f" ({detail})" if detail else "")
    return SimpleNamespace(labels=labels, model=model, method=method, name=name,
                           label_map=label_map)


def cluster_scores(data, cols, labels, reference=None):
    """
    Quality measures of a single partition.

    Internal (no knowledge of true labels), computed WITHOUT noise points:
      silhouette          −1..1, higher is better (points closer to their own cluster than to others)
      davies_bouldin      ≥ 0, LOWER is better (clusters compact and far from each other)
      calinski_harabasz   ≥ 0, higher is better (between- / within-cluster variance)
    External (when `reference` is given, e.g. target_emotion), noise = a separate group:
      ARI                 agreement of image pairs with the labels, 0 = random, 1 = identical
      AMI                 mutual information adjusted for chance, 0 = random, 1 = identical;
                          less sensitive to unequal sizes and different numbers of clusters
      NMI                 mutual information, 0..1 (no adjustment: grows with the number of clusters)
    Note: methods with noise discard difficult points, so their internal measures are inflated -
    read them together with the "noise %" column.
    """
    X = data.loc[labels.index, cols].to_numpy()
    mask = (labels != -1).to_numpy()
    lab = labels.to_numpy()
    n = len(np.unique(lab[mask]))

    row = {"n_clusters": n, "noise %": 100 * (~mask).mean(),
           "smallest": int(labels[mask].value_counts().min()) if n else 0}
    # internal measures require at least 2 clusters
    if n >= 2:
        row["silhouette"] = silhouette_score(X[mask], lab[mask])
        row["davies_bouldin"] = davies_bouldin_score(X[mask], lab[mask])
        row["calinski_harabasz"] = calinski_harabasz_score(X[mask], lab[mask])
    else:
        row.update(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
    if reference is not None:
        ref = reference.reindex(labels.index)
        row["ARI"] = adjusted_rand_score(ref, lab)
        row["AMI"] = adjusted_mutual_info_score(ref, lab)
        row["NMI"] = normalized_mutual_info_score(ref, lab)
    return row


def _within_ss(X, labels):
    # sum of squared distances from the cluster center (= K-Means inertia), without noise
    X, lab = np.asarray(X), np.asarray(labels)
    return sum(((X[lab == c] - X[lab == c].mean(axis=0)) ** 2).sum()
               for c in np.unique(lab) if c != -1)


def compare_clusterings(data, cols, results, reference=None):
    """Table of measures (cluster_scores) for a list of run_clustering results; row = partition."""
    return pd.DataFrame({r.name: cluster_scores(data, cols, r.labels, reference)
                         for r in results}).T


def cluster_grid(data, cols, methods, k_range=range(2, 13), reference=None, random_state=0):
    """
    The same measures for many methods and many k (for choosing the number of clusters).

    methods: {label: run_clustering parameters}, e.g.
             {"K-Means": {"method": "kmeans"},
              "Ward": {"method": "agglomerative", "linkage": "ward"}}
    Returns a DataFrame indexed by (method, k); column "inertia" = sum of squared distances
    from the cluster centers (for K-Means this is its inertia; for other methods the same measure).
    """
    rows = {}
    for label, spec in methods.items():
        for k in k_range:
            res = run_clustering(data, cols, n_clusters=k, random_state=random_state, **spec)
            rows[(label, k)] = cluster_scores(data, cols, res.labels, reference)
            rows[(label, k)]["inertia"] = _within_ss(data.loc[res.labels.index, cols], res.labels)
    return pd.DataFrame(rows).T.rename_axis(["method", "k"])


def plot_cluster_metrics(grid, metrics=("silhouette", "davies_bouldin", "ARI"), title=""):
    """Measures from cluster_grid as a function of k, one line per method."""
    metrics = [m for m in metrics if m in grid.columns]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False)
    better = {"davies_bouldin": "lower = better"}
    for ax, m in zip(axes[0], metrics):
        # unstack: rows = k, columns = methods -> one line per method
        grid[m].astype(float).unstack(0).plot(ax=ax, marker="o")
        ax.set_title(f"{m} ({better.get(m, 'higher = better')})")
        ax.set_xlabel("k")
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def gmm_bic(data, cols, k_range=range(1, 13), covariance_types=("full", "diag", "tied", "spherical"),
            random_state=0, n_init=5):
    """
    BIC of Gaussian mixtures for each k and covariance type (+ plot).

    BIC = model fit penalized for the number of parameters; LOWER = better. It also allows
    comparing k = 1 (a single cloud, no clusters). "full" has the most parameters (a separate
    12 × 12 covariance matrix per cluster), "spherical" the fewest.
    Returns a DataFrame: rows = k, columns = covariance types.
    """
    X = _prepare_X(data, cols).to_numpy()
    bic = pd.DataFrame(index=pd.Index(list(k_range), name="k"), columns=list(covariance_types),
                       dtype=float)
    for cov in covariance_types:
        for k in k_range:
            gm = GaussianMixture(n_components=k, covariance_type=cov, n_init=n_init,
                                 random_state=random_state).fit(X)
            bic.loc[k, cov] = gm.bic(X)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bic.plot(ax=ax, marker="o")
    # the minimum of each covariance type marked with a star
    for cov in bic.columns:
        k_best = bic[cov].idxmin()
        ax.plot(k_best, bic.loc[k_best, cov], "*", color="black", ms=12)
    ax.set_xlabel("k")
    ax.set_ylabel("BIC (lower = better)")
    ax.set_title("GMM: BIC by number of clusters and covariance type (★ = minimum)")
    plt.tight_layout()
    plt.show()
    return bic


def _elbow(x, y, increasing=False):
    """
    Elbow / knee of a curve: the point farthest from the straight line joining its ends
    (simplified "kneedle", Satopää et al., 2011). increasing=False: decreasing convex curve
    (inertia), True: increasing convex curve (k-distance). Returns the position of the point.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    xn = (x - x[0]) / (x[-1] - x[0])
    yn = (y - y.min()) / (y.max() - y.min())
    # after normalization to 0..1 the line between the ends is y = x (increasing) or y = 1 − x
    # (decreasing); elbow = the largest distance of the curve below that line
    gap = xn - yn if increasing else (1 - xn) - yn
    return int(np.argmax(gap))


def _shade_excluded(ax, exclude_k, ks):
    # gray band over k values excluded from selection (they stay on the plot)
    first = True
    for k in exclude_k:
        if k in ks:
            ax.axvspan(k - 0.5, k + 0.5, color="#dddddd", alpha=0.6, zorder=0,
                       label="excluded from selection" if first else None)
            first = False


def plot_k_diagnostics(grid, bic=None, null_res=None, elbow_method="K-Means", title="",
                       exclude_k=()):
    """
    Measures as a function of k in a single figure (each measure in a separate panel):

    - silhouette (cluster_grid): higher = better, we look for the maximum,
    - Calinski-Harabasz (cluster_grid): between- / within-cluster variance, higher = better,
    - Davies-Bouldin (cluster_grid): mean similarity of each cluster to its most similar one,
      lower = better,
    - inertia = within-cluster sum of squares (cluster_grid): always decreases with k, we look
      for the "elbow" (marked for `elbow_method`),
    - BIC of Gaussian mixtures (gmm_bic): lower = better, ★ = minimum,
    - gap statistic (null_comparison): Tibshirani's rule.

    exclude_k: k values that are shown (gray band) but cannot be indicated as the best k
    (e.g. the trivial k = 2). The elbow is searched for on the curve without these k.
    Returns a Series with the k indicated by each criterion.
    """
    excl = list(exclude_k)
    sil = grid["silhouette"].astype(float).unstack(0)
    ch = grid["calinski_harabasz"].astype(float).unstack(0)
    db = grid["davies_bouldin"].astype(float).unstack(0)
    wss = grid["inertia"].astype(float).unstack(0)
    ks = list(sil.index)
    panels = 4 + (bic is not None) + (null_res is not None)
    ncols = 3
    nrows = int(np.ceil(panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[panels:]:
        ax.set_visible(False)
    axes = axes[:panels]
    best = {}

    # silhouette, CH (higher = better) and DB (lower = better): best k per method, k ∉ exclude_k
    for ax, (name, M, higher) in zip(axes, [("silhouette", sil, True),
                                            ("Calinski-Harabasz", ch, True),
                                            ("Davies-Bouldin", db, False)]):
        M.plot(ax=ax, marker="o", ms=4, lw=1.5)
        allowed = M.drop(index=excl, errors="ignore")
        for m in M.columns:
            k_best = int(allowed[m].idxmax() if higher else allowed[m].idxmin())
            ax.plot(k_best, M.loc[k_best, m], "*", color="black", ms=10)
            best[f"{name}: {'maximum' if higher else 'minimum'} ({m})"] = k_best
        ax.set_title(f"{name} ({'higher' if higher else 'lower'} = better, ★ = best)")

    ax = axes[3]
    wss.plot(ax=ax, marker="o", ms=4, lw=1.5)
    if elbow_method in wss.columns:
        w = wss[elbow_method].drop(index=excl, errors="ignore")
        k_el = int(w.index[_elbow(w.index, w)])
        ax.axvline(k_el, ls=":", color="#444444", label=f"elbow {elbow_method}: k = {k_el}")
        best[f"inertia: elbow ({elbow_method})"] = k_el
    ax.set_title("Inertia (look for the elbow)")
    ax.set_ylabel("within-cluster sum of squares")

    i = 4
    if bic is not None:
        ax = axes[i]
        i += 1
        bic.plot(ax=ax, marker="o", ms=4, lw=1.5)
        allowed = bic.drop(index=excl, errors="ignore")
        for cov in bic.columns:
            k_best = int(allowed[cov].idxmin())
            ax.plot(k_best, bic.loc[k_best, cov], "*", color="black", ms=11)
            best[f"BIC: minimum (GMM {cov})"] = k_best
        ax.set_title("GMM: BIC (lower = better, ★ = minimum)")

    if null_res is not None:
        ax = axes[i]
        t = null_res.table
        gap_k, no_stop = gap_rule(null_res.gap_k1, t, excl)
        ax.errorbar(t.index, t["gap"], yerr=t["gap_se"], fmt="o-", ms=4, capsize=3,
                    label=f"gap (null: {null_res.null})")
        rule = "gap rule: no stop" if no_stop else f"gap rule: k = {gap_k}"
        ax.axvline(gap_k, color="#444444", ls=":", label=rule)
        best["gap: Tibshirani's rule"] = "no stop" if no_stop else gap_k
        ax.set_title("Gap statistic (higher = more compact than null)")

    for ax in axes:
        _shade_excluded(ax, excl, ks)
        ax.set_xlabel("k")
        ax.legend(fontsize=7)
    fig.suptitle(title + (f" (k excluded from selection: {excl})" if excl else ""))
    fig.tight_layout()
    plt.show()
    return pd.Series(best, name="suggested k")


def plot_clustree(data, cols, spec, k_range=range(1, 9), reference=None, random_state=0,
                  min_prop=0.1, title=None):
    """
    Clustree-style diagram (Zappia and Oshlack, 2018): how clusters split as k grows.

    Row = one k, node = cluster (area ∝ number of images). An edge joins a cluster at k−1
    with a cluster at k if they share images: width ∝ number of shared images,
    opacity ∝ the fraction of the new cluster that comes from this "parent"
    (edges < min_prop are skipped). Numbers (and colors) are matched to the previous k, so
    a cluster that survives keeps its color.

    Reading: a clean tree (each cluster has one parent) = a stable, hierarchical
    structure. Many semi-transparent edges entering one node = at this k the method
    reshuffles images between clusters, i.e. the partition is arbitrary.

    spec: run_clustering parameters without n_clusters, e.g. {"method": "kmeans"}.
    reference: e.g. target_emotion -> below each node the most frequent category and its share.
    Returns {k: labels}.
    """
    ks = list(k_range)
    index = data[cols].dropna().index
    N = len(index)
    levels, prev = {}, None
    for k in ks:
        lab = (pd.Series(0, index=index, name="cluster") if k == 1 else
               run_clustering(data, cols, n_clusters=k, random_state=random_state, **spec).labels)
        if prev is not None:
            lab = align_labels(lab, prev)
        levels[k] = lab
        prev = lab

    # node positions: in each row ordered by the mean position of the parents
    # (barycentre heuristic - fewer crossing edges), equal spacing
    pos = {}
    for i, k in enumerate(ks):
        clusters = sorted(set(levels[k]) - {-1})
        if i == 0:
            bary = {c: j for j, c in enumerate(clusters)}
        else:
            ct = pd.crosstab(levels[ks[i - 1]], levels[k]).drop(index=-1, columns=-1,
                                                               errors="ignore")
            px = pd.Series({p: pos[(ks[i - 1], p)] for p in ct.index})
            bary = {c: (ct[c] * px).sum() / ct[c].sum() for c in clusters}
        for j, c in enumerate(sorted(clusters, key=bary.get)):
            pos[(k, c)] = (j + 1) / (len(clusters) + 1)

    fig, ax = plt.subplots(figsize=(13, 1.15 * len(ks) + 1))
    for i in range(1, len(ks)):
        kp, kc = ks[i - 1], ks[i]
        ct = pd.crosstab(levels[kp], levels[kc]).drop(index=-1, columns=-1, errors="ignore")
        child_n = ct.sum(axis=0)
        for p in ct.index:
            for c in ct.columns:
                cnt = ct.loc[p, c]
                prop = cnt / child_n[c]
                if cnt == 0 or prop < min_prop:
                    continue
                ax.plot([pos[(kp, p)], pos[(kc, c)]], [-kp, -kc], color="#444444",
                        lw=0.5 + 8 * cnt / N, alpha=0.15 + 0.85 * prop, zorder=1,
                        solid_capstyle="round")

    for k in ks:
        lab = levels[k]
        sizes = lab[lab != -1].value_counts()
        for c, n in sizes.items():
            x = pos[(k, c)]
            ax.scatter(x, -k, s=40 + 1600 * n / N, color=cluster_color(c), edgecolor="white",
                       linewidth=1.5, zorder=3)
            text = f"{c}: n={n}"
            if reference is not None:
                top = reference.reindex(lab.index[lab == c]).value_counts(normalize=True)
                text += f"\n{top.index[0]} {top.iloc[0]:.0%}"
            ax.text(x + 0.012 + 0.03 * np.sqrt(n / N), -k, text, va="center", fontsize=7,
                    color="#333333", zorder=4)

    ax.set_yticks([-k for k in ks], [f"k = {k}" for k in ks])
    ax.set_xticks([])
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-ks[-1] - 0.6, -ks[0] + 0.6)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title or f"Clustree: {spec.get('method')} "
                          f"(edges: fraction of cluster from parent ≥ {min_prop:.0%})")
    fig.tight_layout()
    plt.show()
    return levels


def _strip_rgb(values, color_of):
    # a single row of RGB pixels: the color of each value in the given order
    return np.array([[to_rgb(color_of(v)) for v in values]])


def _add_strip(divider, rgb, where="top", size="3%", pad=0.03, extent=None):
    # a narrow axis attached to the plot (label strip); "left"/"right" -> vertical strip
    cax = divider.append_axes(where, size=size, pad=pad)
    img = rgb if where in ("top", "bottom") else rgb.transpose(1, 0, 2)
    cax.imshow(img, aspect="auto", interpolation="nearest", extent=extent)
    cax.set_axis_off()
    return cax


def _cluster_handles(labels):
    # legend entries: color + number + size of the cluster
    sizes = labels.value_counts()
    return [Patch(color=cluster_color(c), label=_cluster_name(c, sizes[c]))
            for c in sorted(sizes.index, key=lambda c: (c == -1, c))]


def plot_dendrograms(data, cols, methods=("ward", "average", "complete"), p=None,
                     cuts=range(2, 8), k=4, align_to=None, reference=None, colors=None,
                     order=None, leaf_labels=False, height=4.5):
    """
    Dendrograms of hierarchical clustering (scipy), one per linkage method, with lines of
    candidate cuts.

    Merge height = the distance at which two groups merge. Long vertical
    segments at the top = distinct clusters: a cut at a long interval between consecutive
    merges gives a stable partition (column "interval" in the returned table).

    p: None = full tree (all images); a number = only the last p merges
       (numbers in parentheses = group size).
    cuts: k for which a cut line is drawn (the height giving exactly k clusters).
    k: branches in cluster colors for the cut at k (the chosen cut - highlighted line).
    align_to: reference partition -> the same cluster numbers / colors as in other methods.
    reference, colors, order: label strip (e.g. target_emotion) below the leaves of the full tree.
    leaf_labels: True = image names below the leaves in cluster colors (full tree only;
                 with hundreds of images readable only after zooming in).

    Returns a table of cuts: method, k, height, interval to the next merge.
    """
    X = _prepare_X(data, cols)
    index, n = X.index, len(X)
    fig, axes = plt.subplots(len(methods), 1, figsize=(16, height * len(methods)), squeeze=False)
    cut_rows = []
    ref_handles = []
    for ax, m in zip(axes[:, 0], methods):
        # linkage returns the merge history: (group a, group b, distance, size of the new group)
        Z = linkage(X.to_numpy(), method=m)
        lab = None
        node_cl = [None] * (2 * n - 1)
        if k:
            lab = _relabel_by_size(pd.Series(fcluster(Z, k, criterion="maxclust"), index=index,
                                             name="cluster"))
            if align_to is not None:
                lab = align_labels(lab, align_to)
            # node n + i is created in the i-th merge; it has the cluster color if both merged
            # branches lie in the same cluster (i.e. below the cut), otherwise gray
            node_cl[:n] = lab.tolist()
            for i, (a, b) in enumerate(Z[:, :2].astype(int)):
                node_cl[n + i] = node_cl[a] if node_cl[a] == node_cl[b] else None

        show_names = leaf_labels and p is None
        truncate = {} if p is None else {"truncate_mode": "lastp", "p": p}
        dn = dendrogram(Z, ax=ax, labels=index.tolist() if show_names else None,
                        no_labels=p is None and not show_names,
                        leaf_font_size=3 if show_names else 7,
                        link_color_func=lambda i: (cluster_color(node_cl[i])
                                                   if node_cl[i] is not None else "#666666"),
                        **truncate)

        # cut line for k: halfway between the merge after which k groups remain
        # and the next one (Z[-k] and Z[-(k − 1)])
        for kk in cuts:
            if not 2 <= kk <= n:
                continue
            low, high = Z[-kk, 2], Z[-kk + 1, 2]
            chosen = kk == k
            ax.axhline((low + high) / 2, ls="--", lw=1.2 if chosen else 0.7,
                       color="#222222" if chosen else "#999999")
            ax.text(1.005, (low + high) / 2, f"k = {kk}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8, color="#222222",
                    fontweight="bold" if chosen else "normal")
            cut_rows.append({"method": m, "k": kk, "height": (low + high) / 2,
                             "interval": high - low})

        if show_names:
            for t in ax.get_xticklabels():
                t.set_color(cluster_color(lab[t.get_text()]))
        elif p is None:
            div = make_axes_locatable(ax)
            leaves = dn["leaves"]
            extent = (0, 10 * n, 0, 1)  # scipy draws leaves at x = 5, 15, 25, ...
            if lab is not None:
                _add_strip(div, _strip_rgb(lab.iloc[leaves], cluster_color), "bottom",
                           extent=extent)
            if reference is not None:
                rgb, ref_colors, levels = _label_strip(reference.reindex(index[leaves]),
                                                       colors, order)
                _add_strip(div, rgb, "bottom", extent=extent)
                present = set(reference.dropna())
                ref_handles = [Patch(color=ref_colors[v], label=v) for v in levels
                               if v in present and v in ref_colors]

        if lab is not None:
            ax.legend(handles=_cluster_handles(lab), loc="upper right", fontsize=7,
                      title=f"cut k = {k}", title_fontsize=7)
        ax.set_title(f"linkage = {m}" + (" (strip below the tree: cluster, target emotion)"
                                         if reference is not None and p is None and not show_names
                                         else ""))
        ax.set_ylabel("merge distance")
    if ref_handles:
        fig.legend(handles=ref_handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.tight_layout()
    plt.show()
    return pd.DataFrame(cut_rows).set_index(["method", "k"])


# ---------------------------------------------------------------------------
# Parameter selection: value sweeps, replicability on independent families, rules
#
# A parameter (k, min_cluster_size, eps, min_samples) is a RESULT of the analysis, not an input:
# the search space and the selection rule are fixed in advance (variants.py: SEARCH, RULES),
# and the value is computed by the rule (select_k, select_density). A manual override (decide)
# requires a justification and is printed next to the rule's decision.
# ---------------------------------------------------------------------------

PARAM_LABELS = {"n_clusters": "k", "min_cluster_size": "min_cluster_size", "eps": "eps",
                "min_samples": "min_samples"}
SELECTED_COLOR = "#1a9e3a"  # value selected by the rule (tables and slider)


def _nearest_centroid(X_train, lab_train, X_test):
    # labels of test images = nearest cluster centroid from the training partition (no noise)
    ok = lab_train != -1
    cents = pd.DataFrame(X_train[ok]).groupby(lab_train[ok]).mean()
    d = ((X_test[:, None, :] - cents.to_numpy()[None, :, :]) ** 2).sum(axis=2)
    return cents.index.to_numpy()[d.argmin(axis=1)]


def _ps_one(lab_test, pred):
    # prediction strength of one split: for each test cluster, the fraction of pairs of its
    # images that the model from the training data also puts together; PS = weakest cluster
    vals = []
    for c in np.unique(lab_test):
        members = lab_test == c
        n = members.sum()
        if c == -1 or n < 2:
            continue
        _, cnt = np.unique(pred[members], return_counts=True)
        vals.append((cnt * (cnt - 1)).sum() / (n * (n - 1)))
    return min(vals) if vals else np.nan


def prediction_strength(data, cols, spec, k_range, groups, n_splits=20, random_state=0):
    """
    Prediction strength (Tibshirani and Walther, 2005) with a SPLIT BY FAMILIES.

    For each of n_splits random draws: groups of dependent images (image_groups) are split into
    two halves (a whole family in one half), both halves are clustered separately with the same
    method, and images of one half are assigned to the nearest cluster centroids of the other.
    PS = for the weakest cluster: the fraction of image pairs that both partitions put together
    (in both directions: A -> B and B -> A). PS ≈ 1 = the partition recurs on INDEPENDENT
    families, PS < 0.8 = at this k the clusters do not replicate (authors' threshold: 0.8–0.9).

    spec: run_clustering parameters without n_clusters, e.g. {"method": "kmeans"}.
    Note: assignment to the nearest centroid is natural for K-Means; for other methods
    (GMM, hierarchical) it approximates their own assignment rule.
    Returns a DataFrame (row = k): PS (mean), PS sd, PS 10th perc.
    """
    X = data[cols].dropna()
    g = groups.reindex(X.index).to_numpy()
    rng = np.random.default_rng(random_state)
    vals = {k: [] for k in k_range}
    for s in range(n_splits):
        in_a = np.zeros(len(X), dtype=bool)
        in_a[_group_sample(g, rng, frac=0.5)] = True
        halves = {"A": X[in_a], "B": X[~in_a]}
        for k in k_range:
            lab = {h: run_clustering(part, cols, n_clusters=k, random_state=random_state + s,
                                     **spec).labels.to_numpy() for h, part in halves.items()}
            for tr, te in (("A", "B"), ("B", "A")):
                pred = _nearest_centroid(halves[tr].to_numpy(), lab[tr], halves[te].to_numpy())
                vals[k].append(_ps_one(lab[te], pred))
    return pd.DataFrame({k: {"PS": np.nanmean(v), "PS sd": np.nanstd(v),
                             "PS 10th perc.": np.nanpercentile(v, 10)}
                         for k, v in vals.items()}).T.rename_axis("k")


def cluster_sweep(data, cols, spec, param, values, reference=None, align_to=None, start=None,
                  groups=None, ps_splits=0, label=None, random_state=0):
    """
    The same method for successive values of one parameter (for tables, rules and the slider).

    param: "n_clusters" (methods with k), "min_cluster_size" (HDBSCAN), "eps" (DBSCAN),
           "min_samples" (OPTICS); spec = the remaining run_clustering parameters.
    Measures for each value (cluster_scores, without noise): silhouette, Calinski-Harabasz,
    Davies-Bouldin, BIC (GMM only - the only method with a likelihood function), ARI / AMI / NMI
    against `reference`; ps_splits > 0 (only param="n_clusters", requires groups) -> PS.
    Cluster numbers: the `start` value is aligned to `align_to`, and successive values to the
    neighboring one (colors track how clusters split as the parameter changes); start=None ->
    each value aligned directly to align_to.
    Returns an object with fields: name, method, param, values, labels ({value: labels}), table.
    """
    values = list(values)
    raw, rows = {}, {}
    for v in values:
        res = run_clustering(data, cols, random_state=random_state, **{**spec, param: v})
        raw[v] = res.labels
        row = cluster_scores(data, cols, res.labels, reference)
        row["BIC"] = (res.model.bic(data.loc[res.labels.index, cols].to_numpy())
                      if res.method == "gmm" else np.nan)
        rows[v] = row
    table = pd.DataFrame(rows).T.rename_axis(PARAM_LABELS[param])
    if ps_splits and param == "n_clusters":
        if groups is None:
            raise ValueError("PS requires groups (image_groups).")
        ps = prediction_strength(data, cols, spec, values, groups, n_splits=ps_splits,
                                 random_state=random_state)
        table["PS"] = ps["PS"]

    labels = {}
    if align_to is not None and start in raw:
        i0 = values.index(start)
        labels[start] = align_labels(raw[start], align_to)
        for i in range(i0 + 1, len(values)):
            labels[values[i]] = align_labels(raw[values[i]], labels[values[i - 1]])
        for i in range(i0 - 1, -1, -1):
            labels[values[i]] = align_labels(raw[values[i]], labels[values[i + 1]])
    elif align_to is not None:
        labels = {v: align_labels(raw[v], align_to) for v in values}
    else:
        labels[values[0]] = raw[values[0]]
        for prev, v in zip(values[:-1], values[1:]):
            labels[v] = align_labels(raw[v], labels[prev])
    name = label or res.name.split(" (")[0]
    return SimpleNamespace(name=name, method=spec["method"], param=param, values=values,
                           labels=labels, table=table, spec=dict(spec))


def select_k(null_res, ps, ps_threshold=0.8, alpha=0.05, exclude_k=(), fallback="ps"):
    """
    Rule for choosing k (fixed before the analysis):
      1. candidates = k at which the partition REPLICATES on independent families
         (prediction strength >= ps_threshold) and the data are better than the null model
         (empirical p <= alpha);
      2. among the candidates: the k with the largest silhouette advantage over the null model
         (silhouette alone favors small k, the advantage over the null does not).
    No candidates (met = False) -> `fallback`:
      "ps"        the k with the largest PS (most replicable);
      "advantage" the k with the largest silhouette advantage over null among the k that beat
                  the null model (p <= alpha), i.e. step 2 without the replicability condition.

    exclude_k: k values that cannot be selected (e.g. the trivial k = 2, a split by valence only);
    they stay in the table (column "excluded") and on the plots.
    null_res: result of null_comparison (preferably null="gaussian_family") or of
    null_comparison_method; ps: table with a "PS" column (prediction_strength or
    cluster_sweep(...).table).
    Returns an object with fields: value (k), met (whether the rule is met), table, reason.
    table["rank"] = order of k under the rule (1 = selected): first the candidates by
    advantage over null, then the remaining non-excluded k in the `fallback` order.
    """
    t = null_res.table
    tab = pd.DataFrame({"silhouette": t["sil_real"],
                        "advantage over null": t["sil_real"] - t["sil_null_mean"],
                        "p": t["sil_p"], "PS": ps["PS"].reindex(t.index).astype(float)})
    tab["excluded"] = tab.index.isin(list(exclude_k))
    if tab["excluded"].all():
        raise ValueError(f"exclude_k = {list(exclude_k)} excludes every k in the range.")
    tab["replicates"] = tab["PS"] >= ps_threshold
    tab["better than null"] = tab["p"] <= alpha
    tab["candidate"] = tab["replicates"] & tab["better than null"] & ~tab["excluded"]
    rest = tab[~tab["candidate"] & ~tab["excluded"]]
    if fallback == "ps":
        rest_order = list(rest.sort_values("PS", ascending=False).index)
    elif fallback == "advantage":
        rest_order = list(rest.sort_values(["better than null", "advantage over null"],
                                           ascending=False).index)
    else:
        raise ValueError(f'fallback must be "ps" or "advantage", not {fallback!r}')
    order = (list(tab[tab["candidate"]].sort_values("advantage over null", ascending=False).index)
             + rest_order)
    tab["rank"] = pd.Series(range(1, len(order) + 1), index=order).reindex(tab.index).astype("Int64")
    k = int(order[0])
    excl = [k_ for k_ in exclude_k if k_ in tab.index]
    note = f" (k excluded from selection: {excl})" if excl else ""
    if tab["candidate"].any():
        met = True
        reason = (f"PS >= {ps_threshold} and p <= {alpha}: k = {list(tab.index[tab['candidate']])}; "
                  f"largest advantage over null at k = {k}{note}")
    else:
        met = False
        how = (f"the k with the largest PS ({tab.at[k, 'PS']:.2f})" if fallback == "ps" else
               f"the k with the largest advantage over null "
               f"({tab.at[k, 'advantage over null']:+.3f}, PS {tab.at[k, 'PS']:.2f})")
        reason = (f"no k meets the rule (PS >= {ps_threshold} and p <= {alpha}){note}; used {how} "
                  f"- structure poorly replicable")
    tab["selected"] = tab.index == k
    return SimpleNamespace(value=k, met=met, table=tab, reason=reason)


def plot_k_selection(sel, ps_threshold=0.8, title=None):
    """
    Rule for choosing k (result of select_k): silhouette advantage over the null model and
    prediction strength as a function of k. Green = selected k, blue = other candidates (meet
    the rule), gray = outside the rule, gray band = excluded from selection (exclude_k).
    """
    t = sel.table
    excl = list(t.index[t["excluded"]]) if "excluded" in t else []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = [SELECTED_COLOR if w else ("#2a78d6" if c else "#bbbbbb")
              for w, c in zip(t["selected"], t["candidate"])]
    ax = axes[0]
    ax.bar(t.index, t["advantage over null"], color=colors)
    _shade_excluded(ax, excl, list(t.index))
    ax.set_xlabel("k")
    ax.set_ylabel("silhouette − null model mean")
    ax.set_title("Advantage over the null model")
    ax.legend(handles=[Patch(color=SELECTED_COLOR, label=f"selected k = {sel.value}"),
                       Patch(color="#2a78d6", label="candidate (meets the rule)"),
                       Patch(color="#bbbbbb", label="outside the rule")]
              + ([Patch(color="#dddddd", label="excluded from selection")] if excl else []),
              fontsize=8)
    ax = axes[1]
    _shade_excluded(ax, excl, list(t.index))
    ax.plot(t.index, t["PS"], "o-", color="#333333")
    ax.scatter(t.index[t["selected"]], t.loc[t["selected"], "PS"], s=140, color=SELECTED_COLOR,
               zorder=3, label=f"selected k = {sel.value}")
    ax.axhline(ps_threshold, ls="--", color="#e34948", label=f"PS threshold = {ps_threshold}")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("k")
    ax.set_ylabel("prediction strength")
    ax.set_title("Replicability on independent families")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(t.index)
    fig.suptitle(title or f"Rule for choosing k: {sel.reason}", fontsize=10)
    fig.tight_layout()
    plt.show()


def select_density(sweep, max_noise=30, min_clusters=2):
    """
    Rule for choosing the parameter of a density-based method (fixed before the analysis):
    among settings with >= min_clusters clusters and noise <= max_noise % - the largest
    silhouette (computed without noise; the noise limit prevents "buying" silhouette by
    discarding difficult images). No such settings -> the method finds no structure at an
    acceptable noise level: the setting with the largest silhouette at >= 2 clusters is used
    (or the first one in the grid), met = False - for visualization and comparisons only.
    Returns an object with fields: value, met, table, reason.
    """
    t = sweep.table.copy()
    t["candidate"] = (t["n_clusters"] >= min_clusters) & (t["noise %"] <= max_noise)
    sil = t["silhouette"].astype(float)
    if t["candidate"].any():
        v, met = sil[t["candidate"]].idxmax(), True
        reason = f">= {min_clusters} clusters and noise <= {max_noise}%: largest silhouette"
    elif (t["n_clusters"] >= min_clusters).any():
        v, met = sil[t["n_clusters"] >= min_clusters].idxmax(), False
        reason = (f"no setting has noise <= {max_noise}% with >= {min_clusters} "
                  f"clusters - the method finds no structure; setting for visualization only")
    else:
        v, met = t.index[0], False
        reason = f"no setting gives >= {min_clusters} clusters - the method finds no structure"
    t["selected"] = t.index == v
    return SimpleNamespace(value=v, met=met, table=t, reason=reason)


def _internal_scores(X, labels):
    # silhouette, Calinski-Harabasz, Davies-Bouldin of one partition (NaN if < 2 clusters)
    if len(np.unique(labels)) < 2:
        return np.nan, np.nan, np.nan
    return (silhouette_score(X, labels), calinski_harabasz_score(X, labels),
            davies_bouldin_score(X, labels))


def _method_scores(Z, cols, index, spec, ks, random_state):
    # internal indices of one method for every k on one dataset -> array (len(ks), 3)
    D = pd.DataFrame(Z, index=index, columns=cols)
    return np.array([_internal_scores(Z, run_clustering(D, cols, n_clusters=k,
                                                        random_state=random_state,
                                                        **spec).labels.to_numpy())
                     for k in ks])


def null_comparison_method(data, cols, spec, k_range, null="gaussian_family", n_null=99,
                           groups=None, random_state=0, n_jobs=1):
    """
    Comparison with the null model (as null_comparison) for ANY method that takes k and for all
    three internal indices. null_comparison covers K-Means silhouette (+ gap) only.

    spec: run_clustering parameters without n_clusters, e.g. {"method": "gmm",
          "covariance_type": "diag"}. The null datasets are drawn exactly as in null_comparison
          (same null models, same random_state -> the same datasets).
    n_jobs: null datasets computed in parallel (joblib); -1 = all cores.
    Returns an object with fields table, null, n_null; table (row = k):
        sil_real, sil_null_mean, sil_null_std, sil_p     silhouette (higher = better)
        CH_real, CH_null_mean, CH_ratio, CH_p            Calinski-Harabasz; ratio = data / null mean
        DB_real, DB_null_mean, DB_advantage, DB_p        Davies-Bouldin (lower = better);
                                                         advantage = null mean - data
    p = empirical: (1 + number of null datasets at least as good as the data) / (n_null + 1).
    The column names match null_comparison, so the result can be passed to select_k.
    """
    from joblib import Parallel, delayed

    Xdf = _prepare_X(data, cols)
    X = Xdf.to_numpy()
    ks = list(k_range)
    rng = np.random.default_rng(random_state)
    if null == "gaussian_family":
        if groups is None:
            raise ValueError('null="gaussian_family" requires groups (image_groups).')
        g = groups.reindex(Xdf.index).to_numpy()
        null_sets = [null_gaussian_family(X, rng, g) for _ in range(n_null)]
    else:
        null_sets = [NULLS[null](X, rng) for _ in range(n_null)]

    real = _method_scores(X, cols, Xdf.index, spec, ks, random_state)
    sims = np.array(Parallel(n_jobs=n_jobs)(
        delayed(_method_scores)(Z, cols, Xdf.index, spec, ks, random_state + b + 1)
        for b, Z in enumerate(null_sets)))  # (n_null, len(ks), 3)

    rows = []
    for i, k in enumerate(ks):
        s, ch, db = real[i]
        ns, nch, ndb = sims[:, i, 0], sims[:, i, 1], sims[:, i, 2]
        rows.append({
            "k": k,
            "sil_real": s, "sil_null_mean": np.nanmean(ns), "sil_null_std": np.nanstd(ns, ddof=1),
            "sil_p": (1 + np.sum(ns >= s)) / (n_null + 1),
            "CH_real": ch, "CH_null_mean": np.nanmean(nch), "CH_ratio": ch / np.nanmean(nch),
            "CH_p": (1 + np.sum(nch >= ch)) / (n_null + 1),
            "DB_real": db, "DB_null_mean": np.nanmean(ndb), "DB_advantage": np.nanmean(ndb) - db,
            "DB_p": (1 + np.sum(ndb <= db)) / (n_null + 1),
        })
    return SimpleNamespace(table=pd.DataFrame(rows).set_index("k"), null=null, n_null=n_null)


_FAMILY = {"kmeans": "centroid", "kmedoids": "centroid", "gmm": "probabilistic",
           "agglomerative": "hierarchical", "hdbscan": "density", "dbscan": "density",
           "optics": "density"}

# columns of the report in reporting order: {internal name: name in the table}
_REPORT_COLUMNS = {
    "setting": "setting", "n_clusters": "k (clusters)", "index rank": "mean index rank",
    "noise %": "noise %", "smallest": "smallest cluster",
    "silhouette": "silhouette", "calinski_harabasz": "Calinski-Harabasz",
    "davies_bouldin": "Davies-Bouldin", "BIC": "BIC",
    "sil_adv": "silhouette advantage over null", "sil_p": "p (silhouette)",
    "CH_ratio": "CH ratio to null", "CH_p": "p (CH)",
    "DB_advantage": "DB advantage over null", "DB_p": "p (DB)",
    "PS": "prediction strength",
    "ARI resamples: mean": "stability: ARI resamples (mean)",
    "ARI resamples: 5th perc.": "stability: ARI resamples (5th perc.)",
    "min Jaccard": "stability: min Jaccard", "clusters < 0.6": "stability: clusters Jaccard < 0.6",
    "ARI seeds: min": "stability: ARI seeds (min)",
    "ARI": "ARI vs target", "AMI": "AMI vs target", "NMI": "NMI vs target",
}
_STAB_COLUMNS = ("ARI resamples: mean", "ARI resamples: 5th perc.", "min Jaccard",
                 "clusters < 0.6", "ARI seeds: min")
# direction of each measure in the mean-difference table: +1 higher = better, -1 lower = better,
# 0 = descriptive (no "better")
_DIRECTION = {
    "silhouette": 1, "Calinski-Harabasz": 1, "Davies-Bouldin": -1,
    "silhouette advantage over null": 1, "CH ratio to null": 1, "DB advantage over null": 1,
    "prediction strength": 1, "stability: ARI resamples (mean)": 1,
    "stability: ARI resamples (5th perc.)": 1, "stability: min Jaccard": 1,
    "stability: clusters Jaccard < 0.6": -1, "stability: ARI seeds (min)": 1,
    "smallest cluster": 0, "ARI vs target": 0, "AMI vs target": 0, "NMI vs target": 0,
}
# measures ranked by rank_by: (column, higher = better)
_RANK_INDICES = {
    "indices": [("silhouette", True), ("calinski_harabasz", True), ("davies_bouldin", False)],
    "indices_vs_null": [("sil_adv", True), ("CH_ratio", True), ("DB_advantage", True)],
}


def _index_rank(full, allowed, rank_by):
    """
    Order of the allowed rows by the three internal indices: each index is ranked among the
    allowed rows (1 = best), the mean of the three ranks decides, silhouette breaks ties.
    Returns (order = list of index values, mean rank Series for the allowed rows).
    """
    sub = full.loc[allowed]
    if sub.empty:
        return [], pd.Series(dtype=float)
    ranks = [sub[c].astype(float).rank(ascending=not higher, method="min")
             for c, higher in _RANK_INDICES[rank_by]]
    mean_rank = pd.concat(ranks, axis=1).mean(axis=1)
    key = pd.DataFrame({"r": mean_rank, "s": -sub["silhouette"].astype(float)})
    return list(key.sort_values(["r", "s"]).index), mean_rank


def _add_stability(full, specs, data, cols, groups, n_resamples, seeds, random_state):
    # stability (cluster_stability) for the settings in `specs` ({row key: spec}); other rows
    # keep what they have (NaN if never computed)
    for c in _STAB_COLUMNS:
        if c not in full:
            full[c] = np.nan
    if not specs:
        return full
    st = cluster_stability(data, cols, specs, n_resamples=n_resamples, scheme="subsample",
                           frac=0.8, seeds=seeds, random_state=random_state,
                           groups=groups).summary
    for key in specs:
        for c in _STAB_COLUMNS:
            full.loc[key, c] = st.loc[key, c]
    return full


def _report_k_method(data, cols, name, spec, ks, groups, reference, n_best, exclude_k, rank_by,
                     ps_threshold, alpha, fallback, null, n_null, ps_splits, n_resamples, seeds,
                     random_state):
    # all k of one method: indices, null comparison, PS, ranking; stability for the shown rows
    sw = cluster_sweep(data, cols, spec, "n_clusters", ks, reference=reference, groups=groups,
                       ps_splits=ps_splits, random_state=random_state)
    nul = null_comparison_method(data, cols, spec, ks, null=null, n_null=n_null, groups=groups,
                                 random_state=random_state)
    full = sw.table.astype(float).copy()
    full["sil_adv"] = nul.table["sil_real"] - nul.table["sil_null_mean"]
    for c in ("sil_p", "CH_ratio", "CH_p", "DB_advantage", "DB_p"):
        full[c] = nul.table[c]
    full["excluded"] = full.index.isin(list(exclude_k))
    if rank_by == "rule":
        sel = select_k(nul, sw.table, ps_threshold=ps_threshold, alpha=alpha,
                       exclude_k=exclude_k, fallback=fallback)
        full["rank"] = sel.table["rank"].astype(float)
        _, mean_rank = _index_rank(full, ~full["excluded"], "indices")
    else:
        order, mean_rank = _index_rank(full, ~full["excluded"], rank_by)
        full["rank"] = pd.Series(range(1, len(order) + 1), index=order,
                                 dtype=float).reindex(full.index)
    full["index rank"] = mean_rank.reindex(full.index)
    full["valid"] = True
    full["setting"] = [f"k={k}" for k in full.index]
    full = full.astype(object)
    shown = [k for k in full.index if pd.notna(full.at[k, "rank"]) and full.at[k, "rank"] <= n_best]
    # excluded k are not ranked, but they stay in the report for comparison (rank "excl.")
    shown += [k for k in full.index if full.at[k, "excluded"]]
    full = _add_stability(full, {k: {**spec, "n_clusters": k} for k in shown}, data, cols, groups,
                          n_resamples, seeds, random_state)
    full.index = pd.Index([str(k) for k in full.index], name="value")
    return name, _FAMILY[spec["method"]], full


def _report_density(data, cols, name, sweep, groups, n_best, exclude_k, max_noise,
                    n_resamples, seeds, random_state):
    # parameter grid of a density-based method: settings with >= 2 clusters and noise <= max_noise
    # ranked by the three internal indices (computed without noise), then the remaining settings
    # with >= 2 clusters; settings that find an excluded number of clusters are not ranked
    full = sweep.table.astype(float).copy()
    two = full["n_clusters"] >= 2
    ok = two & (full["noise %"] <= max_noise)
    excluded = full["n_clusters"].isin(list(exclude_k))
    order_ok, mean_rank = _index_rank(full, ok & ~excluded, "indices")
    order_rest, _ = _index_rank(full, two & ~ok & ~excluded, "indices")
    order = order_ok + order_rest
    full["rank"] = pd.Series(range(1, len(order) + 1), index=order,
                             dtype=float).reindex(full.index)
    full["index rank"] = mean_rank.reindex(full.index)
    full["valid"] = ok
    full["excluded"] = excluded
    full["setting"] = [f"{PARAM_LABELS[sweep.param]}={v:g}" for v in full.index]
    full = full.astype(object)
    # excluded settings stay in the report (rank "excl."): for each excluded number of clusters
    # its best setting (noise limit met first, then silhouette); a method with fewer than n_best
    # ranked settings is filled with further excluded ones, so every method appears
    ex = full[two & excluded].copy()
    ex["_ok"] = ok[ex.index].astype(bool)
    ex["_s"] = ex["silhouette"].astype(float)
    ex = ex.sort_values(["_ok", "_s"], ascending=False)
    shown = list(ex.drop_duplicates("n_clusters").index)
    shown += [v for v in ex.index if v not in shown][:max(0, n_best - len(order) - len(shown))]
    top = order[:n_best] + shown
    full = _add_stability(full, {v: {**sweep.spec, sweep.param: v} for v in top}, data, cols,
                          groups, n_resamples, seeds, random_state)
    full.index = pd.Index([f"{v:g}" for v in full.index], name="value")
    return name, "density", full


def _stability_rows(data, cols, spec, ks, groups, n_resamples, seeds, random_state):
    # stability of one method at extra k values -> {k: {column: value}}
    st = cluster_stability(data, cols, {k: {**spec, "n_clusters": k} for k in ks},
                           n_resamples=n_resamples, scheme="subsample", frac=0.8, seeds=seeds,
                           random_state=random_state, groups=groups).summary
    return {k: {c: st.loc[k, c] for c in _STAB_COLUMNS} for k in ks}


def best_k_report(data, cols, methods, k_range, groups, density=None, reference=None, n_best=3,
                  exclude_k=(), rank_by="indices", ps_threshold=0.8, alpha=0.05, fallback="ps",
                  null="gaussian_family", n_null=99, ps_splits=20, max_noise=30,
                  n_resamples=100, seeds=range(10), random_state=0, n_jobs=-1, verbose=True):
    """
    Reporting table: the best k of EVERY method, the most common best k across methods, and
    the mean difference of all validation measures between that k and the excluded k.

    methods: {name: run_clustering parameters without n_clusters} - methods with k
             (K-Means, K-Medoids, GMM of each covariance type, hierarchical linkages).
    density: {name: cluster_sweep result} - density-based methods (HDBSCAN, DBSCAN, OPTICS),
             ranked over their parameter grid; their "k" = the number of clusters they find
             (only settings with noise <= max_noise compete first).

    rank_by - how the k of each method are ranked (k in exclude_k never):
      "indices"          (default) the three internal validation indices: silhouette (higher),
                         Calinski-Harabasz (higher), Davies-Bouldin (lower); each ranks the k,
                         the mean of the three ranks decides (column "mean index rank"),
                         silhouette breaks ties;
      "indices_vs_null"  the same three indices relative to the null model (silhouette and DB
                         advantage, CH ratio) - corrects for indices that change with k even in
                         data without clusters; density-based methods use "indices";
      "rule"             the select_k rule (PS >= ps_threshold and p <= alpha, then `fallback`).
    Prediction strength, comparison with the null model, stability and ARI / AMI / NMI with
    `reference` are REPORTED for every row but do not decide the ranking (except "rule").

    exclude_k: k never ranked (e.g. the trivial k = 2); they stay in the table as rank "excl."
               with all measures (density: the best setting finding that many clusters).

    Returns an object with fields:
        best       - method x rank 1..n_best: the best k (density: number of clusters, setting;
                     ⚠ = the setting exceeds the noise limit)
        common     - k -> in how many methods it is the best k / in the top n_best (density
                     methods vote only with settings within the noise limit)
        best_k     - the most common best k (ties -> the one more often in the top n_best,
                     then the smaller k)
        table      - per method: the n_best ranked rows + the excluded k, all measures
        mean_diff  - mean over the methods with k of every measure at best_k and at each
                     excluded k, their difference and which is better
        diff_by_method - the same difference for each method separately
        full       - all k / settings of all methods (stability only where computed)
    Methods run in parallel (joblib, n_jobs). Computation: several minutes.
    """
    from joblib import Parallel, delayed

    if rank_by not in ("indices", "indices_vs_null", "rule"):
        raise ValueError('rank_by must be "indices", "indices_vs_null" or "rule"')
    ks = list(k_range)
    excl = [k for k in exclude_k if k in ks]
    jobs = [delayed(_report_k_method)(data, cols, name, spec, ks, groups, reference, n_best,
                                      exclude_k, rank_by, ps_threshold, alpha, fallback, null,
                                      n_null, ps_splits, n_resamples, seeds, random_state)
            for name, spec in methods.items()]
    jobs += [delayed(_report_density)(data, cols, name, sw, groups, n_best, exclude_k, max_noise,
                                      n_resamples, seeds, random_state)
             for name, sw in (density or {}).items()]
    results = Parallel(n_jobs=n_jobs)(jobs)

    parts = []
    for name, family, full in results:
        full = full.copy()
        full.insert(0, "method", name)
        full.insert(0, "family", family)
        parts.append(full.reset_index())
    full = pd.concat(parts, ignore_index=True)
    cols_out = [c for c in _REPORT_COLUMNS if c in full.columns]
    num = [c for c in cols_out + ["rank"] if c != "setting"]
    full[num] = full[num].apply(pd.to_numeric, errors="coerce")
    full["excluded"] = full["excluded"].astype(bool)
    full["valid"] = full["valid"].astype(bool)
    order = list(dict.fromkeys(full["method"]))
    is_k = full["family"] != "density"

    # most common best k (rank 1) across ALL methods (density: number of clusters found);
    # a density method whose best setting exceeds the noise limit does not vote
    ranked = full[full["rank"].notna() & (full["rank"] <= n_best)].copy()
    first_all = ranked[ranked["rank"] == 1]
    no_vote = list(first_all.loc[~first_all["valid"], "method"])
    first = first_all[first_all["valid"]]
    ranked_v = ranked[ranked["valid"]]
    common = pd.DataFrame({
        "best k in (methods)": first.groupby("n_clusters")["method"].nunique(),
        f"in top {n_best} of (methods)": ranked_v.groupby("n_clusters")["method"].nunique(),
        "methods where it is the best k": first.groupby("n_clusters")["method"]
                                               .agg(lambda s: ", ".join(s)),
    }).fillna({"best k in (methods)": 0, f"in top {n_best} of (methods)": 0,
               "methods where it is the best k": ""})
    common.index = common.index.astype(int).rename("k")
    common["best k in (methods)"] = common["best k in (methods)"].astype(int)
    common[f"in top {n_best} of (methods)"] = common[f"in top {n_best} of (methods)"].astype(int)
    common = common.sort_values(["best k in (methods)", f"in top {n_best} of (methods)"],
                                ascending=False, kind="stable")
    best_k = int(common.index[0])

    # stability at best_k (and the excluded k) for every method with k, for the mean difference
    need = {}
    for name in order:
        rows = full[(full["method"] == name) & is_k]
        if rows.empty:
            continue
        missing = [k for k in [best_k] + excl
                   if rows.loc[rows["n_clusters"] == k, "ARI resamples: mean"].isna().all()]
        if missing:
            need[name] = missing
    if need:
        extra = Parallel(n_jobs=n_jobs)(
            delayed(_stability_rows)(data, cols, methods[name], ks_, groups, n_resamples, seeds,
                                     random_state) for name, ks_ in need.items())
        for name, res in zip(need, extra):
            for k, vals in res.items():
                mask = (full["method"] == name) & (full["n_clusters"] == k) & is_k
                for c, v in vals.items():
                    full.loc[mask, c] = v

    # table: ranked rows + excluded rows (those with computed stability)
    ranked = full[full["rank"].notna() & (full["rank"] <= n_best)].copy()
    shown_ex = full[full["rank"].isna() & full["excluded"]
                    & full["ARI resamples: mean"].notna()].copy()
    shown_ex["rank"] = n_best + 1
    rows = pd.concat([ranked, shown_ex])
    rows["_m"] = rows["method"].map(order.index)
    rows = rows.sort_values(["_m", "rank", "silhouette"], ascending=[True, True, False])
    rows["rank"] = [str(int(r)) if r <= n_best else "excl." for r in rows["rank"]]
    table = rows.set_index(["family", "method", "rank"])[cols_out].rename(columns=_REPORT_COLUMNS)

    # best: method x rank -> k (density: "k (setting)")
    lab = ranked.assign(label=[f"{int(n)}" if fam != "density" else
                               f"{int(n)} ({s})" + ("" if v else f" ⚠ noise > {max_noise}%")
                               for n, fam, s, v in zip(ranked["n_clusters"], ranked["family"],
                                                       ranked["setting"], ranked["valid"])])
    best = lab.pivot(index="method", columns="rank", values="label").reindex(order)
    best.columns = [f"rank {int(r)}" for r in best.columns]

    # mean difference over the methods with k: best_k vs each excluded k
    measures = [c for c in cols_out if _REPORT_COLUMNS[c] in _DIRECTION]
    kfull = full[is_k].set_index(["method", "n_clusters"])[measures].rename(columns=_REPORT_COLUMNS)
    mean_diff, diff_by_method = None, None
    if excl:
        at_best = kfull.xs(best_k, level="n_clusters")
        md = {f"k = {best_k} (mean)": at_best.mean()}
        dbm = {}
        for k in excl:
            at_ex = kfull.xs(k, level="n_clusters")
            md[f"k = {k} (mean)"] = at_ex.mean()
            md[f"difference (k={best_k} − k={k})"] = (at_best - at_ex).mean()
            dbm[f"k={best_k} − k={k}"] = at_best - at_ex
        mean_diff = pd.DataFrame(md)
        for k in excl:
            dcol = mean_diff[f"difference (k={best_k} − k={k})"]
            mean_diff[f"better (vs k={k})"] = [
                "—" if _DIRECTION[m] == 0 or not np.isfinite(d) or d == 0 else
                (f"k = {best_k}" if np.sign(d) == _DIRECTION[m] else f"k = {k}")
                for m, d in dcol.items()]
        diff_by_method = pd.concat(dbm, axis=1) if len(dbm) > 1 else next(iter(dbm.values()))

    full_out = (full.set_index(["family", "method", "value"])
                [["rank", "excluded"] + cols_out].rename(columns=_REPORT_COLUMNS))
    if verbose:
        n_methods = len(order) - len(no_vote)
        top = common.iloc[0]
        print(f"Ranking: {rank_by}; k excluded from ranking (shown as 'excl.'): {excl or 'none'}")
        print(f"Most common best k: k = {best_k} - the best k in {top.iloc[0]} of {n_methods} "
              f"methods, in the top {n_best} of {int(top.iloc[1])}.")
        if no_vote:
            print(f"Not counted (no setting with noise <= {max_noise}%): {', '.join(no_vote)}.")
        if len(common) > 1:
            print("Next: " + "; ".join(f"k = {k} (best in {int(r.iloc[0])}, top {n_best} in "
                                      f"{int(r.iloc[1])})" for k, r in common.iloc[1:4].iterrows()))
    return SimpleNamespace(best=best, common=common, best_k=best_k, table=table,
                           mean_diff=mean_diff, diff_by_method=diff_by_method, full=full_out,
                           exclude_k=excl, rank_by=rank_by)


def decide(name, selection, overrides=None, log=None):
    """
    Value of parameter `name`: from the rule (selection = result of select_k / select_density) or
    from a manual override overrides[name] = (value, justification) - a justification is required.
    The decision is printed and appended to `log` (list -> decision table in the notebook).
    """
    overrides = overrides or {}
    value, how, why = selection.value, "rule", selection.reason
    if name in overrides:
        value, why = overrides[name]
        if not str(why).strip():
            raise ValueError(f"Override {name!r} requires a justification: OVERRIDES[{name!r}] = "
                             f"(value, 'why').")
        how = f"manual override (rule: {selection.value})"
    warn = "" if selection.met or how != "rule" else "⚠ "
    print(f"{warn}DECISION {name} = {value} [{how}]: {why}")
    if log is not None:
        log.append({"parameter": name, "value": value, "source": how,
                    "rule met": selection.met, "justification": why})
    return value


def show_sweep(sweep, selected=None, decimals=3):
    """Parameter sweep table (cluster_sweep); silhouette of the selected value in green."""
    t = sweep.table.astype(float).round(decimals)
    t = t.dropna(axis=1, how="all")  # e.g. BIC outside GMM
    shown = t.astype(object)
    if selected is not None and selected in t.index:
        shown.at[selected, "silhouette"] = (f'<b style="color:{SELECTED_COLOR}">'
                                            f'{t.at[selected, "silhouette"]} ★</b>')
    print(f"{sweep.name}: {PARAM_LABELS[sweep.param]} = {sweep.values[0]}…{sweep.values[-1]}"
          + (f", selected: {selected}" if selected is not None else ""))
    display(HTML(shown.to_html(escape=False)))


def k_distance_knee(data, cols, k=None):
    """eps at the knee of the k-distance plot (as in plot_k_distance; default k = 2 × n features)."""
    X = _prepare_X(data, cols).to_numpy()
    k = k or 2 * X.shape[1]
    dist, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    d = np.sort(dist[:, -1])
    return float(d[_elbow(np.arange(len(d)), d, increasing=True)])


def plot_k_distance(data, cols, k=None, eps=None):
    """
    k-distance plot for choosing eps in DBSCAN.

    For each point: distance to its k-th nearest neighbor, sorted in ascending order.
    eps is chosen at the "knee" of the curve (where the distances start to grow quickly):
    points above it are noise candidates. k = min_samples; default 2 × number of features
    (rule of Sander et al., 1998). The knee is marked automatically (_elbow).
    eps: number or list - selected values as horizontal lines (+ % of points above).
    Returns the sorted distances.
    """
    X = _prepare_X(data, cols).to_numpy()
    k = k or 2 * X.shape[1]
    # k + 1, because the nearest neighbor of every point is the point itself (distance 0)
    dist, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    d = np.sort(dist[:, -1])

    plt.figure(figsize=(8, 4.5))
    plt.plot(d, color="#2a78d6", lw=2)
    # auxiliary percentile lines - typical knee locations
    for q in (90, 95):
        plt.axhline(np.percentile(d, q), ls=":", color="gray")
        plt.text(0, np.percentile(d, q), f" {q}th percentile = {np.percentile(d, q):.2f}",
                 va="bottom", fontsize=8, color="gray")
    # knee found automatically (point farthest below the line joining the curve's ends)
    i_knee = _elbow(np.arange(len(d)), d, increasing=True)
    plt.plot(i_knee, d[i_knee], "o", color="#222222", ms=8,
             label=f"knee: eps ≈ {d[i_knee]:.2f} ({100 * (d > d[i_knee]).mean():.1f}% above)")
    # selected eps: points above the line are not core points (noise candidates)
    for e in np.atleast_1d(eps if eps is not None else []):
        plt.axhline(e, ls="--", color="#e34948", lw=1.2,
                    label=f"eps = {e} ({100 * (d > e).mean():.1f}% above)")
    plt.xlabel("points (sorted)")
    plt.ylabel(f"distance to neighbor {k}")
    plt.title(f"k-distance (k = min_samples = {k})")
    plt.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.show()
    return d


def plot_optics_reachability(res, reference=None, colors=None, order=None, eps=None, title=None):
    """
    OPTICS reachability plot for a result of run_clustering(method="optics").

    Images in OPTICS order (neighbors next to each other), bar height = reachability
    distance. Cluster = a "valley" (run of low bars) bounded by high bars.
    Deep, wide valleys = dense, distinct clusters; a flat profile = no density
    structure. Bar color = cluster (noise gray).

    eps: number or list -> horizontal line; cutting the plot at this height corresponds to
         DBSCAN(eps, min_samples of this OPTICS): valleys below the line are DBSCAN clusters.
    reference, colors, order: label strip (e.g. target_emotion) below the plot.
    """
    model = res.model
    o = model.ordering_
    reach = model.reachability_[o].copy()
    # the first point (and starts of disconnected parts) has reachability ∞ -> drawn at the top
    top = np.nanmax(reach[np.isfinite(reach)]) * 1.05
    reach[~np.isfinite(reach)] = top
    lab = res.labels.iloc[o]

    fig, ax = plt.subplots(figsize=(15, 4.5))
    ax.bar(np.arange(len(reach)), reach, width=1.0, linewidth=0,
           color=[cluster_color(c) for c in lab])
    for e in np.atleast_1d(eps if eps is not None else []):
        ax.axhline(e, ls="--", color="#222222", lw=1, label=f"eps = {e} (DBSCAN-type cut)")
    ax.set_xlim(-0.5, len(reach) - 0.5)
    ax.set_ylabel("reachability distance")
    ax.set_xticks([])
    handles = _cluster_handles(res.labels)
    if eps is not None:
        handles += ax.get_legend_handles_labels()[0]
    ax.legend(handles=handles, fontsize=7, loc="upper right")

    if reference is not None:
        div = make_axes_locatable(ax)
        rgb, ref_colors, levels = _label_strip(reference.reindex(lab.index), colors, order)
        _add_strip(div, rgb, "bottom", size="6%", pad=0.05)
        present = set(reference.dropna())
        fig.legend(handles=[Patch(color=ref_colors[v], label=v) for v in levels
                            if v in present and v in ref_colors],
                   loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    ax.set_title(title or f"OPTICS: reachability plot - {res.name}"
                 + (" (strip: target emotion)" if reference is not None else ""))
    fig.tight_layout()
    plt.show()


def hdbscan_condensed_tree(res):
    """
    HDBSCAN condensed tree (like `condensed_tree_` in the hdbscan package) from a result of
    run_clustering(method="hdbscan"). sklearn does not expose it publicly, so we compute it
    from the stored single-linkage tree with the same function that sklearn uses.

    Returns a DataFrame: parent, child, lambda (= 1 / distance), child_size. child < n is an
    image "falling out" of cluster parent; child ≥ n is a subcluster.
    """
    from sklearn.cluster._hdbscan._tree import _condense_tree
    model = res.model
    tree = pd.DataFrame(_condense_tree(model._single_linkage_tree_, model.min_cluster_size))
    tree = tree.rename(columns={"value": "lambda", "cluster_size": "child_size"})
    # identical images (distance 0) have λ = ∞ -> replaced with the largest finite value
    finite = tree["lambda"][np.isfinite(tree["lambda"])]
    tree["lambda"] = tree["lambda"].where(np.isfinite(tree["lambda"]), finite.max())
    return tree


def plot_hdbscan_condensed_tree(res, title=None):
    """
    HDBSCAN condensed tree (icicle plot, as in the hdbscan package).

    Vertical axis: λ = 1 / distance (down = higher density). Each "icicle" is a candidate
    cluster: it starts when it splits off from its parent, and its width = number of images,
    which shrinks as individual images drop off as less dense. It ends with a split
    into two subclusters (horizontal line) or with dissolution.
    Icicle area ≈ cluster stability; HDBSCAN selects the set of clusters with the largest total
    stability. Selected clusters = colored (colors as in the other plots),
    others = gray. Images that dropped off before the selected cluster = noise.
    """
    tree = hdbscan_condensed_tree(res)
    n = len(res.labels)
    root = int(tree["parent"].min())
    is_cl = tree["child"] >= n
    cl_rows, pt_rows = tree[is_cl], tree[~is_cl]
    children = cl_rows.groupby("parent")["child"].apply(list).to_dict()
    birth = dict(zip(cl_rows["child"], cl_rows["lambda"]))
    birth[root] = 0.0
    size = dict(zip(cl_rows["child"], cl_rows["child_size"]))
    size[root] = n
    nodes = [root] + cl_rows["child"].tolist()

    # images in each tree cluster (directly + in subclusters), from the leaves upwards
    points = {c: set(pt_rows.loc[pt_rows["parent"] == c, "child"]) for c in nodes}
    for c in sorted(nodes, reverse=True):  # children have larger numbers than their parents
        for ch in children.get(c, []):
            points[c] |= points[ch]

    # which tree nodes correspond to the resulting clusters: largest Jaccard
    selected = {}
    lab = res.labels.to_numpy()
    for L in sorted(set(lab) - {-1}):
        members = set(np.where(lab == L)[0])
        jac = {c: len(members & points[c]) / len(members | points[c]) for c in nodes}
        selected[max(jac, key=jac.get)] = L

    # layout: each node occupies an interval of width = its size; children lie
    # inside the parent's interval, evenly spaced (images that dropped off earlier)
    lo = {root: 0.0}
    stack = [root]
    while stack:
        c = stack.pop()
        kids = children.get(c, [])
        if not kids:
            continue
        gap = (size[c] - sum(size[k] for k in kids)) / (len(kids) + 1)
        x = lo[c] + gap
        for k in kids:
            lo[k] = x
            x += size[k] + gap
            stack.append(k)

    fig, ax = plt.subplots(figsize=(13, 6))
    for c in nodes:
        rows = tree[tree["parent"] == c]
        death = rows["lambda"].max() if len(rows) else birth[c]
        drops = np.sort(pt_rows.loc[pt_rows["parent"] == c, "lambda"].to_numpy())
        # icicle width at successive λ levels (shrinks with every image that drops off)
        ys = np.concatenate([[birth[c]], drops, [death]])
        widths = size[c] - np.concatenate([[0], np.arange(1, len(drops) + 1), [len(drops)]])
        cx = lo[c] + size[c] / 2
        is_sel = c in selected
        ax.fill_betweenx(ys, cx - widths / 2, cx + widths / 2, step="post", linewidth=0,
                         color=cluster_color(selected[c]) if is_sel else "#d4d4d4",
                         alpha=1.0 if is_sel else 0.9, zorder=2 if is_sel else 1)
        kids = children.get(c, [])
        if kids:
            xs = [lo[k] + size[k] / 2 for k in kids]
            ax.hlines(birth[kids[0]], min(xs), max(xs), color="#444444", lw=1, zorder=3)
        if is_sel:
            ax.text(cx, birth[c], f"cluster {selected[c]}\n(n={(lab == selected[c]).sum()})",
                    ha="center", va="bottom", fontsize=8, color="#222222", zorder=4)

    ax.invert_yaxis()
    ax.set_ylim(tree["lambda"].max() * 1.02, -tree["lambda"].max() * 0.06)
    ax.set_xlim(0, n)
    ax.set_xticks([])
    ax.set_ylabel("λ = 1 / distance")
    ax.set_xlabel("width = number of images in the cluster")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title or f"HDBSCAN: condensed tree - {res.name} "
                          f"(color = selected cluster, gray = rejected)")
    fig.tight_layout()
    plt.show()
    return tree


def cluster_crosstab(labels, reference, order=None):
    """Table: rows = reference labels (e.g. target_emotion), columns = clusters."""
    table = pd.crosstab(reference.reindex(labels.index), labels)
    return table.reindex(order) if order is not None else table


def plot_cluster_profiles(data, cols, labels, title="Cluster profiles", figsize=None,
                          stat="mean"):
    """
    Heatmap: mean (stat="mean") or median (stat="median") of each feature in each
    cluster (row = cluster, n = size).
    For standardized data 0 = an average image, values in SD units.
    """
    prof = data.loc[labels.index, cols].groupby(labels).agg(stat)
    sizes = labels.value_counts()
    codes = prof.index.tolist()
    prof.index = [f"{'noise' if c == -1 else c} (n={sizes[c]})" for c in prof.index]
    # color scale symmetric around 0, so that color = direction of deviation from the mean
    m = np.nanmax(np.abs(prof.to_numpy()))

    plt.figure(figsize=figsize or (1.5 + 0.7 * len(cols), 2 + 0.6 * len(prof)))
    ax = sns.heatmap(prof, annot=True, fmt=".1f", cmap="coolwarm", vmin=-m, vmax=m,
                     cbar_kws={"shrink": 0.8})
    # strip with the cluster color on the left (same colors as in the other plots);
    # row labels moved onto the strip
    cax = make_axes_locatable(ax).append_axes("left", size=0.18, pad=0.04)
    cax.imshow(np.array([[to_rgb(cluster_color(c))] for c in codes]), aspect="auto")
    cax.set_xticks([])
    cax.set_yticks(range(len(codes)), prof.index)
    cax.set_ylabel("cluster")
    for side in cax.spines.values():
        side.set_visible(False)
    ax.set_yticks([])
    ax.set_ylabel("")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()
    return prof


AGREEMENT_METRICS = {"ARI": adjusted_rand_score, "AMI": adjusted_mutual_info_score,
                     "NMI": normalized_mutual_info_score}


def partition_agreement(results, reference=None, reference_name="target_emotion",
                        metrics=("ARI", "AMI", "NMI")):
    """
    Agreement of every pair of partitions (results of run_clustering / consensus_clustering) and
    (when `reference` is given) of every partition with the reference labels.

    metrics:
      ARI  adjusted Rand: agreement on image pairs (whether a pair is together / apart in both
           partitions); 0 = as random, 1 = identical. Strict when the numbers of clusters differ.
      AMI  adjusted mutual information: how much we know about one partition knowing the other,
           corrected for chance; 0 = as random, 1 = identical. Better with unequal clusters
           and different numbers of clusters (e.g. 3 HDBSCAN clusters vs 7 GMM).
      NMI  normalized mutual information: the same without chance correction (0..1); grows
           with the number of clusters, so compare it only between partitions with similar k.
    Noise (-1) is treated as a separate group; images present in both partitions are compared.

    Returns an object with fields:
      matrices      {measure: DataFrame method × method} (with a `reference_name` row / column)
      pairs         table: method pair × measures
      vs_reference  table: method × measures against `reference` (None without reference)
    """
    parts = {r.name: r.labels for r in results}
    if reference is not None:
        parts[reference_name] = reference
    names = list(parts)
    matrices = {m: pd.DataFrame(np.eye(len(names)), index=names, columns=names) for m in metrics}
    pairs = {}
    for a, b in combinations(names, 2):
        common = parts[a].dropna().index.intersection(parts[b].dropna().index)
        row = {}
        for m in metrics:
            row[m] = AGREEMENT_METRICS[m](parts[a][common], parts[b][common])
            matrices[m].loc[a, b] = matrices[m].loc[b, a] = row[m]
        pairs[(a, b)] = row

    pairs = pd.DataFrame(pairs).T.rename_axis(["partition A", "partition B"])
    vs_ref = None
    if reference is not None:
        vs_ref = pd.DataFrame({m: matrices[m].loc[[r.name for r in results], reference_name]
                               for m in metrics})
        pairs = pairs.drop(index=reference_name, level="partition B", errors="ignore")
    return SimpleNamespace(matrices=matrices, pairs=pairs, vs_reference=vs_ref,
                           reference_name=reference_name if reference is not None else None)


def plot_agreement_matrices(agr, title=None):
    """
    ARI, AMI and NMI heatmaps side by side (result of partition_agreement). The row / column
    of reference labels (e.g. target_emotion) is separated by a line.
    """
    metrics = list(agr.matrices)
    n = len(next(iter(agr.matrices.values())))
    size = 1 + 0.5 * n
    # separate narrow column for a shared color bar -> heatmaps have equal widths
    fig, axes = plt.subplots(1, len(metrics) + 1, figsize=(size * len(metrics) + 2.5, size),
                             gridspec_kw={"width_ratios": [1] * len(metrics) + [0.04]})
    for i, (ax, m) in enumerate(zip(axes[:-1], metrics)):
        sns.heatmap(agr.matrices[m], annot=True, fmt=".2f", annot_kws={"fontsize": 7},
                    cmap="viridis", vmin=0, vmax=1, ax=ax, cbar=i == 0, cbar_ax=axes[-1])
        if agr.reference_name is not None:
            ax.axhline(n - 1, color="white", lw=3)
            ax.axvline(n - 1, color="white", lw=3)
        ax.set_title(m)
        ax.tick_params(labelsize=7)
        if i > 0:
            ax.set_yticks([])
    fig.suptitle(title or "Partition agreement: ARI / AMI / NMI")
    fig.tight_layout()
    plt.show()


def plot_partition_agreement(results, metric="ARI", title=None, reference=None,
                             reference_name="target_emotion"):
    """
    Agreement of every pair of partitions with one measure (heatmap); metric: "ARI", "AMI" or
    "NMI" (described in partition_agreement). reference -> extra row / column with the labels.
    High agreement of different methods = the structure does not depend on one method's assumptions.
    """
    M = partition_agreement(results, reference, reference_name, metrics=(metric,)).matrices[metric]
    names = M.index

    plt.figure(figsize=(1.5 + 0.8 * len(names), 1 + 0.6 * len(names)))
    sns.heatmap(M, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1, square=True,
                cbar_kws={"shrink": 0.8})
    plt.title(title or f"Partition agreement ({metric})")
    plt.tight_layout()
    plt.show()
    return M


# ---------------------------------------------------------------------------
# Structure and quality of partitions
#
# A common 2D layout (PCA, t-SNE, UMAP computed once) for all methods, so that plots of
# different algorithms are comparable. Cluster colors: cluster_color.
# ---------------------------------------------------------------------------

def embed_2d(data, cols, methods=("pca", "tsne", "umap"), random_state=42, tsne_params=None,
             umap_params=None):
    """
    2D projections computed ONCE, for drawing all partitions in the same layout.

    Returns {name: DataFrame (images × 2 axes)}; PCA axis names include % of variance.
    tsne_params / umap_params: run_embedding parameters (e.g. {"perplexity": 50}).
    """
    out = {}
    for m in methods:
        if m == "pca":
            res = run_pca(data, cols, n_components=2, verbose=False)
            sc = res.scores[["PC1", "PC2"]]
            sc.columns = [f"PC{i + 1} ({res.explained.iloc[i]:.1%})" for i in range(2)]
            out["PCA"] = sc
        else:
            params = (tsne_params if m == "tsne" else umap_params) or {}
            res = run_embedding(data, cols, method=m, n_components=2, random_state=random_state,
                                **params)
            out["t-SNE" if m == "tsne" else "UMAP"] = res.scores
    return out


def _labels_trace(xy, values, color_of, customdata, size):
    # points colored by labels; noise / missing at the bottom, then the rest in random
    # order (no group systematically hides another) - hence one trace
    # per panel rather than one trace per group (plotly draws traces in sequence)
    noise = (values.isna() | (values == -1)).to_numpy()
    rest = np.flatnonzero(~noise)
    o = np.concatenate([np.flatnonzero(noise),
                        rest[np.random.default_rng(0).permutation(len(rest))]])
    return go.Scatter(
        x=xy.iloc[o, 0], y=xy.iloc[o, 1], mode="markers", customdata=customdata[o],
        hovertemplate=HOVER_TEMPLATE, showlegend=False,
        marker=dict(size=np.where(noise[o], size * 0.75, size),
                    color=[NOISE_COLOR if noise[i] else color_of(values.iloc[i]) for i in o],
                    line=dict(color="white", width=0.3)))


def _legend_entry(name, color, legend="legend"):
    # legend entry without points on the plot (point colors are in one trace per panel)
    return go.Scatter(x=[None], y=[None], mode="markers", name=name, legend=legend,
                      marker=dict(size=9, color=color), hoverinfo="skip")


def plot_embedding_pairs(emb, res, reference=None, colors=None, order=None, title=None,
                         marker_size=5, images=None):
    """
    One partition in the same 2D layout as all the others (result of embed_2d).

    Columns = projections (PCA, t-SNE, UMAP). Top row = reference labels
    (e.g. target_emotion, colors `colors`), bottom = clusters (cluster_color colors, noise gray).
    The pair of panels one above the other shows which categories go to which
    cluster and where the "borderline" images lie.
    On hover: image name, label and cluster; images=<folder with images>
    -> also an image thumbnail.
    """
    names = list(emb)
    rows = 2 if reference is not None else 1
    titles = ([f"{n}: labels" for n in names] if reference is not None else []) + \
             [f"{n}: clusters" for n in names]
    fig = make_subplots(rows, len(names), subplot_titles=titles, horizontal_spacing=0.03,
                        vertical_spacing=0.08)
    ref_color = lambda v: colors.get(v, "#cccccc") if colors else "#555555"
    for j, name in enumerate(names, start=1):
        xy = emb[name]
        lab = res.labels.reindex(xy.index)
        info = pd.DataFrame(index=xy.index)
        if reference is not None:
            info["label"] = reference.reindex(xy.index)
        info["cluster"] = lab.map(lambda c: _cluster_name(int(c)), na_action="ignore")
        cd = _hover_info(info, info.columns)
        if reference is not None:
            fig.add_trace(_labels_trace(xy, info["label"], ref_color, cd, marker_size),
                          row=1, col=j)
        fig.add_trace(_labels_trace(xy, lab, cluster_color, cd, marker_size), row=rows, col=j)
        fig.update_xaxes(title_text=xy.columns[0], title_font_size=10, row=rows, col=j)
        fig.update_yaxes(title_text=xy.columns[1], title_font_size=10, row=rows, col=j)

    # legends: labels next to the top row, clusters next to the bottom one
    cluster_legend = "legend"
    if reference is not None and colors:
        present = set(reference.dropna())
        for v in [v for v in (order or colors) if v in present]:
            fig.add_trace(_legend_entry(v, colors[v]), row=1, col=1)
        cluster_legend = "legend2"
    sizes = res.labels.value_counts()
    for c in sorted(sizes.index, key=lambda c: (c == -1, c)):
        fig.add_trace(_legend_entry(_cluster_name(c, sizes[c]), cluster_color(c), cluster_legend),
                      row=1, col=1)

    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    fig.update_layout(title=title or res.name, hovermode="closest",
                      width=330 * len(names) + 230, height=330 * rows + 100,
                      legend=dict(y=1, yanchor="top", font_size=10),
                      legend2=dict(y=0.46, yanchor="top", font_size=10))
    _show(fig, images)


def _fmt_metric(v, fmt):
    return "–" if v is None or pd.isna(v) else format(v, fmt)


def _sweep_annotation(sweep, v, selected):
    # slider step description: partition measures + cluster sizes in their colors
    r = sweep.table.loc[v]
    sil = _fmt_metric(r["silhouette"], ".3f")
    if selected is not None and v == selected:
        sil = f'<span style="color:{SELECTED_COLOR}"><b>{sil} ★ selected by the rule</b></span>'
    parts = [f"<b>{PARAM_LABELS[sweep.param]} = {v:g}</b>", f"clusters: {int(r['n_clusters'])}"]
    if r["noise %"] > 0:
        parts.append(f"noise: {r['noise %']:.1f}%")
    parts += [f"silhouette: {sil}",
              f"Calinski-Harabasz: {_fmt_metric(r['calinski_harabasz'], '.0f')}",
              f"Davies-Bouldin: {_fmt_metric(r['davies_bouldin'], '.3f')}",
              f"BIC: {_fmt_metric(r['BIC'], '.0f')}" if sweep.method == "gmm"
              else "BIC: n/a (GMM only)"]
    if "ARI" in r:
        parts.append(f"ARI with target_emotion: {_fmt_metric(r['ARI'], '.3f')}")
    if "PS" in r:
        parts.append(f"PS: {_fmt_metric(r['PS'], '.2f')}")
    sizes = sweep.labels[v].value_counts()
    legend = "  ".join(f'<span style="color:{cluster_color(c)}">●</span> {_cluster_name(c, sizes[c])}'
                       for c in sorted(sizes.index, key=lambda c: (c == -1, c)))
    return dict(text=" | ".join(parts) + "<br>" + legend, xref="paper", yref="paper", x=0,
                y=1.08, xanchor="left", yanchor="bottom", align="left", showarrow=False,
                font=dict(size=11))


def plot_param_slider(emb, sweep, reference=None, colors=None, order=None, selected=None,
                      title=None, marker_size=5, images=None):
    """
    Partitions of one method for successive parameter values (result of cluster_sweep) on the
    same PCA / t-SNE / UMAP projections (result of embed_2d) - the slider chooses the value
    (k, min_cluster_size, eps, min_samples).

    Top row (when reference is given) = reference labels, fixed; bottom = clusters at the
    chosen value (numbers / colors aligned between successive values, noise gray).
    Above the plot: silhouette, Calinski-Harabasz, Davies-Bouldin, BIC (GMM), ARI with
    `reference` (and PS, if computed) - at the value selected by the rule (`selected`) the
    silhouette is green and the slider shows a star. On hover: image name, label and cluster
    (images=<folder with images> -> also a thumbnail).
    The slider is for exploration (how clusters split and where borderline images lie),
    not for choosing the parameter "by eye": t-SNE / UMAP projections distort distances.
    """
    names = list(emb)
    rows = 2 if reference is not None else 1
    plabel = PARAM_LABELS[sweep.param]
    titles = ([f"{n}: labels" for n in names] if reference is not None else []) + \
             [f"{n}: {sweep.name}" for n in names]
    fig = make_subplots(rows, len(names), subplot_titles=titles, horizontal_spacing=0.03,
                        vertical_spacing=0.08)
    ref_color = lambda v: colors.get(v, "#cccccc") if colors else "#555555"
    start = selected if selected in sweep.values else sweep.values[0]

    def step_style(v, idx):
        lab = sweep.labels[v].reindex(idx)
        color = [NOISE_COLOR if pd.isna(c) or c == -1 else cluster_color(c) for c in lab]
        text = [f"{plabel} = {v:g}: " + ("–" if pd.isna(c) else _cluster_name(int(c))) for c in lab]
        return color, text

    panel_idx, cluster_traces = [], []
    for j, name in enumerate(names, start=1):
        xy = emb[name]
        info = pd.DataFrame(index=xy.index)
        if reference is not None:
            info["label"] = reference.reindex(xy.index)
        cd = pd.DataFrame(_hover_info(info, info.columns), index=xy.index)
        if reference is not None:
            fig.add_trace(_labels_trace(xy, info["label"], ref_color, cd.to_numpy(),
                                        marker_size), row=1, col=j)
        # fixed, random drawing order: no cluster systematically hides the others
        idx = xy.index[np.random.default_rng(0).permutation(len(xy))]
        color, text = step_style(start, idx)
        fig.add_trace(go.Scatter(
            x=xy.loc[idx].iloc[:, 0], y=xy.loc[idx].iloc[:, 1], mode="markers",
            customdata=cd.loc[idx].to_numpy(), text=text, showlegend=False,
            hovertemplate="%{customdata[1]}<br>%{text}<extra></extra>",
            marker=dict(size=marker_size, color=color, line=dict(color="white", width=0.3))),
            row=rows, col=j)
        fig.update_xaxes(title_text=xy.columns[0], title_font_size=10, row=rows, col=j)
        fig.update_yaxes(title_text=xy.columns[1], title_font_size=10, row=rows, col=j)
        panel_idx.append(idx)
        cluster_traces.append(len(fig.data) - 1)

    if reference is not None and colors:
        present = set(reference.dropna())
        for v in [v for v in (order or colors) if v in present]:
            fig.add_trace(_legend_entry(v, colors[v]), row=1, col=1)

    base = [a.to_plotly_json() for a in fig.layout.annotations]  # panel titles
    steps = []
    for v in sweep.values:
        styles = [step_style(v, idx) for idx in panel_idx]
        steps.append(dict(
            method="update", label=f"{v:g}" + (" ★" if v == selected else ""),
            args=[{"marker.color": [s[0] for s in styles], "text": [s[1] for s in styles]},
                  {"annotations": base + [_sweep_annotation(sweep, v, selected)]},
                  cluster_traces]))
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    fig.update_layout(
        title=dict(text=title or f"{sweep.name}: partitions at different {plabel}", y=0.99,
                   yanchor="top"),
        annotations=base + [_sweep_annotation(sweep, start, selected)],
        sliders=[dict(active=sweep.values.index(start), steps=steps, pad=dict(t=40),
                      currentvalue=dict(prefix=f"{plabel} = "))],
        hovermode="closest", width=330 * len(names) + 230, height=330 * rows + 290,
        margin=dict(t=150), legend=dict(y=1, yanchor="top", font_size=10))
    _show(fig, images)
    return fig


def plot_silhouettes(data, cols, results, ncols=3):
    """
    Silhouette plot for each partition: each image = a horizontal bar with the length of its
    silhouette, grouped by cluster and sorted in descending order (color = cluster).

    Image silhouette: (b − a) / max(a, b), a = mean distance to images in its own cluster,
    b = to the nearest other cluster. Close to 1 = well assigned, around 0 = on the border,
    < 0 = closer to another cluster (probably misassigned).
    A good cluster: a wide "knife" far to the right of the mean (dashed line), few
    negative values. Noise (-1) omitted.

    Returns a table: (method, cluster) -> n, mean silhouette, % negative.
    """
    nrows = int(np.ceil(len(results) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.2 * nrows), squeeze=False)
    rows = {}
    for ax, r in zip(axes.flat, results):
        lab = r.labels[r.labels != -1]
        if lab.nunique() < 2:
            # silhouette requires at least 2 clusters (e.g. HDBSCAN that labeled everything noise)
            ax.text(0.5, 0.5, "fewer than 2 clusters\n(silhouette undefined)", ha="center",
                    va="center", fontsize=9, color="#333333", transform=ax.transAxes)
            ax.set_title(r.name, fontsize=9)
            ax.set_axis_off()
            continue
        X = data.loc[lab.index, cols].to_numpy()
        sil = pd.Series(silhouette_samples(X, lab.to_numpy()), index=lab.index)
        y = 0
        for c in sorted(lab.unique()):
            v = np.sort(sil[lab == c].to_numpy())[::-1]
            ax.fill_betweenx(np.arange(y, y + len(v)), 0, v, color=cluster_color(c), linewidth=0)
            ax.text(-0.02, y + len(v) / 2, str(c), ha="right", va="center", fontsize=8)
            rows[(r.name, c)] = {"n": len(v), "silhouette": v.mean(),
                                 "% negative": 100 * (v < 0).mean()}
            y += len(v) + 10  # gap between clusters
        ax.axvline(sil.mean(), color="#222222", ls="--", lw=1)
        noise = 100 * (r.labels == -1).mean()
        ax.set_title(f"{r.name}\nmean = {sil.mean():.2f}"
                     + (f", noise {noise:.0f}% omitted" if noise else ""), fontsize=9)
        ax.set_xlim(-0.4, 1)
        ax.set_yticks([])
        ax.set_xlabel("silhouette")
    for ax in axes.flat[len(results):]:
        ax.set_axis_off()
    fig.tight_layout()
    plt.show()
    return pd.DataFrame(rows).T.rename_axis(["method", "cluster"])


def plot_gmm_membership(data, cols, res, emb, uncertain=0.8, title=None, images=None):
    """
    GMM membership probabilities (result of run_clustering(method="gmm")).

    GMM gives each image a probability of belonging to each cluster.
    Uncertainty = 1 − max p (0 = certain assignment, close to 1 − 1/k = an image "in between").
    Top row: uncertainty maps in the embed_2d layouts (darker = more uncertain).
    Bottom: each image's probabilities as a stacked bar (color = cluster),
    images grouped by cluster and sorted from the most certain. Colored "notches" of
    other clusters = images shared between clusters.
    On hover over a point / bar: image name, cluster and probabilities;
    images=<folder with images> -> also an image thumbnail.

    uncertain: max p threshold below which an image counts as uncertainly assigned.
    Returns an object: proba (images × clusters), summary (per cluster: n, mean max p,
    % uncertain).
    """
    lab = res.labels
    X = data.loc[lab.index, cols].to_numpy()
    P = res.model.predict_proba(X)
    # predict_proba columns = component numbers in the model -> cluster numbers in labels
    # (a component that won for no image gets the next free number)
    nxt = max(res.label_map.values()) + 1
    col_ids = []
    for c in range(P.shape[1]):
        if c in res.label_map:
            col_ids.append(res.label_map[c])
        else:
            col_ids.append(nxt)
            nxt += 1
    P = pd.DataFrame(P, index=lab.index, columns=col_ids).sort_index(axis=1)
    pmax = P.max(axis=1)
    unc = 1 - pmax

    # image description in the tooltip (same data on the maps and on the bars)
    info = pd.DataFrame({"cluster": lab.map(_cluster_name), "max p": pmax, "uncertainty": unc})
    info = info.join(P.rename(columns=lambda c: f"p ({_cluster_name(c)})"))
    cd = pd.DataFrame(_hover_info(info, info.columns), index=lab.index)

    names = list(emb)
    n = len(names)
    fig = make_subplots(2, n, specs=[[{}] * n, [{"colspan": n}] + [None] * (n - 1)],
                        row_heights=[0.57, 0.43], vertical_spacing=0.1, horizontal_spacing=0.03,
                        subplot_titles=[f"{name}: uncertainty (1 − max p)" for name in names])
    # most uncertain on top
    o = unc.sort_values().index
    for j, name in enumerate(names, start=1):
        xy = emb[name].loc[o]
        fig.add_trace(go.Scatter(
            x=xy.iloc[:, 0], y=xy.iloc[:, 1], mode="markers", customdata=cd.loc[o].to_numpy(),
            hovertemplate=HOVER_TEMPLATE, showlegend=False,
            marker=dict(size=6, color=unc[o], coloraxis="coloraxis",
                        line=dict(color="#bbbbbb", width=0.3))), row=1, col=j)
        fig.update_xaxes(showticklabels=False, row=1, col=j)
        fig.update_yaxes(showticklabels=False, row=1, col=j)

    order_idx = (pd.DataFrame({"c": lab, "p": pmax})
                 .sort_values(["c", "p"], ascending=[True, False]).index)
    x = np.arange(len(order_idx))
    for c in P.columns:
        fig.add_trace(go.Bar(x=x, y=P.loc[order_idx, c], name=_cluster_name(c),
                             marker=dict(color=cluster_color(c), line_width=0),
                             customdata=cd.loc[order_idx].to_numpy(),
                             hovertemplate=HOVER_TEMPLATE), row=2, col=1)
    # cluster boundaries
    bounds = np.cumsum(lab.loc[order_idx].value_counts(sort=False).reindex(
        sorted(lab.unique())).to_numpy())
    for b in bounds[:-1]:
        fig.add_vline(x=b - 0.5, line=dict(color="white", width=2), row=2, col=1)
    fig.update_xaxes(range=[-0.5, len(x) - 0.5], showticklabels=False, row=2, col=1,
                     title_text="images (grouped by cluster, from the most certain)")
    fig.update_yaxes(range=[0, 1], title_text="probability", row=2, col=1)
    fig.update_layout(
        title=title or f"GMM: membership probabilities - {res.name}",
        barmode="stack", bargap=0, hovermode="closest",
        width=330 * n + 230, height=780,
        coloraxis=dict(colorscale="Reds", cmin=0, cmax=1 - 1 / P.shape[1],
                       colorbar=dict(title="1 − max p", len=0.5, y=1, yanchor="top")),
        legend=dict(y=0, yanchor="bottom", font_size=10, traceorder="normal"))
    _show(fig, images)

    summary = pd.DataFrame({
        "n": lab.value_counts(),
        "mean max p": pmax.groupby(lab).mean(),
        f"% uncertain (max p < {uncertain})": 100 * (pmax < uncertain).groupby(lab).mean(),
    }).sort_index().rename_axis("cluster")
    return SimpleNamespace(proba=P, summary=summary)


def plot_distance_heatmaps(data, cols, results, reference=None, colors=None, order=None,
                           ncols=3, metric="euclidean"):
    """
    Distance matrix between images, ordered by the clusters of each partition.

    Rows / columns: images grouped by cluster (noise at the end), within a cluster in VAT
    order. Dark = close (as in VAT). Squares in the cluster color = cluster blocks on the
    diagonal. A good partition: dark, uniform blocks on the diagonal and light rectangles
    outside them. Dark bands off the diagonal = clusters lying close to each other (merge
    candidates); lighter bands inside a block = subgroups (split candidates).
    Strips at the top: cluster and (optionally) reference label.
    """
    X = _prepare_X(data, cols)
    D = pd.DataFrame(squareform(pdist(X.to_numpy(), metric=metric)), index=X.index,
                     columns=X.index)
    nrows = int(np.ceil(len(results) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 5.6 * nrows), squeeze=False)
    ref_handles = []
    for ax, r in zip(axes.flat, results):
        lab = r.labels
        idx, bounds = [], []
        for c in sorted(lab.unique(), key=lambda c: (c == -1, c)):
            members = lab.index[lab == c]
            # VAT order within the cluster: similar images next to each other
            _, o = vat(D.loc[members, members].to_numpy())
            bounds.append((len(idx), len(members), c))
            idx.extend(members[o])
        ax.imshow(D.loc[idx, idx].to_numpy(), cmap="gray", interpolation="nearest")
        for start, size, c in bounds:
            if c == -1:
                continue
            ax.add_patch(plt.Rectangle((start - 0.5, start - 0.5), size, size, fill=False,
                                       edgecolor=cluster_color(c), lw=1.8))
        ax.set_xticks([])
        ax.set_yticks([])
        div = make_axes_locatable(ax)
        top = _add_strip(div, _strip_rgb(lab[idx], cluster_color), "top", size="3%", pad=0.03)
        if reference is not None:
            rgb, ref_colors, levels = _label_strip(reference.reindex(idx), colors, order)
            top = _add_strip(div, rgb, "top", size="3%", pad=0.02)
            present = set(reference.dropna())
            ref_handles = [Patch(color=ref_colors[v], label=v) for v in levels
                           if v in present and v in ref_colors]
        # title above the topmost strip
        top.set_title(r.name, fontsize=9, pad=4)
    for ax in axes.flat[len(results):]:
        ax.set_axis_off()
    if ref_handles:
        fig.legend(handles=ref_handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8,
                   title="top strip", title_fontsize=8)
    fig.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Comparing partitions and profiling clusters
#
# A partition can be given as a run_clustering / consensus_clustering result (fields labels, name)
# or as a Series of labels (e.g. df["target_emotion"]).
# ---------------------------------------------------------------------------

def _as_labels(x, name=None):
    # method result or Series -> (labels, name)
    if hasattr(x, "labels"):
        return x.labels, name or x.name
    return x, name or x.name or "partition"


def _sorted_values(values, order=None):
    # order of values: `order` first, then the rest; numbers ascending, noise (-1) at the end
    values = list(pd.unique(pd.Series(list(values)).dropna()))
    first = [v for v in (order or []) if v in values]
    rest = sorted((v for v in values if v not in first), key=lambda v: (v == -1, v))
    return first + rest


def _value_name(v):
    return "noise" if isinstance(v, (int, np.integer)) and v == -1 else str(v)


def _value_color(v, colors=None):
    # color of a value: from the `colors` dict (e.g. emotions), otherwise the cluster color
    if colors is not None:
        return colors.get(v, "#cccccc")
    return cluster_color(v) if isinstance(v, (int, np.integer)) else "#cccccc"


def plot_contingency(a, b, name_a=None, name_b=None, normalize="index", colors_a=None,
                     colors_b=None, order_a=None, order_b=None, title=None):
    """
    Contingency table of two partitions as a heatmap.

    Numbers in cells = number of shared images. Color = share: normalize="index" -> what
    part of the row cluster goes to the column cluster (rows sum to 100%),
    "columns" -> composition of the column cluster, None -> color by number of images.
    Reading: one dark cell in a row = the cluster moves as a whole into a single cluster
    of the other method; several lighter ones = the cluster is split.
    Strips: cluster colors (or `colors_a` / `colors_b`, e.g. emotion_colors for labels).
    The title shows ARI and AMI of the two partitions. Returns the table of counts.
    """
    la, na = _as_labels(a, name_a)
    lb, nb = _as_labels(b, name_b)
    common = la.dropna().index.intersection(lb.dropna().index)
    la, lb = la[common], lb[common]
    ct = pd.crosstab(la, lb)
    ct = ct.reindex(index=_sorted_values(ct.index, order_a),
                    columns=_sorted_values(ct.columns, order_b))

    if normalize == "index":
        shade, cbar_label = 100 * ct.div(ct.sum(axis=1), axis=0), "% of row"
    elif normalize == "columns":
        shade, cbar_label = 100 * ct.div(ct.sum(axis=0), axis=1), "% of column"
    else:
        shade, cbar_label = ct, "n images"
    annot = ct.astype(str).where(ct > 0, "")

    nr, nc = ct.shape
    fig, ax = plt.subplots(figsize=(2.8 + 0.62 * nc, 1.6 + 0.4 * nr))
    sns.heatmap(shade, annot=annot, fmt="", cmap="Blues", vmin=0,
                vmax=100 if normalize else None, ax=ax, annot_kws={"fontsize": 8},
                cbar_kws={"label": cbar_label, "shrink": 0.8}, linewidths=0.5,
                linecolor="white")
    div = make_axes_locatable(ax)
    # column strip on top, row strip on the left (row tick labels moved onto the strip)
    _add_strip(div, _strip_rgb(ct.columns, lambda v: _value_color(v, colors_b)), "top",
               size=0.15, pad=0.04)
    cax = div.append_axes("left", size=0.15, pad=0.04)
    cax.imshow(np.array([[to_rgb(_value_color(v, colors_a))] for v in ct.index]), aspect="auto")
    cax.set_xticks([])
    cax.set_yticks(range(nr), [f"{_value_name(v)} (n={n})" for v, n in ct.sum(axis=1).items()],
                   fontsize=8)
    cax.set_ylabel(na)
    for side in cax.spines.values():
        side.set_visible(False)
    ax.set_yticks([])
    ax.set_ylabel("")
    ax.set_xticks(np.arange(nc) + 0.5,
                  [f"{_value_name(v)}\n(n={n})" for v, n in ct.sum(axis=0).items()], fontsize=8,
                  rotation=0 if nc <= 8 else 90)
    ax.set_xlabel(nb)
    ari = adjusted_rand_score(la, lb)
    ami = adjusted_mutual_info_score(la, lb)
    fig.suptitle(title or f"{na} × {nb}   (ARI = {ari:.2f}, AMI = {ami:.2f})", fontsize=10)
    fig.tight_layout()
    plt.show()
    return ct


def plot_alluvial(columns, colors=None, order=None, min_flow=1, title=None, figsize=None):
    """
    Alluvial (Sankey) diagram: how images move between partitions.

    columns: {column name: partition} in drawing order, e.g.
             {"target_emotion": ref, "K-Means k=4": res_km, "HDBSCAN": res_hdb} or successive k
             of the same method ({f"k = {k}": labels}).
    Column = partition, block = cluster (height ∝ number of images), ribbon = images that
    are together in a given pair of clusters in both adjacent partitions (color = source cluster).
    A thick ribbon from one block to one block = the cluster moves as a whole; many
    thin ones = the cluster is split / reshuffled.
    colors: {column name: {value: color}} for label columns (e.g. emotions);
            the remaining columns use cluster colors.
    order: {column name: order of values}.
    min_flow: ribbons with fewer images are not drawn (but they take up space in the block).
    """
    colors, order = colors or {}, order or {}
    names = list(columns)
    labs = {n: _as_labels(columns[n], n)[0] for n in names}
    common = labs[names[0]].dropna().index
    for n in names[1:]:
        common = common.intersection(labs[n].dropna().index)
    labs = {n: l[common] for n, l in labs.items()}
    N = len(common)
    gap = 0.015 * N
    w = 0.09

    values, blocks = {}, {}
    for n in names:
        values[n] = _sorted_values(set(labs[n]), order.get(n))
        y = 0.0
        for v in values[n]:
            s = int((labs[n] == v).sum())
            blocks[(n, v)] = (y, s)
            y += s + gap

    color_of = lambda n, v: _value_color(v, colors.get(n))
    fig, ax = plt.subplots(figsize=figsize or (3.4 * len(names) + 1.5, 7.5))
    t = np.linspace(0, 1, 60)
    ease = t * t * (3 - 2 * t)  # smooth transition (smoothstep)
    for j in range(len(names) - 1):
        a, b = names[j], names[j + 1]
        ct = pd.crosstab(labs[a], labs[b])
        out_off = {v: blocks[(a, v)][0] for v in values[a]}
        in_off = {v: blocks[(b, v)][0] for v in values[b]}
        # loop source -> target in block order: ribbons leave and enter without crossing
        # inside a block
        for va in values[a]:
            for vb in values[b]:
                f = int(ct.at[va, vb]) if va in ct.index and vb in ct.columns else 0
                if f == 0:
                    continue
                if f >= min_flow:
                    y0, y1 = out_off[va], in_off[vb]
                    x = (j + w / 2) + (1 - w) * t
                    top = y0 + (y1 - y0) * ease
                    ax.fill_between(x, top, top + f, color=color_of(a, va), alpha=0.45,
                                    linewidth=0)
                out_off[va] += f
                in_off[vb] += f

    for j, n in enumerate(names):
        for v in values[n]:
            y, s = blocks[(n, v)]
            ax.add_patch(plt.Rectangle((j - w / 2, y), w, s, color=color_of(n, v), linewidth=0))
            if s < 0.012 * N:
                continue
            text = f"{_value_name(v)} ({s})"
            if j == 0:
                ax.text(j - w / 2 - 0.03, y + s / 2, text, ha="right", va="center", fontsize=7,
                        color="#222222")
            else:
                ax.text(j + w / 2 + 0.03, y + s / 2, text, ha="left", va="center", fontsize=7,
                        color="#222222")
        ax.text(j, -gap, n, ha="center", va="bottom", fontsize=9, fontweight="bold")

    total = max(blocks[(n, values[n][-1])][0] + blocks[(n, values[n][-1])][1] for n in names)
    ax.set_xlim(-0.75, len(names) - 0.25)
    ax.set_ylim(total + gap, -4 * gap)
    ax.set_axis_off()
    ax.set_title(title or "Flow of images between partitions")
    fig.tight_layout()
    plt.show()


def plot_cluster_sizes(results, title=None):
    """
    Cluster sizes: one horizontal bar per partition, segment = cluster (cluster colors,
    noise gray at the end). Returns a table: partition × cluster.
    """
    rows = {}
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(results) + 1.4))
    for i, r in enumerate(results):
        lab, name = _as_labels(r)
        sizes = lab.value_counts()
        left = 0
        for v in _sorted_values(sizes.index):
            s = sizes[v]
            ax.barh(i, s, left=left, height=0.7, color=cluster_color(v), edgecolor="white",
                    linewidth=1)
            if s >= 0.035 * len(lab):
                ax.text(left + s / 2, i, str(s), ha="center", va="center", fontsize=7,
                        color="#111111")
            left += s
        rows[name] = sizes
    table = pd.DataFrame(rows).T.fillna(0).astype(int)
    table = table[_sorted_values(table.columns)]
    ax.set_yticks(range(len(results)), list(rows), fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("n images")
    ax.legend(handles=[Patch(color=cluster_color(c), label=_cluster_name(c))
                       for c in table.columns],
              loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title or "Cluster sizes")
    fig.tight_layout()
    plt.show()
    return table


def profile_table(data, cols, labels, decimals=2):
    """
    Cluster profile in ORIGINAL units (pass unscaled data, e.g. df).

    For each cluster and feature: n, mean, SD, median, Q1, Q3, IQR (= Q3 − Q1); column
    "all" = the whole data set. Noise (-1) as a separate group.
    Returns an object with fields:
      long    table (cluster, feature) × statistics
      report  feature × cluster, text "mean | median [Q1–Q3]" (for a table in the thesis)
    """
    d = data.loc[labels.index, cols]
    groups = [(c, d[labels == c]) for c in _sorted_values(labels.unique())] + [("all", d)]
    rows = {}
    for c, g in groups:
        for f in cols:
            x = g[f].dropna()
            rows[(c, f)] = {"n": len(x), "mean": x.mean(), "SD": x.std(),
                            "median": x.median(), "Q1": x.quantile(0.25),
                            "Q3": x.quantile(0.75)}
    long = pd.DataFrame(rows).T
    long["IQR"] = long["Q3"] - long["Q1"]
    long.index.names = ["cluster", "feature"]

    fmt = f".{decimals}f"
    report = pd.DataFrame({
        f"{_value_name(c)} (n={len(g)})" if c != "all" else f"all (n={len(g)})":
            {f: f"{long.at[(c, f), 'mean']:{fmt}} | {long.at[(c, f), 'median']:{fmt}} "
                f"[{long.at[(c, f), 'Q1']:{fmt}}–{long.at[(c, f), 'Q3']:{fmt}}]" for f in cols}
        for c, g in groups
    })
    report.index.name = "mean | median [Q1–Q3]"
    return SimpleNamespace(long=long, report=report)


def _effect_label(value, kind, dfm=1):
    """
    Verbal effect size:
      eps2  (ε² in Kruskal–Wallis; Tomczak & Tomczak, 2014): 0.01 small, 0.08 medium, 0.26 large
      V     (Cramér's V; Cohen's thresholds for w = V·√df*, df* = min(rows, columns) − 1):
            0.1 small, 0.3 medium, 0.5 large
      delta (Cliff's δ; Romano et al., 2006): 0.147 small, 0.33 medium, 0.474 large
    """
    if pd.isna(value):
        return ""
    v = abs(value)
    cuts = {"eps2": (0.01, 0.08, 0.26), "delta": (0.147, 0.33, 0.474)}.get(kind)
    if kind == "V":
        v *= np.sqrt(dfm)
        cuts = (0.1, 0.3, 0.5)
    names = ["negligible", "small", "medium", "large"]
    return names[sum(v >= c for c in cuts)]


def _p_report(p):
    # APA style: no leading zero, very small p as "< .001"
    return "< .001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def cluster_vs_rest(data, cols, labels, p_adjust="holm"):
    """
    Each cluster vs the rest of the images (without noise), for each feature: Mann-Whitney test
    and Cliff's δ effect size (−1..1: +1 = every image in the cluster has a higher value than
    every image outside it, 0 = no difference). p correction over all tests together.
    Returns a table (cluster, feature) sorted by |δ| within each cluster.
    """
    lab = labels[labels != -1]
    rows = {}
    for c in _sorted_values(lab.unique()):
        inside = lab.index[lab == c]
        outside = lab.index[lab != c]
        for f in cols:
            x, y = data.loc[inside, f].dropna(), data.loc[outside, f].dropna()
            U, p = stats.mannwhitneyu(x, y, alternative="two-sided")
            rows[(c, f)] = {"median in cluster": x.median(), "median outside": y.median(),
                            "Cliff's δ": 2 * U / (len(x) * len(y)) - 1, "p": p}
    out = pd.DataFrame(rows).T
    out.index.names = ["cluster", "feature"]
    out["p adjusted"] = _adjust_pvalues(out["p"], p_adjust)
    out["p (report)"] = out["p adjusted"].map(_p_report)
    out["effect"] = out["Cliff's δ"].map(lambda d: _effect_label(d, "delta"))
    out["|δ|"] = out["Cliff's δ"].abs()
    out = (out.sort_values("|δ|", ascending=False)
              .sort_index(level="cluster", sort_remaining=False)
              .drop(columns="|δ|"))
    return out


def _dist_plot(ax, datasets, positions, colors, kind="violin", alphas=None):
    # distributions side by side: violins (with median) or boxes; one color per distribution
    alphas = alphas or [0.85] * len(datasets)
    keep = [i for i, d in enumerate(datasets) if len(d) > 1]
    datasets = [datasets[i] for i in keep]
    positions = [positions[i] for i in keep]
    colors = [colors[i] for i in keep]
    alphas = [alphas[i] for i in keep]
    if kind == "violin":
        parts = ax.violinplot(datasets, positions=positions, widths=0.8, showmedians=True,
                              showextrema=False)
        for body, col, a in zip(parts["bodies"], colors, alphas):
            body.set_facecolor(col)
            body.set_edgecolor("none")
            body.set_alpha(a)
        parts["cmedians"].set_color("#111111")
        parts["cmedians"].set_linewidth(1.5)
    else:
        bp = ax.boxplot(datasets, positions=positions, widths=0.6, patch_artist=True,
                        showfliers=False, medianprops={"color": "#111111", "linewidth": 1.5})
        for box, col, a in zip(bp["boxes"], colors, alphas):
            box.set_facecolor(col)
            box.set_alpha(a)
            box.set_edgecolor("#555555")


def plot_top_features(data, cols, labels, n_top=3, kind="violin", p_adjust="holm"):
    """
    Features that most distinguish each cluster (largest |Cliff's δ| cluster vs rest,
    cluster_vs_rest), in ORIGINAL units (pass unscaled data).

    Row = cluster, column = its k-th most distinguishing feature. Each plot shows the
    distribution of that feature in all clusters: the row's cluster in its own color, the others
    light gray. kind: "violin" or "box".
    Returns an object: top (n_top features per cluster), all (full cluster_vs_rest table).
    """
    vs = cluster_vs_rest(data, cols, labels, p_adjust)
    clusters = _sorted_values(labels[labels != -1].unique())
    top = vs.groupby(level="cluster", sort=False).head(n_top)
    all_cl = _sorted_values(labels.unique())

    fig, axes = plt.subplots(len(clusters), n_top, figsize=(3.4 * n_top, 2.4 * len(clusters)),
                             squeeze=False)
    for i, c in enumerate(clusters):
        feats = top.loc[c].index.tolist()
        for j, f in enumerate(feats):
            ax = axes[i, j]
            datasets = [data.loc[labels.index[labels == g], f].dropna().to_numpy() for g in all_cl]
            cols_ = [cluster_color(g) if g == c else "#d4d4d4" for g in all_cl]
            _dist_plot(ax, datasets, list(range(len(all_cl))), cols_, kind)
            ax.set_xticks(range(len(all_cl)), [_value_name(g) for g in all_cl], fontsize=7)
            d = top.at[(c, f), "Cliff's δ"]
            ax.set_title(f"{f}\nδ = {d:+.2f} ({top.at[(c, f), 'effect']})", fontsize=8)
            ax.tick_params(axis="y", labelsize=7)
        axes[i, 0].set_ylabel(_cluster_name(c, int((labels == c).sum())), fontsize=8)
    fig.suptitle("Features that most distinguish the clusters (original units; "
                 "Cliff's δ: cluster vs rest)", fontsize=10)
    fig.tight_layout()
    plt.show()
    return SimpleNamespace(top=top, all=vs)


def plot_cluster_fingerprints(data, cols, labels, kind="parallel", title=None):
    """
    Cluster "fingerprint": the median of each feature in the cluster.

    kind="parallel": parallel coordinates - X axis = features, line = cluster median, band
                     = IQR (Q1–Q3), gray dashed = median of all images.
    kind="radar":    a radar chart for each cluster separately (same scales), gray
                     dashed polygon = median of all images.
    Standardized data (e.g. X_clu) works best: then 0 = an average image,
    and features on different scales are comparable. Noise is omitted.
    """
    lab = labels[labels != -1]
    d = data.loc[lab.index, cols]
    clusters = _sorted_values(lab.unique())
    g = d.groupby(lab)
    med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
    overall = data.loc[labels.index, cols].median()
    names = [c.removesuffix("_mean") for c in cols]
    sizes = lab.value_counts()

    if kind == "parallel":
        fig, ax = plt.subplots(figsize=(1.5 + 0.85 * len(cols), 5))
        x = np.arange(len(cols))
        ax.plot(x, overall, ls="--", color="#888888", lw=1.2, label="all images (median)")
        for c in clusters:
            ax.fill_between(x, q1.loc[c], q3.loc[c], color=cluster_color(c), alpha=0.15,
                            linewidth=0)
            ax.plot(x, med.loc[c], "o-", color=cluster_color(c), lw=2, ms=5,
                    label=_cluster_name(c, sizes[c]))
        ax.set_xticks(x, names, rotation=45, ha="right")
        ax.set_ylabel("median (band: Q1–Q3)")
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(title or "Cluster profiles: parallel coordinates")
    elif kind == "radar":
        angles = np.linspace(0, 2 * np.pi, len(cols), endpoint=False)
        loop = lambda v: np.append(np.asarray(v, dtype=float), v[0])
        a_loop = np.append(angles, angles[0])
        lo = min(med.min().min(), overall.min())
        hi = max(med.max().max(), overall.max())
        pad = 0.1 * (hi - lo)
        fig, axes = plt.subplots(1, len(clusters), figsize=(3.6 * len(clusters), 4),
                                 subplot_kw={"projection": "polar"}, squeeze=False)
        for ax, c in zip(axes[0], clusters):
            ax.plot(a_loop, loop(overall.to_numpy()), ls="--", color="#888888", lw=1)
            ax.plot(a_loop, loop(med.loc[c].to_numpy()), color=cluster_color(c), lw=2)
            ax.fill(a_loop, loop(med.loc[c].to_numpy()), color=cluster_color(c), alpha=0.25)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xticks(angles, names, fontsize=7)
            ax.tick_params(axis="y", labelsize=6)
            ax.set_title(_cluster_name(c, sizes[c]), fontsize=9, pad=14)
        fig.suptitle(title or "Cluster profiles: radar charts (medians; gray = all)",
                     fontsize=10)
    else:
        raise ValueError("kind: 'parallel' or 'radar'")
    fig.tight_layout()
    plt.show()


def plot_heldout_profiles(data, labels, numeric=None, categorical=None, colors=None, order=None,
                          kind="box", ncols=4):
    """
    Distributions of variables NOT USED in clustering (held-out) in each cluster.

    numeric: numeric variables -> boxes / violins for each cluster (cluster colors).
    categorical: categorical variables -> 100% bars: composition of each cluster.
    colors: {variable: {category: color}} (e.g. {"target_emotion": emotion_colors});
            other categories in default colors.
    order: {variable: order of categories}.
    Held-out variables let you check whether clusters differ in more than the features
    they were built on (e.g. valence, intensity, share of AI images).
    Returns {categorical variable: % table (cluster × category)}.
    """
    colors, order = colors or {}, order or {}
    clusters = _sorted_values(labels.unique())
    xt = [_value_name(c) for c in clusters]
    if numeric:
        nrows = int(np.ceil(len(numeric) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.8 * nrows), squeeze=False)
        for ax, f in zip(axes.flat, numeric):
            datasets = [data.loc[labels.index[labels == c], f].dropna().to_numpy() for c in clusters]
            _dist_plot(ax, datasets, list(range(len(clusters))),
                       [cluster_color(c) for c in clusters], kind)
            ax.set_xticks(range(len(clusters)), xt, fontsize=7)
            ax.set_title(f, fontsize=9)
            ax.tick_params(axis="y", labelsize=7)
        for ax in axes.flat[len(numeric):]:
            ax.set_axis_off()
        fig.suptitle("Held-out variables (numeric) in clusters", fontsize=10)
        fig.tight_layout()
        plt.show()

    shares = {}
    if categorical:
        fig, axes = plt.subplots(len(categorical), 1, figsize=(10, 1.1 + 0.45 * len(clusters))
                                 if len(categorical) == 1 else
                                 (10, (1.1 + 0.45 * len(clusters)) * len(categorical)),
                                 squeeze=False)
        for ax, f in zip(axes[:, 0], categorical):
            ct = pd.crosstab(labels, data.loc[labels.index, f].astype(str)
                             .where(data.loc[labels.index, f].notna(), "missing"))
            ct = ct.reindex(index=clusters, columns=_sorted_values(ct.columns, order.get(f)))
            pct = 100 * ct.div(ct.sum(axis=1), axis=0)
            shares[f] = pct
            cmap = colors.get(f) or dict(zip(pct.columns, sns.color_palette(
                "tab10" if len(pct.columns) <= 10 else "tab20", len(pct.columns))))
            left = np.zeros(len(pct))
            for cat in pct.columns:
                ax.barh(range(len(pct)), pct[cat], left=left, color=cmap.get(cat, "#cccccc"),
                        edgecolor="white", linewidth=0.8, height=0.75, label=cat)
                left += pct[cat].to_numpy()
            ax.set_yticks(range(len(pct)), [f"{_value_name(c)} (n={int(ct.loc[c].sum())})"
                                            for c in clusters], fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xlabel("% of images in cluster")
            ax.set_title(f, fontsize=9)
            ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5),
                      ncol=1 if len(pct.columns) <= 12 else 2)
        fig.suptitle("Held-out variables (categorical): cluster composition", fontsize=10)
        fig.tight_layout()
        plt.show()
    return shares


def cluster_tests(data, labels, numeric=None, categorical=None, clustering_cols=None,
                  p_adjust="holm", include_noise=False):
    """
    Tests of differences between clusters + effect sizes, with a multiple-comparison correction
    (all tests in the table together).

    numeric:     Kruskal–Wallis test; effect ε² = H / (n − 1) (0..1, share of rank variability
                 explained by the clusters).
    categorical: χ² test of independence (cluster × category); effect Cramér's V (0..1).
                 Column "% E < 5": share of cells with expected count < 5 (when large,
                 χ² is inaccurate).
    clustering_cols: features used for clustering -> column "role".

    NOTE: the p-values are too optimistic. The clusters were built to differ (for
    clustering features the test is "significant" by definition - circular reasoning), and
    images from one family are not independent. Report effect sizes first and foremost; treat p
    descriptively. Held-out variables are the most informative.
    """
    lab = labels if include_noise else labels[labels != -1]
    clusters = _sorted_values(lab.unique())
    clustering_cols = set(clustering_cols or [])
    rows = {}
    for f in numeric or []:
        groups = [data.loc[lab.index[lab == c], f].dropna() for c in clusters]
        H, p = stats.kruskal(*groups)
        n = sum(len(x) for x in groups)
        eps2 = H / (n - 1)
        rows[f] = {"role": "clustering feature" if f in clustering_cols else "held-out",
                   "test": "Kruskal–Wallis", "statistic": H, "df": len(groups) - 1, "n": n,
                   "p": p, "effect measure": "ε²", "effect": eps2,
                   "effect size": _effect_label(eps2, "eps2")}
    for f in categorical or []:
        x = data.loc[lab.index, f]
        ct = pd.crosstab(lab[x.notna()], x.dropna().astype(str))
        ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
        chi2, p, dof, expected = stats.chi2_contingency(ct)
        dfm = min(ct.shape) - 1
        V = np.sqrt(chi2 / (ct.to_numpy().sum() * dfm))
        rows[f] = {"role": "clustering feature" if f in clustering_cols else "held-out",
                   "test": "χ²", "statistic": chi2, "df": dof, "n": int(ct.to_numpy().sum()),
                   "p": p, "effect measure": "Cramér's V", "effect": V,
                   "effect size": _effect_label(V, "V", dfm),
                   "% E < 5": 100 * (expected < 5).mean()}
    out = pd.DataFrame(rows).T
    num = ["statistic", "p", "effect"] + (["% E < 5"] if categorical else [])
    out[num] = out[num].astype(float)
    out[["df", "n"]] = out[["df", "n"]].astype(int)
    out["p adjusted"] = _adjust_pvalues(out["p"], p_adjust)
    out["p (report)"] = out["p adjusted"].map(_p_report)
    out.index.name = "variable"
    cols = ["role", "test", "statistic", "df", "n", "p", "p adjusted", "p (report)",
            "effect measure", "effect", "effect size"] + (["% E < 5"] if categorical else [])
    return out[cols]


# ---------------------------------------------------------------------------
# Clustering stability and consensus
#
# A cluster is credible if it reappears when we (1) change the sample
# (subsampling / bootstrap), (2) change the random seed, (3) change the algorithm.
# ---------------------------------------------------------------------------

def _jaccard_verdict(j):
    # Hennig's thresholds (2007, fpc package): < 0.6 do not trust; 0.6–0.75 pattern, but
    # uncertain boundaries; ≥ 0.75 stable; ≥ 0.85 very stable
    if pd.isna(j):
        return ""
    if j >= 0.85:
        return "very stable"
    if j >= 0.75:
        return "stable"
    if j >= 0.6:
        return "pattern (uncertain boundaries)"
    return "UNSTABLE"


def _best_jaccard(ref_labels, new_labels):
    """
    For each cluster of ref_labels: the largest Jaccard |A ∩ B| / |A ∪ B| with any
    cluster of new_labels (excluding noise), on points present in both partitions.
    Returns {ref cluster: (jaccard, number of the matched new cluster)}.
    """
    common = ref_labels.index.intersection(new_labels.index)
    r, n = ref_labels[common], new_labels[common]
    new_sets = {c: set(n.index[n == c]) for c in n.unique() if c != -1}
    out = {}
    for c in sorted(r.unique()):
        if c == -1:  # noise is not a cluster
            continue
        members = set(r.index[r == c])
        scores = {c2: len(members & s) / len(members | s) for c2, s in new_sets.items()}
        # no clusters in the new partition (noise points only) -> the cluster "dissolved"
        best = max(scores, key=scores.get) if scores else None
        out[c] = (scores[best] if scores else 0.0, best)
    return out


def bootstrap_stability(data, cols, spec, n_resamples=100, scheme="subsample", frac=0.8,
                        random_state=0, groups=None):
    """
    Stability of a single method with respect to changing the sample.

    1. Reference partition = run_clustering on the full data.
    2. n_resamples times: draw a sample and cluster it from scratch with the same method.
    3. Compare the new partition with the reference one on the images present in the sample:
       - ARI of the whole partition (1 = identical),
       - for each reference cluster: Jaccard with the best-matching new cluster
         (Hennig, 2007). Mean Jaccard < 0.6 = suspicious cluster.

    spec: run_clustering parameters, e.g. {"method": "kmeans", "n_clusters": 4}.
    scheme: "subsample" (default) - frac of the data without replacement; "bootstrap" - n images
            with replacement (duplicates artificially densify the data, which disturbs density
            methods). With subsampling the density drops by (1 − frac), so DBSCAN / OPTICS with
            fixed eps / min_samples label somewhat more noise - the test is stricter for them.
    groups: Series image -> group of dependent images (image_groups) -> we draw GROUPS (frac of
            groups or a bootstrap of groups), and each drawn group enters the sample as a whole.
            Without this, almost identical "sister" images remain in every sample and stability
            is inflated.

    Returns an object with fields: name, reference (run_clustering result), ari (n_resamples),
    jaccard (DataFrame: resample × cluster), clusters (cluster summary), partitions
    (list of resample partitions - for coassociation).
    """
    X = data[cols].dropna()
    ref = run_clustering(X, cols, random_state=random_state, **spec)
    rng = np.random.default_rng(random_state)
    n = len(X)
    if scheme not in ("subsample", "bootstrap"):
        raise ValueError(f"Unknown scheme: {scheme}")
    g = groups.reindex(X.index).to_numpy() if groups is not None else None

    aris, jac_rows, partitions = [], [], []
    for b in range(n_resamples):
        if g is not None:
            idx = _group_sample(g, rng, frac=frac, replace=scheme == "bootstrap")
        elif scheme == "subsample":
            idx = np.sort(rng.choice(n, size=int(frac * n), replace=False))
        else:
            idx = rng.choice(n, size=n, replace=True)

        # a different seed for each resample -> sampling and initialization variability together
        lab = run_clustering(X.iloc[idx], cols, random_state=random_state + b + 1, **spec).labels
        # with the bootstrap an image may appear several times -> one label per image
        lab = lab[~lab.index.duplicated()]
        partitions.append(lab)

        aris.append(adjusted_rand_score(ref.labels[lab.index], lab))
        jac_rows.append({c: j for c, (j, _) in _best_jaccard(ref.labels, lab).items()})

    jac = pd.DataFrame(jac_rows).rename_axis(columns="cluster")
    clusters = pd.DataFrame({
        "n": ref.labels.value_counts().reindex(jac.columns),
        "jaccard_mean": jac.mean(),
        "jaccard_sd": jac.std(),
        # share of resamples in which the cluster "dissolved" (Jaccard < 0.5, as in fpc)
        "dissolved %": 100 * (jac < 0.5).mean(),
    })
    clusters["verdict"] = clusters["jaccard_mean"].map(_jaccard_verdict)
    return SimpleNamespace(name=ref.name, reference=ref, ari=np.array(aris), jaccard=jac,
                           clusters=clusters, partitions=partitions, scheme=scheme,
                           by_groups=groups is not None)


def seed_stability(data, cols, spec, seeds=range(10)):
    """
    Stability with respect to the random seed: same method and data, different random_state.

    Returns an object: ari (ARI of every pair of runs), mean, min, runs (partitions).
    Deterministic methods (hierarchical, HDBSCAN, DBSCAN, OPTICS) always give ARI = 1.
    """
    runs = [run_clustering(data, cols, random_state=s, **spec).labels for s in seeds]
    ari = np.array([adjusted_rand_score(a, b) for a, b in combinations(runs, 2)])
    return SimpleNamespace(ari=ari, mean=ari.mean(), min=ari.min(), runs=runs)


def cluster_stability(data, cols, specs, n_resamples=100, scheme="subsample", frac=0.8,
                      seeds=range(10), random_state=0, groups=None):
    """
    bootstrap_stability + seed_stability for many methods at once.

    specs: {label: run_clustering parameters}, e.g.
           {"K-Means k=4": {"method": "kmeans", "n_clusters": 4}}
    groups: groups of dependent images (image_groups) -> sampling by groups (bootstrap_stability).
    Returns an object with fields:
        summary   - row per method: resample ARI (mean, SD, 5th percentile), seed ARI,
                    smallest mean Jaccard of a cluster, number of clusters < 0.6
        clusters  - row per (method, cluster): n, Jaccard (mean, SD), dissolved %, verdict
        details   - {label: bootstrap_stability result (with a .seeds field)}
    """
    details, rows, tables = {}, {}, []
    for label, spec in specs.items():
        bs = bootstrap_stability(data, cols, spec, n_resamples, scheme, frac, random_state,
                                 groups=groups)
        bs.seeds = seed_stability(data, cols, spec, seeds)
        details[label] = bs

        c = bs.clusters
        rows[label] = {
            "clusters": len(c),
            "noise %": 100 * (bs.reference.labels == -1).mean(),
            "ARI resamples: mean": bs.ari.mean(),
            "ARI resamples: SD": bs.ari.std(ddof=1),
            # 5th percentile = "worse case" - how much the partition can change
            "ARI resamples: 5th perc.": np.percentile(bs.ari, 5),
            "ARI seeds: mean": bs.seeds.mean,
            "ARI seeds: min": bs.seeds.min,
            "min Jaccard": c["jaccard_mean"].min(),
            "clusters < 0.6": int((c["jaccard_mean"] < 0.6).sum()),
        }
        # MultiIndex (method, cluster) -> one table for all methods
        tables.append(pd.concat({label: c}, names=["method", "cluster"]))

    return SimpleNamespace(summary=pd.DataFrame(rows).T, clusters=pd.concat(tables),
                           details=details, scheme=scheme, n_resamples=n_resamples)


def plot_stability(stab, title=""):
    """Distribution of resample ARI (boxes) and mean Jaccard of each cluster (bars ± SD)."""
    labels = list(stab.details)
    c = stab.clusters
    fig, axes = plt.subplots(1, 2, figsize=(15, max(4, 0.3 * len(c) + 1)),
                             gridspec_kw={"width_ratios": [1, 1.3]})

    ax = axes[0]
    # box = distribution of ARI over all resamples of a method; vert=False -> readable names
    ax.boxplot([stab.details[l].ari for l in labels], orientation="horizontal", tick_labels=labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("ARI with the reference partition")
    ax.set_title(f"Partition stability ({stab.n_resamples} resamples, {stab.scheme})")

    ax = axes[1]
    names = [f"{m} | {k} (n={int(c.loc[(m, k), 'n'])})" for m, k in c.index]
    # color = cluster (as in the other plots); verdict by Hennig's thresholds as text
    y = np.arange(len(c))
    ax.barh(y, c["jaccard_mean"], xerr=c["jaccard_sd"],
            color=[cluster_color(k) for _, k in c.index], capsize=2, height=0.75)
    for yi, j, sd in zip(y, c["jaccard_mean"], c["jaccard_sd"].fillna(0)):
        if j < 0.6:
            ax.text(j + sd + 0.02, yi, "do not trust", va="center", fontsize=7, color="#222222",
                    fontweight="bold")
    ax.set_yticks(y, names, fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0.6, color="#222222", ls="--", lw=1, label="0.6 (below: do not trust)")
    ax.axvline(0.75, color="#222222", ls=":", lw=1, label="0.75 (stable)")
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("mean Jaccard (± SD)")
    ax.set_title("Cluster stability")
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_cluster_stability_bars(stab, ncols=4, title=None):
    """
    Cluster stability: a separate bar chart for each method (cluster_stability result).

    Bar = cluster (color as in all plots, so the same cluster is easy to compare across
    methods), height = mean Jaccard from subsampling ± SD. Lines: Hennig's thresholds
    0.6 (below: do not trust) and 0.75 (stable). Under each bar: number, size
    and share of resamples in which the cluster dissolved (Jaccard < 0.5).
    """
    c = stab.clusters
    methods = list(stab.details)
    nrows = int(np.ceil(len(methods) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.4 * nrows), squeeze=False,
                             sharey=True)
    for ax, m in zip(axes.flat, methods):
        if m not in c.index.get_level_values("method"):
            # method without clusters (e.g. HDBSCAN that labeled everything as noise)
            ax.text(0.5, 0.5, "no clusters\n(noise only)", ha="center", va="center", fontsize=9,
                    color="#333333", transform=ax.transAxes)
            ax.set_title(m, fontsize=9)
            ax.set_xticks([])
            continue
        t = c.loc[m]
        x = np.arange(len(t))
        ax.bar(x, t["jaccard_mean"], yerr=t["jaccard_sd"], capsize=3, width=0.7,
               color=[cluster_color(k) for k in t.index])
        ax.axhline(0.6, color="#222222", ls="--", lw=1)
        ax.axhline(0.75, color="#222222", ls=":", lw=1)
        ax.set_xticks(x, [f"{k}\nn={int(row['n'])}\ndissolved {row['dissolved %']:.0f}%"
                          for k, row in t.iterrows()], fontsize=7)
        ax.set_ylim(0, 1.1)
        ax.set_title(m, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("mean Jaccard (± SD)")
    for ax in axes.flat[len(methods):]:
        ax.set_axis_off()
    fig.suptitle(title or "Cluster stability (lines: 0.6 do not trust, 0.75 stable)")
    fig.tight_layout()
    plt.show()


def coassociation(partitions, index):
    """
    Co-association matrix: M[i, j] = share of partitions in which images i and j landed
    in THE SAME cluster, out of the partitions in which both were present.

    partitions: list of Series with labels (may cover only some images, e.g. resamples from
                bootstrap_stability). Noise (-1) is not a shared cluster.
    index: all images (order of the matrix rows / columns).
    """
    index = pd.Index(index)
    n = len(index)
    together = np.zeros((n, n))
    present = np.zeros((n, n))
    for lab in partitions:
        # positions of this partition's images in the full matrix
        ii = index.get_indexer(lab.index)
        v = lab.to_numpy()
        # np.ix_ -> matrix block for the images present in this partition
        present[np.ix_(ii, ii)] += 1
        together[np.ix_(ii, ii)] += (v[:, None] == v[None, :]) & (v[:, None] != -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        M = np.where(present > 0, together / present, 0.0)
    np.fill_diagonal(M, 1.0)
    return pd.DataFrame(M, index=index, columns=index)


def consensus_clustering(M, n_clusters=None, threshold=0.5, min_size=10, align_to=None):
    """
    Consensus partition from the co-association matrix (evidence accumulation, Fred & Jain, 2005).

    Distance = 1 − co-association; hierarchical clustering with average linkage.
    n_clusters: number of clusters; None -> cut at `threshold`: groups are merged if on
                average they were in the same cluster in more than threshold of partitions
                (0.5 = in the majority) - the number of clusters then follows from the data.
    min_size: groups smaller than min_size -> -1 (images without a stable assignment).
    align_to: reference partition -> same cluster numbers / colors as in other methods.

    Returns an object with fields: labels, membership (mean co-association of an image with the
    rest of its cluster: 1 = always together; low = image "on the boundary"), linkage, name.
    """
    D = 1 - M.to_numpy()
    np.fill_diagonal(D, 0)
    # squareform: full matrix -> distance vector required by linkage
    Z = linkage(squareform(D, checks=False), method="average")
    if n_clusters is not None:
        raw = fcluster(Z, n_clusters, criterion="maxclust")
    else:
        raw = fcluster(Z, t=1 - threshold, criterion="distance")
    labels = pd.Series(raw, index=M.index, name="cluster")

    sizes = labels.value_counts()
    labels[labels.isin(sizes.index[sizes < min_size])] = -1
    labels = _relabel_by_size(labels)
    if align_to is not None:
        labels = align_labels(labels, align_to)

    # membership strength: mean M with the other members of the same cluster
    Mv = M.to_numpy()
    lab = labels.to_numpy()
    membership = np.full(len(lab), np.nan)
    for c in np.unique(lab[lab != -1]):
        idx = np.where(lab == c)[0]
        block = Mv[np.ix_(idx, idx)]
        membership[idx] = (block.sum(axis=1) - 1) / max(len(idx) - 1, 1)  # excluding diagonal

    detail = f"k={n_clusters}" if n_clusters is not None else f"threshold={threshold}"
    return SimpleNamespace(labels=labels, membership=pd.Series(membership, index=M.index),
                           linkage=Z, name=f"consensus ({detail})")


def _label_strip(lab, colors=None, levels=None):
    # color strip: one row of RGB pixels in the order of `lab`; missing color / NaN -> gray
    levels = list(levels or (colors.keys() if colors else pd.unique(lab.dropna())))
    if colors is None:
        colors = dict(zip(levels, sns.color_palette("tab10" if len(levels) <= 10 else "tab20",
                                                    len(levels))))
    return np.array([[to_rgb(colors.get(v, "#cccccc")) for v in lab]]), colors, levels


def plot_coassociation(M, labels, reference=None, colors=None, order=None,
                       title="Co-association matrix"):
    """
    Heatmap of the co-association matrix, images ordered by consensus clusters
    (and within a cluster by `reference`). Bright square = group of images almost always together.
    Strips on top: consensus cluster and (optionally) the reference label.
    """
    # sorting: cluster (noise at the end), then reference category
    key = pd.DataFrame({"c": labels.replace(-1, labels.max() + 1)})
    if reference is not None:
        ref_order = {v: i for i, v in enumerate(order or pd.unique(reference.dropna()))}
        key["r"] = reference.reindex(labels.index).map(ref_order)
    idx = key.sort_values(list(key.columns)).index

    fig, ax = plt.subplots(figsize=(8, 7.5))
    im = ax.imshow(M.loc[idx, idx].to_numpy(), cmap="viridis", vmin=0, vmax=1,
                   interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.7, label="share of partitions with the same cluster")

    divider = make_axes_locatable(ax)
    # order of adding: each append_axes("top") lands above the previous one
    # cluster strip in cluster_color colors (as in all plots)
    top = _add_strip(divider, _strip_rgb(labels[idx], cluster_color), "top", size="3%", pad=0.05)
    handles = _cluster_handles(labels)
    if reference is not None:
        strip_r, cmap_r, levels_r = _label_strip(reference.reindex(idx), colors, order)
        top2 = divider.append_axes("top", size="3%", pad=0.03)
        top2.imshow(strip_r, aspect="auto", interpolation="nearest")
        top2.set_axis_off()
        handles += [Patch(color=cmap_r[v], label=v) for v in levels_r if v in cmap_r]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    top.set_title(title, pad=24 if reference is not None else 6)
    plt.show()


def core_structure(anchor, solutions, min_jaccard=0.5, min_solutions=None, reference=None):
    """
    Core structure: groups that appear across several different algorithms.

    anchor: partition whose clusters we check (e.g. consensus_clustering).
    solutions: best partitions from each family of methods (run_clustering results).
    For each `anchor` cluster we look for the best-matching cluster in each partition
    (Jaccard). A cluster is matched when Jaccard ≥ min_jaccard. A group belongs to the
    core when it is matched in at least min_solutions partitions (by default in
    all of them). Core images = intersection of the anchor cluster and all matched ones.

    reference: e.g. target_emotion -> column with the core composition (3 most frequent categories).
    Returns an object: table (row = anchor cluster), labels (core; -1 = outside the core), name.
    """
    min_solutions = min_solutions or len(solutions)
    matches = {s.name: _best_jaccard(anchor.labels, s.labels) for s in solutions}
    core = pd.Series(-1, index=anchor.labels.index, name="core")

    rows = {}
    for c in sorted(set(anchor.labels) - {-1}):
        members = set(anchor.labels.index[anchor.labels == c])
        row, core_members, n_matched = {"n": len(members)}, set(members), 0
        for s in solutions:
            j, best = matches[s.name][c]
            row[s.name] = j
            if j >= min_jaccard:
                n_matched += 1
                # intersection with the matched cluster of this method
                core_members &= set(s.labels.index[s.labels == best])
        row["matched"] = f"{n_matched}/{len(solutions)}"
        is_core = n_matched >= min_solutions
        row["core?"] = is_core
        row["n core"] = len(core_members) if is_core else 0
        if is_core:
            core[list(core_members)] = c
            if reference is not None:
                top = reference.reindex(list(core_members)).value_counts().head(3)
                row["core composition"] = ", ".join(f"{k} {v}" for k, v in top.items())
        rows[c] = row

    table = pd.DataFrame(rows).T.rename_axis("cluster")
    return SimpleNamespace(table=table, labels=core, name="core")


def assignment_instability(partitions, reference):
    """
    How often each image lands in a different group than in the reference partition.

    partitions: list of Series with labels (may cover only some images, e.g. resamples
                from bootstrap_stability).
    reference: reference partition (e.g. consensus_clustering(...).labels).
    Each partition is first aligned to `reference` (align_labels), so "the same
    group" = the same number. An image is counted only in partitions in which it was present.

    Returns a DataFrame (row = image, from those changing group most often):
      group                       group in `reference` (-1 = no stable assignment)
      n partitions                in how many partitions the image was present
      % in another group          share of partitions in which it was outside its group
      most frequent other group   where it lands when it changes group
      % in most frequent other    share of partitions in that group
      entropy                     dispersion of assignments in bits (0 = always the same group,
                                  1 = split equally between two groups)
    """
    counts = None
    for p in partitions:
        a = align_labels(p, reference)
        ct = pd.crosstab(a.index, a)  # image × group, 1 where the image landed
        counts = ct if counts is None else counts.add(ct, fill_value=0)
    counts = counts.reindex(reference.index, fill_value=0).fillna(0)
    n = counts.sum(axis=1)
    P = counts.div(n.replace(0, np.nan), axis=0)

    # share in its own group; images without a group (-1) -> NaN
    own = pd.Series([P.at[i, g] if g in P.columns and g != -1 else np.nan
                     for i, g in reference.items()], index=reference.index)
    # most frequent other group: mask the image's own group
    others = P.copy()
    for g in set(reference) & set(P.columns):
        others.loc[reference == g, g] = -1
    other_group = others.idxmax(axis=1)
    other_share = others.max(axis=1).clip(lower=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -(P * np.log2(P.where(P > 0))).sum(axis=1)

    out = pd.DataFrame({
        "group": reference,
        "n partitions": n.astype(int),
        "% in another group": 100 * (1 - own),
        "most frequent other group": other_group.where(other_share > 0).astype("Int64"),
        "% in most frequent other": 100 * other_share,
        "entropy": entropy,
    })
    return out.sort_values(["% in another group", "entropy"], ascending=False)


def _n_groups(bs):
    # number of the method's clusters (excluding noise) in the full-data partition
    return len(set(bs.reference.labels) - {-1})


def image_stability(stab, methods, k, ascending=False, n=None, reference=None, align_to=None,
                    min_size=10, target_emotions=None, groups=None):
    """
    Assignment stability of each image in selected methods with the same number of groups k.

    1. Reference groups: consensus from the subsampling resamples of the selected methods
       (co-association matrix cut into exactly k groups; consensus_clustering).
    2. For each method: image stability = % of its resamples in which the image was in its
       consensus group (100 − "% in another group" from assignment_instability).
    3. Mean stability over the compared methods; sorting by it (ties, e.g. 100% in all
       methods, are broken by membership, i.e. the mean co-association of the image
       with the rest of its group).

    stab: cluster_stability result.
    methods: method names as in stability_specs (keys of stab.details), e.g.
             ["K-Means k=4", "Ward k=4"]. All must give k groups.
    ascending: False = most stable images on top, True = most unstable.
    n: how many images to return (None = all).
    reference: e.g. target_emotion -> additional column.
    align_to: reference partition -> group numbers / colors as in the other plots.
    min_size: consensus groups smaller than min_size -> -1.
    target_emotions: list of `reference` values (e.g. ["awe", "excitement"]) -> only images
                     with these labels (requires reference).
    groups: list of reference group numbers (e.g. [0, 2]) -> only images from these groups.
    Filters are applied after the groups and stability are computed on all images, so they
    do not change the results, they only narrow the table.

    Returns an object with fields:
      table      row = image: group, stability in each method [%], mean
                 stability, membership (and reference); sorted by the mean
      consensus  consensus_clustering result (reference groups)
      M          co-association matrix
    """
    if target_emotions is not None:
        if reference is None:
            raise ValueError("target_emotions requires reference (e.g. df['target_emotion']).")
        missing = sorted(set(target_emotions) - set(reference.dropna()))
        if missing:
            raise ValueError(f"Not in reference: {missing}. Available: "
                             f"{sorted(reference.dropna().unique())}")
    methods = list(methods)
    unknown = [m for m in methods if m not in stab.details]
    if unknown:
        raise ValueError(f"Not in stab.details: {unknown}. Available: {list(stab.details)}")
    wrong_k = {m: _n_groups(stab.details[m]) for m in methods if _n_groups(stab.details[m]) != k}
    if wrong_k:
        raise ValueError(f"Methods with a number of groups other than k = {k}: {wrong_k}")

    partitions = [p for m in methods for p in stab.details[m].partitions]
    index = stab.details[methods[0]].reference.labels.index
    M = coassociation(partitions, index)
    cons = consensus_clustering(M, n_clusters=k, min_size=min_size, align_to=align_to)

    table = pd.DataFrame({"group": cons.labels})
    for m in methods:
        inst = assignment_instability(stab.details[m].partitions, cons.labels)
        table[m] = 100 - inst["% in another group"]
    table["mean stability"] = table[methods].mean(axis=1)
    table["membership"] = cons.membership
    if reference is not None:
        table[reference.name or "reference"] = reference.reindex(table.index)

    if target_emotions is not None:
        table = table[reference.reindex(table.index).isin(target_emotions)]
    if groups is not None:
        missing = sorted(set(groups) - set(cons.labels))
        if missing:
            raise ValueError(f"Missing groups {missing}. Reference groups: "
                             f"{sorted(set(cons.labels))}")
        table = table[table["group"].isin(groups)]

    # images without a consensus group (-1) have no stability -> at the end
    table = table.sort_values(["mean stability", "membership"], ascending=ascending,
                              na_position="last")
    if n is not None:
        table = table.head(n)
    return SimpleNamespace(table=table, consensus=cons, M=M)


def emotion_stability(stab, methods, k, reference, ascending=True, n=None, align_to=None,
                      target_emotions=None, groups=None, threshold=50, colors=None, plot=True):
    """
    Stability of target emotions: how often images with a given label (e.g. target_emotion)
    change cluster in the compared methods (image_stability, averaged over images).

    For each label: number of images, mean stability of its images in each method,
    "mean stability" (mean over methods; sorting by it), median of the images' mean
    stability and share of images with mean stability < threshold %.

    methods, k, align_to: as in image_stability.
    ascending: True = most unstable emotions on top, False = most stable.
    n: how many emotions to return (None = all).
    target_emotions: list of labels to compare (None = all).
    groups: only images from these reference groups (e.g. emotion stability in group 0).
    colors: {label: color} for the plot; plot=False -> table only.
    Plot: bar = mean stability, markers = mean in each method (spread of the
    markers = how much the result depends on the method).

    Returns an object with fields: table (row = label), images (image_stability table).
    """
    res = image_stability(stab, methods, k, reference=reference, align_to=align_to,
                          target_emotions=target_emotions, groups=groups)
    img = res.table.dropna(subset=["mean stability"])
    ref = img[reference.name or "reference"]
    g = img.groupby(ref)
    table = g[list(methods)].mean()
    table.insert(0, "n images", g.size())
    table["mean stability"] = g["mean stability"].mean()
    table["median image stability"] = g["mean stability"].median()
    table[f"% images < {threshold}%"] = 100 * (img["mean stability"] < threshold).groupby(ref).mean()
    table = table.sort_values("mean stability", ascending=ascending)
    table.index.name = reference.name or "reference"
    if n is not None:
        table = table.head(n)

    if plot:
        fig, ax = plt.subplots(figsize=(8, 0.4 * len(table) + 1.5))
        y = np.arange(len(table))
        ax.barh(y, table["mean stability"], height=0.65,
                color=[(colors or {}).get(e, "#888888") for e in table.index])
        markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
        for i, m in enumerate(methods):
            ax.scatter(table[m], y, marker=markers[i % len(markers)], s=28, color="#222222",
                       zorder=3, label=m)
        ax.set_yticks(y, [f"{e} (n={int(c)})" for e, c in table["n images"].items()], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("mean image stability [%] (bar = mean over methods)")
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        order = "least" if ascending else "most"
        ax.set_title(f"Stability of target emotions (k = {k}; from {order} stable)")
        fig.tight_layout()
        plt.show()
    return SimpleNamespace(table=table, images=res.table)


def plot_assignment_instability(inst, emb, reference=None, colors=None, order=None, top=20,
                                title=None, images=None):
    """
    Map of images changing group (assignment_instability result) in the embed_2d layouts.

    Point color = % of partitions in which the image was outside its group (darker = more often);
    the `top` images changing group most often are marked with a black ring.
    reference (e.g. target_emotion) -> additional plot: mean % of group change for each
    category (which target emotions give images "between" groups).
    On hover: image name, label and the row from `inst`;
    images=<folder with images> -> also an image thumbnail.
    Returns a per-category table (when reference is given).
    """
    v = inst["% in another group"]
    top_idx = v.dropna().sort_values(ascending=False).index[:top]
    names = list(emb)
    n_panels = len(names) + (reference is not None)
    titles = [f"{name}: % of partitions in another group" for name in names] + \
             (["By target emotion"] if reference is not None else [])
    fig = make_subplots(1, n_panels, subplot_titles=titles, horizontal_spacing=0.05)

    info = inst.copy()
    if reference is not None:
        info.insert(0, "label", reference.reindex(inst.index))
    cd = pd.DataFrame(_hover_info(info, info.columns), index=inst.index)
    o = v.fillna(0).sort_values().index  # images changing group most often on top
    for j, name in enumerate(names, start=1):
        xy = emb[name].loc[inst.index]
        fig.add_trace(go.Scatter(
            x=xy.loc[o].iloc[:, 0], y=xy.loc[o].iloc[:, 1], mode="markers",
            customdata=cd.loc[o].to_numpy(), hovertemplate=HOVER_TEMPLATE, showlegend=False,
            marker=dict(size=6, color=v[o].fillna(0), coloraxis="coloraxis",
                        line=dict(color="#bbbbbb", width=0.3))), row=1, col=j)
        fig.add_trace(go.Scatter(
            x=xy.loc[top_idx].iloc[:, 0], y=xy.loc[top_idx].iloc[:, 1], mode="markers",
            customdata=cd.loc[top_idx].to_numpy(), hovertemplate=HOVER_TEMPLATE,
            showlegend=False,
            marker=dict(size=13, symbol="circle-open", color="#111111", line_width=1.5)),
            row=1, col=j)
        fig.update_xaxes(showticklabels=False, row=1, col=j)
        fig.update_yaxes(showticklabels=False, row=1, col=j)

    summary = None
    if reference is not None:
        ref = reference.reindex(inst.index)
        summary = pd.DataFrame({
            "n": ref.value_counts(),
            "mean % in another group": v.groupby(ref).mean(),
            "images > 25%": (v > 25).groupby(ref).sum(),
        })
        levels = [l for l in (order or summary.index) if l in summary.index]
        summary = summary.reindex(levels)
        fig.add_trace(go.Bar(
            x=summary["mean % in another group"], y=levels, orientation="h", showlegend=False,
            marker_color=[colors.get(l, "#888888") if colors else "#888888" for l in levels],
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>"), row=1, col=n_panels)
        fig.update_xaxes(title_text="mean % of partitions in another group", row=1, col=n_panels)
        fig.update_yaxes(autorange="reversed", tickfont_size=10, row=1, col=n_panels)

    fig.update_layout(
        title=title or f"Images changing group (ring: {top} most frequent)",
        hovermode="closest", width=360 * n_panels + 120, height=480,
        coloraxis=dict(colorscale="Reds", cmin=0, cmax=max(50, v.max()),
                       colorbar=dict(title="% in another group", orientation="h", len=0.5,
                                     x=len(names) / n_panels / 2, y=-0.08, yanchor="top")))
    _show(fig, images)
    return summary


# ---------------------------------------------------------------------------
# Bipolar dimensions ("Additional analysis" section)
#
# `pairs` in all functions is a dict {dimension name: (pole +, pole −)},
# e.g. {"valence": ("positive_mean", "negative_mean")}. Pole − = None means
# a unipolar dimension (a single scale only).
# ---------------------------------------------------------------------------

def check_bipolarity(data, pairs, method="spearman", threshold=-0.5):
    """
    Checks whether the two scales of each pair are opposite ends of a single axis.

    If so, an image rated high on pole + should be rated low
    on pole −, i.e. the correlation of the two scales (over all images) is strongly negative.
    A pair is considered bipolar when r <= threshold (default −0.5; a conventional threshold).

    Returns a table with a row per pair: pole names, their SD, correlation and verdict.
    """
    rows = {}
    for name, (pos, neg) in pairs.items():
        # a unipolar dimension has no second scale -> nothing to correlate
        if neg is None:
            continue

        # correlation of two columns computed over all images (rows);
        # spearman (default) looks at ranks, so it is robust to non-linearity and outliers
        r = data[pos].corr(data[neg], method=method)

        rows[name] = {
            "pole +": pos,
            "pole −": neg,
            # SD of both poles: with method="raw" in make_bipolar the pole with the larger SD
            # dominates the difference, so it is worth seeing whether the spreads are similar
            "SD +": round(data[pos].std(), 2),
            "SD −": round(data[neg].std(), 2),
            f"r ({method})": round(r, 2),
            "bipolar?": r <= threshold,
        }

    # pd.DataFrame from {pair: {column: value}} makes the pairs columns,
    # so the transpose (.T) gives one row per pair
    return pd.DataFrame(rows).T


def make_bipolar(data, pairs, method="z"):
    """
    Computes bipolar dimensions: one output column per pair of scales.

    method: "raw" -> pos − neg
                     result in scale units; > 0 = image rated more on +
                     than on −, 0 = both ratings equal. The pole with the larger SD weighs more.
            "z"   -> (z(pos) − z(neg)) / 2
                     each pole is first standardized (mean 0, SD 1), so both
                     have the same weight; 0 = image average relative to the whole set.
    Pole − = None -> unipolar dimension: the + scale alone
                     ("raw" unchanged, "z" after standardization).

    Returns a DataFrame with columns = dimension names and the same index as `data`
    (so that e.g. target_emotion can later be attached with .join).
    """
    # z-score of a column: (x − mean) / SD -> mean 0, SD 1
    # (SD from pandas, i.e. sample SD, ddof=1)
    z = lambda s: (s - s.mean()) / s.std()

    out = {}
    for name, (pos, neg) in pairs.items():
        a = data[pos]

        if method == "raw":
            # plain difference of ratings; without pole − only the + scale remains
            out[name] = a - data[neg] if neg else a

        elif method == "z":
            # z(pos) − z(neg) = z(pos) + (−z(neg)): pole − is reversed so that both
            # point in the same direction of the axis, and dividing by 2 makes it the mean
            # of two indicators -> result on a scale close to a single z-score
            out[name] = (z(a) - z(data[neg])) / 2 if neg else z(a)

        else:
            raise ValueError(f"Unknown method: {method}")

    return pd.DataFrame(out, index=data.index)


def plot_pole_pairs(data, pairs, hue=None, colors=None, order=None, alpha=0.6, s=15):
    """
    Scatter plot of pole + (X axis) vs pole − (Y axis), a separate panel for each pair.

    Each point is one image. A bipolar pair lies along the ↘ diagonal
    (high on + = low on −). A cloud with no clear direction or a rising ↗ one means
    that the scales are not opposites. In the panel title: Spearman correlation ρ.

    hue: column used to color the points (e.g. "target_emotion"),
    colors: {value: color}, order: order of values in the legend.
    """
    # skip unipolar dimensions (they have no Y axis)
    pairs = {k: v for k, v in pairs.items() if v[1] is not None}
    n = len(pairs)

    # one row of panels, one per pair; squeeze=False -> axes always 2D (axes[0] = row)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), squeeze=False)

    # zip pairs consecutive axes with consecutive pairs; enumerate gives the panel number (i)
    for i, (ax, (name, (pos, neg))) in enumerate(zip(axes[0], pairs.items())):
        # legend only on the last panel - on the others it would be repeated
        sns.scatterplot(data=data, x=pos, y=neg, hue=hue, palette=colors, hue_order=order,
                        alpha=alpha, s=s, ax=ax, legend="auto" if i == n - 1 else False)
        r = data[pos].corr(data[neg], method="spearman")
        ax.set_title(f"{name}: ρ = {r:.2f}")

    if hue is not None:
        # legend moved outside the last panel (to the right) so it does not cover the points
        axes[0, -1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_dims(data, dims, color=None, colors=None, order=None, title=None,
              opacity=0.7, marker_size=None, width=900, height=None):
    """
    Interactive scatter plot (plotly) in the space of dimensions - without PCA.

    dims: 2 or 3 column names (e.g. make_bipolar result) -> 2D or 3D plot.
    Each point is one image; on hover its name is shown (index of `data`).
    On the 2D plot, lines at 0 divide the space into quadrants
    (e.g. valence > 0 and arousal > 0 = positive and arousing images).

    color: column used for coloring, colors: {value: color},
    order: legend order (default: order of the `colors` keys).
    """
    # plotly needs the index (image names) as a regular column to show it in the hover
    df_plot = data.reset_index()

    # parameters shared by 2D and 3D; hover_name = column shown in bold in the hover
    # (reset_index names the column "index" if the index had no name)
    kwargs = dict(color=color, hover_name=data.index.name or "index",
                  opacity=opacity, width=width, title=title)

    if color is not None:
        # legend order: `order`, and when missing - the order of the `colors` keys
        # (list(dict) returns the list of keys)
        kwargs["category_orders"] = {color: list(order or colors or [])}
    if colors:
        kwargs["color_discrete_map"] = colors

    # assigning dimensions to axes: 2 dimensions -> x, y; 3 dimensions -> x, y, z
    axes = dict(zip(["x", "y", "z"], dims))

    if len(dims) == 3:
        # 3D: smaller points and a taller plot (by default), because points overlap
        fig = px.scatter_3d(df_plot, **axes, height=height or 750, **kwargs)
        fig.update_traces(marker=dict(size=marker_size or 4))
    else:
        fig = px.scatter(df_plot, **axes, height=height or 650, **kwargs)
        fig.update_traces(marker=dict(size=marker_size or 7))
        # dotted lines at 0 on both axes -> division into quadrants
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        fig.add_vline(x=0, line_dash="dot", line_color="gray")

    fig.show()
    return fig
