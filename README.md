# Emotion profiles of original and AI-generated images: cluster analysis

Analysis code for a master's thesis. The question is whether images form **distinct groups** based on
how people rated the emotions they evoke, and if so, **how many** groups there are. A second question
is how those groups relate to the emotion each image was designed to evoke (its *target emotion*).

The analysis is exploratory and unsupervised (clustering). It is built to make every analytic choice
explicit and to test whether the results survive changes to the data and the methods.

## Data

| path | contents |
|---|---|
| `data/LAI-GAI_means.csv` | One row per image (943 images): mean (`*_mean`) and SD (`*_std`) ratings, number of raters `n` (54–93), target emotion, image metadata (`is_ai`, `culture`, `used_in_study`, ...) and derived indices (`intensity`, `discreteness`, `success_index`, ...). |
| `data/raw/S1_data.csv` … `S6_data.csv` | Trial-level ratings from the six rating studies (one row per participant × image, with participant metadata). The notebooks don't read these files; they use the per-image means above. |
| `LAI-GAI/media/images/` | Image files (847 AI-generated images). The 96 original photographs are **not** included because they can't be redistributed. They stay in the analysis because their ratings are available, but they are never displayed and never matched to other files. |

Ratings use a 1–7 scale and cover:
- **12 discrete emotions**: amusement, awe, excitement, joy, attachment love, nurturant love,
  craving, neutral, anger, disgust, fear, sadness. These are the clustering features.
- **6 affective scales**: positive, negative, aroused, calm, approach, avoid. These are held out
  and used only to profile the clusters.

Images come in **families**: an original photograph plus its AI-generated versions. The versions
include Midjourney renderings, cultural variants (`_midj_af/ar/as/euna/in/sa`) and age/sex variants
(`_ai_age*`, `_ai_sex*`). Images within a family receive almost identical ratings, so they aren't
independent observations. The analysis accounts for this (see *Split by families* below).

## Workflow

Run the notebooks in order, from the repository root, top to bottom (Restart & Run All):

| notebook | purpose |
|---|---|
| `01_cleaning.ipynb` | Data checks: images without a file (the originals), files that are byte-for-byte identical under different names, how strongly originals and their AI versions agree in their ratings, and a preview of the deduplication settings. The raw data is never modified or re-saved. |
| `02_analysis.ipynb` | The main analysis, **one notebook for all data variants**, selected by parameters (below). It covers descriptives, PCA/UMAP/t-SNE, cluster tendency (VAT/iVAT, null models), choosing the number of clusters, clustering with several method families, stability, consensus, interactive exploration and cluster profiling. |
| `03_comparison.ipynb` | Recomputes the key results for every data variant, with and without deduplication, using the **same rules**, and shows them in one table and two plots. This is the robustness check: does the same rule choose the same number of clusters everywhere? |

### Parameters of `02_analysis.ipynb`

All parameters are set in the cell tagged `parameters` at the top of the notebook (papermill-compatible):

- `VARIANT` selects which images and emotions are analyzed (`VARIANTS` in `variants.py`):
  - `full`: all images, 12 emotions,
  - `excluded_positive`: images with a negative target emotion only, 4 negative emotions,
  - `excluded_neutral_craving`: without neutral and craving images, 10 emotions.
- `DEDUP` controls whether byte-identical image files are merged into one row (`None` = no, `True`
  = default settings, `dict` = custom settings). It works with every variant. When the merged files
  have different target emotions, the target emotion is chosen by majority, then by file name, then
  manually via `MANUAL_EMOTION` in `variants.py`.
- `OVERRIDES` holds manual overrides of the rule-based decisions, e.g.
  `{"k": (4, "justification")}`. A justification is required. Each override is printed next to
  the rule's own choice and recorded in the decisions table.

## Analysis design

### Search space → rule → decision
Analytic choices are separated into three kinds, so none of them is a hidden hard-coded number:

| kind | examples | where |
|---|---|---|
| **Search space** (fixed in advance) | k = 2…number of emotions; grids for HDBSCAN `min_cluster_size`, DBSCAN `eps` (relative to the k-distance knee), OPTICS `min_samples` | `SEARCH` in `variants.py`, the same for all variants |
| **Selection rule** (fixed in advance) | number of clusters: replicability across independent families plus advantage over a null model; density methods: at least 2 clusters, at most 30% noise, highest silhouette | `RULES` in `variants.py`; `select_k` / `select_density` in `functions.py` |
| **Decision** (a result) | the chosen `K`, `min_cluster_size`, `eps`, `min_samples` | computed in the *DECISION* cells of `02_analysis.ipynb`; changed only through `OVERRIDES` |

The **rule for the number of clusters K** works in two steps:
1. **Candidates**: values of k at which the partition replicates on independent families
   (prediction strength ≥ 0.8; Tibshirani & Walther, 2005) **and** the data beat a family-preserving
   null model (empirical p ≤ 0.05).
2. **Choice**: among the candidates, the k with the largest silhouette advantage over that null model.

If no k qualifies, the notebook uses the most replicable k and flags it with ⚠.

### Split by families
Every random split or resample draws **families**, not single images. An image's AI siblings
therefore never end up on both sides of a split.

- `image_groups()` assigns each image to a group. A group is a family, with two corrections:
  - inconsistently written family names (`animal_carcass_5` / `animalcarcass5`) count as one family,
  - families that share a byte-identical file are merged.
- The groups are used in three places:
  1. **Null model `gaussian_family`**: data with no clusters but the same family "clumps" as the
     real data.
  2. **Prediction strength**: families are split into two halves, each half is clustered on its own,
     and the procedure checks whether the clusters of one half recur in the other.
  3. **Stability**: subsampling draws 80% of the families instead of 80% of the images.
- Clustering itself always uses individual images. Nothing is averaged within families.

### Methods
- **Cluster tendency**:
  - VAT/iVAT,
  - comparison of K-Means silhouette and the gap statistic with three null models: `gaussian`,
    `pca_permute` and `gaussian_family`.
- **Clustering**, with labels aligned across methods so that the same cluster has the same number
  and color everywhere:
  - centroid-based: K-Means, K-Medoids,
  - probabilistic: GMM, with BIC,
  - hierarchical: Ward, average, complete,
  - density-based: HDBSCAN, DBSCAN, OPTICS.
- **Quality measures**:
  - silhouette, Calinski-Harabasz, Davies-Bouldin and BIC (GMM only),
  - agreement with the target emotion: ARI, AMI and NMI,
  - prediction strength.
- **Robustness**:
  - stability under family subsampling and random seeds (ARI, per-cluster Jaccard after Hennig, 2007),
  - agreement between method families,
  - consensus clustering from a co-association matrix,
  - the *core* of clusters found by all method families,
  - images that frequently change cluster.
- **Interactive exploration**: for every method, a plotly figure with PCA | t-SNE | UMAP panels and
  a **slider** over the method's parameter (k, `min_cluster_size`, `eps`, `min_samples`).
  - Above the plot, the metrics for the current setting; the rule's choice is marked with ★ and a
    green silhouette.
  - Hovering over a point shows the image and its details.
  - The slider is for exploration, not for choosing parameters by eye: t-SNE and UMAP distort
    distances.
- **Profiling**:
  - cluster profiles in z-scores and in original units (median, IQR),
  - the features that most distinguish each cluster (Cliff's δ),
  - held-out variables, tested with Kruskal–Wallis (ε²) and χ² (Cramér's V), with Holm correction.
  - p-values are descriptive only: the clusters were built from the same ratings (double dipping).

## Code

| file | contents |
|---|---|
| `functions.py` | All analysis functions, grouped by topic (data description, duplicates, family groups, PCA/embeddings with image-hover tooltips, cluster tendency and null models, clustering, parameter-selection rules and sliders, structure plots, partition comparison and profiling, stability and consensus, bipolar dimensions). The module docstring lists the functions in each group. |
| `variants.py` | One place for analysis settings: data loading (`load_raw`, `load_data`), data variants (`VARIANTS`), search space (`SEARCH`), selection rules (`RULES`), deduplication defaults (`DEDUP_DEFAULTS`, `MANUAL_EMOTION`), emotion colors. To add a variant, add an entry to `VARIANTS`; don't copy a notebook. |
| `requirements.txt` | Pinned package versions used to produce the results. |
| `archive/` | Notebooks from before the restructuring (one copy per data variant), kept for reference. They are in Polish and no longer run from this folder. |
| `LAI-GAI/*.ipynb` | Older exploratory notebooks (Polish, kept as is). |

## Setup

```bash
python -m venv venv
venv/Scripts/activate          # Windows; on macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Open the notebooks in Jupyter or VS Code with the `venv` kernel and run them from the repository root.

Notes:
- Image previews in the interactive plots are served by a small local HTTP server inside the kernel.
  After a kernel restart, re-run any plotting cell to bring the thumbnails back.
- Random seeds are fixed. A full run of `02_analysis.ipynb` takes about 15 minutes, and
  `03_comparison.ipynb` about 10 minutes, mostly for null models and prediction strength.
- Notebooks are committed without outputs; run them to reproduce the results.
