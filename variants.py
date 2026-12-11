"""
Analysis variants and data loading - a single place for 02_analysis.ipynb and 03_comparison.ipynb.

- load_raw:  raw data (data/LAI-GAI_means.csv) with unified target emotion names
- load_data: data for a variant (set of images and emotions), optionally after deduplication
             of identical images (a parameter independent of the variant), + SEARCH, RULES and groups
             of dependent images

Three kinds of settings: VARIANTS = which data; SEARCH = parameter search space;
RULES = parameter selection rules. The selected values (k, min_cluster_size, eps, ...) are NOT
entered here - 02_analysis.ipynb computes them with the rules (manual override: OVERRIDES in the notebook).
New variant = new entry in VARIANTS.
"""
from types import SimpleNamespace

import pandas as pd
from IPython.display import Markdown, display

from archive.old.functions import deduplicate_images, image_groups

RAW_PATH = "data/LAI-GAI_means.csv"
IMAGES_PATH = "LAI-GAI/media/images"

# order in legends and tables
EMOTIONS = ["amusement", "awe", "excitement", "joy", "attachment_love", "nurturant_love",
            "craving", "neutral", "anger", "disgust", "fear", "sadness"]
NEGATIVE = ["anger", "disgust", "fear", "sadness"]
WITHOUT_NEUTRAL_CRAVING = [e for e in EMOTIONS if e not in ("neutral", "craving")]

EMOTION_COLORS = {
    "amusement":       "#C8FF00",
    "awe":             "#FFA126",
    "excitement":      "#9B7E20",
    "joy":             "#FDD700",
    "attachment_love": "#05640A",
    "nurturant_love":  "#0CF76E",
    "craving":         "#D35C0D",
    "neutral":         "#9E9E9E",
    "anger":           "#E31A1C",
    "disgust":         "#7B3FA0",
    "fear":            "#5BC0EB",
    "sadness":         "#1F2F6B",
}

# Variant = WHICH data we analyze (no analytical choices - those are computed by the rules in RULES):
#   label          variant caption in plot titles
#   targets        target emotions of the images that are kept (None = all images)
#   emotions       emotion ratings the analysis is computed on (other *_mean/_std columns are dropped)
#   search         (optional) SEARCH keys overridden for the variant - only with a justification
#                  in notes (e.g. different data dimensionality)
#   notes          notes on the variant (displayed when loading)

VARIANTS = {
    "full": dict(
        label="all images, 12 emotions",
        targets=None, emotions=EMOTIONS,
    ),
    "excluded_positive": dict(
        label="negative images, 4 negative emotions",
        targets=NEGATIVE, emotions=NEGATIVE,
    ),
    "excluded_neutral_craving": dict(
        label="without neutral and craving images, 10 emotions",
        targets=WITHOUT_NEUTRAL_CRAVING, emotions=WITHOUT_NEUTRAL_CRAVING,
    ),
}

# Search space - fixed in advance, the same for all variants:
#   k_max               largest k (k = 2…k_max); None = number of analyzed emotions
#   clustree_max        largest k in clustree plots; None = k_max
#   hdbscan_mcs         HDBSCAN min_cluster_size values tested
#   dbscan_eps_factors  DBSCAN eps = knee of the k-distance plot × factor (distances grow
#                       with the number of dimensions, hence a relative grid rather than fixed values);
#                       DBSCAN min_samples = 2 × number of emotions (Sander et al., 1998)
#   optics_ms           OPTICS min_samples values tested
SEARCH = dict(
    k_max=None,
    clustree_max=None,
    hdbscan_mcs=[5, 8, 10, 15, 25, 40],
    dbscan_eps_factors=[0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
    optics_ms=[5, 10, 15, 20, 25],
)

# Selection rules - fixed in advance (select_k, select_density in functions.py):
#   k: candidates = PS >= ps_threshold (the partition replicates on independent families)
#      and p <= alpha under the family-aware null model; among them, k with the largest silhouette advantage
#   density-based methods: >= 2 clusters and noise <= max_noise %, among them the largest silhouette
#   exclude_k: k values that are computed, shown on all plots and in all tables, but are NEVER
#      chosen as the best k (select_k, plot_k_diagnostics, gap rule, BIC minimum, best_k_report).
#      k = 2 is excluded because it is only the split by valence (positive vs negative): the
#      advantage over the pca_permute null model, which preserves the bimodality of valence, is
#      ~0.01-0.02. [] = no exclusion. Density-based DECISIONS (select_density) choose a
#      parameter, not k, so they are not affected; best_k_report does not rank density settings
#      that find an excluded number of clusters.
#   fallback: what select_k does when NO k meets the rule (PS >= ps_threshold and p <= alpha):
#      "ps"        the k with the largest PS. PS usually falls with k, so this favors the smallest
#                  allowed k (with exclude_k=[2]: k = 3);
#      "advantage" the k with the largest silhouette advantage over the null model among the k
#                  that beat it (step 2 of the rule without the replicability condition).
#      Also sets the order of ranks 2, 3, ... in best_k_report.
RULES = dict(
    ps_threshold=0.8,  # Tibshirani and Walther (2005): 0.8–0.9
    ps_splits=20,      # number of random splits of families into halves
    alpha=0.05,
    n_null=99,         # null datasets; smallest p = 0.01
    max_noise=30,      # % noise
    exclude_k=[2],     # k never chosen as the best k (see above)
    fallback="ps",     # "ps" | "advantage" (see above)
)


# Manual choice of the target emotion for groups of identical images that are resolved neither by
# majority nor by file name: {name of any image in the group: emotion}. List of such groups: deduplication
# section in 01_cleaning.ipynb. Currently unresolved: h022_ai_age2.jpg (sadness) =
# h022_ai_sex2.jpg (disgust), e.g. {"h022_ai_age2.jpg": "disgust"}.
MANUAL_EMOTION = {}

# deduplicate_images settings for dedup=True (a dict in load_data overrides individual keys):
# only byte-for-byte identical files; unresolved groups stay not merged until
# they are added to MANUAL_EMOTION
DEDUP_DEFAULTS = dict(
    only_identical_bytes=True,
    rules=("manual", "majority", "filename"),
    manual=MANUAL_EMOTION,
    unresolved="keep",
    show=("manual", "majority", "filename", "unresolved"),
)


def load_raw(path=RAW_PATH):
    """
    Raw data: index = image name (image_name), target emotion in lower case
    with "_" instead of spaces ("Attachment love" -> "attachment_love").
    The index must remain the image name - otherwise results (e.g. tables of ambiguous images)
    and get_image_family get numbers 0, 1, 2, ... instead of names.
    """
    df = pd.read_csv(path).set_index("image_name")
    df["target_emotion"] = df["target_emotion"].str.strip().str.lower().str.replace(" ", "_")
    return df


def load_data(variant="full", dedup=None, verbose=True):
    """
    Data for a variant from VARIANTS.

    dedup: deduplication of identical images (deduplicate_images), independent of the variant:
           None / False = no deduplication; True = DEDUP_DEFAULTS; dict = DEDUP_DEFAULTS
           with overridden keys, e.g. dict(rules=("majority",)) or dict(unresolved="error").
           Deduplication is computed on ALL images, before selecting the variant's images,
           so the target emotion of a duplicate group does not depend on the variant.

    Returns an object with fields: df, variant, config (entry from VARIANTS), emotions, emotion_cols,
    colors, label (caption for titles), dedup (result of deduplicate_images or None),
    images_path, search (SEARCH with k_max / clustree_max filled in), rules (RULES),
    groups (groups of dependent images: image_groups - the sampling unit for family-based splits).
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant!r} (available: {list(VARIANTS)})")
    cfg = VARIANTS[variant]
    df = load_raw()
    n_raw = len(df)

    dd = None
    if dedup:
        if verbose:
            print("Deduplication of identical images (on all images):")
        settings = {**DEDUP_DEFAULTS, **({} if dedup is True else dedup)}
        dd = deduplicate_images(df, IMAGES_PATH, verbose=verbose, **settings)
        df = dd.data

    if cfg["targets"] is not None:
        df = df[df["target_emotion"].isin(cfg["targets"])]
    # emotion rating columns outside the variant (means and SDs) are dropped so they do not enter
    # the analysis; exact names, so as not to drop other columns by accident
    other = [e for e in EMOTIONS if e not in cfg["emotions"]]
    df = df.drop(columns=[f"{e}_{s}" for e in other for s in ("mean", "std")], errors="ignore")

    emotions = list(cfg["emotions"])
    label = cfg["label"] + (", deduplicated" if dd is not None else "")
    search = {**SEARCH, **cfg.get("search", {})}
    # by default the maximum number of clusters = number of analyzed emotions
    search["k_max"] = search["k_max"] or len(emotions)
    search["clustree_max"] = search["clustree_max"] or search["k_max"]
    groups = image_groups(df.index, IMAGES_PATH)
    if verbose:
        print(f"Variant: {variant} ({label})")
        print(f"Images: {len(df)} (raw data: {n_raw}), emotions: {len(emotions)}, "
              f"groups of dependent images (families): {groups.nunique()}, k = 2…{search['k_max']}")
        if cfg.get("notes"):
            display(Markdown(f"**Notes on the variant:** {cfg['notes']}"))
    return SimpleNamespace(df=df, variant=variant, config=cfg, emotions=emotions,
                           emotion_cols=[f"{e}_mean" for e in emotions],
                           colors={e: EMOTION_COLORS[e] for e in emotions}, label=label,
                           dedup=dd, images_path=IMAGES_PATH, search=search, rules=dict(RULES),
                           groups=groups)
