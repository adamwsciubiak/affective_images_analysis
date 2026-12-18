# CLAUDE.md: clusterability literature and the R package `clusterability`

Read this file before running, changing or interpreting the pre-testing step (clusterability analysis) of any
study. The global rules are in the root `CLAUDE.md`.

## The most important warnings

> **1. SILENT ERROR: an invalid argument is replaced by the package's default, with only a warning.**
> Python writes `False`; R needs `FALSE`. If `pca_scale` arrives as the text `False`, the package uses `TRUE`
> and returns a normal-looking result of a **different analysis** (standardized variables). This happened in
> our first test of the bridge.
> **Protection:** always call the package through `clusterability_tests` (`functions.py`). It converts the
> logical values, and `clusterability.R` turns every R warning into an error. Do not remove
> `options(warn = 2)`, and do not call the package from Python in any other way.

> **2. THE IMAGES ARE NOT INDEPENDENT.** An original and its AI versions (`2190.jpg`, `2190_midj.jpg`,
> `2190_ai_age1.jpg`, …) form a family with very similar ratings. The tests were evaluated only on
> **independent** observations (Neville et al., *Reuse potential*).
> **Consequence:** families form small groups of near-identical points, so p-values can be too small
> (a false "there are clusters"). See *How much the families matter* below.
> The problem is serious for **Silverman** (32.5% false alarms on PCA in our most realistic simulation) and
> negligible for the dip test in data shaped like LAI-GAI.
> **How we deal with it:** versions are not marked for now. Dip tests on all images; never Silverman on all images. See
> *Decision rule*.
> **Reminder for Claude:** tell the user about this again before every stability assessment, and especially before
> comparing the studies S1–S6 (then also analyze whether such a replication is worth the work; see *Reminders* in the
> `CLAUDE.md` of study 2).

## Files

| file | contents |
|---|---|
| `Neville et al. - 2026 - …pdf` | Description of the R package. *Journal of Open Research Software*, 14: 37, https://doi.org/10.5334/jors.389. Parameters: appendix. |
| `To Cluster, or Not to Cluster …pdf` | Adolfsson, Ackerman & Brownstein: comparison of the methods (simulations, guidelines). **This PDF is the 2018 arXiv preprint** (1808.08317v1). Cite the published version: *Pattern Recognition*, 2019, 88, 13–26, https://doi.org/10.1016/j.patcog.2018.10.026, and check the numbers there. |
| `clusterability_0.2.3.0.tar.gz` | Source code of the package (the same version as on CRAN on 2026-12-15). |

## What the package does

`clusterabilitytest()` asks, **before** any clustering, whether the data contain groups at all:
1. it reduces the data to one dimension;
2. it tests whether that distribution has more than one mode. H0: one mode (no evidence of clusters).

Reductions (`reduction`):
- `"distance"`: all pairwise distances. With clusters there are many small distances (within) and many large
  ones (between). Works for non-linear shapes too.
- `"pca"`: scores on the first principal component. Sees only structure that lies along this one axis.
- `"spca"`: sparse PCA, meant for data with very many variables.
- `"none"`: no reduction; only for data that already have one dimension (see *Why not the classic version*).

Tests (`test`):
- `"dip"`: conservative, robust to outliers; can miss small or close clusters.
- `"silverman"`: also detects small clusters, and treats outliers as clusters.

## How to use it

Python stays the language of the analysis. `clusterability_tests` (`functions.py`) writes the data and the table
of runs to temporary CSV files, calls `clusterability.R` (repository root) with `Rscript`, and reads the results
back. Nothing is reimplemented and no extra Python module is needed (`rpy2` was rejected: an additional
dependency).

```python
from functions import clusterability_tests

runs = [
    {"test": "dip",       "reduction": "distance", "distance_standardize": "none"},
    {"test": "silverman", "reduction": "distance", "distance_standardize": "none", "s_setseed": 42},
    {"test": "dip",       "reduction": "pca", "pca_scale": False},
    {"test": "silverman", "reduction": "pca", "pca_scale": False, "s_setseed": 42},
]
results = clusterability_tests(df, emotion_cols, runs)
```

- Each dictionary is one test; the keys are the arguments of `clusterabilitytest()` (Neville et al., appendix).
- Returned columns: the arguments + `statistic` (the dip, or Silverman's critical bandwidth), `p_value`,
  `message` (from R), `version`. A `p_value` of 0 means "too small to show": report p < .001.
- Missing values in the data raise an error (decide about them in preprocessing).
- `rscript=` gives the path to `Rscript.exe` (default: R 4.4.2; R is not in the PATH). Change it after an R update.

Installed on 2026-12-15 in the user's R library: `clusterability` 0.2.3.0, `diptest` 0.77-2, `elasticnet` 1.3,
`sparsepca` 0.1.2. On another computer: `install.packages("clusterability")`.

**Verified:** the function reproduces Table 2 of Neville et al. (7 data sets × 6 tests). Dip: identical up to
rounding. Silverman: differences of at most 0.0023; the authors report such differences between computers.

## What else to watch out for

- **The defaults break our decision to use the raw 1–7 scale.** PCA (`pca_scale`) and distances
  (`distance_standardize`) standardize the variables by default. Always write `pca_scale: False` and
  `distance_standardize: "none"` explicitly.
- **Sparse PCA adds nothing here.** With the default penalty and few variables it gives practically the same
  p-values as unscaled PCA. Counting it as a separate test would count the same evidence twice.
- **Dip on distances of 943 images:** there are 444,153 pairs, but the table of the dip test ends at n = 72,000.
  The p-value is approximate; `message` says so. This is expected, not an error.
- **Time for 943 × 12:** dip below 0.1 s; Silverman on PCA 0.6 s; Silverman on distances about 74 s.
- **Interpretation.** A significant result does not give k and does not confirm any typology: the number of
  modes is not the number of clusters. A non-significant result means "no evidence of clusters", not "there are
  no clusters".
- **Do not look at the results before the decision rule is fixed** (which tests, which one is the main one,
  what happens when H0 is not rejected).

## Claude's checks on synthetic data (2026-12-15)

Run in the chat, not in a notebook. **They must not go into *Notes for the report* unless a notebook cell computes
them** (root `CLAUDE.md`, notebook rule 8). None of the tests has been run on the real ratings yet.

### How much the families matter

Percentage of false alarms: data with **one** cluster in which the test still gave p < .05. It should be about 5%
or less. 200 data sets per row; the families were derived from the file names (about 270, of which 94 have one
image and the largest 13; the count is approximate).

| synthetic data, 943 images | dip, distances | dip, PCA | Silverman, PCA |
|---|---|---|---|
| independent images | 0% | 0% | 4.5% |
| **most realistic:** real family sizes, real covariance between and within families | 0% | 0.5% | **32.5%** |
| the same, one image per family | 0% | 0% | 5% |

Silverman on distances was checked only in a simpler variant: 0 of 15 data sets with families (too few to
conclude), 3.5% of 200 with one image per family.

**Why the dip test on distances gave 0% in one simulation and 90% in another.** Two things differed, and only
both together break the test (within-family share of the variance: 8% in all rows):

| family sizes | emotions | dip, distances |
|---|---|---|
| real | real correlations | 0% |
| real | uncorrelated | 0% |
| 96 equal families | real correlations | 0% |
| 96 equal families | **uncorrelated** | **83%** (90% in the first simulation) |

- With 12 uncorrelated emotions, unrelated images are all at a similar, large distance from each other, so the
  small distances within families form a separate bump: a second mode.
- The real emotions correlate strongly (the first principal component holds 74% of the variance), so distances
  between unrelated images range from small to large and hide that bump. Equal families also have more
  within-family pairs (0.94% of all pairs vs 0.53%).
- LAI-GAI is in the safe situation. Check this again for every other dataset.

### Power: which clusters each test can find

Percentage of data sets with clusters in which p < .05 (higher is better). 100 data sets per row, real family
sizes and covariance; SD = the spread of all real images along the given component. In brackets: one image per
family (about 270 images).

| clusters | dip, distances | dip, PCA |
|---|---|---|
| 2 along PC1, 3 SD apart | 0% (0%) | 73% (27%) |
| 2 along PC1, 4 SD apart | 62% (29%) | 100% (99%) |
| 3 in a row along PC1, 4 SD steps | 87% (62%) | 100% (97%) |
| 4 in a square on PC1–PC2, 4 SD sides | 46% (12%) | 100% (100%) |
| 3 in a triangle on PC1–PC2, 4 SD | 12% (2%) | 22% (0%) |
| 2 along PC2 only, 4 SD apart | 0% (0%) | 1% (0%) |
| 2 along PC2 only, 6 SD apart | 100% (99%) | 85% (75%) |

- In data shaped like ours the dip on distances is usually the **weaker** test; it wins only for far-apart
  clusters outside PC1.
- Both tests can miss real clusters: a non-significant result is weak evidence.
- One image per family costs power.

### Why not the classic version

"Classic" = the test run directly on the table, without a reduction (`reduction = "none"`). R then pools all
cells into one long list (943 × 12 = 11,316 ratings) and forgets which rating belongs to which image and emotion.
It tests whether the **ratings** have several modes, not whether the **images** form groups.

| synthetic data (100 data sets), % p < .05 | classic dip | classic Silverman | dip, distances | dip, PCA | Silverman, PCA |
|---|---|---|---|---|---|
| one cluster, emotions with different means (1.5 vs 4.5) | **100%** | **100%** | 0% | 0% | 4% |
| two clusters, centers 5.5 SD apart | **0%** | **1%** | **1%** | 100% | 100% |

- The classic version finds clusters when some emotions are simply rated higher than others, and misses real
  groups. Adolfsson et al. also advise against it for multidimensional data.
- The second row shows why distances alone are not enough: the dip on distances missed two clusters that PCA found.

## Decision rule

**Approved by the user (2026-12-15):**
- **two tests, on all images: dip on distances and dip on PCA, each at α = 0.05** (not the classic version; the
  stricter 0.025 was rejected). **Silverman's test is not used** (first approved, then dropped for simplicity).
  Reason: on all images it finds clusters that do not exist, because of the versions of the same image.
  Consequence: with two chances, the risk of at least one false alarm can reach about 10% in theory; in our
  simulations with data shaped like LAI-GAI each dip test gave 0–0.5%;
- if the tests show no structure, the user decides individually, case by case. Remind them that the pipeline of
  Adolfsson et al. (Fig. 1) says: do not cluster, or go back to preprocessing;
- **versions of the same image ("families") are not marked for now** (to speed up the work; consequences in
  `MOST_IMPORTANT_DECISIONS.md`, point 1).

| dip, all images | conclusion |
|---|---|
| at least one p < .05 | evidence of structure: go on to clustering |
| none | no evidence of structure: the user decides what next |

Consequences of dropping Silverman: no test aimed at small clusters; a non-significant result is weak evidence,
because the dip test is conservative. A significant result is **not** weakened.

**Optional extension (not planned):** Silverman, and a check of the dip tests, on the **independent subset**: the AI
images of S1 + all images of S2 (240 images, 240 different sources by file name, no identical files, 20 per target
emotion): `df[((df.used_in_study == 1) & df.is_ai) | (df.used_in_study == 2)]`. Useful mainly if neither dip test is
significant. A test added after seeing the results must be reported as exploratory.

Percentage of p < .05 on synthetic data with 240 independent images (300 data sets for one cluster, 100 for the others):

| data | dip, distances | dip, PCA | Silverman, distances | Silverman, PCA |
|---|---|---|---|---|
| one cluster (false alarms) | 0% | 0% | 3% | 9% |
| two clusters along PC1, 3 SD apart | 0% | 27% | 3% | 86% |
| two clusters along PC1, 4 SD apart | 22% | 100% | 67% | 100% |
| four clusters in a square, 4 SD sides | 15% | 100% | 55% | 100% |

Limits of the subset: it finds fewer real clusters than all images; Silverman on PCA has slightly too many false
alarms; it says nothing about the versions in S3–S6; 30 source images are not in it.

Rejected: Silverman on all images (32.5% false alarms on PCA); one random image per source in 100 draws (needs the
versions to be marked).

Interpretation proposed by Claude: only Silverman significant = a trace of small clusters or outliers, not strong
evidence; only PCA significant = structure along the main axis of the emotions, to be reported, not ignored.

**Seed:** not a multiverse axis. It affects only the bootstrap of Silverman's test (random error of p, not an
analytic decision). For a more precise p increase `s_m` (default 999) instead of changing the seed.
