# CLAUDE.md: aggregated validity indexes (A1, A2) and the R package `fpc`

Read this file before planning, running or interpreting the validation step (aggregated metrics) of any study.
Status (2026-12-16): **a description of how to implement the step; nothing is decided or implemented yet.** The open
decisions are listed at the end.

## Files

| file | contents |
|---|---|
| `Comparing clusterings and numbers of clusters by aggregation of calibrated clustering validity indexes.pdf` | Akhanli & Hennig. **This PDF is the arXiv version** (2002.01822v4). Cite the published one: *Statistics and Computing*, 2020, 30, 1523–1544, https://doi.org/10.1007/s11222-020-09958-2 (check the pages). |
| `../clustering/An overview of clustering methods ….pdf` | Gao et al. (2023), *Psychiatry Research*, 327, 115265: overview of clustering method families. |

## What A1 and A2 are (Akhanli & Hennig, Sections 3–5)

The idea: there is no single best clustering; the user chooses which properties of a clustering matter. Several
indexes, each measuring **one** property, are made comparable and then averaged. The best clustering (method + k)
is the one with the highest aggregated value, compared over **all methods and all k together**.

| index | measures | better |
|---|---|---|
| `avewithin` (I_ave.wit) | average distance within clusters (homogeneity) | smaller |
| `pearsongamma` (I_Pearson) | how well "same / different cluster" reproduces the distances | larger |
| `sindex` (I_sep.index, p = 0.1) | distance to the nearest other cluster of the 10% of points closest to it (separation) | larger |
| `widestgap` (I_widest.gap) | the widest gap inside a cluster | smaller |
| `boot` (I_Boot, Fang & Wang, 2012) | instability: how often pairs change "same / different cluster" between two bootstrap samples | smaller |

- **A1 = avewithin + pearsongamma + boot**: homogeneous clusters, with protection against splitting a homogeneous
  group and against tiny unstable clusters.
- **A2 = sindex + widestgap + boot**: separated clusters without gaps inside; finds clusters of any shape.
- Equal weights. Signs are turned so that larger = better before averaging.

**Calibration (the key step).** Raw indexes have different scales; averaging them raw lets the index with the
largest spread decide alone (paper, Wine data). Therefore every index is turned into a Z-score relative to its
values on **random clusterings of the same data**: 4 kinds (random K-centroids, random K-single, K-complete and
K-average linkage), B = 100 of each, for every k. The genuine clusterings are included in the reference set.
For A1 and A2 the paper calibrates over **all k together** (not separately for each k), with Z-scores, Bootstab
with A = 50 bootstrap pairs.

**What the paper found** (to keep in mind):
- neither A1 nor A2 works everywhere: A1 is good for compact clusters, A2 for separated and non-linear ones;
- **on real, noisy data A2 tended to pick single-linkage solutions that only isolate outliers**; A1 did better;
- the best calibrated values on real data were often barely above 0, i.e. barely better than random clusterings;
- A1 and A2 were themselves selected from many candidates on the authors' experiments (possible selection bias);
- aggregation over all k can produce "degenerate" optima at the lower or upper bound of k (our rule: an optimum at
  k = 18 must be flagged, root `CLAUDE.md`).

## Implementation: R package `fpc` (Hennig), called from Python

The whole method is implemented by the authors in `fpc::clusterbenchstats` (paper, end of Section 6). Same approach
as for the clusterability tests: use the authors' implementation through `Rscript`, do not reimplement it.

```r
cbs <- clusterbenchstats(x, G = 2:18,
         clustermethod = c("kmeansCBI", "claraCBI", "hclustCBI", "hclustCBI", ...),
         methodnames   = c("kmeans", "pam", "ward", "average", ...),
         clustermethodpars = list(list(runs = 100), list(usepam = TRUE),
                                  list(method = "ward.D2"), list(method = "average"), ...),
         distmethod = rep(FALSE, m), scaling = FALSE,          # raw 1-7 data
         useboot = TRUE, bootmethod = "nselectboot", bootruns = 50,
         bootclassif = c("centroid", "centroid", "centroid", "averagedist", ...),
         kmruns = 100, nnruns = 100, fnruns = 100, avenruns = 100,
         useallg = TRUE)                                         # calibrate over all k
s  <- cbs$sstat$statistics                                       # Z-score calibration
A1 <- as.numeric(s %in% c("avewithin", "pearsongamma", "boot"))
A2 <- as.numeric(s %in% c("sindex", "widestgap", "boot"))
print(cbs$sstat, aggregate = TRUE, weights = A1)
```

Checked on synthetic data (2026-12-16, fpc 2.2-14): runs end to end; the 17 statistics come in the order
`avewithin, mnnd, cvnnd, maxdiameter, widestgap, sindex, minsep, asw, dindex, denscut, highdgap, pearsongamma,
withinss, entropy, pamc, boot, dmode`, so the weights above equal the authors' example for A1 and A2.

**Traps (the same kind as the silent error of `clusterability`):**
- `scaling = TRUE` is the **default**: it standardizes the emotions and breaks our raw 1–7 decision. Set `FALSE`.
- `useallg = FALSE` is the **default** (calibration separately per k). The paper's A1/A2 use `TRUE`.
- Use `sstat` (Z-scores), not `qstat` (percentages).
- Build the weights **from the statistic names**, never as a typed vector of 0/1: the order changes when options
  (e.g. `npstats`) add statistics.
- `bootclassif` must match the method (table below); a wrong rule makes a method look unstable.

## Which clustering methods fit A1/A2

The four quality indexes only need a crisp partition and the distances, so they work for **any method that gives
every image one label**. The limits come from **Bootstab**: the method must take k as input (fpc: `ncinput = TRUE`,
the only methods allowed with `useboot`), and it needs a rule that assigns images left out of a bootstrap sample to
the clusters (paper, Table 1).

| family | methods | fits A1/A2? | Bootstab rule (fpc) | notes |
|---|---|---|---|---|
| centroid-based | k-means, PAM | **yes** | `centroid` | the natural case (paper's Table 1) |
| hierarchical | Ward | **yes** | `centroid` | as in the paper's Table 1 |
| hierarchical | average linkage | **yes** | `averagedist` | |
| hierarchical | single linkage | technically yes | `knn`, nnk = 1 | the paper: on noisy real data it isolates outliers, and A2 then picks it. Probably not worth including |
| hierarchical | complete linkage | partly | none matching | the paper's rule (furthest neighbour) **is not in fpc** (`classifdist` offers averagedist, centroid, qda, knn); another rule would bias its stability |
| model-based | Gaussian mixture with **fixed** k | **yes, with a caveat** | `qda` | only with k fixed (not the BIC choice of k). In our test the full-covariance model (VVV) **crashed in Bootstab**: bootstrap samples contain repeated images, which break the covariance estimate. Needs a simpler covariance model or a fix; to be tested |
| density-based | DBSCAN, HDBSCAN, OPTICS | **no** | — | k is an output, not an input (no Bootstab in fpc); noise points are not part of any cluster, so it is not a partition of all images; no HDBSCAN wrapper in fpc. Would need its own validation, i.e. not the same indexes |
| other | spectral clustering | possibly | not in Table 1 | used in the paper; rule to be checked if wanted |

## Cost: the paper's settings are not feasible on 943 images

Measured on synthetic data of the same size (943 × 12), one core (fpc's parallel option does not work on Windows):
- one random K-average clustering 15.5 s, K-complete 8 s, K-single 1.9 s; indexes for one clustering 2 s;
- **Bootstab of one random K-average clustering: 36 s per bootstrap pair.** fpc runs Bootstab for every random
  clustering too. With the paper's settings (4 × 100 random clusterings × 17 values of k, 50 pairs) this is
  hundreds of hours; even with 20 random clusterings and 10 pairs, about 34 hours for K-average alone;
- on 240 images: K-average 2.2 s, its Bootstab 4.4 s per pair (about 8 times faster);
- a tiny test (300 images, k = 2–5, 3 methods, 3 random clusterings of each kind, 3 pairs) took 2.7 minutes.

## ⚠️ Versions of the same image (reminder required by the root `CLAUDE.md`)

Bootstab is a stability measure, and A1 and A2 both contain it. With the versions of the same image ignored,
a left-out image almost always has a near-twin in the bootstrap sample, so it is easy to classify: **stability is
overestimated**, and the stability part of A1/A2 loses some of its power to separate good from bad clusterings.
The 240 independent images (S1 AI + S2, see `MOST_IMPORTANT_DECISIONS.md`) do not have this problem.

## Open decisions (for the user)

1. A1, A2 or both. Claude: both, fixed before the results are seen; A1 is expected to be more relevant for noisy
   rating data, A2 adds a different view (methodological aim).
2. The set of methods: those that fit (k-means, PAM, Ward, average linkage, Gaussian mixture with fixed k if the
   Bootstab problem is solved); excluded: density-based (and probably single and complete linkage).
3. How to make it computable: (a) the 240 independent images, reduced numbers of random clusterings and bootstrap
   pairs (hours, overnight), then apply the chosen method and k to all 943; (b) all 943 images with strongly reduced
   settings (days); (c) a Linux container with 16 cores (fpc's parallel option), more setup; (d) A1/A2 without
   Bootstab (fast, but no longer the published indexes).
