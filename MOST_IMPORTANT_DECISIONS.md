# Most important decisions

The decisions that shape the results of the thesis, with their consequences. Details are in the `CLAUDE.md` of each
study and in *Notes for the report* of each notebook. Add every new key decision here.
Last update: 2026-12-15.

> Numbers marked **[check]** come from checks run outside the notebooks (simulated data or file names). They may go
> into the thesis only after a notebook cell computes them.

---

## ⚠️ 1. Versions of the same image ("families") are ignored for now

**Decision (2026-12-15):** we do not mark which images are versions of the same source image. All images are treated
as separate, independent images.

**Why:** file names are not reliable (the same number can mean different scenes, different names can mean the same
file), so marking them needs manual work, and the projects must move faster.

**What the problem is:** LAI-GAI has 943 images but only about 270 source images [check]. The rest are AI versions of
the same scene (another culture, age or sex), and people rate them almost the same. At least 174 images are in groups
of identical files [check]. So 943 images carry less information than 943 independent ones.

| where | consequence of ignoring it | how serious |
|---|---|---|
| Pre-testing, dip test | practically none (0–0.5% false alarms [check]) | negligible |
| Pre-testing, Silverman on all images | finds clusters that do not exist (32.5% false alarms on PCA instead of 5% [check]) | **serious**, avoided by leaving Silverman out (point 2) |
| Clustering | scenes with many versions weigh more: they pull the centroids and make their cluster look larger | moderate |
| Density methods (HDBSCAN) | versions of one scene can form their own small "cluster" | moderate; use a minimum cluster size above 13, the largest number of versions [check] |
| Stability (split halves, bootstrap, prediction strength) | **overestimated**: versions of one scene land in both halves (e.g. ARI 0.78 instead of 0.59 [check]) | **serious** |
| Replication between studies S1–S6 | **not a real replication**: most images of S3–S6 have a version in another study | **serious** |
| p-values in general (also Mantel, study 3) | too small: the real number of independent images is lower | moderate |

**What we must not claim while this decision holds:**
- that the typology is stable or replicates on *new* images (only: on other versions and other raters);
- that the size of a cluster shows how common a type of image is.

**Cheap protection, without marking versions:** the AI images of S1 + all images of S2 are 240 images with 240
different sources (by file name; no identical files), 20 per target emotion [check]. Use this **independent subset** to
check any result that depends on independence. S1 and S2 share no source image, so S1 vs S2 is the only pair of studies
confirmed as suitable for an honest replication.

**If time allows, this is the most important point to come back to:** build a table with the source image of every
image (names + identical files + manual corrections), and repeat the stability and replication analyses with it.

---

## 2. Pre-testing (clusterability) without families

**Status:** approved by the user (2026-12-15): all images, only the dip tests, Silverman's test left out. The tests have not been run on the real ratings yet.

**Two dip tests on all images** (R package `clusterability`): on distances and on PCA, each at α = 0.05, raw 1–7 data.
At least one significant = evidence of structure. None significant = no evidence; the user decides case by case.

**Consequences:**
- Ignoring the versions of the same image does practically no harm here: the dip test gave 0–0.5% false alarms [check].
- Silverman's test is left out, because on all images it finds clusters that do not exist (32.5% on PCA [check]). We lose
  the only test aimed at small clusters.
- The dip test is conservative: a non-significant result is weak evidence that there are no clusters.
- Two tests: the risk of at least one false alarm is up to about 10% in theory (much lower in simulations).
- A significant result does not give the number of clusters and does not confirm a typology.

---

## 3. Other decisions so far

| decision | consequence |
|---|---|
| **Focus on study 2** (per-image means); study 1 (single reactions) on hold; study 3 (humans vs AI) outside the thesis | The thesis is about types of **images**, not types of individual reactions |
| **Order of the basic analysis:** preprocessing → pre-testing → clustering → validation → visual exploration → analysis | Plots do not influence the choice of the solution |
| **Raw 1–7 ratings, no transformation** (study 2 and 3) | Emotions with a larger spread weigh more; the level of the ratings is part of the result |
| **Study 1: ratings centered within each person** | Clusters mean "more / less than usual for this person" |
| **Only the 12 discrete emotions define the clusters** | The 6 affective scales can only describe them |
| **k = 2 … 18** (1.5 × number of emotions), best k chosen per method and index | "No clusters" (k = 1) is tested only by pre-testing; a best k of 18 must be flagged |
| **Aggregated validation metrics**, rule fixed before the results are seen | Simpler interpretation, but the rule is the researcher's decision |
| **Means recomputed from the raw files** with the cleaning of study 1 | Small differences from the published per-image file |
| **Clusterability tests only through the R package**, called with `clusterability_tests` | Methods exactly as published; R must be installed |
| **Seed is not a multiverse axis** | One fixed seed; more repetitions instead of more seeds |
| **Study 3: the AI side = mean of 5 models** | Differences between single models are hidden |
| **Study 3 pre-testing:** dip on distances (main) + dip on PCA, all 480 images, any p < .05; no Silverman | Same rule as study 2; both sources passed (p < .001) |
| **Study 3 without clustering** (2026-12-17, with the course supervisor): only correlations and interpretation | The pre-testing result stays descriptive; clustering plans kept in the study's `CLAUDE.md` (*If the study is to be continued*) |
