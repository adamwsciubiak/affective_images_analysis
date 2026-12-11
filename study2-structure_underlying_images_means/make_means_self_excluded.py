"""Build data/LAI-GAI/LAI-GAI_means_self-excluded.csv: per-image means and SDs of the ratings,
recomputed from the raw LAI-GAI files (S1–S6) with the cleaning rules of data/LAI-GAI/exclusion rules.md
plus one rule from study 1 (repeated sessions on the same images).

Rules:
- participant kept only if (exclusion rules.md, section 3): attention check passed (at least 17 of the
  18 scales = 7), no refusal of data use (useData != "No"), valid age (18–100);
- repeated sessions on the same images (as in study 1): if a person (prolific_id) rated an image they had
  already rated in an earlier session (by date_of_completion), the whole later session is removed. This also
  removes a session saved twice under two participant IDs (S5 P333 = copy of P322; the lower ID is kept);
- only single-image ratings (rating_cat == 0); rows with all 18 scales empty are dropped
  (the recommended option; the original LAI-GAI_means.csv kept them in `n`).
Per image: mean and sample SD (ddof=1) of each scale, missing values skipped; n = number of ratings.
Image metadata that do not come from the ratings (is_ai, culture, prompt_gpt) are taken from the original
LAI-GAI_means.csv: the raw `is_AI` flag is wrong for 53 images (49 AI cultural variants marked 0,
4 originals marked 1), while the original file matches the available AI image files exactly.
Rating-derived columns of the original file (is_efficient, is_max, discreteness, intensity, success_index, ...)
are not copied: their formulas are not documented and they would not match the recomputed ratings.

Run from anywhere: python study2-structure_underlying_images_means/make_means_self_excluded.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "LAI-GAI" / "raw"
ORIGINAL = ROOT / "data" / "LAI-GAI" / "LAI-GAI_means.csv"  # source of the image metadata only
OUT = ROOT / "data" / "LAI-GAI" / "LAI-GAI_means_self-excluded.csv"
METADATA = ["is_ai", "culture", "prompt_gpt"]

SCALES = ["Amusement", "Awe", "Anger", "Attachment_love", "Craving", "Disgust",
          "Excitement", "Fear", "Joy", "Neutral", "Nurturant_love", "Sadness",
          "Positive", "Negative", "Aroused", "Calm", "Approach", "Avoid"]
PERSON = ["study", "participantID"]  # participantID restarts in each study
# ratings on the scale that matches the image's target valence / arousal / motivation: averaged per image
TARGET_RATINGS = ["target_val", "target_aro", "target_mot"]
# image properties that are constant for an image: raw column -> output column
IMAGE_COLS = {"target_emo_ind_name": "target_emotion", "is_positive": "is_positive",
              "is_arousing": "is_arousing", "is_approach": "is_approach"}
# the raw files spell two target emotions in two ways; use the spelling of LAI-GAI_means.csv
TARGET_NAMES = {"Attachmentlove": "Attachment love", "Nurturantlove": "Nurturant love"}

# 1. load the six studies
raw = pd.concat([pd.read_csv(f, low_memory=False).assign(study=f.name.split("_")[0])
                 for f in sorted(RAW_DIR.glob("S*_data.csv"))], ignore_index=True)
numeric = SCALES + ["target_emo_ind_score"] + TARGET_RATINGS
raw[numeric] = raw[numeric].apply(pd.to_numeric, errors="coerce")

# 2. participant exclusions
attention = raw[raw.rating_cat == 3].set_index(PERSON)[SCALES]
age = pd.to_numeric(raw.age, errors="coerce").groupby([raw.study, raw.participantID]).max()
keep = pd.DataFrame({
    "attention": (attention == 7).sum(axis=1) >= 17,
    "consent": raw.groupby(PERSON).useData.first().ne("No"),
    "age": age.between(18, 100),
}).fillna(False).astype(bool).all(axis=1)

# 3. repeated sessions on the same images: remove every later session of a person that repeats an image
seen = (raw.loc[raw.rating_cat == 0, PERSON + ["prolific_id", "date_of_completion", "Image_name"]]
        .dropna(subset=["prolific_id"])
        .drop_duplicates(PERSON + ["Image_name"])
        .sort_values(["date_of_completion", "study", "participantID"]))
repeated = pd.MultiIndex.from_frame(seen.loc[seen.duplicated(["prolific_id", "Image_name"]), PERSON]).unique()
keep &= ~keep.index.isin(repeated)

# 4. single-image ratings of kept participants, without all-empty rows
ratings = raw[(raw.rating_cat == 0) & raw.set_index(PERSON).index.isin(keep.index[keep])]
ratings = ratings[ratings[SCALES].notna().any(axis=1)]

# 5. per-image statistics
g = ratings.groupby("Image_name")
stats = g[SCALES + ["target_emo_ind_score"]].agg(["mean", "std"])
stats.columns = [f"{col.lower()}_{stat}" for col, stat in stats.columns]
stats = stats[[f"{c.lower()}_mean" for c in SCALES + ["target_emo_ind_score"]]
              + [f"{c.lower()}_std" for c in SCALES + ["target_emo_ind_score"]]]
stats["n"] = g.size()
stats[TARGET_RATINGS] = g[TARGET_RATINGS].mean()

assert (g[list(IMAGE_COLS)].nunique() <= 1).all().all(), "image properties differ within an image"
image_info = g[list(IMAGE_COLS)].first().rename(columns=IMAGE_COLS)
image_info["target_emotion"] = image_info["target_emotion"].replace(TARGET_NAMES)
image_info["used_in_study"] = g.study.first().str[1:].astype(int)
metadata = pd.read_csv(ORIGINAL).set_index("image_name")[METADATA]
assert set(metadata.index) == set(image_info.index), "images differ from the original file"

out = stats.join(image_info).join(metadata).rename_axis("image_name").reset_index()
out.to_csv(OUT, index=False)
print(f"{len(out)} images, {int(keep.sum())} participants, {len(ratings)} ratings -> {OUT.relative_to(ROOT)}")
