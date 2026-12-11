# Exclusion rules for the raw LAI-GAI data

These rules were worked out by reverse-engineering the two processed files from `data/raw/S1–S6_data.csv`. Applied as written, they reproduce both files exactly:

- `data/LAI-GAI_means.csv`: the same participants per image, and identical `n`, `*_mean` and `*_std` for all 943 images (S1–S6).
- `data/LAIGAI-human-context.csv`: the same 42,211 rows (S1–S3).

## 1. Raw file structure

One row is one page of the survey. The `rating_cat` column gives the page type:

| `rating_cat` | Page | Rows per participant |
|---|---|---|
| 0 | One image rated on the 18 scales (`Image_name`) | 24–36 |
| 1 | Two images compared (`Image_name` vs `CompImage_name`); S1 and S3 only | 12 |
| 2 | The 18 scales with no image (page 4). The participant's mood at the start, used as `*_Before` in human-context | 1 |
| 3 | **Attention check** (`Image_name == "Attention_check.jpg"`) | 1 |

`participantID` (P001, …) restarts in each study, so identify a participant by **(`study`, `participantID`)**. The same `prolific_id` can appear in more than one study. Those participants were **not** excluded.

## 2. What the attention check is

Once per participant, among the image pages (page 134–194, depending on the study), the person sees `Attention_check.jpg`. It is rated on the same 18 scales (1–7) as a normal image, and the correct response is **7 on every scale**. I didn't see the image itself; this is inferred from the data:

- 2,450 of 2,609 participants (94%) answered 7 on all 18 scales.
- 56 answered 7 on 17 scales and left one empty. Nobody with 17 sevens gave a different value on the 18th scale.
- The rest answered 7 on at most 16 scales, most of them on 0–3.

**Pass rule:** at least 17 of the 18 scales equal 7. Leaving one scale empty is tolerated (most likely a slider that was never moved). Any other value on a scale, or two or more empty scales, is a fail.

## 3. Exclusion rules

A participant is **kept only if all three conditions hold**:

| # | Rule | Condition in the raw data | Excluded* |
|---|---|---|---|
| 1 | Attention check passed | `(att[SCALES] == 7).sum(axis=1) >= 17` | 103 |
| 2 | Did not refuse data use | `useData != "No"`. A missing value and `"Sim."` (Portuguese "yes") count as consent | 25 |
| 3 | Valid age | `age` is present and between 18 and 100. This drops a missing age, −1, −26 and 234 | 11 |

\*Each count is the participants removed by that rule after the earlier rules have been applied: 139 of 2,609 in total, leaving 2,470.

Participants kept per study: S1 589/620, S2 296/314, S3 726/770, S4 275/290, S5 224/239, S6 360/376.

**Rule 3 is why 27 of the S1–S3 participants who passed the attention check were still excluded.** 18 of them answered `useData == "No"`. The other 9 have no age (8 people; most likely they never reached or never answered the demographics page) or an impossible age (−1). In S4–S6 the same rule also drops S4 P441 (no age) and S6 P321 (age 234). Without rule 3 the means file cannot be reproduced. The bounds 18–100 are an assumption: the data only show that the youngest kept participant is 18, the oldest is 77, and −1 and 234 were excluded.

There was **no** exclusion based on completion time, giving the same answer to every scale, or repeated Prolific IDs.

## 4. Row-level rules (after excluding participants)

1. Keep only single-image ratings: `rating_cat == 0`.
2. Rows with all 18 scales empty (17 rows in all, 5 of them in S1–S3):
   - `LAI-GAI_means.csv` **kept** them. `n` counts them, while the means and SDs skip missing values, so `n` is 1 too high for 17 images.
   - `LAIGAI-human-context.csv` **dropped** them.
   - **Recommended: drop them.**
3. Other missing values within a row stay as missing. human-context writes them as the string `"unknown"`, so read them back with `pd.to_numeric(..., errors="coerce")`.

Per image in the means file:
- `*_mean`: missing values skipped.
- `*_std`: sample SD (`ddof=1`), missing values skipped.
- `n`: number of rows, including all-empty rows.

## 5. pandas implementation

Run this from the project root.

```python
import glob
import pandas as pd

SCALES = ["Amusement", "Awe", "Anger", "Attachment_love", "Craving", "Disgust",
          "Excitement", "Fear", "Joy", "Neutral", "Nurturant_love", "Sadness",
          "Positive", "Negative", "Aroused", "Calm", "Approach", "Avoid"]
KEY = ["study", "participantID"]          # participantID alone repeats across studies

# 1. load all studies
raw = pd.concat(
    [pd.read_csv(f, low_memory=False).assign(study=f"S{i}")
     for i, f in enumerate(sorted(glob.glob("data/raw/S*_data.csv")), start=1)],
    ignore_index=True)
raw[SCALES] = raw[SCALES].apply(pd.to_numeric, errors="coerce")

# 2. participant-level checks
att = raw[raw.rating_cat == 3].set_index(KEY)[SCALES]
p = pd.DataFrame({
    "att_sevens": (att == 7).sum(axis=1),
    "use_data":   raw.groupby(KEY).useData.first(),
    "age":        raw.assign(age=pd.to_numeric(raw.age, errors="coerce")).groupby(KEY).age.max(),
})
p["pass_attention"] = p.att_sevens >= 17          # max. 1 scale skipped, none answered != 7
p["pass_consent"]   = p.use_data.ne("No")         # NaN and "Sim." count as consent
p["pass_age"]       = p.age.between(18, 100)      # missing / -1 / 234 fail
p["keep"] = p.pass_attention & p.pass_consent & p.pass_age

# 3. keep single-image ratings of retained participants
ratings = raw[raw.rating_cat == 0].join(p.keep, on=KEY)
ratings = ratings[ratings.keep].drop(columns="keep")
ratings_for_means = ratings                                       # -> LAI-GAI_means.csv (68,522 rows)
ratings = ratings[ratings[SCALES].notna().any(axis=1)]            # -> LAIGAI-human-context.csv (68,505 rows; S1–S3 = 42,211)

# 4. per-image aggregation as in LAI-GAI_means.csv
agg = ratings.groupby("Image_name")[SCALES].agg(["mean", "std"])  # NaN-skipping, ddof=1
n = ratings.groupby("Image_name").size()
```

`age` is taken with `max()` for each participant, because in S1–S4 it is not filled in on every row.

## 6. How human-context differs from this cleaned data

`LAIGAI-human-context.csv` contains the same S1–S3 rows as above, with these changes:

- **Participant IDs renumbered:**
  - S1 unchanged.
  - S2: raw `Pxxx` becomes `P2xxx`.
  - S3: raw `P0xx`, `P1xxx`, `P2xxx`, `P3xxx` become `P4xxx`, `P5xxx`, `P6xxx`, `P7xxx`.
- **Columns added:**
  - `prev_target_emotion`: the target emotion of the previous image. It is "Neutral" for the first image.
  - `*_Before`: the 18 ratings from the `rating_cat == 2` page.
  - `emotion_name_Before`: mostly the highest-rated `*_Before` scale(s).
- **Countries tidied:** for example "United States Of America", extra spaces removed, missing values set to "Unknown".
