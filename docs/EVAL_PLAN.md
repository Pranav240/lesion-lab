# Evaluation plan, version 1

Status: APPROVED

Written before any model was trained on HAM10000. Once approved it is tagged `eval-plan-v1`, and
the code refuses to open the test set if this file changes after the tag.

## 1. Question

Does a pretrained ResNet-18 find more melanomas than the 2023 internship CNN, **at the same
false-alarm rate**, on lesions neither model has seen?

## 2. What was already known when this was written

- The metadata of both sets had been read: class counts, lesion IDs, sources, age, sex. This
  includes the test set's class counts (section 3).
- Test photos were compared with training photos to find lesions that are in both sets
  (section 4). That used pixels and lesion IDs, not diagnoses.
- No model had been trained or scored on any HAM10000 or test image.
- The 2023 CNN scored 82.6% accuracy on a *different*, two-class dataset. That number is not
  comparable with anything here and is not used.

## 3. Data

| | Images | Lesions | Melanoma images | Melanoma lesions |
|---|---|---|---|---|
| HAM10000, for training and cross-validation | 10,015 | 7,387 | 1,113 | 612 |
| ISIC 2018 Task 3 test set, locked | 1,484 | 1,202 | 169 | 108 |

These are the counts after the duplicate check in section 4. As published, HAM10000 has 7,470 lesion
IDs and the test set has 1,511 photos of 1,222 lesions.

Source: [doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T), CC BY-NC 4.0. Files are
checked against the published MD5 sums. `ISIC_0035068` has a test label but no image in the
archive, so it is left out.

**Unit of analysis: the lesion.** Probabilities are averaged over a lesion's photos before scoring,
so a lesion photographed six times counts once.

## 4. Splits

- Five outer folds, stratified by diagnosis and grouped by lesion (`StratifiedGroupKFold`, seed
  20261216). The folds are committed in `splits/ham10000_folds.csv`.
- Inside each outer fold, one eighth of the remaining lesions is the **inner validation set**.
  Early stopping, learning rate, temperature and the melanoma cutoff are all chosen there.
- The outer fold is predicted once, by the model chosen on inner validation.

**Lesions filed under two IDs.** The dataset's lesion IDs are not complete. Every photo in both sets
was compared by small skin details (SIFT keypoints), counting how many line up after one shift,
rotation and zoom. Lookalikes rarely pass 7 lined-up details, so:

| Lined-up details | Training photos with different IDs | Training and test photo | Rule |
|---|---|---|---|
| 10 or more | 122 pairs | 28 pairs | Clearly one lesion: same fold, scored as one |
| 8 or 9 | 26 pairs | 4 pairs | Unsure: same fold, scored separately |

- If the IDs had been trusted, 97 of the 122 clear pairs would have been split across folds.
- Any test lesion with a match of 8 or more is **left out of the test set**: 20 lesions, 27 photos.
- One clear pair has two diagnoses, melanoma and benign keratosis. Nothing here can say which is
  right, so the two entries share a fold and are scored separately.
- The cutoffs were set by looking at the pairs, before any model was trained. All pairs are listed in
  `splits/duplicate_pairs.csv`.
- **The check is not perfect.** On photos the dataset itself marks as the same lesion, it finds 91% at
  8 or more details. Some hidden duplicates probably remain.

## 5. Models

| Arm | Model | Input | Why it is here |
|---|---|---|---|
| A | 2023 CNN, ported layer by layer from Keras | 64 px | The baseline |
| B | ResNet-18, random start | 224 px | Separates architecture and image size from pretraining |
| C | ResNet-18, ImageNet start | 224 px | The proposed model |

C minus B is the effect of pretraining. B minus A is the effect of a modern network with larger
images. C minus A is the total.

## 6. Training

The same recipe and the same tuning effort for every arm, so the baseline is not handicapped:

- AdamW, weight decay 1e-4, batch size 64, cosine schedule, at most 30 epochs, stop after 8 epochs
  without improvement.
- Learning rate chosen from 1e-4, 3e-4 and 1e-3, separately in every fold, by inner-validation loss.
- Augmentation: random crop, flip, quarter turns, mild colour changes.
- Class imbalance: weighted cross-entropy. A class's weight is the square root of its inverse
  frequency. Full inverse frequency would weight a dermatofibroma 58 times a nevus, which tends to
  make training unstable.

That is 45 training runs. If the measured speed does not fit the free Kaggle quota, the number of
learning rates is cut to two for **all** arms, before any score is seen, and recorded in section 13.

## 7. From model output to a decision

1. **Seven-class decision:** the most likely class from the weighted model.
2. **Melanoma risk:** class weighting distorts probabilities, so it is undone by subtracting
   log(weight) from each logit. One temperature, fitted on inner validation, then corrects over- or
   under-confidence.
3. **Melanoma flag:** the lowest cutoff that keeps specificity at 90% or more on inner validation
   lesions. It is then applied unchanged to the outer fold.

90% specificity means about 1 in 10 non-melanoma lesions is flagged by mistake. It is a fixed point
for comparing models fairly. It is not a recommendation for clinical use.

## 8. Measures

**Primary:** melanoma recall per lesion at the fixed cutoff, always shown with the specificity
actually reached.

**Secondary:**
- Recall, precision, F1 and AUROC for each of the seven classes
- Balanced accuracy (the mean of the seven recalls)
- Melanoma AUROC and average precision
- Calibration before and after correction: expected calibration error for melanoma, Brier score,
  reliability curves
- Confusion matrices

Plain accuracy is shown but never as the headline: always answering "nevus" would be right for 72%
of lesions and find no melanoma.

## 9. Statistics and the decision rule

- 95% intervals from 5,000 bootstrap resamples of lesions, within each diagnosis. Comparisons are
  paired on the same lesions.
- **There is one primary comparison: C minus A, in cross-validation.**
  - Interval entirely above zero: "C finds more melanomas than A".
  - Interval includes zero: "no difference shown". It will not be called a trend.
  - Interval entirely below zero: "C finds fewer", and that becomes the headline.
- If C and A end up more than 2 points apart in specificity, the recall gap is reported together
  with that difference and not as a clean win.
- All other comparisons are exploratory and labelled as such.
- The intervals cover which lesions were sampled, not the luck of a training run. Each fold's result
  is shown as well, to give a sense of that.

What the data can show, from a simulation at 60% recall: cross-validation (612 melanoma lesions) has
69–90% power for a 5-point gap and at least 94% for 7 points. The test set (108) reaches only 53–79%
for 10 points. So **models are compared in cross-validation**, and the test set checks whether the
result holds on new data.

## 10. The locked test set

- Scored once, after the cross-validation report is committed. All three arms are scored together.
- Each arm is the average of its five fold models, and its cutoff is the mean of their five cutoffs.
- The command refuses to run unless this plan is approved, tagged and unchanged, and all work is
  committed. Every attempt is written to `results/final_test/ledger.jsonl`.
- A second attempt needs a written reason and is disclosed in the README.
- Nothing is changed or retrained because of the test result.

## 11. Checks for shortcuts and weak spots

Reported for every arm, with group sizes:

- **Without `vidir_molemax`.** 94% of that source's images are nevi, so a model could score well by
  recognising the camera. If performance drops clearly without it, the README says so.
- Each image source separately
- Lesions confirmed by histopathology only
- Age under 50, 50 and over, and sex

Small groups are shown with their size and not over-read.

## 12. Known limits that no analysis here can fix

- **No patient IDs.** Different lesions from one patient may be in both training and test data.
- **Some hidden duplicates may remain** (section 4).
- **No skin-tone labels.** The images come from clinics in Austria and Australia. Darker skin is
  under-represented, and performance on it is unknown.
- Dermatoscopic images only. Nothing here applies to phone photos.
- Not every label was confirmed under a microscope. All melanomas were, but 75% of nevus lesions
  rest on follow-up or expert consensus.
- The test set partly comes from the same clinics, so it is not a fully independent population.
- Not clinically validated. Research prototype, not medical advice.

## 13. Changes after approval

None. Any change gets a date, a reason and a statement of which results had been seen.
