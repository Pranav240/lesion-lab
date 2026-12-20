# Clusters of photo features plan, version 1

Status: APPROVED by Pranav on 21 December 2026

Written before any code for it existed and before any photo had been clustered. It is tagged `cluster-plan-v1`,
and nothing in it changes without a new version.

**Research prototype, not medical advice.** Clusters are not diagnoses.

## 1. Questions

1. When a computer groups lesions by how their photos look, without being told any diagnosis, do the
   groups line up with the diagnoses?
2. Do they line up better than groups made from six plain colour numbers?

The same 512 numbers were already used, **with** diagnoses, in the retraining part. There they found 60%
of melanomas at 90% specificity, so some diagnosis information is known to be in them. The open question
is whether it is strong enough to shape the groups when nobody points at it.

## 2. Data

- **HAM10000 only.** The locked ISIC 2018 test set is not opened.
- **One photo per real lesion:** the first by image ID, with the corrected lesion groups (`scored_as` in
  `splits/ham10000_folds.csv`). That gives 7,387 lesions. Body site, sex, source and diagnosis method are
  those of the chosen photo.
- **Diagnoses are used only to score the clusters afterwards.** They never reach the clustering.

| Diagnosis | Lesions | Share |
|---|---|---|
| Nevus | 5,351 | 72.4% |
| Benign keratosis | 700 | 9.5% |
| Melanoma | 612 | 8.3% |
| Basal cell carcinoma | 326 | 4.4% |
| Actinic keratosis / Bowen's | 228 | 3.1% |
| Vascular lesion | 98 | 1.3% |
| Dermatofibroma | 72 | 1.0% |

## 3. What is compared

| Name | Numbers per photo | Before k-means |
|---|---|---|
| **Network** (main) | 512, from a ResNet-18 trained only on ImageNet. It never saw a skin lesion. The saved file from `lesionlab features` is used as it is | Standardise, then PCA to 50 directions |
| **Colour** (control) | 6: mean and standard deviation of red, green and blue in the centre crop. No network | Standardise. No PCA, because there are only 6 numbers |

**"Colour" is there to keep the test fair.** If six colour numbers do as well, the network adds nothing.

## 4. Method

- Standardising and PCA are fitted on the 7,387 chosen photos.
- k-means with 10 restarts and the project seed, 20261216, for k = 2 to 10.
- **The main result is k = 7,** the number of diagnoses. The other values of k are shown, and never used
  to pick a winner.

## 5. Measures

| Measure | What it says |
|---|---|
| **Adjusted Rand index (ARI)** against the diagnosis | Main measure. 0 is chance, 1 is a perfect match |
| Normalised mutual information (NMI) against the diagnosis | Second measure of the match, from 0 to 1 |
| Silhouette | How separate the clusters are, without any diagnosis. Measured on the numbers k-means was given |
| Shuffled diagnoses, 200 times at k = 7 | What chance alone gives. The 95th percentile is reported |
| Each cluster at k = 7 | Size, mix of diagnoses and share of melanoma, next to 8.3% overall |
| NMI against body site, sex, image source and diagnosis method | Whether the clusters follow something other than the diagnosis |
| **Gap:** network ARI minus colour ARI at k = 7 | Whether the network adds anything. Its 95% interval comes from 5,000 paired resamples of lesions, within each diagnosis, with the clusters kept as they are |
| **Other seeds:** k = 7 again with seeds 20261217 to 20261226 | Whether the result hangs on one lucky start. The lowest and highest ARI and gap are reported |
| **Inside each image source:** ARI and NMI of the same k = 7 clusters, scored on one source at a time | Whether the link is more than the camera |

The last two are reported only. They do not decide anything.

Two pictures show the first two PCA directions, one coloured by diagnosis and one by cluster.

## 6. Rules

All are judged at k = 7, on the network features.

| Result | What is reported |
|---|---|
| ARI is above the shuffled 95th percentile, **and** at least 0.02 above the colour ARI, **and** the 95% interval of that gap is above zero | "Some diagnosis signal" |
| NMI with any of body site, sex, image source or diagnosis method is higher than NMI with the diagnosis | "Clusters follow something else", and which |
| Both of these | Both are reported, and "clusters follow something else" is the headline |
| Neither | "No clear link" |

## 7. What is expected

Written before running: **a low ARI, under 0.1**, with clusters driven by colour, lighting and body site.

## 8. What was looked at before this plan

Only counts of diagnoses and of the four other columns. No feature, colour or cluster was looked at. The
counts show how hard these rules really are:

- **Seven clusters of equal size can reach an ARI of only about 0.16,** even when they are as pure as
  possible, because nevi alone would fill five of them. So unless the clusters are very uneven, an ARI
  under 0.1 is likely whatever the photos hold, and meeting the expectation proves little.
- **Chance is almost zero.** For such clusters the shuffled 95th percentile is about 0.0001. Beating it
  is easy, so the comparison with colour decides the result.
- **Two of the other columns are tied to the diagnosis.** All 3,691 lesions labelled by follow-up are
  nevi, and every melanoma was labelled by a lab test. NMI with the diagnosis is 0.30 for diagnosis method,
  0.20 for image source, 0.09 for body site and 0.005 for sex. A link with the first two cannot be
  fully told apart from a link with the diagnosis.

## 9. Running it

- The command is run **once**. It refuses to start if this plan is not approved, not tagged or changed
  since the tag, and it records every attempt in `results/clusters/ledger.jsonl`.
- It runs on the laptop's processor. The network is not run again.
- The result is published either way, next to the expectation in section 7.
- **Cost: ₹0.**

## 10. Limits

- This is not a classifier and cannot be used as one.
- k-means prefers round clusters of similar size, and 72% of these lesions are nevi. A low score can mean
  that k-means does not suit the data, not that the features hold nothing.
- NMI depends on how many groups a column has and how even they are, so comparing it between
  columns is rough.
- One extractor and one dataset. All lesions are used, so nothing is held back to confirm the
  result.
- Darker skin is under-represented, only dermatoscopic photos are used, and nothing is clinically validated.

## 11. Order of work

1. Approval and tag.
2. Write the code and its tests, on made-up data with a known answer.
3. Run the command once. Report it, whatever it shows.
