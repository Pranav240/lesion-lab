# lesion-lab

Testing honestly how well a small neural network recognises melanoma in dermatoscopic images.

> **Research prototype. Not a medical device and not medical advice.** It has not been clinically
> validated. If you are worried about a mole, see a doctor.

## Status

| Part | State |
|---|---|
| Data checks, lesion-grouped splits, metrics, training code, tests | Built |
| Evaluation plan | [Approved and locked on 16 December 2026](docs/EVAL_PLAN.md), before any training |
| Model results | Training started on Kaggle on 18 December 2026. No results yet |
| Reading synthetic lab reports: free local reader vs Azure | [Plan approved on 18 December 2026](docs/INTAKE_PLAN.md). No result yet: the first run, on 19 December, lost its connection to Azure after 61 of 120 reports. Nothing was scored or saved |
| MySQL, Airflow, chat assistant, Neo4j, other Azure comparisons | Planned, not built |

## Why this exists

My 2023 internship project was a CNN that reached 82.6% accuracy on 660 images, sorting lesions into
benign or malignant. Looking back, that number has problems:

- The 660 images were also used as validation data during training, so they were not truly unseen.
- Only accuracy was reported. Nobody could tell how many cancers it missed.
- The model was not saved, so it cannot be checked today.

This project rebuilds the same network, trains it on a public dataset and compares it with a modern
one, with the evaluation fixed in writing before any result is seen. The old 82.6% comes from a
different dataset, so it is **not** comparable with anything reported here.

## What is done differently

- **Split by lesion, not by image.** HAM10000 has 10,015 images but only 7,470 lesion IDs. Random
  splitting would put photos of the same mole in both training and test data.
- **The lesion IDs were checked, and they are incomplete.** Comparing all 11,526 photos by small skin
  details found 122 pairs that clearly show one mole under two IDs. Trusting the IDs would have split
  97 of those pairs across folds. It also found 20 lesions in the official test set that may already
  be in the training data, and these are left out. See [section 4 of the plan](docs/EVAL_PLAN.md).
- **The headline is melanomas found at a fixed false-alarm rate**, not accuracy. Always answering
  "nevus" would be right for 72% of lesions and find no melanoma.
- **Three models, not two**, so the effect of pretraining is separate from the effect of a newer
  network and larger images.
- **The test set is locked.** The code refuses to open it unless the plan is approved, tagged and
  unchanged, and it logs every attempt.

![Images per diagnosis, and diagnosis mix by source](results/eda/dataset_overview.png)

## Run it

Needs [uv](https://docs.astral.sh/uv/). Training needs a GPU and runs in
[`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb); everything else runs on a laptop.

```bash
uv sync
uv run pytest
uv run lesionlab download
uv run lesionlab prepare
uv run lesionlab report
```

The document comparison needs extra packages: `uv sync --extra intake`, then
`uv run lesionlab intake-dev` reads the synthetic development reports with the free local reader.

Data is stored next to the repo in `../data`, or wherever `LESIONLAB_DATA` points. Images and
weights are never committed.

## Limitations

- **Skin tone.** The images come from clinics in Austria and Australia. Darker skin is
  under-represented and there are no skin-tone labels, so performance on darker skin is unknown.
- **Dermatoscopic images only.** Nothing here applies to phone photos.
- **No patient IDs.** Different lesions from the same patient may be in both training and test data.
- **Some duplicates may remain.** The duplicate check finds 91% of repeat photos that are already known.
- **Labels are not all biopsy-proven.** All melanomas are, but 75% of nevus lesions rest on follow-up
  or expert consensus.
- **Possible shortcut.** 94% of the images from one source are nevi, so a model could learn to
  recognise the camera. Results are also reported without that source.
- **Not clinically validated.**

## Data and licence

HAM10000: Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of
multi-source dermatoscopic images of common pigmented skin lesions.* Sci. Data 5, 180161 (2018).
[doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T), CC BY-NC 4.0.

Images, trained weights and figures that show images are for non-commercial use only. No patient data
was collected for this project.
