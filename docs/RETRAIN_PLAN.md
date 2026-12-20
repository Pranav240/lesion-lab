# Retraining and promotion plan, version 1

Status: APPROVED by Pranav on 19 December 2026

Written before any of this code exists. It fixes when a newly trained model may replace the current
one, so the rule cannot be bent to fit the results.

**Everything here is a simulation.** HAM10000 has no arrival dates, so "new" batches are random
lesions released one batch at a time. Nothing here shows how a model ages in a real clinic.

## 1. Questions

1. Does a fixed rule replace the model when that helps, and refuse when the new data is bad?
2. Does Airflow do anything here that a plain Python script would not?

## 2. The model

A small classifier (logistic regression) on 512 numbers per photo from a ResNet-18 trained only on
ImageNet. That network has never seen a skin lesion, so no lesion can leak through it. Training takes
seconds on a laptop.

It will be **weaker than model C**, which was trained on lesions from start to end. This part tests the
process of replacing a model, not the best model. Model C's results are not touched.

## 3. Data

| Lesions | Use |
|---|---|
| Folds 0 to 2 | 1,000 random lesions to start with, and the rest in 6 equal batches |
| Fold 3 | **Gate.** Compares the new model with the current one after each batch. Never trained on |
| Fold 4 | **Final check.** Opened once, after the last batch |

The official ISIC test set is not used.

**Two spoiled batches** are added on purpose, at fixed places:

- After batch 2, a batch in which 50 lesions are already stored. The checks should refuse it.
- After batch 4, a copy of batch 5 with 60% of its labels shuffled. No simple check can see this, so
  the gate has to catch it. The correct batch 5 follows.

## 4. Steps for each batch

1. **Check:** every lesion is new, every label is one of the seven, every photo exists and can be read,
   and the share of melanomas is within three times the starting share, up or down. A batch that fails
   is refused whole.
2. **Train** a new model on all accepted lesions plus this batch.
3. **Compare** it with the current model on the gate.
4. **Decide** by the rule below.
5. **Record** every step in the audit log, including refusals.

## 5. The rule

Both models are scored on the same gate lesions. The measure is melanoma log loss: how far the
predicted risks are from the truth, lower is better. The 95% interval comes from 5,000 paired
resamples of lesions, within melanoma and non-melanoma.

| New minus current log loss | Decision |
|---|---|
| Interval entirely below zero, **and** melanomas found at 90% specificity fall by no more than 2 points | Replace the model. Keep the batch |
| Interval entirely above zero | Keep the current model. Set the batch aside for a person to look at |
| Anything else | Keep the current model. Keep the batch |

The only way to change the current model is this rule, which moves the `champion` label in MLflow. A
person can always move it back, and that is logged too.

Fold 3 is used many times, so a model could win there by luck. That is what fold 4 is for: at the end,
the first and last current models are compared once on fold 4, and the result is reported either way.

## 6. Does Airflow earn its place?

The same steps are first written as plain Python functions that run without Airflow. Airflow is kept
only if **all three** of these work, each shown by a test that is recorded:

1. Training is killed half way. Airflow retries it, and the batch finishes with no duplicate rows.
2. MySQL is stopped for a minute during a run. The run recovers without help.
3. The history shows, for any batch, when each step ran, how often it was tried, and why it failed.

It must also run within 4 GB of memory on this laptop. If any of these fails, the plain script is used
and Airflow is not listed as a tool this project uses.

## 7. What will be reported

Every batch and decision, both spoiled batches, the fold 4 check, the three Airflow tests and the
memory used. If the spoiled labels get through the gate, that is the headline.

## 8. Cost

₹0. Everything runs on the laptop in Docker.
