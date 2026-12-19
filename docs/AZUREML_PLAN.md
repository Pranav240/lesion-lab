# Azure Machine Learning comparison plan, version 1

Status: APPROVED by Pranav on 19 December 2026

Written before anything has been created or run in Azure Machine Learning. This is a **comparison
test**. Whatever the result, it counts only as a comparison test, never as production experience.

## 1. Question

Training ran on Kaggle's free GPU. Would Azure Machine Learning do the same job well enough to be
worth paying for in this project?

**What I expect:** probably not. The job is small and both services offer the same T4 graphics card.
The test is still useful, because the answer will rest on a measured run and not on a guess.

## 2. The job

One training job that Kaggle has already finished, with the same code (`eval-plan-v1`), data, split,
seed and settings:

| | Job | Kaggle's training time |
|---|---|---|
| Main | Model C, fold 0, on one T4 (`Standard_NC4as_T4_v3`) | 17.6 minutes |
| Backup, if no GPU is allowed | Model A, fold 0, on 4 CPU cores (`Standard_D4s_v3` or similar) | 9.3 minutes, on a GPU |

New Azure accounts often have a GPU limit of zero. If so, one free request for a higher limit is made.
If that is not granted within a day, the backup runs instead, and the README says so.

The job downloads HAM10000 from Harvard Dataverse itself, as on Kaggle. Nothing is uploaded from the
laptop. **The locked test set is not downloaded or used.**

## 3. What is measured

- **Time** from sending the job to having the results, and how much of it was training
- **Cost** in rupees, from Azure's own cost report and from the price list
- **Same answer?** Difference in melanoma AUROC on fold 0, and the share of lesions given the same
  diagnosis. The software versions differ, so small differences are expected. This is reported and
  decides nothing.
- **Effort:** the number of steps done by hand on each service, listed

## 4. Decision rule

Azure Machine Learning is kept only if at least one of these is true:

1. Main job: training is at least twice as fast as on Kaggle.
2. A later part of this project needs a GPU job started by a script, and Kaggle cannot do it.

Otherwise it is cut and not listed as a tool this project uses. The backup job cannot pass rule 1,
because a CPU is not a fair match for Kaggle's GPU. One job is one measurement, so small differences
in time will not be read as meaningful.

## 5. Cost

List prices for Central India on 19 December 2026, before 18% GST:

| Item | Price | Expected | At most |
|---|---|---|---|
| T4 machine | ₹53.79 per hour | ₹50 | ₹242 (three tries of 90 minutes) |
| or CPU machine | ₹19.51 to ₹31.31 per hour | ₹60 | ₹188 (two tries of 3 hours) |
| Disk, storage, logs | small | ₹10 | ₹20 |
| **Total with GST** | | **about ₹70 to ₹85** | **about ₹310** |

Limits that hold the cost down: at most one machine, which switches off 2 minutes after the job ends;
every job is stopped by Azure at its time limit; work stops and Pranav is asked before the total
passes ₹350. It is covered by the account's free credit.

## 6. What is created, and the clean-up

- Seven Azure services are switched on for the account (free): Machine Learning, Compute, Storage, Key
  Vault, Insights, Operational Insights and Container Registry
- One resource group, `rg-lesionlab-ml`, holding a workspace, the storage, key vault and logs it needs,
  and one compute cluster that has no machines when idle
- The `ml` add-on for the Azure command line, on the laptop

After the results are saved in this repo, the whole group is deleted, with Pranav's yes, and checked.

## 7. Reporting

The result goes in `results/azureml/` and the README whichever way it turns out, including failed
tries and what they cost.
