**Clusters follow something else**: image source, diagnosis method.

7,387 lesions, one photo each, k = 7. Clusters are not diagnoses.

| Measure | Network | Colour |
|---|---|---|
| ARI with the diagnosis | 0.024 | 0.046 |
| NMI with the diagnosis | 0.082 | 0.094 |
| Silhouette | 0.073 | 0.236 |

| Rule | Needed | Result |
|---|---|---|
| ARI against shuffled diagnoses | above 0.0029 | 0.0244 |
| ARI gap over colour | at least 0.020, interval above zero | -0.021 [-0.027, -0.015] |

Expected before running: ARI under 0.1, driven by colour, lighting and body site.

| Network clusters against | NMI |
|---|---|
| **Diagnosis** | **0.082** |
| Body site | 0.047 |
| Sex | 0.051 |
| Image source | 0.204 |
| Diagnosis method | 0.184 |

| Cluster | Lesions | Melanoma share | Actinic keratosis / Bowen's | Basal cell carcinoma | Benign keratosis | Dermatofibroma | Melanoma | Nevus | Vascular lesion |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1,997 | 4.4% | 102 | 92 | 199 | 24 | 87 | 1,479 | 14 |
| 2 | 1,300 | 18.7% | 65 | 128 | 171 | 12 | 243 | 674 | 7 |
| 3 | 1,101 | 0.7% | 1 | 2 | 48 | 15 | 8 | 1,002 | 25 |
| 4 | 1,041 | 3.8% | 5 | 14 | 27 | 1 | 40 | 932 | 22 |
| 5 | 754 | 23.3% | 10 | 30 | 141 | 3 | 176 | 373 | 21 |
| 6 | 689 | 0.3% | 1 | 2 | 11 | 5 | 2 | 660 | 8 |
| 7 | 505 | 11.1% | 44 | 58 | 103 | 12 | 56 | 231 | 1 |

Over all lesions, 8.3% are melanoma.

Other numbers of clusters, not used to pick a winner:

| k | Network ARI | Network NMI | Network silhouette | Colour ARI | Colour NMI | Colour silhouette |
|---|---|---|---|---|---|---|
| 2 | -0.064 | 0.011 | 0.197 | -0.020 | 0.033 | 0.288 |
| 3 | -0.034 | 0.022 | 0.143 | 0.004 | 0.038 | 0.241 |
| 4 | 0.052 | 0.095 | 0.084 | 0.008 | 0.046 | 0.231 |
| 5 | 0.058 | 0.114 | 0.080 | 0.048 | 0.086 | 0.242 |
| 6 | 0.059 | 0.116 | 0.080 | 0.040 | 0.084 | 0.232 |
| 7 | 0.024 | 0.082 | 0.073 | 0.046 | 0.094 | 0.236 |
| 8 | 0.059 | 0.125 | 0.059 | 0.028 | 0.087 | 0.231 |
| 9 | 0.054 | 0.124 | 0.059 | 0.043 | 0.096 | 0.236 |
| 10 | 0.037 | 0.120 | 0.053 | 0.035 | 0.096 | 0.228 |

With 10 other seeds at k = 7, lowest to highest: network ARI 0.024 to 0.025, colour ARI 0.045 to 0.046, gap -0.022 to -0.021.

The same network clusters, scored inside one image source at a time:

| Image source | Lesions | ARI | NMI |
|---|---|---|---|
| vidir_molemax | 3,922 | 0.006 | 0.028 |
| vidir_modern | 1,638 | 0.018 | 0.043 |
| rosendahl | 1,551 | 0.052 | 0.060 |
| vienna_dias | 276 | -0.014 | 0.066 |
