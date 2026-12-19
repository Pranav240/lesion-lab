1,202 lesions, 108 of them melanoma. Brackets are 95% intervals from resampling lesions.

| Model | Melanomas found | Specificity | Missed | False alarms | Balanced accuracy | Accuracy |
|---|---|---|---|---|---|---|
| A: 2023 CNN | 74.1% [65.7%, 82.4%] | 83.5% [81.4%, 85.6%] | 28 | 180 | 51.4% [46.7%, 56.2%] | 71.5% |
| B: ResNet-18 from scratch | 78.7% [71.3%, 86.1%] | 86.3% [84.4%, 88.2%] | 23 | 150 | 62.1% [57.5%, 66.8%] | 76.6% |
| C: ResNet-18 pretrained | 85.2% [77.8%, 91.7%] | 88.2% [86.3%, 90.0%] | 16 | 129 | 77.4% [73.1%, 81.4%] | 85.8% |

Recall for each diagnosis, using the most likely class:

| Diagnosis | Lesions | A: 2023 CNN | B: ResNet-18 from scratch | C: ResNet-18 pretrained |
|---|---|---|---|---|
| Actinic keratosis / Bowen's | 31 | 48.4% [32.3%, 67.7%] | 61.3% [45.2%, 77.4%] | 80.6% [67.7%, 93.5%] |
| Basal cell carcinoma | 73 | 52.1% [41.1%, 63.0%] | 54.8% [43.8%, 65.8%] | 75.3% [64.4%, 84.9%] |
| Benign keratosis | 163 | 42.3% [35.0%, 50.3%] | 52.1% [44.2%, 60.1%] | 73.0% [65.6%, 79.8%] |
| Dermatofibroma | 39 | 25.6% [12.8%, 41.0%] | 51.3% [35.9%, 66.7%] | 71.8% [56.4%, 84.6%] |
| Melanoma | 108 | 55.6% [46.3%, 64.8%] | 56.5% [47.2%, 65.7%] | 75.0% [66.7%, 83.3%] |
| Nevus | 758 | 86.0% [83.5%, 88.4%] | 89.1% [86.7%, 91.2%] | 92.5% [90.5%, 94.3%] |
| Vascular lesion | 30 | 50.0% [33.3%, 70.0%] | 70.0% [53.3%, 86.7%] | 73.3% [56.7%, 86.7%] |

Differences in percentage points, same lesions:

| Comparison | Melanomas found | Specificity | Balanced accuracy |
|---|---|---|---|
| C: ResNet-18 pretrained minus A: 2023 CNN | +11.1 [+2.8, +19.4] | +4.7 [+2.6, +6.8] | +25.9 [+20.9, +30.7] |
| C: ResNet-18 pretrained minus B: ResNet-18 from scratch | +6.5 [-1.9, +14.8] | +1.9 [+0.1, +3.7] | +15.2 [+10.2, +20.3] |
| B: ResNet-18 from scratch minus A: 2023 CNN | +4.6 [-0.9, +11.1] | +2.7 [+1.2, +4.3] | +10.7 [+6.3, +15.1] |
