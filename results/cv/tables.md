7,387 lesions, 612 of them melanoma. Brackets are 95% intervals from resampling lesions.

| Model | Melanomas found | Specificity | Missed | False alarms | Balanced accuracy | Accuracy |
|---|---|---|---|---|---|---|
| A: 2023 CNN | 69.1% [65.5%, 72.5%] | 89.0% [88.3%, 89.7%] | 189 | 742 | 59.6% [57.3%, 62.0%] | 79.4% |
| B: ResNet-18 from scratch | 72.5% [69.0%, 76.0%] | 89.6% [88.9%, 90.3%] | 168 | 702 | 65.5% [63.2%, 67.8%] | 81.0% |
| C: ResNet-18 pretrained | 77.8% [74.5%, 81.0%] | 89.3% [88.6%, 90.1%] | 136 | 722 | 74.3% [72.0%, 76.5%] | 85.3% |

Recall for each diagnosis, using the most likely class:

| Diagnosis | Lesions | A: 2023 CNN | B: ResNet-18 from scratch | C: ResNet-18 pretrained |
|---|---|---|---|---|
| Actinic keratosis / Bowen's | 228 | 53.9% [47.4%, 60.5%] | 51.8% [45.2%, 58.3%] | 68.0% [61.8%, 73.7%] |
| Basal cell carcinoma | 326 | 62.6% [57.1%, 67.5%] | 67.5% [62.3%, 72.7%] | 78.5% [73.9%, 82.8%] |
| Benign keratosis | 700 | 47.4% [43.9%, 51.0%] | 49.9% [46.1%, 53.4%] | 68.1% [64.7%, 71.4%] |
| Dermatofibroma | 72 | 30.6% [20.8%, 41.7%] | 55.6% [44.4%, 66.7%] | 61.1% [48.6%, 72.2%] |
| Melanoma | 612 | 49.7% [45.8%, 53.4%] | 51.1% [47.2%, 55.1%] | 63.1% [59.2%, 67.0%] |
| Nevus | 5351 | 89.7% [88.8%, 90.5%] | 90.7% [89.9%, 91.4%] | 91.5% [90.7%, 92.2%] |
| Vascular lesion | 98 | 83.7% [75.5%, 90.8%] | 91.8% [85.7%, 96.9%] | 89.8% [83.7%, 94.9%] |

Differences in percentage points, same lesions:

| Comparison | Melanomas found | Specificity | Balanced accuracy |
|---|---|---|---|
| C: ResNet-18 pretrained minus A: 2023 CNN | +8.7 [+4.9, +12.4] | +0.3 [-0.5, +1.0] | +14.7 [+12.0, +17.2] |
| C: ResNet-18 pretrained minus B: ResNet-18 from scratch | +5.2 [+1.6, +8.8] | -0.3 [-1.0, +0.4] | +8.8 [+6.3, +11.4] |
| B: ResNet-18 from scratch minus A: 2023 CNN | +3.4 [+0.3, +6.7] | +0.6 [+0.0, +1.2] | +5.8 [+3.6, +8.1] |
