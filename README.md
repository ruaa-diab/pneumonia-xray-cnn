# Pneumonia detection from chest X-rays

A convolutional network that looks at a chest X-ray and says whether it shows pneumonia. It finds 398 of the 411 pneumonia cases in the test set.

[Amal Alwahidi](https://github.com/amaln2002) and I made it together for our machine learning course at Birzeit University.

## Results

We trained a small baseline first, to have something to beat, then a deeper network. Both were tested on 582 X-rays they had never seen.

| Model | Accuracy | Precision | Recall | F1 | Missed pneumonia |
|---|---|---|---|---|---|
| Baseline | 93.8% | 95.2% | 96.1% | 95.6% | 16 |
| **Deeper model** | **94.8%** | **95.9%** | **96.8%** | **96.4%** | **13** |

<img src="images/confusion-matrix.png" width="460" alt="Confusion matrix of the deeper model: 154 normal and 398 pneumonia right, 17 false alarms, 13 missed">

Recall matters the most here, because a missed pneumonia is worse than a false alarm.

## The two networks

| | Baseline | Deeper model |
|---|---|---|
| Convolutional layers | 1 (16 filters, stride 3) | 3 (32, 64 and 128 filters) |
| Pooling | average | max |
| Dropout | none | 0.5 before the output |
| Parameters | 1.4 million | 6.5 million |
| Time per epoch | about 5 seconds | over a minute |

Three layers let the network build up from edges to larger shapes in the lungs. Dropout is there because that many parameters can easily memorize 4,077 training images.

![Accuracy per epoch for both models](images/training.png)

The deeper model still starts to memorize near the end: training accuracy keeps climbing to 98% while validation stays around 96 to 97%.

## What we'd do next

- Stop training when validation stops improving.
- Lower the 0.5 threshold, and see how many of the 13 missed cases come back and how many false alarms that costs.
- Start from a network that was already trained on a large image set.

The gap between the two models is only a few images, so part of it could be chance. This is a course project, not something to use on patients.

## The notebook

Everything is in [`pneumonia_cnn.ipynb`](pneumonia_cnn.ipynb), with the results saved, so you can read it without running it. The images aren't included. To run it, put a dataset next to the notebook with `train`, `valid` and `test` folders, each holding one folder for normal and one for pneumonia.

```bash
pip install -r requirements.txt
jupyter notebook pneumonia_cnn.ipynb
```

## Who made it

Ruaa Diab and [Amal Alwahidi](https://github.com/amaln2002), January 2026.
