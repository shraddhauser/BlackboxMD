# Model card: BlackboxMD DenseNet-121

| | |
|---|---|
| Model | DenseNet-121, ImageNet-pretrained, 4-class classifier |
| Served checkpoint | `densenet121_v2.pth` (SHA256 `68ff4b75…a208`, checked by `scripts/download_weights.py`) |
| Input | One 2D chest CT slice as PNG or JPEG, resized to 256×256 RGB |
| Output | Probabilities for adenocarcinoma, large cell carcinoma, squamous cell carcinoma and normal |
| Status | Student research prototype. Not a medical device, not clinically validated. |
| Code licence | MIT (see [LICENSE](../LICENSE)) |

## Intended use

* Learning about and demonstrating explainable AI on medical images.
* Studying evaluation problems such as duplicate leakage and calibration.

## Not intended use

* Diagnosis, screening, triage, treatment decisions or any use with real patients.
* Deciding whether a person has, or does not have, cancer. A "normal" output does not rule out disease.
* Images other than chest CT slices like those in the dataset. The model has no "other" class and will always
  choose one of the four.

## Data

[Chest CT-Scan images Dataset](DATASET.md) (Kaggle, ODbL v1.0). Of 1,000 files, 847 are unique. One is excluded because
the dataset gives it two labels, which leaves 846:

| Class | Images |
|---|---:|
| Adenocarcinoma | 337 |
| Squamous cell carcinoma | 257 |
| Large cell carcinoma | 186 |
| Normal | 66 |

The dataset has no patient IDs. `scripts/group_near_duplicates.py` groups images that look like the same scan
(269 groups, `data_splits/groups_v3.csv`); this approximates patients but is not exact.

## Training

AdamW (learning rate 4e-4, weight decay 1e-4), cosine annealing, 12 epochs, batch size 16, label smoothing 0.05, seed
42. Trained layers: denseblock3, denseblock4, norm5 and the classifier. Augmentation: horizontal flip, rotation up to
15°, brightness and contrast jitter. The best epoch is chosen on validation accuracy. Source: `train.py`, `ml_common.py`.

## Metrics

### How well the method generalises: grouped 5-fold cross-validation

Use these numbers. Each image is tested once, by a model that saw no image of its group.

| Metric (mean ± std over 5 folds) | Value |
|---|---:|
| Accuracy | 81.8% ± 9.8% (folds: 69.7, 94.0, 86.8, 84.4, 74.3) |
| Macro-F1 | 0.819 ± 0.107 |
| ECE, raw softmax | 0.096 ± 0.027 |
| ECE, after temperature scaling | 0.131 ± 0.088 |
| Recall, adenocarcinoma | 0.920 ± 0.008 |
| Recall, normal | 0.895 ± 0.086 |
| Recall, squamous cell carcinoma | 0.760 ± 0.183 |
| Recall, large cell carcinoma | 0.719 ± 0.345 |

Source: `results/metrics_v3_cv.json`, produced by `python evaluate.py --cv 5`.

### The served v2 checkpoint on its own test split: inflated

| Metric | Value |
|---|---:|
| Accuracy | 99.2% (126 of 127), 95% bootstrap CI 97.6–100% |
| Macro-F1 | 0.986 |
| Precision, normal | 0.909 (10 images) |
| ECE, raw softmax → T = 0.516 | 0.059 → 0.012 |

Source: `results/metrics_v2.json`, produced by `python evaluate.py`.

98 of the 127 test images share a near-duplicate group with a training image
(checked by `test_v2_split_is_not_group_safe`). The result mostly measures recognition of images like the
training ones, so **99.2% must not be quoted as the model's accuracy**.

The v2 checkpoint itself has no leakage-free test result. The cross-validation describes the same training recipe
(five other models), not this exact file.

## Limitations

* **Location.** Locations refer to image coordinates; single 2D slices without orientation metadata cannot determine anatomical side or lobe.
* **One public dataset, no external validation.** Scanner, hospital and population are unknown. Performance elsewhere is unknown.
* **Unknown label quality.** The labels come from Kaggle folder names; no pathology report is available. One image has two labels.
* **2D slices.** The model sees one slice, not the CT volume, and no clinical information.
* **Class balance.** 66 normal images against 780 cancer images, 337 of them adenocarcinoma.
* **Marks on images.** Some images contain drawn lines or printed text, including several normal ones (pairs 21, 22, 24, 25 and 30 in `docs/images/near_dup_examples.png`). The model may have learned such marks.
* **Main error.** 52 of 186 large cell and 50 of 257 squamous images are predicted as adenocarcinoma.
* **Unstable results.** Accuracy ranges from 69.7% to 94.0% between folds. All 47 large cell images of fold 0 are in one group, and 7 of them were classified correctly.
* **Confidence is not reliable.** T = 0.516 was fitted on a validation split that shares near-duplicates with the training data. It pushes probabilities towards 100%. In cross-validation, temperature scaling made the mean ECE worse. A displayed 99% does not mean 99% correct.
* **Remaining leakage.** Grouping approximates patients, so some related images may still be on both sides of a split.
* **Attention maps** show what influenced the model, not where disease is, and have not been compared with expert annotations.
* **SHAP** explains the class ranked first on a 128×128 copy, which can differ from the class shown for the 256×256 image.
* **Demo samples** may be in the training data of the served checkpoint, so good results on them prove nothing.

## Ethical considerations

* A wrong "normal" could delay care and a wrong "cancer" could cause harm and distress. This is why every output says
  it is not a diagnosis and needs clinician review.
* Attention maps can make a wrong prediction look convincing. The text calls them "model attention" and never a finding,
  and describes no location for a Normal prediction.
* Age, sex, ethnicity and country are not in the dataset, so fairness between groups cannot be measured.
* Do not upload real patient images or enter patient identifiers. The app does not save uploads, but it has not been
  reviewed for handling health data.
* The images come from a public dataset. How they were collected and anonymised is not documented there.
  <!-- TODO(Shraddha): confirm on the Kaggle page. -->

## Reproduce

```bash
python scripts/build_clean_split.py --verify   # needs Data/
python train.py                                # v2 checkpoint (GPU recommended)
python scripts/fit_temperature.py
python evaluate.py                             # results/metrics_v2.json
python train.py --cv 5
python evaluate.py --cv 5                      # results/metrics_v3_cv.json
```

The five fold checkpoints are not published; `results/predictions_v3_cv.csv` holds their logits.
