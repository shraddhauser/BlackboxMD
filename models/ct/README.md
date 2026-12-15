# Lung CT: 4-class classifier (from BlackboxMD)

The model of [BlackboxMD](https://github.com/shraddhauser/BlackboxMD), unchanged: torchvision DenseNet-121 with a
Dropout(0.2) + Linear head, trained on the Kaggle "Chest CT-Scan images" dataset. Classes: adenocarcinoma,
large.cell.carcinoma, normal, squamous.cell.carcinoma. Input: one 2D CT slice (PNG/JPEG), resized to 256×256.

| File | Content |
|---|---|
| `weights/densenet121_v2.pth` | BlackboxMD v2 checkpoint (gitignored; download below) |
| `calibration.json` | Temperature T = 0.516 for that checkpoint, from BlackboxMD `scripts/fit_temperature.py` |
| `common.py` | Model definition, preprocessing, weights download, Grad-CAM |
| `infer.py` | `predict(image_path)` |

## v3: retrained so it reads the lung, not the image style (2026-12-15)

**Problem found.** On a whole-chest CT slice with a clear left-lung mass and a grey background, v2 answered "normal"
(77.8%), and its Grad-CAM pointed at the scanner table. In the Kaggle dataset the cancer slices are zoomed in on a
black background while the normal slices come from another source and show the whole chest, so v2 learned the style
(shortcut learning). Giving each test slice the other style (grey background, zoomed out, brighter) changes v2's answer
for 56% of them, and its accuracy falls from 98.9% to 43.8%.

**Fix.**
* `standardize.py`: every slice is reduced to the body on a black background, cropped so the body fills a square
  frame, with contrast stretched inside the body. Used in training and in `predict()`.
* `train.py`: DenseNet-121 from ImageNet, 224 px, a third of the training slices restyled on purpose, grouped split
  (fold_0 of BlackboxMD `data_splits/folds_v3.csv`, near-duplicates kept together): 534 train, 134 validation,
  178 test. Trained on the laptop CPU, 14 epochs in 58 minutes; best epoch 11 by validation macro F1.

**Results** (`outputs/metrics_v3.json`, 178 held-out test slices):

| | v2 | v3 |
|---|---:|---:|
| Same answer after restyling | 43.8% | **94.4%** |
| Accuracy, slices as they are | 98.9%* | 64.6% (95% CI 57.3-71.9%) |
| Accuracy, restyled slices | 43.8% | **62.4%** |

\* v2 was trained on another split; many of these slices or their near-duplicates were probably in its training
data, so 98.9% is too high. BlackboxMD's leakage-free cross-validation for the v2 recipe was 81.8% +/- 9.8%.

v3 per class (recall / precision): adenocarcinoma 88% / 55%, **large cell carcinoma 11% / 56%** (42 of 47 called
adenocarcinoma), normal 54% / 78% (only 13 test slices), squamous cell carcinoma 86% / 85%. Macro F1 0.59.

On the slice that exposed the problem, v3 answers squamous cell carcinoma 47.7%, adenocarcinoma 29.7%, normal 19.9%:
cancer rather than normal, and "uncertain" in the app because the top class is below 80%. Its Grad-CAM is inside the
lungs, though centred on the hilum rather than on the mass.

**Trade-off.** v3 is much less fooled by where a slice came from, which matters for images from other hospitals, but
it is less accurate than v2 looked on the dataset's own style and it hardly recognises large cell carcinoma. No single
slice reliably gives the cancer type; that needs a biopsy. The app uses v3 when `weights/densenet121_v3.pth` and
`outputs/metrics_v3.json` both exist; to use v2 instead set `CT_WEIGHTS=models/ct/weights/densenet121_v2.pth`.

Retrain (about an hour on a laptop CPU, or faster on Colab):
`python models/ct/train.py --data "<BlackboxMD repo folder with Data/ and data_splits/>"`

## Weights

```bash
python models/ct/infer.py --download-weights
```

Downloads `densenet121_v2.pth` (28 MB) from the BlackboxMD release `v2.0-weights` and checks its SHA256
(`68ff4b75…a208`).

## Inference

Same interface as `models/xray/infer.py`:

```python
from models.ct.infer import predict
r = predict("slice.png")
r["prediction"], r["probability"]   # e.g. "large.cell.carcinoma", 0.9985
r["probabilities"]                  # all 4 classes
r["gradcam"].save("cam.png")        # PIL image, 256x256, Grad-CAM for the predicted class
```

Command line: `python models/ct/infer.py slice.png --out cam.png`.

Probabilities are softmax after temperature scaling, exactly as in the BlackboxMD app: on BlackboxMD's 8 sample
images, `predict()` returns the same probabilities as BlackboxMD's `xai/xai_engine.py`. Grad-CAM uses
pytorch-grad-cam on the last dense block (`features.denseblock4`), the layer BlackboxMD uses.

## Limits (see the BlackboxMD [model card](https://github.com/shraddhauser/BlackboxMD/blob/main/docs/MODEL_CARD.md))

* In grouped 5-fold cross-validation the training recipe reached 81.8% ± 9.8% accuracy (BlackboxMD
  `results/metrics_v3_cv.json`). This checkpoint has no leakage-free test result of its own.
* A displayed probability near 100% does not mean the prediction is right: the temperature was fitted on a split that
  shares near-duplicates with the training data.
* Grad-CAM shows what influenced the model, not where disease is. For a "normal" prediction it points at nothing in
  particular.
* Research prototype, not for clinical use.
