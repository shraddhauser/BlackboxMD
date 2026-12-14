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
