# Chest X-ray: pneumonia vs normal

Data: Kaggle [paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
(pediatric chest X-rays, classes NORMAL and PNEUMONIA). Download it yourself; it is not in this repository.

## Train (Colab, recommended)

1. Put the dataset zip (usually `archive.zip`) in the top level of your Google Drive.
2. Open `xray_colab.ipynb` in Colab, choose **Runtime > Change runtime type > T4 GPU**, then **Run all**.
3. `xray_outputs.zip` is downloaded at the end. Extract it into `models/xray/outputs/`.

Locally (if you have the data and accept the CPU time): `python models/xray/train.py --data path/to/extracted/zip`.

After changing `common.py`, `data.py`, `train.py` or `infer.py`, rebuild the notebook:
`python models/xray/build_colab_notebook.py`.

## What training does

| Setting | Value |
|---|---|
| Model | timm, ImageNet-pretrained. GPU: `densenet121`. CPU: `resnet18` |
| Input | 224×224 RGB, ImageNet normalisation |
| Epochs | At most 3. Epoch 1: backbone frozen, head only (lr 1e-3). Later: all layers (lr 1e-4) |
| Time limit | If an epoch would take more than 5 minutes, it uses a random subsample that fits |
| Loss | Cross-entropy with class weights (the training data has about 3× more pneumonia) |
| Validation | `train/` + `val/` pooled; 10% of patient IDs held out (the given `val/` has only 16 images) |
| Best epoch | Highest validation AUROC |
| Test | The dataset's own `test/` folder; PNEUMONIA if its probability ≥ 0.5 |

Patient IDs come from file names (`person123_…`, `IM-0115-…`). `metrics.json` reports how many test patient IDs
also appear in train/val.

## Outputs (`models/xray/outputs/`)

| File | Content |
|---|---|
| `best_model.pth` | Weights of the best epoch (gitignored; share as a release asset) |
| `metrics.json` | Test accuracy, AUROC, sensitivity (pneumonia recall), specificity (normal recall), confusion matrix, per-epoch history, split details |
| `confusion_matrix.png` | Test confusion matrix |
| `gradcam_*.png` | 6 test images: 2 true positives, 2 true negatives, 1 false positive, 1 false negative where available |

## Inference

```python
from models.xray.infer import predict
r = predict("some_xray.jpeg")
r["prediction"], r["probability"], r["pneumonia_probability"]
r["gradcam"].save("cam.png")   # PIL image, Grad-CAM for the predicted class
```

Command line: `python models/xray/infer.py some_xray.jpeg --out cam.png`.

Grad-CAM shows which areas influenced the model, not where disease is.
