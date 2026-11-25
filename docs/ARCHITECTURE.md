# Architecture

One FastAPI process (`server.py`) serves the JSON API and the built React app (`frontend/dist`). The model runs in
the same process. There is no database, no queue, no user account and no call to an outside service: a request is
computed in memory and nothing about it is saved.

## Request flow

```mermaid
flowchart TD
    UI["React UI<br/>frontend/src"] -->|"multipart form"| API["FastAPI<br/>server.py"]
    API --> CHECK["Upload checks<br/>read_upload, read_image"]
    CHECK --> PRE["Preprocess: RGB, 256×256,<br/>ImageNet mean/std<br/>preprocess_image"]
    PRE --> NET["DenseNet-121, 4 classes<br/>load_model"]
    NET --> PROB["Softmax of logits / T<br/>predict"]
    PROB --> CAM["Grad-CAM (default)<br/>optional: IG, SHAP"]
    CAM --> OVER["Overlay at the original<br/>image size"]
    CAM --> FEAT["Heatmap features<br/>feature_extractor.py"]
    FEAT --> TEXT["Template text<br/>nlp_explainer.py"]
    PROB --> TEXT
    OVER --> JSON["JSON response"]
    TEXT --> JSON
    OVER --> PDF["PDF report<br/>report_generator.py"]
    TEXT --> PDF
```

## Steps

| Step | Code | What it does |
|---|---|---|
| Upload checks | `server.py`: `read_upload`, `read_image` | At most 5 MB and 16 megapixels. PNG or JPEG, decided from the file content. |
| Preprocess | `xai/xai_engine.py`: `preprocess_image` | RGB, resize to 256×256 (aspect ratio is not kept), ImageNet normalisation. |
| Model | `xai/xai_engine.py`: `load_model` | DenseNet-121 with dropout 0.2 and a 4-output linear layer. Uses `models/densenet121_v2.pth` if it exists, otherwise `models/best_densenet121.pth` (v1). Loaded once and cached. |
| Probabilities | `xai/xai_engine.py`: `predict` | Softmax of logits divided by T. T comes from `models/calibration.json` only if that file names the checkpoint being served, otherwise T = 1. |
| Grad-CAM | `xai/xai_engine.py`: `run_gradcam` | Gradient-weighted activations of `features.denseblock4` for the predicted class, scaled to a peak of 1. |
| Integrated Gradients | `xai/xai_engine.py`: `run_integrated_gradients` | Captum, black baseline, 15 steps. |
| SHAP | `xai/xai_engine.py`: `run_shap` | `GradientExplainer`, black background, on a 128×128 copy of the image. |
| Overlay | `xai/xai_engine.py`: `heatmap_to_overlay` | The heatmap is resized to the original image before blending. |
| Features | `xai/feature_extractor.py` | Location in image coordinates, share of the image above 40% of the peak, and spread. `None` for a flat map. |
| Text | `xai/nlp_explainer.py` | Fixed templates filled with those values. No language model. |
| PDF | `xai/report_generator.py` | ReportLab, built in memory. |

## Rules the code follows

* **Attention is not a finding.** Text says "model attention" and gives image coordinates only. It never names a lobe,
  a lung or a patient side, and never uses the dataset's folder names.
* **Normal prediction.** The map is shown, but no location, area or spread is described.
* **Nothing is filled in.** A missing value is left out of the text and the PDF; there are no default values.
* **No weights, no prediction.** Without a usable checkpoint the API runs in degraded mode and answers 503.

## Training and evaluation

These run offline (Google Colab was used: `notebooks/train_eval_v2_colab.ipynb`) and are not part of the server.

```mermaid
flowchart LR
    DATA["Data/ (Kaggle)"] --> SPLIT["build_clean_split.py<br/>remove identical files"]
    SPLIT --> GROUP["group_near_duplicates.py"]
    GROUP --> FOLDS["build_cv_folds.py"]
    FOLDS --> TRAIN["train.py --cv 5"]
    TRAIN --> EVAL["evaluate.py --cv 5"]
    EVAL --> MET["results/metrics_v3_cv.json"]
```

The served v2 checkpoint is a single model from `python train.py`, not one of the five fold models.
See [MODEL_CARD.md](MODEL_CARD.md) for what that means for the numbers.

## Files that are not part of the running app

`xai/gradcam.py`, `xai/integrated_gradients.py`, `xai/shap_explainer.py` and `xai/xai_common.py` are early standalone
scripts. Nothing imports them, and their loader cannot read the current checkpoints.
`segment_lung_mask` in `xai/feature_extractor.py` is tested but not used for the report.
