# API

Local base URL: `http://127.0.0.1:8000`. FastAPI also serves interactive docs at `/docs` and `/redoc`, and the schema
at `/openapi.json`. There is no authentication.

The examples are real responses for the bundled sample `large.cell.carcinoma/000108.png` with the v2 checkpoint on
CPU. Base64 images are shortened to `...`. They show the format; they are not evidence of accuracy.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web UI |
| GET | `/assets/...` | Files of the built UI |
| GET | `/api/status` | Is the model loaded? |
| GET | `/api/samples` | List demo images |
| GET | `/api/sample-image/{class_name}/{filename}` | One demo image |
| POST | `/api/predict` | Class probabilities |
| POST | `/api/explain` | Probabilities, attention maps and text |
| POST | `/api/report/pdf` | PDF report |
| POST | `/api/report/export-custom-pdf` | PDF from values sent by the client |
| GET | `/api/metrics` | Metrics of a local training/evaluation run, if any |

## Choosing the image

`/api/predict`, `/api/explain` and `/api/report/pdf` take `multipart/form-data` with **either** an upload **or** a
sample. If both are sent, the upload is used.

| Field | Type | Meaning |
|---|---|---|
| `file` | file | PNG or JPEG, at most 5 MB and 16 megapixels. Checked from the content, not the file name. |
| `sample_class` | text | Class folder, e.g. `normal` |
| `sample_filename` | text | File in that folder, e.g. `10.png` |

Errors shared by these three endpoints (`{"detail": "..."}`):

| Status | When | `detail` |
|---|---|---|
| 400 | No image given | `Must provide an uploaded image file or sample_class and sample_filename` (wording differs slightly per endpoint) |
| 400 | Valid header but unreadable image data | `The file is not a readable image` |
| 404 | Unknown sample | `Sample image file not found` |
| 413 | More than 5 MB | `The file is larger than 5 MB` |
| 413 | More than 16 megapixels | `The image has more than 16 megapixels` |
| 415 | Not a PNG or JPEG | `Only valid PNG or JPEG images are accepted` |
| 422 | Field of the wrong type or too long | FastAPI validation list |
| 500 | Unexpected error | `Internal server error` (details are in the server log) |
| 503 | No usable model weights (degraded mode) | e.g. `Model weights not found at models/densenet121_v2.pth. Run: python scripts/download_weights.py` |

## GET /api/status

Always 200. In degraded mode `status` is `"degraded"`, `model_loaded` is `false` and `message` explains it.

```json
{
  "status": "online",
  "message": "ok",
  "device": "cpu",
  "model": "DenseNet-121",
  "model_checkpoint_exists": true,
  "model_loaded": true,
  "num_classes": 4,
  "classes": ["adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"],
  "clean_classes": ["Adenocarcinoma", "Large Cell Carcinoma", "Normal (Non-Malignant)", "Squamous Cell Carcinoma"],
  "capabilities": {
    "xai_methods": ["Grad-CAM", "Integrated Gradients", "SHAP"],
    "feature_extraction": true,
    "nlp_explanation": true,
    "pdf_export": true
  }
}
```

## GET /api/samples

Up to 12 file names per class, from `Data/test/` if the dataset is present, otherwise from `samples/`.

```json
{
  "samples": {
    "adenocarcinoma": ["000114.png", "000115.png"],
    "large.cell.carcinoma": ["000108.png", "000110.png"],
    "normal": ["10.png", "21.png"],
    "squamous.cell.carcinoma": ["000111.png", "000119.png"]
  }
}
```

## GET /api/sample-image/{class_name}/{filename}

The image file (`image/png`). 404 `Sample image not found` for any name that is not an image in a known class folder.

## POST /api/predict

```bash
curl -F "file=@scan.png" http://127.0.0.1:8000/api/predict
```

```json
{
  "source": "Sample: large.cell.carcinoma/000108.png",
  "predicted_class": "large.cell.carcinoma",
  "clean_class": "Large Cell Carcinoma",
  "predicted_index": 1,
  "confidence": 0.9985401630401611,
  "confidence_percentage": 99.9,
  "probabilities": {
    "adenocarcinoma": 0.0009695795015431941,
    "large.cell.carcinoma": 0.9985401630401611,
    "normal": 0.00030716246692463756,
    "squamous.cell.carcinoma": 0.0001832262787502259
  },
  "clean_probabilities": {
    "Adenocarcinoma": 0.0009695795015431941,
    "Large Cell Carcinoma": 0.9985401630401611,
    "Normal (Non-Malignant)": 0.00030716246692463756,
    "Squamous Cell Carcinoma": 0.0001832262787502259
  },
  "original_image_base64": "data:image/png;base64,..."
}
```

`confidence` is the softmax probability after temperature scaling. Do not read it as the chance of being right:
see [MODEL_CARD.md](MODEL_CARD.md).

## POST /api/explain

Extra field:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `method` | text | `all` | Comma-separated: `gradcam`, `integrated_gradients` (or `ig`), `shap`, `all`, `none`. Anything else is 400 `Unknown method. Allowed: ...` |

Send `method=gradcam` unless you need the others: the default `all` also runs Integrated Gradients and SHAP, which
are slow on a CPU. The web UI sends `gradcam`.

```bash
curl -F "file=@scan.png" -F "method=gradcam" http://127.0.0.1:8000/api/explain
```

```json
{
  "source": "Sample: large.cell.carcinoma/000108.png",
  "predicted_class": "large.cell.carcinoma",
  "clean_class": "Large Cell Carcinoma",
  "confidence": 0.9985401630401611,
  "confidence_percentage": 99.9,
  "probabilities": {"...": "as in /api/predict"},
  "original_image_base64": "data:image/png;base64,...",
  "explanations": {
    "gradcam": {
      "method": "Grad-CAM",
      "overlay_base64": "data:image/png;base64,...",
      "max_activation": 1.0,
      "mean_activation": 0.2375517040491104,
      "features": {"...": "same object as heatmap_features"},
      "description": "Model attention: areas of the final dense block that raised the score of the predicted class."
    }
  },
  "heatmap_features": {
    "location": "image top",
    "attention_area_pct": 22.9,
    "attention_area_str": "22.9% of the image",
    "concentration": "Spread out",
    "dispersion_score": 0.223,
    "center_of_mass": {"y": 61.5, "x": 132.9},
    "bounding_box": {"ymin": 0, "xmin": 69, "ymax": 195, "xmax": 199, "width": 130, "height": 195},
    "heatmap_size": {"height": 256, "width": 256},
    "attended_pixels": 15023
  },
  "nlp_explanation": {
    "primary_explanation": "The model predicts Large Cell Carcinoma with 99.9% model confidence. The centre of model attention lies in the image top. Attention covers 22.9% of the image (spread out).",
    "model_summary": "Model output: Large Cell Carcinoma (99.9%). This is not a diagnosis. It is output from an AI research prototype and needs clinician review.",
    "patient_summary": "The model's prediction for this image is Large Cell Carcinoma (model confidence 99.9%). The attention map shows what influenced the model, not where disease is. This is not a diagnosis. It is output from an AI research prototype and needs clinician review.",
    "next_step": "Have the full CT study reviewed by a qualified clinician. Do not act on this output alone.",
    "attention_text": "The centre of model attention lies in the image top. Attention covers 22.9% of the image (spread out).",
    "location_note": "Locations refer to image coordinates; single 2D slices without orientation metadata cannot determine anatomical side or lobe.",
    "disclaimer": "This is not a diagnosis. It is output from an AI research prototype and needs clinician review.",
    "feature_list": [
      {"label": "Model prediction", "value": "Large Cell Carcinoma"},
      {"label": "Model confidence", "value": "99.9%"},
      {"label": "Attention location", "value": "image top"},
      {"label": "Attention area", "value": "22.9% of the image"},
      {"label": "Attention spread", "value": "Spread out"}
    ],
    "metadata": {
      "predicted_class": "Large Cell Carcinoma",
      "full_class_name": "Large Cell Carcinoma",
      "confidence_score": 0.9985401630401611,
      "confidence_percentage": 99.9
    }
  }
}
```

* Overlays have the pixel size of the input image. `heatmap_features` use 256×256 heatmap coordinates.
* `heatmap_features` come from Grad-CAM if it ran, otherwise from Integrated Gradients, otherwise from SHAP.
* For a Normal prediction, or an empty map, `heatmap_features`, every `features` and `location_note` are `null`.
* If Integrated Gradients or SHAP fails, its entry is `null` and the rest is still returned.
* `max_activation` is 1.0 for every non-empty map, because maps are scaled to their own peak. It is not a strength.

## POST /api/report/pdf

Extra fields:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `scan_id` | text, at most 100 characters | built from the file name | Printed in the report and used in the file name |
| `patient_id` | text, at most 100 characters | `ANONYMIZED-STUDY` | Printed in the report. Do not send real patient identifiers. |

```bash
curl -F "file=@scan.png" -o report.pdf http://127.0.0.1:8000/api/report/pdf
```

Returns `application/pdf` with, for example,
`Content-Disposition: attachment; filename="BlackBoxMD_Report_CT-large.-000108.pdf"`. Grad-CAM is always used.

## POST /api/report/export-custom-pdf

Takes a JSON object and renders it without running the model. **The server does not check that the values came from
the model.** The web UI does not use this endpoint.

| Key | Meaning |
|---|---|
| `original_image_base64`, `gradcam_image_base64` | Base64 data URIs of a PNG or JPEG, at most 16 megapixels. Paths and URLs are refused. |
| `prediction_data` | `predicted_class`, `confidence`, `probabilities` |
| `features` | As `heatmap_features` above |
| `nlp_data` | As `nlp_explanation` above |
| `scan_id`, `patient_id` | Text, default `CT-STUDY-CUSTOM` and `ANONYMIZED-STUDY` |

All keys are optional. Text is printed as plain text. Errors: 400 `Images must be base64 data URIs` or
`The report data is not valid`, 413 and 415 as for uploads, 422 if the body is not a JSON object.

## GET /api/metrics

Reads `models/training_history.npy` (written by `train.py`) and `results/test_labels.npy` +
`results/test_predictions.npy` (written by `evaluate.py`). These files are not committed, so on a fresh clone:

```json
{"history": null, "test_results": null}
```

The committed results are in `results/metrics_v3_cv.json` and `results/metrics_v2.json`.

## Known limits

No authentication, no rate limit, and no size limit on the JSON body of the custom PDF export.
See [SECURITY.md](../SECURITY.md).

## Settings

| Environment variable | Default | Meaning |
|---|---|---|
| `ALLOWED_ORIGINS` | localhost and 127.0.0.1 on ports 3000, 7860 and 8000 | Comma-separated origins that may call the API from a browser on another site |
