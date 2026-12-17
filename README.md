---
title: BlackboxMD
emoji: 🫁
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Lung CT classification demo, research prototype
---

![BlackboxMD](docs/images/banner.svg)

[![CI](https://github.com/shraddhauser/BlackboxMD/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shraddhauser/BlackboxMD/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![Code licence: MIT](https://img.shields.io/badge/code%20licence-MIT-green)](LICENSE)
<!-- TODO(Shraddha): Live Demo badge once the Space is public. -->

BlackboxMD classifies a 2D chest CT image into four classes (adenocarcinoma, large cell carcinoma, squamous cell
carcinoma, normal) and shows what influenced the model: a Grad-CAM overlay, a short template-based text and a PDF
report. It is a student research prototype for people learning about explainable AI, **not a medical device**. In
grouped 5-fold cross-validation the method reaches **81.8% ± 9.8% accuracy** on 846 unique images
(`results/metrics_v3_cv.json`), and results vary widely between folds.

## Phase two: multimodal prototype

This branch (`main`) is phase one, the lung CT app. Phase two lives on the
[`multimodal`](https://github.com/shraddhauser/BlackboxMD/tree/multimodal) branch, a separate project with its own
history (do not merge the two branches). It adds:

* chest X-ray (pneumonia vs normal), lung CT and cardiac MRI (ACDC, five groups) models behind one FastAPI backend,
  plus an ultrasound clip upload marked "in development";
* a React dashboard with Grad-CAM for each scan, a patient history table across visits and a multi-page PDF report;
* a retrained CT model (v3). Testing on a new CT image showed that this branch's v2 checkpoint partly learned the
  image style of the dataset's sources rather than the disease (a slice with a visible mass was called normal); v3
  standardises every slice first. Details and numbers: `models/ct/README.md` on that branch.

To run it: `git clone -b multimodal https://github.com/shraddhauser/BlackboxMD.git`, then `run.bat` (Windows).
`run.bat` downloads the X-ray, MRI and CT v3 weights from the
[`multimodal-weights-v1`](https://github.com/shraddhauser/BlackboxMD/releases/tag/multimodal-weights-v1) release and
checks each SHA-256.

## Demo

<!-- TODO(Shraddha): docs/images/demo.gif (at most 20 s and 8 MB): upload, result, explanation, PDF. Live demo link once the Space is public. -->

A demo GIF and a hosted demo are planned. Until then, run it locally: see [Quick start](#quick-start).
Example reports (model outputs for two dataset images, no patient data):
[clinical_report_000114.pdf](results/clinical_report_000114.pdf) and
[test_sample_report.pdf](results/test_sample_report.pdf).

Screenshots of a local run on the bundled sample `large.cell.carcinoma/000108.png` with the v2 checkpoint on CPU.
This sample may be in the training data of the served checkpoint, so the confidence shown is not evidence of accuracy.

**1. Choose an image and the explanation methods**

![Upload screen with a sample selected and Grad-CAM ticked](docs/images/screenshot-upload.png)

**2. Prediction, class probabilities, attention summary, template text and the Grad-CAM map**

![Prediction and Grad-CAM result](docs/images/screenshot-prediction.png)

**3. PDF report, first page**

![First page of the generated PDF report](docs/images/screenshot-report.png)

## The problem

An image classifier returns a class and a percentage, but not why. Without that, a person cannot see whether the model
looked at a plausible part of the scan or at the table edge. Explanations bring a second risk: a colourful map or a
fluent sentence can make a wrong prediction look convincing. Reported accuracy can mislead too, when copies of the same
scan are in both the training and the test data. BlackboxMD is an attempt to show the model's attention plainly and to
measure its accuracy honestly.

## What we built and my role

A team of four built BlackboxMD. See [CONTRIBUTORS.md](CONTRIBUTORS.md).

<!-- TODO(Shraddha): 2-3 sentences on exactly what you built. -->

**My role (Shraddha):** TEAM LEAD

## Architecture

```mermaid
flowchart LR
    U["CT image<br/>PNG/JPEG"] --> P["Preprocess<br/>256×256"]
    P --> D["DenseNet-121"]
    D --> S["Softmax / T"]
    D --> G["Grad-CAM"]
    G --> F["Heatmap<br/>features"]
    S --> T["Template<br/>text"]
    F --> T
    G --> O["Overlay"]
    T --> R["UI and PDF"]
    O --> R
```

1. FastAPI checks the upload: PNG or JPEG, at most 5 MB.
2. DenseNet-121 gives four logits; softmax with a fitted temperature turns them into probabilities.
3. Grad-CAM maps what raised the score of the predicted class. The overlay has the size of the original image.
4. Location (image coordinates), area and spread are measured from the map.
5. Fixed templates turn these values into text. No language model is used.
6. The React UI shows the result, and ReportLab builds the PDF.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Endpoints: [docs/API.md](docs/API.md).

## Tech stack

<!-- TODO(Shraddha): confirm the "Why" column. -->

| Layer | Technology | Why chosen |
|---|---|---|
| Model | PyTorch, torchvision DenseNet-121 | ImageNet weights available for a small dataset |
| Explanations | Grad-CAM (own code), Captum, SHAP | Grad-CAM is fast enough to wait for on a CPU; the others allow comparison |
| Text | Python templates (rule-based) | Same input gives the same text, nothing is invented |
| API | FastAPI, Uvicorn | Typed form fields and automatic API docs |
| UI | React 19, Vite | Single-page UI, served as static files by the API |
| PDF | ReportLab | Builds the report in memory, no external program |
| Evaluation | scikit-learn | Grouped, stratified folds and standard metrics |
| Tests | pytest | Fast suite without weights, GPU or dataset |
| Hosting | Docker, Hugging Face Spaces (planned) | One container for API and UI |

## Key features

* Four-class prediction with all class probabilities.
* Grad-CAM by default; Integrated Gradients and SHAP on request (slow on a CPU).
* Text that only repeats measured values: attention is called "model attention", never a finding, and no region is described for a Normal prediction.
* PDF report with the image, overlay, probabilities and disclaimer.
* Degraded mode: without weights the API answers 503 instead of guessing.
* Hosted demo, demo GIF and CI (planned).

## Results

| Result | Value | Source | Command |
|---|---|---|---|
| **Accuracy, grouped 5-fold CV** | **81.8% ± 9.8%** | `results/metrics_v3_cv.json` | `python evaluate.py --cv 5` |
| Macro-F1, grouped 5-fold CV | 0.819 ± 0.107 | `results/metrics_v3_cv.json` | `python evaluate.py --cv 5` |
| ECE, raw softmax | 0.096 ± 0.027 | `results/metrics_v3_cv.json` | `python evaluate.py --cv 5` |
| ECE, after temperature scaling | 0.131 ± 0.088 | `results/metrics_v3_cv.json` | `python evaluate.py --cv 5` |
| Accuracy, v2 single split (inflated) | 99.2% of 127 | `results/metrics_v2.json` | `python evaluate.py` |

Values are mean ± standard deviation over 5 folds. The commands need the dataset and checkpoints; the five fold
checkpoints are not published and come from `python train.py --cv 5`.

| Class | Recall (mean ± std) | Images |
|---|---:|---:|
| Adenocarcinoma | 0.920 ± 0.008 | 337 |
| Large cell carcinoma | 0.719 ± 0.345 | 186 |
| Normal | 0.895 ± 0.086 | 66 |
| Squamous cell carcinoma | 0.760 ± 0.183 | 257 |

| Fold | Test images | Accuracy | Macro-F1 |
|---:|---:|---:|---:|
| 0 | 178 | 69.7% | 0.665 |
| 1 | 167 | 94.0% | 0.934 |
| 2 | 167 | 86.8% | 0.877 |
| 3 | 167 | 84.4% | 0.861 |
| 4 | 167 | 74.3% | 0.760 |

![Confusion matrix, held-out folds combined](docs/images/confusion_matrix_v3_cv.png)

**Limits of these numbers**

* **The spread is large:** 69.7% to 94.0%. A single split can land anywhere in that range.
* **Cancers predicted as adenocarcinoma are the main error:** 52 of 186 large cell and 50 of 257 squamous images.
* **Fold 0 depends on one group:** all 47 of its large cell images belong to one near-duplicate group, and 7 were right.
* **Temperature scaling did not help:** mean ECE got worse. Do not trust the displayed confidence.
* **99.2% is inflated:** 98 of the 127 v2 test images share a near-duplicate group with a training image. The demo serves this v2 checkpoint.
* **Some leakage may remain:** the dataset has no patient IDs, so groups only approximate patients.
* **No external validation.** These results are not clinical diagnostic accuracy.

More: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Quick start

Needs Python 3.11 and git. Node is only needed to change the UI: the built UI is in the repository.

**Windows (PowerShell)**

```powershell
git clone https://github.com/shraddhauser/BlackboxMD.git
cd BlackboxMD
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/download_weights.py densenet121_v2.pth
python server.py
```

**Linux/macOS**

```bash
git clone https://github.com/shraddhauser/BlackboxMD.git
cd BlackboxMD
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/download_weights.py densenet121_v2.pth
python server.py
```

Open http://127.0.0.1:8000 and choose a sample. Problems: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

To train or evaluate, download the dataset first: [scripts/download_data.md](scripts/download_data.md).

## Running tests

```bash
pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest
```

Expected: `423 passed, 13 deselected` (on Windows one symlink test may be skipped). No weights, GPU, internet or dataset is needed. The suite covers preprocessing,
prediction, Grad-CAM, report text, the PDF, the API, its security checks and the data splits. Coverage and gaps:
[docs/TESTING.md](docs/TESTING.md).

## Project structure

```text
├── server.py            FastAPI app and API
├── xai/                 model loading, Grad-CAM/IG/SHAP, features, text, PDF
├── frontend/            React UI (src) and its build (dist)
├── ml_common.py         shared model, transforms and data code
├── train.py             training (v2 split or --cv 5)
├── evaluate.py          metrics
├── scripts/             splits, near-duplicate groups, weights download, smoke run
├── data_splits/         split, group and fold CSV files (ODbL)
├── samples/             8 demo images (ODbL)
├── models/              calibration.json; weights are downloaded here
├── results/             metrics, logs and example PDFs
├── notebooks/           Colab notebook for training and evaluation
├── tests/               unit, integration and data tests
├── .github/             CI workflow and templates
└── docs/                documentation and images
```

## Engineering decisions and trade-offs

* **Grouped cross-validation instead of one split:** a much lower headline, but not inflated by the near-duplicates we could detect.
* **Templates instead of a language model:** repetitive, but testable and nothing is invented.
* **Grad-CAM by default:** coarse, but fast. SHAP and Integrated Gradients are optional.
* **DenseNet-121:** pretrained on ImageNet; no comparison with other backbones is in this repository.

Reasons and alternatives: [docs/DECISIONS.md](docs/DECISIONS.md).

## Limitations and future work

* One public dataset of 2D slices; no patient IDs, no external validation, few normal images.
* Locations are image coordinates only; no anatomical side or lobe can be derived.
* Attention maps have not been compared with expert annotations.
* The confidence shown is not calibrated reliably.
* No authentication or rate limit; see [SECURITY.md](SECURITY.md).

(planned) Hosted demo, demo GIF, evaluation on a second dataset.

## Credits

* Team: [CONTRIBUTORS.md](CONTRIBUTORS.md).
* Dataset: Mohamed Hany, "Chest CT-Scan images Dataset", Kaggle. Details and citation: [docs/DATASET.md](docs/DATASET.md).

Contains information from [Chest CT-Scan images Dataset](https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images), which is made available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).

## Licence

* **Code:** [MIT](LICENSE).
* **Dataset-derived files** (`data_splits/`, `samples/`): [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/).
  See [data_splits/LICENSE.md](data_splits/LICENSE.md) and [samples/README.md](samples/README.md).

## Contact

[github.com/shraddhauser](https://github.com/shraddhauser), or open an issue in this repository.

## Disclaimer

BlackboxMD is an experimental research prototype. It is **not a medical device and is not intended to diagnose, treat,
cure, or prevent any disease**. Do not use its output as a substitute for professional medical evaluation.
