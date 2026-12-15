# Cardiac MRI: ACDC diagnostic groups

Data: ACDC (Automated Cardiac Diagnosis Challenge, MICCAI 2017), from a Kaggle copy that you download yourself.
ACDC is for non-commercial research; check the licence on the page you download from. The data is not in this
repository.

Classes: NOR (normal), MINF (previous myocardial infarction), DCM (dilated cardiomyopathy), HCM (hypertrophic
cardiomyopathy), RV (abnormal right ventricle). ACDC has 100 training patients (20 per class) and 50 test patients
(10 per class).

**This is a very small dataset.** The model sees one 2D image per patient: the middle short-axis slice of the
end-diastole (ED) volume. That gives about 80 training, 20 validation and 50 test images. One test image changes
accuracy by 2 percentage points. `metrics.json` reports the sizes per class and a bootstrap 95% confidence interval.
Results are not comparable to ACDC challenge results, which use segmentations of full 3D+time volumes.

## Results

One run on Colab (Tesla T4): ResNet-18 (ImageNet-pretrained), 60 epochs in 0.7 minutes, best epoch 18 by
validation. Test set: the dataset's `testing` folder, 50 patients (10 per class), one slice each.

| Metric | Value |
|---|---:|
| Accuracy | 56% (28 of 50), bootstrap 95% CI 42% to 70% |
| Macro F1 | 0.56 |

| Class | Recall | Precision | n |
|---|---:|---:|---:|
| NOR (normal) | 30% | 30% | 10 |
| MINF | 70% | 64% | 10 |
| DCM | 80% | 50% | 10 |
| HCM | 50% | 62.5% | 10 |
| RV | 50% | 100% | 10 |

Confusion matrix (rows true, columns predicted; NOR, MINF, DCM, HCM, RV):
`[[3,1,4,2,0], [2,7,1,0,0], [1,0,8,1,0], [2,2,1,5,0], [2,1,2,0,5]]`

Source: `outputs/metrics.json` from `python models/mri/train.py` (notebook `mri_colab.ipynb`). The same accuracy and
confusion matrix were reproduced from `best_model.pth` with `predict()` on the 50 test volumes on a second machine.

**Read with care:** this model is weak. Chance level for 5 balanced classes is 20%; 56% is above that, but the 95% CI
is wide (42-70%) and only 3 of 10 normal hearts are called normal, so a "disease" output is often wrong. It was
trained on 80 single slices. Treat any MRI output as a low-confidence hint for a cardiologist, never as a finding.
The report marks most MRI outputs "uncertain" because probabilities rarely reach 0.80.

![Confusion matrix](outputs/confusion_matrix.png)

## Train (Colab, at most 15 minutes)

1. Put the ACDC zip in the top level of your Google Drive. It must contain the `patientXXX` folders with `Info.cfg`
   and `patientXXX_frameYY.nii.gz`.
2. Open `mri_colab.ipynb` in Colab, choose **Runtime > Change runtime type > T4 GPU**, then **Run all**.
3. `mri_outputs.zip` is downloaded at the end. Extract it into `models/mri/outputs/`.

Locally: `python models/mri/train.py --data path/to/extracted/acdc`. After changing the code, rebuild the notebook
with `python models/mri/build_colab_notebook.py`.

## What training does

| Setting | Value |
|---|---|
| Input | ED frame from `Info.cfg`, middle slice (`n_slices // 2`), intensities clipped to the 1st–99th percentile, 224×224 RGB |
| Model | ImageNet-pretrained ResNet-18 (timm), all layers trained, AdamW lr 3e-4, label smoothing 0.1 |
| Time limit | The whole run stops training early enough to finish within 15 minutes; at most 60 epochs |
| Test | Patients in the dataset's testing folder (if it has groups), otherwise 20% of each class held out |
| Validation | 20% of the other patients of each class; picks the best epoch (val accuracy, then val loss) |

## Outputs (`models/mri/outputs/`)

| File | Content |
|---|---|
| `best_model.pth` | Weights of the best epoch (gitignored) |
| `metrics.json` | Test accuracy with 95% CI, macro-F1, per-class precision/recall, confusion matrix, dataset sizes, epochs, stop reason |
| `confusion_matrix.png` | Test confusion matrix |
| `gradcam_*.png` | Grad-CAM for 2 test patients per class |

## Inference

```python
from models.mri.infer import predict
r = predict("patient101_frame01.nii.gz")   # ED volume, or a 2D image of its middle slice
r["prediction"], r["probability"], r["probabilities"]
r["gradcam"].save("cam.png")               # PIL image, 224x224, Grad-CAM for the predicted class
```

Command line: `python models/mri/infer.py patient101_frame01.nii.gz --out cam.png`. Give the ED frame, not the
4D file (it is refused) and not the ES frame (the model was not trained on it).

Grad-CAM shows what influenced the model, not where disease is. Research prototype, not for clinical use.
