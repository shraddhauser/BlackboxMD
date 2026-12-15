# One scan vs two scans per upload: does accuracy change?

**No.** The same X-ray gets exactly the same output whether it is uploaded alone or together with a CT scan of the
same patient, and the CT output is unchanged too. Each modality has its own model and there is no fusion model, so a
second scan cannot change the first scan's result; this check confirms it end to end through the API.

## Method

* 200 chest X-rays from the Kaggle test folder, 100 normal and 100 pneumonia, drawn at random (seed 0).
* Each X-ray went through `POST /studies` + `POST /patients/{id}/analyze` twice: alone (one patient) and together
  with one of the 8 BlackboxMD CT samples (another patient). Each CT sample was also analysed alone.
* Real weights: `xray/densenet121@sha256:2f24a6b56f50`, `ct/densenet121_v2@sha256:68ff4b756801`, on the laptop CPU.

## Result

| | One scan | Two scans |
|---|---:|---:|
| Accuracy | 83.0% | 83.0% |
| AUROC | 0.960 | 0.960 |
| Sensitivity | 99.0% | 99.0% |
| Specificity | 67.0% | 67.0% |

* Largest difference in any X-ray probability: 0.0; top class changed: 0; status changed: 0.
* Largest difference in any CT probability: 0.0; top class changed: 0.

These 200 images are a balanced subset, so the numbers differ from the full 624-image test set in
`models/xray/outputs/metrics.json` (89.4% accuracy, 72.6% specificity), where 62.5% of images are pneumonia. The
point here is the comparison, not the absolute accuracy. Raw numbers: `single_vs_two_scans.json`.
