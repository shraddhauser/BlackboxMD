"""Fixed background text for the report: what each finding is, how each model works, and how reliable it is.

Disease text is short, general background, written once and reviewed; it is the same for every patient and is not a
statement about the patient. Model reliability is read from the training outputs (metrics.json) when they exist, so
the numbers in a report always match the weights in use; the CT figure comes from the BlackboxMD model card.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DISEASE_INFO = {
    "PNEUMONIA": {
        "about": "Pneumonia is an infection that inflames the air sacs of the lung, which can fill with fluid or pus.",
        "imaging": "On a chest X-ray it usually shows as areas of increased whiteness (consolidation or patchy "
                   "opacities) in one or more parts of the lung.",
        "next": "Clinicians weigh this with symptoms, examination, oxygen levels and blood tests; treatment and any "
                "follow-up imaging are clinical decisions.",
    },
    "NORMAL": {
        "about": "The X-ray model did not find the pneumonia pattern it was trained to detect.",
        "imaging": "It only separates pneumonia from normal; other chest conditions are outside its scope.",
        "next": "A normal model output does not rule out disease; the image still needs a clinician's reading.",
    },
    "adenocarcinoma": {
        "about": "Adenocarcinoma is the most common type of non-small cell lung cancer. It often starts in the outer "
                 "(peripheral) parts of the lung.",
        "imaging": "On CT it often appears as a peripheral nodule or mass, which may be solid, partly solid or "
                   "ground-glass.",
        "next": "A suspected lung cancer is assessed by a specialist team; further imaging (for example PET-CT) and a "
                "biopsy are needed to confirm the type.",
    },
    "large.cell.carcinoma": {
        "about": "Large cell carcinoma is a less common, often fast-growing type of non-small cell lung cancer that can "
                 "arise anywhere in the lung.",
        "imaging": "On CT it often appears as a large, usually peripheral mass.",
        "next": "A suspected lung cancer is assessed by a specialist team; further imaging (for example PET-CT) and a "
                "biopsy are needed to confirm the type.",
    },
    "squamous.cell.carcinoma": {
        "about": "Squamous cell carcinoma is a type of non-small cell lung cancer that often arises in the central "
                 "airways (bronchi) and is strongly linked to smoking.",
        "imaging": "On CT it often appears as a central mass near the hilum, sometimes with a cavity.",
        "next": "A suspected lung cancer is assessed by a specialist team; further imaging (for example PET-CT) and a "
                "biopsy are needed to confirm the type.",
    },
    "normal": {
        "about": "The CT model did not find one of the three lung cancer types it was trained on.",
        "imaging": "It does not look for any other disease (for example infection, emphysema or small nodules).",
        "next": "A normal model output does not rule out disease; the scan still needs a radiologist's reading.",
    },
    "NOR": {
        "about": "In the ACDC dataset, NOR is the group of hearts with normal size and function.",
        "imaging": "The model saw one short-axis slice at end-diastole; it does not measure volumes, ejection fraction "
                   "or wall thickness.",
        "next": "Cardiac function is judged from full cine MRI measurements and the clinical picture.",
    },
    "MINF": {
        "about": "Previous myocardial infarction (heart attack) with reduced pumping function. In ACDC: left "
                 "ventricular ejection fraction below 40% with several abnormally contracting segments.",
        "imaging": "On cine MRI the scarred wall moves poorly and may be thinned; the model saw one still slice only.",
        "next": "A cardiologist would review the full cine and, where available, late-gadolinium images and "
                "measurements.",
    },
    "DCM": {
        "about": "Dilated cardiomyopathy: an enlarged left ventricle that pumps weakly. In ACDC: left ventricular "
                 "diastolic volume above 100 mL/m2 and ejection fraction below 40%.",
        "imaging": "On short-axis MRI the left ventricular cavity looks large with a relatively thin wall.",
        "next": "A cardiologist would confirm with measured volumes and ejection fraction and look for a cause.",
    },
    "HCM": {
        "about": "Hypertrophic cardiomyopathy: abnormally thick heart muscle. In ACDC: left ventricular mass above "
                 "110 g/m2, several segments thicker than 15 mm in diastole, normal ejection fraction.",
        "imaging": "On short-axis MRI the left ventricular wall looks thick, often unevenly.",
        "next": "A cardiologist would confirm with wall-thickness and mass measurements and the clinical history.",
    },
    "RV": {
        "about": "Abnormal right ventricle: an enlarged right ventricle and/or reduced right ventricular function.",
        "imaging": "On short-axis MRI the right ventricle looks large relative to the left.",
        "next": "A cardiologist would confirm with right ventricular volumes and function and look for a cause.",
    },
}

HOW_IT_WORKS = {
    "XRAY": [
        "The X-ray is resized to 224 x 224 pixels and normalised.",
        "A DenseNet-121 network (pretrained on ImageNet, then trained on {train} pediatric chest X-rays from the Kaggle "
        "chest-xray-pneumonia dataset) gives a probability of pneumonia; 50% or more is read as pneumonia.",
        "Grad-CAM on the network's last convolutional block shows which image regions raised that output.",
    ],
    "CT": [
        "The CT slice is standardised: only the body is kept on a black background, cropped to fill the frame, with "
        "its contrast stretched, so images from different scanners look alike; then it is resized to 224 x 224 pixels.",
        "A DenseNet-121 network (pretrained on ImageNet, retrained on 534 slices of the Kaggle chest CT-scan dataset, "
        "a third of them deliberately restyled) scores four classes (adenocarcinoma, large cell carcinoma, squamous "
        "cell carcinoma, normal).",
        "Grad-CAM on the last dense block shows which image regions raised the chosen class.",
    ],
    "MRI": [
        "From the end-diastole volume, the middle short-axis slice is taken, its brightness clipped to the 1st-99th "
        "percentile and resized to 224 x 224 pixels.",
        "A ResNet-18 network (pretrained on ImageNet, then trained on {train} ACDC slices, one per patient) scores five "
        "groups: NOR, MINF, DCM, HCM, RV.",
        "Grad-CAM on the last residual block shows which image regions raised the chosen group.",
    ],
}


def label_of(code):
    return code.replace(".", " ")


def _metrics(modality):
    path = ROOT / "models" / {"XRAY": "xray", "MRI": "mri"}.get(modality, "_") / "outputs" / "metrics.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def how_it_works(modality):
    m = _metrics(modality) or {}
    train = (m.get("split", {}).get("train_images") if modality == "XRAY"
             else m.get("dataset_size", {}).get("train", {}).get("n"))
    return [s.format(train=f"{train:,}" if train else "the training") for s in HOW_IT_WORKS.get(modality, [])]


def reliability(modality, code=None):
    """Lines on how often the model was right on held-out data, including for the class it chose."""
    m = _metrics(modality)
    if modality == "XRAY" and m:
        t, cm = m["test"], m["test"]["confusion_matrix"]
        lines = [f"On the dataset's own test set ({t['n_images']} X-rays): accuracy {t['accuracy']:.1%}, AUROC "
                 f"{t['auroc']:.3f}, sensitivity {t['sensitivity']:.1%}, specificity {t['specificity']:.1%}."]
        if code == "PNEUMONIA":
            lines.append(f"When it said pneumonia there, it was right {cm['tp']} of {cm['tp'] + cm['fp']} times "
                         f"({cm['tp'] / (cm['tp'] + cm['fp']):.0%}); {cm['fp']} of {cm['tn'] + cm['fp']} normal X-rays "
                         "were called pneumonia.")
        elif code == "NORMAL":
            lines.append(f"When it said normal there, it was right {cm['tn']} of {cm['tn'] + cm['fn']} times "
                         f"({cm['tn'] / (cm['tn'] + cm['fn']):.0%}).")
        lines.append("Some test patients may also appear in the training data, so real-world performance can be lower.")
        return lines, "models/xray/outputs/metrics.json"
    if modality == "MRI" and m:
        t = m["test"]
        lo, hi = t["accuracy_95ci_bootstrap"]
        lines = [f"On {t['n_images']} ACDC test patients: accuracy {t['accuracy']:.0%} (95% CI {lo:.0%}-{hi:.0%}); "
                 "chance level for 5 groups is 20%. This model is weak."]
        labels, rows = t["confusion_matrix"]["labels"], t["confusion_matrix"]["rows_true_cols_pred"]
        if code in labels:
            j = labels.index(code)
            said = sum(r[j] for r in rows)
            if said:
                lines.append(f"When it said {code} there, it was right {rows[j][j]} of {said} times ({rows[j][j] / said:.0%}).")
        return lines, "models/mri/outputs/metrics.json"
    if modality == "CT":
        v3 = ROOT / "models" / "ct" / "outputs" / "metrics_v3.json"
        try:
            m3 = json.loads(v3.read_text(encoding="utf-8"))
            using_v3 = (ROOT / "models" / "ct" / "weights" / "densenet121_v3.pth").is_file()
        except (OSError, ValueError):
            using_v3 = False
        if using_v3:
            t = m3["test"]
            lo, hi = t["accuracy_95ci_bootstrap"]
            lines = [f"On {t['n_images']} held-out test slices: accuracy {t['accuracy']:.0%} (95% CI {lo:.0%}-{hi:.0%}). "
                     f"It gives the same answer for {m3['style_test']['new_model_same_answer']:.0%} of slices when "
                     "their style (background, zoom, brightness) is changed."]
            labels, rows = t["confusion_matrix"]["labels"], t["confusion_matrix"]["rows_true_cols_pred"]
            if code in labels:
                j = labels.index(code)
                said = sum(r[j] for r in rows)
                if said:
                    lines.append(f"When it said {label_of(code)} there, it was right {rows[j][j]} of {said} times "
                                 f"({rows[j][j] / said:.0%}).")
            lines.append("It rarely recognises large cell carcinoma, and one CT slice cannot confirm a cancer type; "
                         "that needs a biopsy.")
            return lines, "models/ct/outputs/metrics_v3.json"
        return (["In grouped 5-fold cross-validation the training recipe reached 81.8% +/- 9.8% accuracy. This "
                 "checkpoint has no leakage-free test result of its own, and a probability near 100% can still be "
                 "wrong."], "BlackboxMD model card (results/metrics_v3_cv.json)")
    return (["No validated performance figures are available."], None)
