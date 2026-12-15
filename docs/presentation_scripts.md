# Presentation scripts

All numbers come from the training outputs in the repository (`models/*/outputs/metrics.json`, `models/ct/README.md`).
Do not quote any other figures.

---

## Umair: technical walkthrough (about 3-4 minutes)

**1. Architecture.**
"BlackboxMD has three parts. A React web app (Vite, Tailwind) where the user uploads scans. A FastAPI backend in
Python. And three specialist PyTorch models, one per modality. Everything runs locally: one command, `run.bat`, sets
up the Python environment, builds the web app and serves both on port 8000. Inference runs on a normal laptop CPU;
training was done only on Google Colab with a Tesla T4 GPU."

**2. The request flow.**
"When you click Run analysis, the browser uploads each scan to `POST /studies` with its modality, patient pseudonym
and scan date. The backend checks the file by its actual bytes, not its name: PNG, JPEG, DICOM, NIfTI, MP4 or WebM.
DICOM files are converted to an image and the header, which can contain the patient's name, is discarded. Then
`POST /patients/{id}/analyze` runs every study of that patient through a modality router: X-ray goes to the X-ray
model, CT to the CT model, MRI to the MRI model. Ultrasound is accepted and stored, but marked 'in development'
because there is no model for it yet."

**3. The models.**
"Each model is a convolutional network pretrained on ImageNet and fine-tuned on a public medical dataset.
- Chest X-ray: DenseNet-121, pneumonia versus normal, Kaggle chest-xray-pneumonia dataset. On the 624-image test set:
  89.4% accuracy, AUROC 0.972, sensitivity 99.5%, specificity 72.6%.
- Lung CT: DenseNet-121 from our earlier BlackboxMD project, four classes: adenocarcinoma, large cell carcinoma,
  squamous cell carcinoma, normal. Probabilities are calibrated with temperature scaling. In 5-fold cross-validation
  the recipe reached 81.8% plus or minus 9.8%.
- Cardiac MRI: ResNet-18 on the ACDC dataset, five groups: normal, previous heart attack, dilated, hypertrophic, and
  abnormal right ventricle. 56% test accuracy against 20% chance. This is our weakest model, trained on only 80
  images, and we say that openly."

**4. Uncertainty.**
"A result is only marked Positive or Negative if the model's probability is at least 80%. Below that it is
'Uncertain, refer to doctor'. We never display 100%: the maximum shown is 'over 99.9%'."

**5. Explainability.**
"For every prediction we run Grad-CAM on the model's last convolutional block. It produces a heatmap of the image
regions that pushed the model towards its answer. We also compute where the heatmap is strongest, for example
'middle right of the image', and how much of the image it covers. A heatmap shows where the model looked; it is not a
lesion outline."

**6. The report.**
"The backend builds a structured report from fixed templates. No text is generated freely, so the report cannot invent
anything. It contains: a summary at a glance, the score for every class, background on the finding, a history table
of every scan of that patient with New, Stable or Changed, how each model works and how reliable it was on test
data, and a doctor-review block. The web app turns this into a multi-page PDF."

**7. Engineering quality.**
"The backend has 72 automated tests. Weights are loaded safely with `weights_only=True`, and every model version is
recorded with a hash of its weights file. We also checked that uploading one scan or two gives identical results:
across 200 X-rays, not a single probability changed, because the models run independently. There is no fusion model."

**8. Limitations, said by us before anyone asks.**
"The MRI model is weak. The X-ray test set shares 170 patient IDs with the training data, so real-world performance
may be lower. The CT checkpoint has no leakage-free test result of its own. This is a research prototype, not a
medical device."

---

## Fatema: data and preprocessing (about 2-3 minutes)

**1. Datasets.**
"We used three public datasets, all downloaded separately. None of them are stored in our repository.
- Chest X-ray: Kaggle 'chest-xray-pneumonia', pediatric chest X-rays labelled normal or pneumonia.
- Lung CT: Kaggle 'Chest CT-Scan images', 2D CT slices in four classes.
- Cardiac MRI: ACDC, the Automated Cardiac Diagnosis Challenge from MICCAI 2017: 150 patients, 30 per group."

**2. Splitting the data, and preventing leakage.**
"How you split matters more than the model. For X-ray, the official validation folder has only 16 images, so we
pooled train and validation and held out 10% of **patient IDs**, not images, so one patient's X-rays never sit in
both training and validation. That gave 4,682 training, 550 validation and 624 test images. The official test folder
is kept untouched. For MRI we used the official 50 test patients, 10 per group, and split the remaining 100 into 80
training and 20 validation, stratified so every group has 16 and 4."

**3. X-ray and CT preprocessing.**
"Every image is converted to 3-channel RGB, because the networks were pretrained on colour photos. It is resized to
224 by 224 pixels for X-ray and 256 by 256 for CT, then normalised with the ImageNet mean and standard deviation.
During training only, we add small random rotations of up to 10 degrees and slight brightness and contrast changes,
so the model does not memorise exact pixel values. For X-ray the classes are unbalanced, about three pneumonia images
for every normal one, so the loss gives more weight to the rarer class."

**4. MRI preprocessing, the hardest one.**
"MRI arrives as a 3D NIfTI volume, not an image. For each patient we read the end-diastole frame number from the
patient's info file, which is when the heart is fully relaxed. From that volume we take the middle short-axis slice.
MRI intensities have no fixed scale, so we clip to the 1st to 99th percentile, which removes extreme bright pixels,
rescale to 0-255, rotate to the standard orientation, then resize to 224 by 224 and normalise. Training adds random
crops of 80-100%, rotations and brightness changes. We also use label smoothing because the dataset is so small."

**5. DICOM in the app.**
"In the app, hospital DICOM files are converted the same careful way: we apply the scanner's rescale slope and
intercept, use the window stored in the file or a percentile window, and invert images stored as MONOCHROME1. Only the
converted image is kept; the DICOM header is thrown away for privacy."

**6. What we learned.**
"Our biggest data lesson: the model is only as good as its split. On X-ray, 170 test patient IDs also appear in the
training data, so we report that as possible leakage instead of hiding it. And for MRI, using one 2D slice per patient
throws away most of the information, which is why that model is weak. The next step is to use the full 3D volume and
several cardiac phases."
