"""Build mri_colab.ipynb: a one-click Colab notebook that embeds the code in this folder.

    python models/mri/build_colab_notebook.py

Run it again after changing common.py, data.py, train.py or infer.py so the notebook stays in sync.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE_FILES = ["common.py", "data.py", "train.py", "infer.py"]
PROJECT = "/content/blackboxmd-multimodal"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def build():
    cells = [md("""
# BlackboxMD multimodal: ACDC cardiac MRI model (one click, at most 15 minutes)

**Runtime > Change runtime type > T4 GPU**, then **Runtime > Run all**.

Before running: download the ACDC dataset zip from Kaggle (any copy that contains the `patientXXX` folders with
`Info.cfg` and `patientXXX_frameYY.nii.gz` files) and put it in the top level of your Google Drive (My Drive).
Check the licence on the Kaggle page: ACDC is for non-commercial research. Do not upload `kaggle.json`.

At the end, `mri_outputs.zip` (weights, metrics.json, confusion matrix, Grad-CAM images) is downloaded and also
copied to `My Drive/blackboxmd_mri_outputs.zip`.
"""),
             code("""
!nvidia-smi -L || echo "No GPU: select Runtime > Change runtime type > T4 GPU"
!pip -q install timm grad-cam nibabel
""")]
    cells.append(code(f"import os\nos.makedirs('{PROJECT}/models/mri/outputs', exist_ok=True)\n"
                      f"open('{PROJECT}/models/__init__.py', 'w').close()\n"
                      f"open('{PROJECT}/models/mri/__init__.py', 'w').close()\n"
                      f"os.chdir('{PROJECT}')\nprint(os.getcwd())"))
    for name in CODE_FILES:
        cells.append(code(f"%%writefile {PROJECT}/models/mri/{name}\n" + (HERE / name).read_text(encoding="utf-8")))
    cells.append(code(r"""
# Find the ACDC zip in My Drive (or set ZIP_PATH yourself) and extract it to /content/acdc
import glob, os, subprocess, zipfile
DATA_DIR = "/content/acdc"
ZIP_PATH = None  # e.g. "/content/drive/MyDrive/archive.zip"

def looks_like_acdc(path):
    try:
        with zipfile.ZipFile(path) as z:
            return any(n.endswith("Info.cfg") for n in z.namelist())
    except zipfile.BadZipFile:
        return False

if not glob.glob(DATA_DIR + "/**/Info.cfg", recursive=True):
    from google.colab import drive
    drive.mount("/content/drive")
    candidates = [ZIP_PATH] if ZIP_PATH else sorted(glob.glob("/content/drive/MyDrive/*.zip"))
    found = next((c for c in candidates if c and os.path.isfile(c) and looks_like_acdc(c)), None)
    if found is None:
        raise FileNotFoundError("No zip with Info.cfg files in the top level of My Drive. Upload it or set ZIP_PATH.")
    print("extracting", found)
    os.makedirs(DATA_DIR, exist_ok=True)
    subprocess.run(["unzip", "-q", "-o", found, "-d", DATA_DIR], check=True)
print(len(glob.glob(DATA_DIR + "/**/Info.cfg", recursive=True)), "patients with Info.cfg")
"""))
    cells.append(code("!python models/mri/train.py --data /content/acdc --minutes 15"))
    cells.append(code("""
import json
from IPython.display import Image, display
m = json.load(open("models/mri/outputs/metrics.json"))
t = m["test"]
print("test accuracy %.3f (95%% CI %.2f-%.2f), macro-F1 %.3f, n=%d" % (
    t["accuracy"], *t["accuracy_95ci_bootstrap"], t["macro_f1"], t["n_images"]))
print(m["dataset_size"]["note"])
display(Image("models/mri/outputs/confusion_matrix.png", width=420))
for g in m["gradcam_examples"]:
    print(g["file"], "p=%.3f" % g["probability"])
    display(Image("models/mri/outputs/" + g["file"], width=224))
"""))
    cells.append(code("""
# Check infer.predict() on one ED volume
from models.mri.infer import predict
from models.mri.data import find_patients
p = find_patients("/content/acdc")[0][-1]
r = predict(p["ed_path"])
print(p["id"], "true", p["group"], "->", r["prediction"], round(r["probability"], 3))
r["gradcam"]
"""))
    cells.append(code("""
import os, shutil
shutil.make_archive("/content/mri_outputs", "zip", "models/mri/outputs")
if os.path.isdir("/content/drive/MyDrive"):
    shutil.copy("/content/mri_outputs.zip", "/content/drive/MyDrive/blackboxmd_mri_outputs.zip")
from google.colab import files
files.download("/content/mri_outputs.zip")
"""))
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i}"
    out = HERE / "mri_colab.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    build()
