"""Build xray_colab.ipynb: a one-click Colab notebook that embeds the code in this folder.

    python models/xray/build_colab_notebook.py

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
# BlackboxMD multimodal: chest X-ray model (one click)

**Runtime > Change runtime type > T4 GPU**, then **Runtime > Run all**.

Before running: download the dataset zip from
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia (Download button, about 2.3 GB, usually
named `archive.zip`) and put it in the top level of your Google Drive (My Drive). Do not upload `kaggle.json`.

At the end, `xray_outputs.zip` (weights, metrics.json, confusion matrix, 6 Grad-CAM images) is downloaded and also
copied to `My Drive/blackboxmd_xray_outputs.zip`.
"""),
             code("""
!nvidia-smi -L || echo "No GPU: select Runtime > Change runtime type > T4 GPU (CPU would train ResNet-18 instead)"
!pip -q install timm grad-cam
""")]
    setup = [f"import os\nos.makedirs('{PROJECT}/models/xray/outputs', exist_ok=True)\n",
             f"open('{PROJECT}/models/__init__.py', 'w').close()\n",
             f"open('{PROJECT}/models/xray/__init__.py', 'w').close()\n",
             f"os.chdir('{PROJECT}')\nprint(os.getcwd())"]
    cells.append(code("".join(setup)))
    for name in CODE_FILES:
        src = (HERE / name).read_text(encoding="utf-8")
        cells.append(code(f"%%writefile {PROJECT}/models/xray/{name}\n{src}"))
    cells.append(code(r"""
# Find the dataset zip in My Drive (or set ZIP_PATH yourself) and extract it to /content/data
import glob, os, subprocess, zipfile
DATA_DIR = "/content/data"
ZIP_PATH = None  # e.g. "/content/drive/MyDrive/archive.zip"

def looks_like_dataset(path):
    try:
        with zipfile.ZipFile(path) as z:
            return any("PNEUMONIA" in n for n in z.namelist())
    except zipfile.BadZipFile:
        return False

if not glob.glob(DATA_DIR + "/**/test/PNEUMONIA", recursive=True):
    from google.colab import drive
    drive.mount("/content/drive")
    candidates = [ZIP_PATH] if ZIP_PATH else sorted(glob.glob("/content/drive/MyDrive/*.zip"))
    found = next((c for c in candidates if c and os.path.isfile(c) and looks_like_dataset(c)), None)
    if found is None:
        raise FileNotFoundError("Dataset zip not found in the top level of My Drive. Upload it there or set ZIP_PATH.")
    print("extracting", found)
    os.makedirs(DATA_DIR, exist_ok=True)
    subprocess.run(["unzip", "-q", "-o", found, "-d", DATA_DIR], check=True)
print(sorted(glob.glob(DATA_DIR + "/**/test", recursive=True)))
"""))
    cells.append(code("!python models/xray/train.py --data /content/data --workers 2"))
    cells.append(code("""
import json
from IPython.display import Image, display
m = json.load(open("models/xray/outputs/metrics.json"))
print(json.dumps({k: m["test"][k] for k in ("accuracy", "auroc", "sensitivity", "specificity", "n_images")}, indent=2))
display(Image("models/xray/outputs/confusion_matrix.png", width=380))
for g in m["gradcam_examples"]:
    print(g["file"], "p(pneumonia)=%.3f" % g["pneumonia_probability"])
    display(Image("models/xray/outputs/" + g["file"], width=224))
"""))
    cells.append(code("""
# Check infer.predict() on one test image
import glob
from models.xray.infer import predict
img = sorted(glob.glob("/content/data/**/test/PNEUMONIA/*.jpeg", recursive=True))[0]
r = predict(img)
print(img, r["prediction"], round(r["probability"], 3))
r["gradcam"]
"""))
    cells.append(code("""
import os, shutil
shutil.make_archive("/content/xray_outputs", "zip", "models/xray/outputs")
if os.path.isdir("/content/drive/MyDrive"):
    shutil.copy("/content/xray_outputs.zip", "/content/drive/MyDrive/blackboxmd_xray_outputs.zip")
from google.colab import files
files.download("/content/xray_outputs.zip")
"""))
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i}"
    out = HERE / "xray_colab.ipynb"
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    build()
