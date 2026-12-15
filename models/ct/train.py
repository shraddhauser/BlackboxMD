"""Retrain the lung CT classifier (v3) so it reads the disease, not the image style.

    python models/ct/train.py --data "<BlackboxMD repo>" [--minutes 90] [--max-epochs 14]

* Data: BlackboxMD's Kaggle "Chest CT-Scan images" copy (Data/train|valid|test/<class>/...) and its near-duplicate
  groups (data_splits/folds_v3.csv). The split is fold_0 of those grouped folds, so near-duplicate slices never sit
  on both sides of a split.
* Every slice goes through models/ct/standardize.py first (body only, black background, body filling the frame,
  stretched contrast). During training a third of the slices are first given the "other source" look (grey
  background, zoomed out, brighter) and then standardised, so the model cannot rely on style.
* Model: torchvision DenseNet-121 pretrained on ImageNet, Dropout(0.2) + Linear head, 224x224. One epoch with the
  backbone frozen, then all layers. Class-weighted cross-entropy with label smoothing 0.05. The best epoch is chosen
  on validation macro F1.
* Afterwards: test metrics, and a style test: each test slice is classified as it is and after `restyle`. The share
  of unchanged answers is reported for the new model and for the v2 model.
Writes models/ct/weights/densenet121_v3.pth (gitignored) and models/ct/outputs/metrics_v3.json.
"""

import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from models.ct.common import CLASS_NAMES, MEAN, STD  # noqa: E402
from models.ct.standardize import VERSION, restyle, standardize  # noqa: E402

IMAGE_SIZE = 224
OUT_WEIGHTS = HERE / "weights" / "densenet121_v3.pth"
OUT_METRICS = HERE / "outputs" / "metrics_v3.json"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_split(root: Path, fold: str):
    rows = list(csv.DictReader(open(root / "data_splits" / "folds_v3.csv", encoding="utf-8")))
    out = {"train": [], "val": [], "test": []}
    for r in rows:
        out[r[fold]].append((root / r["filepath"], CLASS_NAMES.index(r["label"]), r["group_id"]))
    return out


class Slices(Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train
        self.raw = [Image.open(p).convert("L").copy() for p, _, _ in items]
        self.std = [standardize(im).resize((256, 256)) for im in self.raw]
        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
                transforms.RandomHorizontalFlip(), transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        else:
            self.tf = eval_tf()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self.train and random.random() < 1 / 3:
            img = standardize(restyle(self.raw[i], background=random.randint(30, 120),
                                      zoom_out=random.uniform(0.05, 0.35), brighten=random.uniform(0.9, 1.2)))
        else:
            img = self.std[i]
        return self.tf(img), self.items[i][1]


def eval_tf():
    return transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(),
                               transforms.Normalize(MEAN, STD)])


def build(pretrained=True):
    m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None,
                           memory_efficient=True)
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.classifier.in_features, len(CLASS_NAMES)))
    return m


@torch.no_grad()
def predict_probs(model, images, tf, batch=16):
    model.eval()
    out = []
    for k in range(0, len(images), batch):
        x = torch.stack([tf(im) for im in images[k:k + batch]])
        out.append(torch.softmax(model(x), 1))
    return torch.cat(out).numpy()


def scores(y, p):
    pred = p.argmax(1)
    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), int)
    for t, q in zip(y, pred):
        cm[t, q] += 1
    per = {}
    for i, c in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        prec = tp / max(cm[:, i].sum(), 1)
        rec = tp / max(cm[i].sum(), 1)
        per[c] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4),
                  "f1": round(float(2 * prec * rec / max(prec + rec, 1e-9)), 4), "n": int(cm[i].sum())}
    acc = float((pred == np.array(y)).mean())
    return {"accuracy": round(acc, 4), "macro_f1": round(float(np.mean([v["f1"] for v in per.values()])), 4),
            "per_class": per, "confusion_matrix": {"labels": CLASS_NAMES, "rows_true_cols_pred": cm.tolist()}}


def bootstrap_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    correct = (p.argmax(1) == np.array(y)).astype(float)
    means = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(n)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def run_epoch(model, loader, loss_fn, opt, budget_end):
    model.train()
    total, seen = 0.0, 0
    for x, y in loader:
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        total += loss.item() * len(y)
        seen += len(y)
        if time.time() > budget_end:
            break
    return total / max(seen, 1), seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="BlackboxMD repo folder with Data/ and data_splits/")
    ap.add_argument("--fold", default="fold_0")
    ap.add_argument("--minutes", type=float, default=90)
    ap.add_argument("--max-epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    start = time.time()
    end = start + args.minutes * 60

    split = read_split(Path(args.data), args.fold)
    log({k: len(v) for k, v in split.items()})
    train_ds, val_ds = Slices(split["train"], True), Slices(split["val"], False)
    test_items = split["test"]
    counts = np.bincount([y for _, y, _ in split["train"]], minlength=len(CLASS_NAMES))
    weights = torch.tensor(counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model = build()
    history, best = [], None
    for epoch in range(1, args.max_epochs + 1):
        frozen = epoch == 1
        for name, p in model.named_parameters():
            p.requires_grad_(not frozen or name.startswith("classifier"))
        lr = 1e-3 if frozen else 1e-4 * (0.5 * (1 + np.cos(np.pi * (epoch - 2) / max(args.max_epochs - 1, 1))))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        t0 = time.time()
        loss, seen = run_epoch(model, loader, loss_fn, opt, end)
        vp = predict_probs(model, val_ds.std, val_ds.tf)
        vs = scores([y for _, y, _ in split["val"]], vp)
        history.append({"epoch": epoch, "backbone_frozen": frozen, "lr": round(float(lr), 6),
                        "train_loss": round(loss, 4), "train_images": seen, "val_accuracy": vs["accuracy"],
                        "val_macro_f1": vs["macro_f1"], "seconds": round(time.time() - t0)})
        log(history[-1])
        if best is None or vs["macro_f1"] > best[0]:
            best = (vs["macro_f1"], epoch)
            OUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state_dict": model.state_dict(), "class_names": CLASS_NAMES, "arch": "densenet121",
                        "image_size": IMAGE_SIZE, "preprocess": VERSION}, OUT_WEIGHTS)
        if time.time() > end:
            log("time limit reached")
            break

    ckpt = torch.load(OUT_WEIGHTS, map_location="cpu", weights_only=True)
    model = build(pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    del train_ds, loader

    # test set, and the style test
    y = [t for _, t, _ in test_items]
    raw = [Image.open(p).convert("L") for p, _, _ in test_items]
    std = [standardize(im) for im in raw]
    styled_std = [standardize(restyle(im)) for im in raw]
    p_new = predict_probs(model, std, eval_tf())
    p_new_styled = predict_probs(model, styled_std, eval_tf())
    test = scores(y, p_new)
    test["accuracy_95ci_bootstrap"] = bootstrap_ci(y, p_new)
    test["n_images"] = len(y)

    from models.ct.common import WEIGHTS_PATH as V2_PATH, build_model as build_v2, eval_transform as v2_tf
    style = {"new_model_same_answer": round(float((p_new.argmax(1) == p_new_styled.argmax(1)).mean()), 4),
             "new_model_accuracy_restyled": scores(y, p_new_styled)["accuracy"]}
    if V2_PATH.is_file():
        v2 = build_v2()
        v2.load_state_dict(torch.load(V2_PATH, map_location="cpu", weights_only=True)["model_state_dict"])
        rgb = [im.convert("RGB") for im in raw]
        p_v2 = predict_probs(v2, rgb, v2_tf())
        p_v2_styled = predict_probs(v2, [restyle(im) for im in raw], v2_tf())
        style.update({"v2_model_same_answer": round(float((p_v2.argmax(1) == p_v2_styled.argmax(1)).mean()), 4),
                      "v2_model_accuracy": scores(y, p_v2)["accuracy"],
                      "v2_model_accuracy_restyled": scores(y, p_v2_styled)["accuracy"],
                      "v2_note": "v2 was trained on another split (split_v2.csv); some of these test slices or "
                                 "near-duplicates of them may have been in its training data, so its plain accuracy "
                                 "here can be too high"})

    metrics = {
        "model": "ct/densenet121_v3", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": "cpu (laptop)", "arch": "densenet121", "pretrained": "ImageNet (torchvision)",
        "image_size": IMAGE_SIZE, "preprocess": VERSION, "best_epoch": best[1], "epochs_run": len(history),
        "run_minutes": round((time.time() - start) / 60, 1),
        "split": {"method": f"{args.fold} of BlackboxMD data_splits/folds_v3.csv (near-duplicate groups kept together)",
                  "train": len(split["train"]), "val": len(split["val"]), "test": len(test_items)},
        "test": test, "style_test": {
            "what": "each test slice classified as it is and after restyle() (grey background 70, 25% zoom out, "
                    "1.3x brighter); a model that reads the disease gives the same answer", **style},
        "history": history, "args": vars(args),
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__},
    }
    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log("test", {k: test[k] for k in ("accuracy", "macro_f1", "accuracy_95ci_bootstrap")}, "style", style)


if __name__ == "__main__":
    main()
