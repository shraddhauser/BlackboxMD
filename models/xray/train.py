"""Train and evaluate the chest X-ray pneumonia classifier.

    python models/xray/train.py --data path/to/extracted/zip

* GPU: DenseNet-121. CPU: ResNet-18. Both pretrained (timm), 224x224 input.
* Epoch 1 trains only the classifier head (backbone frozen); later epochs train everything. At most 3 epochs.
* If an epoch would take longer than --epoch-budget seconds (default 300), it is cut to a random subsample of the
  training images that fits the budget. The number of images actually used is saved in metrics.json.
* Validation: the dataset's own val/ folder has only 16 images, so train/ + val/ are pooled and 10% of the patients
  are held out (split by patient ID from the file names). The best epoch is chosen on validation AUROC.
* Test: the dataset's own test/ folder, untouched, threshold 0.5 on the pneumonia probability.

Writes to models/xray/outputs/: best_model.pth, metrics.json, confusion_matrix.png, gradcam_*.png.
"""

import argparse
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

try:
    from .common import (CLASS_NAMES, IMAGE_SIZE, OUTPUT_DIR, POSITIVE_INDEX, build_model, eval_transform,  # noqa: E402
                         load_rgb, make_gradcam, pick_architecture, set_backbone_trainable, train_transform)
    from .data import XrayDataset, find_data_root, group_split, list_split, patient_id  # noqa: E402
except ImportError:
    from common import (CLASS_NAMES, IMAGE_SIZE, OUTPUT_DIR, POSITIVE_INDEX, build_model, eval_transform,  # noqa: E402
                        load_rgb, make_gradcam, pick_architecture, set_backbone_trainable, train_transform)
    from data import XrayDataset, find_data_root, group_split, list_split, patient_id  # noqa: E402

THRESHOLD = 0.5
WARMUP_BATCHES = 5  # batches timed before deciding whether to subsample an epoch


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, loss_fn, device, budget_s, scaler):
    """One pass over the loader, cut short if the projected time exceeds budget_s."""
    model.train()
    start = time.time()
    n_batches = len(loader)
    limit = n_batches
    total_loss, seen = 0.0, 0
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            loss = loss_fn(model(x), y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * len(y)
        seen += len(y)
        if i + 1 == WARMUP_BATCHES and n_batches > WARMUP_BATCHES:
            per_batch = (time.time() - start) / (i + 1)
            projected = per_batch * n_batches
            if projected > budget_s:
                limit = max(i + 1, int(budget_s / per_batch))
                log(f"  full epoch would take ~{projected / 60:.1f} min > {budget_s / 60:.1f} min: "
                    f"subsampling to {limit} of {n_batches} batches")
        if i + 1 >= limit:
            break
    return total_loss / max(seen, 1), seen, limit < n_batches, time.time() - start


@torch.no_grad()
def predict_probs(model, loader, device):
    """Pneumonia probabilities and true labels for every image in the loader."""
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        out = torch.softmax(model(x.to(device)).float(), dim=1)[:, POSITIVE_INDEX]
        probs.append(out.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def binary_metrics(probs, labels, threshold=THRESHOLD):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    auroc = float(roc_auc_score(labels, probs)) if len(set(labels.tolist())) == 2 else None
    return {
        "accuracy": float((tp + tn) / len(labels)),
        "auroc": auroc,
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,  # pneumonia recall
        "specificity": float(tn / (tn + fp)) if tn + fp else None,  # normal recall
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n_images": int(len(labels)),
        "threshold": threshold,
    }


def save_confusion_matrix(m, path, title):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4.5), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, str(v), ha="center", va="center", fontsize=14,
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pick_gradcam_examples(items, probs, labels, n=6, seed=0):
    """Up to 2 true positives, 2 true negatives, 1 false positive, 1 false negative; topped up from correct ones."""
    preds = (probs >= THRESHOLD).astype(int)
    rng = random.Random(seed)
    buckets = {"TP": [], "TN": [], "FP": [], "FN": []}
    for i, (p, y) in enumerate(zip(preds, labels)):
        key = ("T" if p == y else "F") + ("P" if p == 1 else "N")
        buckets[key].append(i)
    for b in buckets.values():
        rng.shuffle(b)
    chosen = []
    for key, k in (("TP", 2), ("TN", 2), ("FP", 1), ("FN", 1)):
        chosen += [(key, i) for i in buckets[key][:k]]
    rest = [(key, i) for key in ("TP", "TN", "FP", "FN") for i in buckets[key] if (key, i) not in chosen]
    rng.shuffle(rest)
    return (chosen + rest)[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder containing the extracted dataset")
    ap.add_argument("--out", default=str(OUTPUT_DIR))
    ap.add_argument("--arch", default=None, help="override: resnet18 or densenet121")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epoch-budget", type=float, default=300, help="seconds per epoch before subsampling")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (only for quick code tests)")
    args = ap.parse_args()
    if not 1 <= args.epochs <= 3:
        ap.error("--epochs must be between 1 and 3")

    seed_everything(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arch = args.arch or pick_architecture(device.type == "cuda")
    log(f"device={device} arch={arch} torch={torch.__version__} timm={timm.__version__}")

    root = find_data_root(args.data)
    pool = list_split(root, "train") + list_split(root, "val")
    test_items = list_split(root, "test")
    train_items, val_items = group_split(pool, args.val_fraction, args.seed)
    overlap = sorted({patient_id(p) for p, _ in test_items} & {patient_id(p) for p, _ in pool})
    log(f"data root {root}: train {len(train_items)}, val {len(val_items)}, test {len(test_items)}; "
        f"patient IDs in both test and train/val: {len(overlap)}")

    pin = device.type == "cuda"
    train_loader = DataLoader(XrayDataset(train_items, train_transform()), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, pin_memory=pin)
    val_loader = DataLoader(XrayDataset(val_items, eval_transform()), batch_size=args.batch_size * 2,
                            num_workers=args.workers, pin_memory=pin)
    test_loader = DataLoader(XrayDataset(test_items, eval_transform()), batch_size=args.batch_size * 2,
                             num_workers=args.workers, pin_memory=pin)

    counts = np.bincount([y for _, y in train_items], minlength=len(CLASS_NAMES))
    class_weights = torch.tensor(counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights.to(device))
    model = build_model(arch, pretrained=not args.no_pretrained).to(device)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        frozen = epoch == 1
        set_backbone_trainable(model, not frozen)
        lr = 1e-3 if frozen else 1e-4
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        log(f"epoch {epoch}/{args.epochs}: {'head only (backbone frozen)' if frozen else 'all layers'}, lr {lr}")
        loss, seen, subsampled, secs = train_one_epoch(model, train_loader, optimizer, loss_fn, device,
                                                       args.epoch_budget, scaler)
        val = binary_metrics(*predict_probs(model, val_loader, device))
        history.append({"epoch": epoch, "backbone_frozen": frozen, "train_loss": loss, "train_images_used": seen,
                        "subsampled": subsampled, "seconds": round(secs, 1), "val_auroc": val["auroc"],
                        "val_accuracy": val["accuracy"]})
        log(f"  loss {loss:.4f}, {seen} images in {secs:.0f}s, val AUROC {val['auroc']}, val acc {val['accuracy']:.4f}")
        score = val["auroc"] if val["auroc"] is not None else val["accuracy"]
        if best is None or score > best[0]:
            best = (score, epoch)
            torch.save({"arch": arch, "state_dict": model.state_dict(), "class_names": CLASS_NAMES,
                        "image_size": IMAGE_SIZE, "threshold": THRESHOLD, "epoch": epoch}, out / "best_model.pth")
            log(f"  saved best_model.pth (epoch {epoch})")

    ckpt = torch.load(out / "best_model.pth", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    probs, labels = predict_probs(model, test_loader, device)
    test = binary_metrics(probs, labels)
    log(f"test: acc {test['accuracy']:.4f}, AUROC {test['auroc']}, sens {test['sensitivity']}, spec {test['specificity']}")

    save_confusion_matrix(test["confusion_matrix"], out / "confusion_matrix.png",
                          f"{arch}, test set (n={test['n_images']})")
    for old in out.glob("gradcam_*.png"):
        old.unlink()
    gradcams = []
    for n, (kind, i) in enumerate(pick_gradcam_examples(test_items, probs, labels), start=1):
        path, label = test_items[i]
        pred = int(probs[i] >= THRESHOLD)
        name = f"gradcam_{n}_{kind}_true-{CLASS_NAMES[label]}_pred-{CLASS_NAMES[pred]}.png"
        make_gradcam(model, arch, load_rgb(path), pred).save(out / name)
        gradcams.append({"file": name, "source": path.name, "kind": kind, "true": CLASS_NAMES[label],
                         "predicted": CLASS_NAMES[pred], "pneumonia_probability": float(probs[i])})

    metrics = {
        "dataset": "kaggle paultimothymooney/chest-xray-pneumonia",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "arch": arch,
        "pretrained": not args.no_pretrained,
        "image_size": IMAGE_SIZE,
        "best_epoch": ckpt["epoch"],
        "positive_class": CLASS_NAMES[POSITIVE_INDEX],
        "test": test,
        "history": history,
        "split": {
            "train_images": len(train_items), "val_images": len(val_items), "test_images": len(test_items),
            "val_method": f"train/ + val/ pooled, {args.val_fraction:.0%} of patient IDs held out (seed {args.seed})",
            "test_method": "dataset's own test/ folder",
            "test_patient_ids_also_in_train_or_val": len(overlap),
        },
        "gradcam_examples": gradcams,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__},
        "args": vars(args),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"done: outputs in {out}")


if __name__ == "__main__":
    main()
