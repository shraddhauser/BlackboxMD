"""Train and evaluate the ACDC cardiac MRI classifier (NOR, MINF, DCM, HCM, RV).

    python models/mri/train.py --data path/to/extracted/acdc

* Input: for each patient, the middle short-axis slice of the end-diastole (ED) volume (frame from Info.cfg).
* Model: ImageNet-pretrained ResNet-18 (timm), 224x224, all layers trained.
* Time limit: the whole run (loading, training, testing, Grad-CAM) stops training early enough to finish within
  --minutes (default 15). Training also stops after --max-epochs.
* Splits: patients in a "testing" folder with a known group are the test set (ACDC: 50). If there are none, 20% of
  the patients of each class are held out as test instead. 20% of the remaining patients of each class are the
  validation set, used only to pick the best epoch (highest val accuracy, then lowest val loss).

Writes to models/mri/outputs/: best_model.pth, metrics.json, confusion_matrix.png, gradcam_*.png.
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
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

try:
    from .common import ARCH, CLASS_NAMES, IMAGE_SIZE, OUTPUT_DIR, build_model, eval_transform, make_gradcam, train_transform  # noqa: E402,E501
    from .data import SliceDataset, find_patients, load_slices, stratified_split  # noqa: E402
except ImportError:
    from common import ARCH, CLASS_NAMES, IMAGE_SIZE, OUTPUT_DIR, build_model, eval_transform, make_gradcam, train_transform  # noqa: E402,E501
    from data import SliceDataset, find_patients, load_slices, stratified_split  # noqa: E402

RUN_START = time.time()
RESERVE_S = 90  # time kept for testing, Grad-CAM and saving


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - RUN_START) / 60:4.1f} min] {msg}", flush=True)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, n, logits_all, labels_all = 0.0, 0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
            logits_all.append(logits.detach().float().cpu())
            labels_all.append(y.cpu())
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all).numpy()
    return total / max(n, 1), logits, labels


def bootstrap_ci(correct: np.ndarray, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    means = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(n_boot)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def test_metrics(probs, labels):
    preds = probs.argmax(1)
    correct = (preds == labels).astype(float)
    prec, rec, f1, support = precision_recall_fscore_support(labels, preds, labels=range(len(CLASS_NAMES)),
                                                             zero_division=0)
    return {
        "accuracy": float(correct.mean()),
        "accuracy_95ci_bootstrap": bootstrap_ci(correct),
        "macro_f1": float(f1_score(labels, preds, labels=range(len(CLASS_NAMES)), average="macro", zero_division=0)),
        "per_class": {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
                          "n": int(support[i])} for i, c in enumerate(CLASS_NAMES)},
        "confusion_matrix": {"labels": CLASS_NAMES,
                             "rows_true_cols_pred": confusion_matrix(labels, preds,
                                                                     labels=range(len(CLASS_NAMES))).tolist()},
        "n_images": int(len(labels)),
    }


def save_confusion_matrix(cm, path, title):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(6, 5.2), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def counts(patients):
    return {c: sum(p["group"] == c for p in patients) for c in CLASS_NAMES}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder containing the extracted ACDC dataset")
    ap.add_argument("--out", default=str(OUTPUT_DIR))
    ap.add_argument("--minutes", type=float, default=15, help="limit for the whole run")
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (only for quick code tests)")
    args = ap.parse_args()
    if not 0 < args.minutes <= 15:
        ap.error("--minutes must be more than 0 and at most 15")
    budget_s = args.minutes * 60

    seed_everything(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device={device} arch={ARCH} torch={torch.__version__} timm={timm.__version__}")

    patients, skipped = find_patients(args.data)
    if not patients:
        raise SystemExit(f"No ACDC patients (Info.cfg + ED volume) found under {args.data}")
    test = [p for p in patients if p["folder_split"] == "test"]
    if test:
        pool = [p for p in patients if p["folder_split"] != "test"]
        test_method = "patients in the dataset's testing folder"
    else:
        pool, test = stratified_split(patients, 0.2, args.seed)
        test_method = "no labelled testing folder found: 20% of the patients of each class held out"
    train, val = stratified_split(pool, args.val_fraction, args.seed + 1)
    load_slices(patients)
    log(f"patients: {len(patients)} (skipped {len(skipped)}); train {len(train)}, val {len(val)}, test {len(test)}")

    train_loader = DataLoader(SliceDataset(train, train_transform()), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SliceDataset(val, eval_transform()), batch_size=64)
    test_loader = DataLoader(SliceDataset(test, eval_transform()), batch_size=64)

    model = build_model(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    history, best, stop_reason = [], None, f"reached --max-epochs ({args.max_epochs})"
    for epoch in range(1, args.max_epochs + 1):
        t0 = time.time()
        train_loss, _, _ = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_logits, val_labels = run_epoch(model, val_loader, loss_fn, device)
        val_acc = float((val_logits.argmax(1).numpy() == val_labels).mean())
        secs = time.time() - t0
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_loss": round(val_loss, 4),
                        "val_accuracy": val_acc, "seconds": round(secs, 1)})
        log(f"epoch {epoch}: train loss {train_loss:.3f}, val loss {val_loss:.3f}, val acc {val_acc:.3f} ({secs:.0f}s)")
        if best is None or (val_acc, -val_loss) > (best[0], -best[1]):
            best = (val_acc, val_loss, epoch)
            torch.save({"arch": ARCH, "state_dict": model.state_dict(), "class_names": CLASS_NAMES,
                        "image_size": IMAGE_SIZE, "epoch": epoch,
                        "input": "middle short-axis slice of the ED volume"}, out / "best_model.pth")
        if time.time() - RUN_START + 1.5 * secs > budget_s - RESERVE_S:
            stop_reason = f"time limit ({args.minutes:g} min for the whole run)"
            break
    log(f"stopped after {len(history)} epochs: {stop_reason}; best epoch {best[2]}")

    ckpt = torch.load(out / "best_model.pth", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    _, test_logits, test_labels = run_epoch(model, test_loader, loss_fn, device)
    probs = torch.softmax(test_logits, 1).numpy()
    metrics_test = test_metrics(probs, test_labels)
    ci = metrics_test["accuracy_95ci_bootstrap"]
    log(f"test: accuracy {metrics_test['accuracy']:.3f} (95% CI {ci[0]:.2f}-{ci[1]:.2f}), "
        f"macro-F1 {metrics_test['macro_f1']:.3f}, n={metrics_test['n_images']}")
    save_confusion_matrix(metrics_test["confusion_matrix"]["rows_true_cols_pred"], out / "confusion_matrix.png",
                          f"ResNet-18, ACDC test (n={metrics_test['n_images']})")

    for old in out.glob("gradcam_*.png"):
        old.unlink()
    gradcams = []
    preds = probs.argmax(1)
    for label, cls in enumerate(CLASS_NAMES):  # 2 test patients per class
        for i in [i for i, p in enumerate(test) if p["label"] == label][:2]:
            pred = int(preds[i])
            name = f"gradcam_{test[i]['id']}_true-{cls}_pred-{CLASS_NAMES[pred]}.png"
            make_gradcam(model, test[i]["image"], pred).save(out / name)
            gradcams.append({"file": name, "patient": test[i]["id"], "true": cls, "predicted": CLASS_NAMES[pred],
                             "probability": float(probs[i, pred]), "slice_index": test[i]["slice_index"],
                             "n_slices": test[i]["n_slices"]})

    n_test = metrics_test["n_images"]
    metrics = {
        "dataset": "ACDC (Automated Cardiac Diagnosis Challenge, MICCAI 2017), Kaggle copy",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "arch": ARCH,
        "pretrained": not args.no_pretrained,
        "input": "one 2D image per patient: middle short-axis slice of the end-diastole volume, 224x224",
        "best_epoch": best[2],
        "epochs_run": len(history),
        "stopped_because": stop_reason,
        "run_minutes": round((time.time() - RUN_START) / 60, 2),
        "test": metrics_test,
        "dataset_size": {
            "patients_total": len(patients),
            "images_total": len(patients),
            "train": {"n": len(train), "per_class": counts(train)},
            "val": {"n": len(val), "per_class": counts(val)},
            "test": {"n": n_test, "per_class": counts(test)},
            "skipped_patients": [{"patient": s[0], "reason": s[1]} for s in skipped],
            "test_method": test_method,
            "val_method": f"{args.val_fraction:.0%} of the non-test patients of each class (seed {args.seed + 1})",
            "note": (f"Very small dataset: one slice per patient, {len(train)} training images, {len(val)} "
                     f"validation and {n_test} test images. One test image changes accuracy by "
                     f"{100 / max(n_test, 1):.1f} percentage points; see the bootstrap 95% CI. The validation set is "
                     "also tiny, so the chosen epoch is noisy. Results are not comparable to ACDC challenge results, "
                     "which use segmentation-based features from full 3D+time volumes."),
        },
        "history": history,
        "gradcam_examples": gradcams,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__},
        "args": vars(args),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"done in {(time.time() - RUN_START) / 60:.1f} min: outputs in {out}")


if __name__ == "__main__":
    main()
