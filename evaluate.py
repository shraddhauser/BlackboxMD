"""Evaluate the v2 checkpoint ONCE on the held-out test split of data_splits/split_v2.csv.

Writes:
    results/metrics_v2.json               accuracy, macro-F1, per-class P/R/F1, confusion matrix,
                                          95% bootstrap CI for accuracy (1,000 resamples), ECE
    docs/images/confusion_matrix_v2.png   confusion matrix figure
    results/test_labels.npy, results/test_predictions.npy   (read by the /api/metrics endpoint)

ECE is reported both for the raw softmax (T = 1) and, if models/calibration.json exists for this
checkpoint, for the temperature fitted on the validation split by scripts/fit_temperature.py.

Usage:
    python evaluate.py
    python evaluate.py --checkpoint models/densenet121_v2.pth
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from ml_common import (
    MODELS_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    SplitCSVDataset,
    collect_logits,
    eval_transform,
    get_device,
    load_checkpoint,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N_BOOTSTRAP = 1000
ECE_BINS = 15
SEED = 42


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """Standard top-label ECE with equal-width confidence bins."""
    confidences = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidences > lo) & (confidences <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidences[in_bin].mean())
    return float(ece)


def bootstrap_accuracy_ci(labels: np.ndarray, preds: np.ndarray, n: int = N_BOOTSTRAP, seed: int = SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(labels), size=(n, len(labels)))
    accs = (preds[idx] == labels[idx]).mean(axis=1)
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def load_temperature(path: Path, checkpoint_name: str):
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("checkpoint") != checkpoint_name:
        print(f"[!] {path.name} was fitted for {data.get('checkpoint')}, not {checkpoint_name}; ignoring it")
        return None
    return float(data["temperature"])


def save_confusion_matrix(cm: np.ndarray, class_names, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("DenseNet-121 v2: test split confusion matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Evaluate the v2 checkpoint once on the test split")
    parser.add_argument("--checkpoint", default=str(MODELS_DIR / "densenet121_v2.pth"))
    parser.add_argument("--calibration", default=str(MODELS_DIR / "calibration.json"))
    parser.add_argument("--out", default=str(RESULTS_DIR / "metrics_v2.json"))
    parser.add_argument("--cm-out", default=str(REPO_ROOT / "docs" / "images" / "confusion_matrix_v2.png"))
    parser.add_argument("--npy-dir", default=str(RESULTS_DIR))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    device = get_device()
    checkpoint_path = Path(args.checkpoint)
    model, class_names, checkpoint = load_checkpoint(checkpoint_path, device)

    test_dataset = SplitCSVDataset("test", transform=eval_transform)
    loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    logits, labels_t = collect_logits(model, loader, device)
    labels = labels_t.numpy()
    probs_raw = torch.softmax(logits, dim=1).numpy()
    preds = probs_raw.argmax(axis=1)  # temperature scaling never changes the argmax

    temperature = load_temperature(Path(args.calibration), checkpoint_path.name)
    ece_calibrated = None
    if temperature is not None:
        ece_calibrated = expected_calibration_error(torch.softmax(logits / temperature, dim=1).numpy(), labels)

    acc = float(accuracy_score(labels, preds))
    ci_low, ci_high = bootstrap_accuracy_ci(labels, preds)
    label_ids = list(range(len(class_names)))
    report = classification_report(labels, preds, labels=label_ids, target_names=class_names,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(labels, preds, labels=label_ids)

    metrics = {
        "model": checkpoint_path.name,
        "checkpoint_sha256": sha256_of(checkpoint_path),
        "checkpoint_best_epoch": checkpoint.get("epoch"),
        "split_file": "data_splits/split_v2.csv",
        "split": "test",
        "n_test": int(len(labels)),
        "class_names": list(class_names),
        "accuracy": acc,
        "accuracy_95ci_bootstrap": [ci_low, ci_high],
        "bootstrap_resamples": N_BOOTSTRAP,
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "per_class": {
            name: {
                "precision": report[name]["precision"],
                "recall": report[name]["recall"],
                "f1": report[name]["f1-score"],
                "support": int(report[name]["support"]),
            }
            for name in class_names
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_axes": "rows = true class, columns = predicted class, order = class_names",
        "ece_bins": ECE_BINS,
        "ece_uncalibrated": expected_calibration_error(probs_raw, labels),
        "temperature": temperature,
        "ece_calibrated": ece_calibrated,
        "produced_by": "python evaluate.py",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(cm, class_names, Path(args.cm_out))
    os.makedirs(args.npy_dir, exist_ok=True)
    np.save(Path(args.npy_dir) / "test_labels.npy", labels)
    np.save(Path(args.npy_dir) / "test_predictions.npy", preds)

    print(f"\nTest images: {len(labels)} (split_v2, held out)")
    print(f"Test accuracy: {acc*100:.2f}%  (95% bootstrap CI {ci_low*100:.2f}–{ci_high*100:.2f}%)")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"ECE (T=1): {metrics['ece_uncalibrated']:.4f}"
          + (f" | ECE (T={temperature:.3f}): {ece_calibrated:.4f}" if temperature is not None else
             " | no calibration.json for this checkpoint"))
    print("\nClassification report:")
    print(classification_report(labels, preds, labels=label_ids, target_names=class_names,
                                digits=4, zero_division=0))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(cm)
    print(f"\nSaved {out}\nSaved {args.cm_out}")


if __name__ == "__main__":
    main()
