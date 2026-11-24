"""Train DenseNet-121 (v2) on the deduplicated split in data_splits/split_v2.csv.

- Trains on split == "train" only.
- Selects the best epoch by validation accuracy (ties broken by lower validation loss).
- Never loads the test split; that is evaluate.py's job, run once at the end.

Outputs:
    models/densenet121_v2.pth          best checkpoint (by val accuracy)
    results/train_history_v2.json      per-epoch train/val loss and accuracy
    models/training_history.npy        same history, for the /api/metrics endpoint

With --cv 5, trains one model per grouped fold of data_splits/folds_v3.csv instead:
    models/densenet121_v3_fold{0..4}.pth, results/train_history_v3_cv.json

Usage:
    python train.py                    # defaults below
    python train.py --cv 5             # grouped 5-fold cross-validation
    python train.py --epochs 12 --num-workers 2
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml_common import (
    CANONICAL_CLASSES,
    FOLDS_CSV,
    IMAGE_SIZE,
    MODELS_DIR,
    RESULTS_DIR,
    SPLIT_CSV,
    SplitCSVDataset,
    build_model,
    check_cv_folds,
    eval_transform,
    fold_checkpoint_path,
    get_device,
    seed_everything,
    text_sha256,
    train_transform,
)

SEED = 42
BATCH_SIZE = 16
EPOCHS = 12
LR = 4e-4
MODEL_PATH = MODELS_DIR / "densenet121_v2.pth"
HISTORY_PATH = RESULTS_DIR / "train_history_v2.json"
CV_HISTORY_PATH = RESULTS_DIR / "train_history_v3_cv.json"


def run_epoch(model, loader, criterion, device, optimizer=None):
    """One pass over loader. Trains if an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def train_model(train_dataset, val_dataset, args, device, checkpoint_path, extra):
    """Fine-tune one model, saving the best-val epoch to checkpoint_path. Returns (best, history, seconds)."""
    seed_everything(args.seed)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin)

    # ImageNet-pretrained DenseNet-121; fine-tune denseblock3, denseblock4, norm5 and the classifier
    model = build_model(len(CANONICAL_CLASSES), pretrained=True)
    for name, param in model.named_parameters():
        param.requires_grad = any(k in name for k in ("denseblock3", "denseblock4", "norm5", "classifier"))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best = {"val_acc": -1.0, "val_loss": float("inf"), "epoch": 0}
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print("\nStarting DenseNet-121 fine-tuning...")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        improved = val_acc > best["val_acc"] or (val_acc == best["val_acc"] and val_loss < best["val_loss"])
        print(f"Epoch {epoch:02d}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%" + ("  <- best" if improved else ""))

        if improved:
            best = {"val_acc": val_acc, "val_loss": val_loss, "epoch": epoch}
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": CANONICAL_CLASSES,
                "image_size": IMAGE_SIZE,
                "val_accuracy": val_acc,
                "val_loss": val_loss,
                "epoch": epoch,
                "selection": "best validation accuracy (ties: lower validation loss)",
                **extra,
            }, checkpoint_path)

    seconds = round(time.time() - t0, 1)
    print(f"\nTraining complete. Best epoch {best['epoch']}: "
          f"val acc {best['val_acc']*100:.2f}%, val loss {best['val_loss']:.4f}")
    print(f"Checkpoint: {checkpoint_path}")
    return best, history, seconds


def run_settings(args, device):
    return {"seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
            "lr": args.lr, "device": str(device)}


def train_single(args, device):
    """v2: one model on data_splits/split_v2.csv."""
    train_dataset = SplitCSVDataset("train", transform=train_transform)
    val_dataset = SplitCSVDataset("val", transform=eval_transform)
    print(f"Split file: {SPLIT_CSV.name} | Train images: {len(train_dataset)} | Val images: {len(val_dataset)}")
    print("Test split is not loaded during training.")
    best, history, seconds = train_model(train_dataset, val_dataset, args, device, MODEL_PATH,
                                         {"split_file": "data_splits/split_v2.csv"})
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "model": "densenet121_v2",
            "split_file": "data_splits/split_v2.csv",
            **run_settings(args, device),
            "train_images": len(train_dataset),
            "val_images": len(val_dataset),
            "best_epoch": best["epoch"],
            "best_val_accuracy": best["val_acc"],
            "best_val_loss": best["val_loss"],
            "training_time_sec": seconds,
            "history": history,
        }, f, indent=2)
    np.save(MODELS_DIR / "training_history.npy", history)
    print(f"History:    {HISTORY_PATH}")


def train_cv(args, device):
    """v3: one model per grouped fold in data_splits/folds_v3.csv. The held-out fold is never loaded."""
    check_cv_folds(args.cv)
    folds_sha = text_sha256(FOLDS_CSV)
    folds = []
    for k in range(args.cv):
        column = f"fold_{k}"
        train_dataset = SplitCSVDataset("train", csv_path=FOLDS_CSV, split_column=column, transform=train_transform)
        val_dataset = SplitCSVDataset("val", csv_path=FOLDS_CSV, split_column=column, transform=eval_transform)
        print(f"\n===== Fold {k} ({k + 1}/{args.cv}) | Train images: {len(train_dataset)} "
              f"| Val images: {len(val_dataset)} | held-out fold not loaded =====")
        best, history, seconds = train_model(
            train_dataset, val_dataset, args, device, fold_checkpoint_path(k),
            {"split_file": "data_splits/folds_v3.csv", "fold": k, "folds_sha256": folds_sha,
             "n_train": len(train_dataset)})
        folds.append({
            "fold": k,
            "train_images": len(train_dataset),
            "val_images": len(val_dataset),
            "best_epoch": best["epoch"],
            "best_val_accuracy": best["val_acc"],
            "best_val_loss": best["val_loss"],
            "training_time_sec": seconds,
            "history": history,
        })
    with open(CV_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump({"model": "densenet121_v3_cv", "split_file": "data_splits/folds_v3.csv",
                   "folds_sha256": folds_sha, **run_settings(args, device), "folds": folds}, f, indent=2)
    print(f"History:    {CV_HISTORY_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Train DenseNet-121 (v2 split, or grouped --cv 5)")
    parser.add_argument("--cv", type=int, default=0, help="train the grouped CV folds (5) instead of v2")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    device = get_device()
    print("Device:", device)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Classes ({len(CANONICAL_CLASSES)}): {CANONICAL_CLASSES}")
    if args.cv:
        train_cv(args, device)
    else:
        train_single(args, device)


if __name__ == "__main__":
    main()
