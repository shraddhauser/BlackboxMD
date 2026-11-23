"""Fit a single softmax temperature T on the validation split (temperature scaling).

T is chosen to minimise the negative log-likelihood (NLL) of the validation labels
under softmax(logits / T), using LBFGS. The test split is never used here.

Output: models/calibration.json, which xai_engine.predict() reads (default T = 1.0
if the file is missing or was fitted for a different checkpoint).

Usage:
    python scripts/fit_temperature.py
    python scripts/fit_temperature.py --checkpoint models/densenet121_v2.pth --out models/calibration.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml_common import (  # noqa: E402
    MODELS_DIR,
    REPO_ROOT,
    SplitCSVDataset,
    collect_logits,
    eval_transform,
    get_device,
    load_checkpoint,
)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 200) -> float:
    """Return the T > 0 that minimises NLL(softmax(logits / T), labels)."""
    log_t = torch.zeros(1, requires_grad=True)  # optimise log T so that T stays positive; start at T = 1
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().item())


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit temperature scaling on the validation split")
    parser.add_argument("--checkpoint", default=str(MODELS_DIR / "densenet121_v2.pth"))
    parser.add_argument("--out", default=str(MODELS_DIR / "calibration.json"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    device = get_device()
    checkpoint_path = Path(args.checkpoint)
    model, class_names, _ = load_checkpoint(checkpoint_path, device)

    val_dataset = SplitCSVDataset("val", transform=eval_transform)
    loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    logits, labels = collect_logits(model, loader, device)

    nll_before = float(F.cross_entropy(logits, labels))
    temperature = fit_temperature(logits, labels)
    nll_after = float(F.cross_entropy(logits / temperature, labels))

    result = {
        "temperature": temperature,
        "checkpoint": checkpoint_path.name,
        "fitted_on": "val split of data_splits/split_v2.csv",
        "n_val": len(val_dataset),
        "val_nll_before": nll_before,
        "val_nll_after": nll_after,
        "method": "temperature scaling, LBFGS on log T, minimising NLL",
        "produced_by": "python scripts/fit_temperature.py",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Validation images: {len(val_dataset)}")
    print(f"Fitted temperature T = {temperature:.4f}")
    print(f"Val NLL: {nll_before:.4f} (T=1)  ->  {nll_after:.4f} (T={temperature:.4f})")
    try:
        shown = out.resolve().relative_to(REPO_ROOT)
    except ValueError:
        shown = out
    print(f"Saved {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
