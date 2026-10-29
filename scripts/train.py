"""Train a model on the tile task (benign / Gleason 3 / 4 / 5).

uv run python scripts/train.py configs/<run>.yaml

Uses the config's `data` (training folds) and `model`, plus a `train` section
(epochs, samples_per_epoch, batch_size, lr, weight_decay, num_workers, val_folds,
val_samples). Only trainable parameters are optimised, so a frozen
backbone (`freeze: true`) trains just the linear head. Each epoch draws
`samples_per_epoch` tiles with equal weight per class, because benign tiles
outnumber the others. Saves experiments/<name>/model.pt (best validation balanced
accuracy, all weights) and config.yaml.
"""
import shutil
import sys
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data import build_dataset
from src.data.tiles import balanced_sampler
from src.models import build_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def evaluate(model, loader, device, num_classes):
    """Accuracy, balanced accuracy (mean per-class recall) and the confusion matrix."""
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for x, y, _ in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            confusion += torch.bincount(y * num_classes + pred, minlength=num_classes ** 2).view(num_classes, -1)
    recall = confusion.diag() / confusion.sum(1).clamp(min=1)
    return (confusion.diag().sum() / confusion.sum()).item(), recall.mean().item(), confusion


if __name__ == "__main__":
    config_path = Path(sys.argv[1])
    cfg = yaml.safe_load(config_path.read_text())
    train = cfg["train"]
    out = PROJECT_ROOT / "experiments" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, out / "config.yaml")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)

    train_set = build_dataset(**cfg["data"], augment=True)
    sampler = balanced_sampler(train_set, train["samples_per_epoch"])
    train_loader = DataLoader(train_set, train["batch_size"], sampler=sampler, num_workers=train["num_workers"])

    val_set = build_dataset(**{**cfg["data"], "folds": train["val_folds"]})
    val_set = Subset(val_set, torch.randperm(len(val_set))[:train["val_samples"]].tolist())
    val_loader = DataLoader(val_set, train["batch_size"], num_workers=train["num_workers"])

    model = build_model(**cfg["model"]).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=train["lr"], weight_decay=train["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, train["epochs"])
    loss_fn = nn.CrossEntropyLoss()
    num_classes = cfg["model"]["num_classes"]

    best = -1.0
    for epoch in range(train["epochs"]):
        model.train()
        total = 0.0
        for x, y, _ in train_loader:
            loss = loss_fn(model(x.to(device)), y.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        scheduler.step()
        accuracy, balanced, confusion = evaluate(model, val_loader, device, num_classes)
        print(f"epoch {epoch + 1}: train loss {total / train['samples_per_epoch']:.3f}, "
              f"val accuracy {accuracy:.3f}, balanced accuracy {balanced:.3f}")
        if balanced > best:
            best = balanced
            torch.save(model.state_dict(), out / "model.pt")
    print(f"best val balanced accuracy {best:.3f}; confusion (rows true benign/G3/G4/G5) of last epoch:\n{confusion}")
