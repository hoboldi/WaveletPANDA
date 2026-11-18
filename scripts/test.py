"""Test trained runs and plot them.

uv run python scripts/test.py experiments/<run> [experiments/<run> ...]

For each run: scores model.pt (best validation balanced accuracy) on the test set (fold 0,
every labelled tile, no augmentation) and saves accuracy, balanced accuracy, per-class recall
and the confusion matrix to experiments/<run>/test.yaml. A test.yaml newer than model.pt is
kept, not recomputed. Then draws experiments/<run>/training.png (per epoch from history.yaml:
lr, train and val loss, train and val balanced accuracy, val accuracy; the test confusion
matrix) and, for all runs, experiments/confusion_matrices.png (every <model>_<grid> run with a
test.yaml, rows normalised to the true class).
"""
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.data import build_dataset
from src.models import load_model
from src.visualization.plots import CLASS_NAMES, plot_confusion_overview, plot_training
from train import evaluate


def test(run: Path, device: str):
    if (run / "test.yaml").exists() and (run / "test.yaml").stat().st_mtime > (run / "model.pt").stat().st_mtime:
        print(f"{run.name}: test.yaml is newer than model.pt, kept")
        return
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    model = load_model(run, device)
    test_set = build_dataset(**{**cfg["data"], "folds": [0]})
    loader = DataLoader(test_set, cfg["train"]["batch_size"], num_workers=cfg["train"]["num_workers"])
    accuracy, balanced, confusion, _ = evaluate(model, loader, device, len(CLASS_NAMES))
    recall = (confusion.diag() / confusion.sum(1).clamp(min=1)).tolist()
    result = {"tiles": len(test_set), "accuracy": round(accuracy, 4), "balanced_accuracy": round(balanced, 4),
              "recall": {c: round(r, 4) for c, r in zip(CLASS_NAMES, recall)},
              "confusion": confusion.tolist()}  # rows true benign/G3/G4/G5, columns predicted
    (run / "test.yaml").write_text(yaml.safe_dump(result, sort_keys=False, default_flow_style=None))
    print(f"{run.name} test ({len(test_set)} tiles): accuracy {accuracy:.3f}, balanced accuracy {balanced:.3f}, "
          f"recall {dict(zip(CLASS_NAMES, [round(r, 3) for r in recall]))}\n"
          f"confusion (rows true benign/G3/G4/G5):\n{confusion}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    runs = [Path(a) for a in sys.argv[1:]]
    for run in runs:
        test(run, device)
        plot_training(run)
    plot_confusion_overview(runs[0].parent)
