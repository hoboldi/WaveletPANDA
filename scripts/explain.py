"""Explain a trained model on test tiles and save a figure.

uv run python scripts/explain.py experiments/<run> [n_per_class] [explainer]

Reads the run's config.yaml and model.pt, picks `n_per_class` random tiles of
every class from the test fold (0), explains the true class with `explainer`
(default: the config's) and saves experiments/<name>/explanations_<explainer>.png.
The model is built without downloading weights; model.pt holds all of them.
"""
import sys
from pathlib import Path

import torch
import yaml

from src.data import build_dataset
from src.data.tiles import LABELS
from src.explainers import build_explainer
from src.models import build_model
from src.visualization.heatmaps import save_explanations

CLASS_NAMES = ["benign", "G3", "G4", "G5"]

if __name__ == "__main__":
    run = Path(sys.argv[1])
    n_per_class = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    explainer_cfg = {"name": sys.argv[3]} if len(sys.argv) > 3 else cfg["explainer"]
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    model = build_model(**{**cfg["model"], "pretrained": False})
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
    model = model.eval().to(device)
    explainer = build_explainer(model=model, **explainer_cfg)

    test_set = build_dataset(**{**cfg["data"], "folds": [0]})
    labels = torch.tensor(test_set.cells.label.map(LABELS).values)
    generator = torch.Generator().manual_seed(0)
    picks = [i for c in range(len(CLASS_NAMES))
             for i in torch.nonzero(labels == c).flatten()[torch.randperm(int((labels == c).sum()), generator=generator)[:n_per_class]].tolist()]

    images, targets, masks = map(torch.stack, zip(*[(x, torch.tensor(y), m) for x, y, m in (test_set[i] for i in picks)]))
    x = images.to(device)
    with torch.no_grad():
        predictions = model(x).argmax(1).cpu()
    heatmaps = explainer.explain(x, targets.to(device)).detach().cpu()

    titles = [f"true {CLASS_NAMES[t]}, pred {CLASS_NAMES[p]}" for t, p in zip(targets.tolist(), predictions.tolist())]
    path = run / f"explanations_{explainer_cfg['name']}.png"
    save_explanations(images, masks, heatmaps, titles, path)
    print(f"saved {path}")
