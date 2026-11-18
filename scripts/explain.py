"""Explain a trained model on test tiles and save a figure per explainer.

uv run python scripts/explain.py experiments/<run> [key ...] [n=3] [key.option=value ...]

Reads the run's config.yaml and model.pt and runs every explainer of the config's
`explainers:` section (or only the keys given), e.g. `explain.py experiments/cnn_grid512
gradcam shearletx`. `n` random tiles of every class in SHOWN are drawn from the test fold (0);
the same tiles for every explainer and every model of a grid. The class the model predicts
is explained (as ShearletX does). `key.option=value` overrides one explainer's setting, e.g.
`rde_pixel.steps=2`.

Saves experiments/<run>/explanations_<key>.png (tile, mask, heatmap, and RDE's explanation
image) and explanations_<key>.pt (tiles, labels, predictions, heatmaps, settings; read by
scripts/evaluate.py). For RDE it also prints the kept fraction and the predicted class's
probability on the tile and on the obfuscated tile (masked + noise); a good mask keeps the
second close to the first.
"""
import sys
import time
from pathlib import Path

import torch
import yaml

from src.data import build_dataset
from src.data.tiles import LABELS
from src.explainers import build_explainer
from src.models import load_model
from src.visualization.heatmaps import save_explanations
from src.visualization.plots import CLASS_NAMES

SHOWN = [1, 2, 3]  # classes to explain tiles of: G3, G4, G5 (benign left out)


def pick_tiles(test_set, n_per_class: int) -> list[int]:
    """n random test tiles per class in SHOWN; draws for every class, so the tiles of a class don't
    depend on which classes are shown."""
    labels = torch.tensor(test_set.cells.label.map(LABELS).values)
    generator = torch.Generator().manual_seed(0)
    draws = [torch.nonzero(labels == c).flatten()[torch.randperm(int((labels == c).sum()), generator=generator)[:n_per_class]].tolist()
             for c in range(len(CLASS_NAMES))]
    return [i for c in SHOWN for i in draws[c]]


def explain(run: Path, key: str, settings: dict, model, images, true_classes, masks, picks, device):
    x = images.to(device)
    with torch.no_grad():
        probabilities = model(x).softmax(1).cpu()
    predictions = probabilities.argmax(1)
    explainer = build_explainer(model=model, **settings)
    start = time.time()
    heatmaps = explainer.explain(x, predictions.to(device)).detach().cpu()
    explanations = getattr(explainer, "images", None)
    explanations = None if explanations is None else explanations.cpu()

    titles = [f"true {CLASS_NAMES[t]}, pred {CLASS_NAMES[p]}" for t, p in zip(true_classes.tolist(), predictions.tolist())]
    p_tile = probabilities[range(len(x)), predictions]
    p_obfuscated = getattr(explainer, "probabilities", None)
    if p_obfuscated is not None:
        p_obfuscated = p_obfuscated.cpu()
        titles = [f"{t}\np {a:.2f} -> {b:.2f} (masked + noise)" for t, a, b in zip(titles, p_tile, p_obfuscated)]
        print(f"{key}: kept {heatmaps.mean():.3f}, p(tile) {p_tile.mean():.2f}, p(masked + noise) "
              f"{p_obfuscated.mean():.2f}, mean |difference| {(p_tile - p_obfuscated).abs().mean():.2f}")
    path = run / f"explanations_{key}.png"
    save_explanations(images, masks, heatmaps, titles, path, explanations)
    scales = getattr(explainer, "scales", None)
    torch.save(dict(tiles=picks, labels=true_classes, predictions=predictions, p_tile=p_tile, p_obfuscated=p_obfuscated,
                    heatmaps=heatmaps, explanations=explanations, scales=None if scales is None else scales.cpu(),
                    explainer=settings), path.with_suffix(".pt"))
    print(f"{key}: saved {path} ({time.time() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    run = Path(sys.argv[1])
    args = sys.argv[2:]
    options = {k: yaml.safe_load(v) for k, v in (a.split("=", 1) for a in args if "=" in a)}
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    explainers = cfg["explainers"]
    keys = [a for a in args if "=" not in a] or list(explainers)
    unknown = [k for k in keys if k not in explainers]
    if unknown:
        sys.exit(f"unknown explainers {unknown}; the config has {list(explainers)}")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    model = load_model(run, device)
    test_set = build_dataset(**{**cfg["data"], "folds": [0]})
    picks = pick_tiles(test_set, int(options.pop("n", 3)))
    images, true_classes, masks = map(torch.stack, zip(*[(x, torch.tensor(y), m) for x, y, m in (test_set[i] for i in picks)]))
    for key in keys:
        settings = {**explainers[key], **{k.split(".", 1)[1]: v for k, v in options.items() if k.startswith(f"{key}.")}}
        explain(run, key, settings, model, images, true_classes, masks, picks, device)
