"""Explain a trained model on test tiles and save a figure.

uv run python scripts/explain.py experiments/<run> [n_per_class] [explainer] [key=value ...]

Reads the run's config.yaml and model.pt, picks `n_per_class` random tiles of
every class from the test fold (0), explains the class the model predicts (as
ShearletX does) with `explainer` (default: the config's) and saves
experiments/<name>/explanations_<label>.png plus the maps as .pt. For RDE it also
prints the kept fraction and the predicted class's probability on the tile and on
the obfuscated tile (masked + noise); a good mask keeps the second close to the first. `key=value` pairs are passed to the explainer, e.g.
`rde representation=starlet`; the label joins the name and the values (a path
counts as its folder name), e.g. explanations_rde_starlet.png.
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
    explainer_cfg = cfg["explainer"]
    if len(sys.argv) > 3:
        explainer_cfg = {"name": sys.argv[3], **{k: yaml.safe_load(v) for k, v in (a.split("=", 1) for a in sys.argv[4:])}}
    label = "_".join([explainer_cfg["name"]] + [Path(v).parent.name if "/" in str(v) else str(v)
                                                for k, v in explainer_cfg.items() if k != "name"])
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

    images, true_classes, masks = map(torch.stack, zip(*[(x, torch.tensor(y), m) for x, y, m in (test_set[i] for i in picks)]))
    x = images.to(device)
    with torch.no_grad():
        probabilities = model(x).softmax(1).cpu()
    predictions = probabilities.argmax(1)
    heatmaps = explainer.explain(x, predictions.to(device)).detach().cpu()
    explanations = getattr(explainer, "images", None)
    explanations = None if explanations is None else explanations.cpu()

    titles = [f"true {CLASS_NAMES[t]}, pred {CLASS_NAMES[p]}" for t, p in zip(true_classes.tolist(), predictions.tolist())]
    p_tile = probabilities[range(len(x)), predictions]
    p_obfuscated = getattr(explainer, "probabilities", None)
    if p_obfuscated is not None:
        p_obfuscated = p_obfuscated.cpu()
        titles = [f"{t}\np {a:.2f} -> {b:.2f} (masked + noise)" for t, a, b in zip(titles, p_tile, p_obfuscated)]
        print(f"kept {heatmaps.mean():.3f}, p(tile) {p_tile.mean():.2f}, p(masked + noise) {p_obfuscated.mean():.2f}, "
              f"mean |difference| {(p_tile - p_obfuscated).abs().mean():.2f}")
    path = run / f"explanations_{label}.png"
    save_explanations(images, masks, heatmaps, titles, path, explanations)
    scales = getattr(explainer, "scales", None)
    torch.save(dict(tiles=picks, labels=true_classes, predictions=predictions, p_tile=p_tile, p_obfuscated=p_obfuscated,
                    heatmaps=heatmaps, explanations=explanations, scales=None if scales is None else scales.cpu(),
                    explainer=explainer_cfg), path.with_suffix(".pt"))
    print(f"saved {path}")
