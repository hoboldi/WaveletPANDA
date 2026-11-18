"""Score saved explanations with the metrics of src/evaluation (Nauta et al., 2023).

uv run python scripts/evaluate.py experiments/<run>/explanations_<label>.pt [more .pt ...] [metric ...] [key=value ...]

For each explanation file written by scripts/explain.py this reloads the run's model and
the same test tiles (fold 0, by the stored indices) and runs the metrics (default: all that
apply; see src/evaluation/__init__.py) on the stored heatmaps and targets (the predicted
classes). `key=value` goes to every metric that takes that argument (e.g. cells=8), and
`metric.key=value` to one metric only. implementation_invariance and data_randomization
run only when given their other run, e.g.
    implementation_invariance.against=experiments/cnn_grid256_seed1
    data_randomization.against=experiments/cnn_grid256_random_labels
fidelity runs only on LIME, SHAP and RDE.

Writes experiments/<run>/evaluation_<label>.yaml (per metric mean, std and number of tiles
with a value, plus the per-tile values with image_id for statistics clustered by slide) and
evaluation_<label>.png (deletion and randomisation curves). With several files of one run,
also evaluation_agreement.yaml: XAI Methods Agreement for every pair.
Metrics that explain again (parameter_randomization, determinism, stability,
target_sensitivity, the two runs) cost a few explanations each; name metrics to skip them.
"""
import inspect
import sys
import time
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

from src.data import build_dataset
from src.evaluation import METRICS, Batch
from src.evaluation.coherence import methods_agreement
from src.models import load_model

AGAINST = ("implementation_invariance", "data_randomization")


def load(path: Path, device: str):
    """Batch, tile image ids and stored file contents of one explanations_<label>.pt."""
    run = path.parent
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if path.stat().st_mtime < (run / "model.pt").stat().st_mtime:
        print(f"warning: {path.name} is older than {run.name}/model.pt; its maps may come from another checkpoint")
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    model = load_model(run, device)
    test_set = build_dataset(**{**cfg["data"], "folds": [0]})
    images, masks = map(torch.stack, zip(*[(x, m) for x, _, m in (test_set[i] for i in saved["tiles"])]))
    batch = Batch(model=model, explainer=saved["explainer"], x=images.to(device), target=saved["predictions"],
                  heatmaps=saved["heatmaps"].float(), masks=masks, p_obfuscated=saved.get("p_obfuscated"))
    return batch, test_set.cells.image_id.iloc[saved["tiles"]].tolist(), saved


def applies(name: str, batch: Batch, kwargs: dict) -> bool:
    if name in AGAINST:
        return "against" in kwargs
    if name == "fidelity":
        return batch.explainer["name"] in ("lime", "shap", "rde")
    return True


def summary(values) -> dict | list:
    if isinstance(values, list):
        return values
    values = values.float()
    if values.dim() == 2:
        return dict(mean=[round(v, 4) for v in values.nanmean(0).tolist()])
    valid = values[~values.isnan()]
    return dict(mean=round(valid.mean().item(), 4) if len(valid) else None,
                std=round(valid.std().item(), 4) if len(valid) > 1 else None, n=len(valid))


def per_tile(values):
    return values if isinstance(values, list) else [[round(v, 4) for v in row] if isinstance(row, list) else round(row, 4)
                                                    for row in values.float().tolist()]


def plot(results: dict, path: Path):
    panels = [(name, r) for name, r in results.items() if any(k.endswith("_curve") for k in r)]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.8), squeeze=False)
    for ax, (name, r) in zip(axes[0], panels):
        x = r["curve_x"]
        for k, v in r.items():
            if k.endswith("_curve"):
                ax.plot(range(len(x)), v.float().nanmean(0).numpy(), marker="o", label=k.removesuffix("_curve"))
        ax.set_xticks(range(len(x)), [f"{v:.0%}" if isinstance(v, float) else v for v in x], rotation=45, fontsize=7)
        ax.set_ylabel("p(target)" if name == "incremental_deletion" else "similarity to the original map")
        ax.set_xlabel("cells removed" if name == "incremental_deletion" else "randomised down to")
        ax.set_title(name)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    args = sys.argv[1:]
    files = [Path(a) for a in args if a.endswith(".pt")]
    names = [a for a in args if not a.endswith(".pt") and "=" not in a]
    options = {k: yaml.safe_load(v) for k, v in (a.split("=", 1) for a in args if "=" in a)}
    unknown = [n for n in names if n not in METRICS]
    if not files or unknown:
        raise SystemExit(f"usage: evaluate.py <explanations .pt> ... [metric ...] [key=value ...]; "
                         f"unknown metrics {unknown}, choose from {list(METRICS)}")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    heatmaps = {}
    for path in files:
        batch, image_ids, saved = load(path, device)
        heatmaps[path] = (saved["tiles"], batch.heatmaps)
        label = path.stem.removeprefix("explanations_")
        results = {}
        for name in names or METRICS:
            metric = METRICS[name]
            accepted = inspect.signature(metric).parameters
            kwargs = {k: v for k, v in options.items() if "." not in k and k in accepted}
            kwargs.update({k.split(".", 1)[1]: v for k, v in options.items() if k.startswith(f"{name}.")})
            if not applies(name, batch, kwargs):
                continue
            start = time.time()
            results[name] = metric(batch, **kwargs)
            shown = {k: v["mean"] for k, v in ((k, summary(v)) for k, v in results[name].items())
                     if isinstance(v, dict) and not isinstance(v["mean"], list)}
            print(f"{label} {name} ({time.time() - start:.0f} s): {shown}", flush=True)
        report = dict(
            explanations=path.name, explainer=saved["explainer"], tiles=len(image_ids), options=options,
            summary={name: {k: summary(v) for k, v in r.items()} for name, r in results.items()},
            per_tile=dict(tile=saved["tiles"], image_id=image_ids, label=saved["labels"].tolist(),
                          target=batch.target.tolist(),
                          **{f"{name}.{k}": per_tile(v) for name, r in results.items() for k, v in r.items()
                             if k != "curve_x"}))
        out = path.parent / f"evaluation_{label}.yaml"
        out.write_text(yaml.safe_dump(report, sort_keys=False, default_flow_style=None, width=200))
        plot(results, out.with_suffix(".png"))
        print(f"saved {out}")
        del batch

    pairs = [(a, b) for a, b in combinations(files, 2) if a.parent == b.parent and heatmaps[a][0] == heatmaps[b][0]]
    if pairs:
        agreement = {f"{a.stem.removeprefix('explanations_')} vs {b.stem.removeprefix('explanations_')}":
                     {k: summary(v) for k, v in methods_agreement(heatmaps[a][1], heatmaps[b][1],
                                                                  options.get("cells", 16)).items()}
                     for a, b in pairs}
        out = pairs[0][0].parent / "evaluation_agreement.yaml"
        out.write_text(yaml.safe_dump(agreement, sort_keys=False, default_flow_style=None))
        print(f"saved {out}")
