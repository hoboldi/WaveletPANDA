"""Contrastivity: is the explanation specific to its target? (Nauta et al., 2023, §6.5)

- target_sensitivity: Target Sensitivity (Sixt et al., 2020; Pope et al., 2019). Explain each
  tile for every other class too; class-specific maps should differ, so low similarity is
  good. Reports the mean over the other classes and the similarity to the runner-up class
  (the second most probable), the hardest contrast (e.g. G3 vs G4).
- data_randomization: Data Randomization Check (Adebayo et al., 2018). `against` is a run
  trained on permuted labels (e.g. experiments/cnn_grid256_random_labels). The stored
  tiles are explained with its model for the same targets; since it learned no relation
  between tissue and grade, its maps should not resemble the stored ones. Read the
  similarity against `consistency.determinism`.
"""
import torch

from .common import Batch, similarity
from .consistency import compare_with_run


def target_sensitivity(batch: Batch, cells: int = 16, seed: int = 0) -> dict:
    with torch.no_grad():
        probabilities = batch.model(batch.x).softmax(1).cpu()
    num_classes = probabilities.shape[1]
    runner_up = probabilities.scatter(1, batch.target.cpu()[:, None], -1.0).argmax(1)
    per_class = {}
    for shift in range(1, num_classes):
        other = (batch.target.cpu() + shift) % num_classes
        per_class[shift] = (other, similarity(batch.heatmaps, batch.explain(target=other, seed=seed), cells))
    keys = next(iter(per_class.values()))[1].keys()
    out = {k: torch.stack([s[k] for _, s in per_class.values()], 1).nanmean(1) for k in keys}
    for k in keys:
        out[f"runner_up_{k}"] = torch.stack([
            next(s[k][i] for other, s in per_class.values() if other[i] == runner_up[i]) for i in range(len(runner_up))])
    return out


def data_randomization(batch: Batch, against: str, cells: int = 16, seed: int = 0) -> dict:
    return compare_with_run(batch, against, cells, seed)
