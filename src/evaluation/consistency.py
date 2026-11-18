"""Consistency: identical inputs, identical explanations (Nauta et al., 2023, §6.3).

- determinism: explain the same tiles again with another seed and compare with the stored
  maps. Grad-CAM should give 1; LIME, KernelSHAP and RDE sample, so this is the ceiling for
  every other similarity of theirs (parameter randomization, stability, target sensitivity,
  data randomization, implementation invariance).
- implementation_invariance: Implementation Invariance (as Tseng et al., 2020: across
  random initialisations). `against` is a run trained the same way with another seed
  (e.g. experiments/cnn_grid256_seed1). The stored tiles are explained with its model for
  the same targets; models that agree on a tile should explain it alike. Scores are over the
  tiles where both predict the same class (`same_prediction`); top-k Jaccard as Tseng et al.
"""
import torch

from src.models import load_model

from .common import Batch, similarity


def determinism(batch: Batch, cells: int = 16, seed: int = 1) -> dict:
    return similarity(batch.heatmaps, batch.explain(seed=seed), cells)


def compare_with_run(batch: Batch, against: str, cells: int = 16, seed: int = 0) -> dict:
    """Similarity of the stored maps to the maps of the model in run `against`, same tiles and targets."""
    other = load_model(against, batch.x.device)
    out = similarity(batch.heatmaps, batch.explain(model=other, seed=seed), cells)
    _, predicted = batch.probabilities(batch.x, model=other)
    out["same_prediction"] = (predicted == batch.target.cpu()).float()
    return out


def implementation_invariance(batch: Batch, against: str, cells: int = 16, seed: int = 0) -> dict:
    out = compare_with_run(batch, against, cells, seed)
    same = out["same_prediction"].bool()
    return {k: v if k == "same_prediction" else torch.where(same, v, torch.nan) for k, v in out.items()}
