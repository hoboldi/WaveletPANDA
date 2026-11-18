"""Covariate complexity and Compactness (Nauta et al., 2023, §6.6, §6.7). No forward passes.

- covariate_regularity: Covariate Regularity. Shannon entropy of the share of |relevance| per
  cell (Tseng et al., 2020; Bhatt et al., 2020), divided by log(cells^2): 0 = everything on
  one cell, 1 = spread evenly. Lower is more regular.
- size: Size. Gini index of |relevance| over cells (sparseness, Chalasani et al., 2020;
  1 = one cell, 0 = flat) and the share of cells holding 80 % of the positive relevance.
  The Preservation/Deletion Check and the decision flip of Incremental Deletion measure
  compactness against the model as well.
"""
import math

import torch

from .common import Batch, cell_scores
from .completeness import region


def covariate_regularity(batch: Batch, cells: int = 16) -> dict:
    share = cell_scores(batch.heatmaps, cells).abs()
    share = share / share.sum(1, keepdim=True).clamp(min=1e-12)
    entropy = -(share * share.clamp(min=1e-12).log()).sum(1)
    return dict(entropy=entropy / math.log(cells * cells))


def gini(values: torch.Tensor) -> float:
    """Gini index of non-negative values (Hurley & Rickard, 2009, as used by Chalasani et al., 2020)."""
    v = values.sort().values
    n = len(v)
    if v.sum() == 0:
        return float("nan")
    k = torch.arange(1, n + 1, dtype=v.dtype)
    return float(1 - 2 * ((v / v.sum()) * (n - k + 0.5) / n).sum())


def size(batch: Batch, cells: int = 16, mass: float = 0.8) -> dict:
    scores = cell_scores(batch.heatmaps, cells)
    return dict(gini=torch.tensor([gini(s.abs()) for s in scores]),
                mass_share=torch.tensor([len(region(s, mass)) / s.numel() if s.clamp(min=0).sum() > 0 else float("nan")
                                         for s in scores]))
