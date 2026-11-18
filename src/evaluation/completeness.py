"""Output-completeness: does the explanation hold enough to explain the output? (Nauta et al., 2023, §6.2)

- preservation_deletion: Preservation Check and Deletion Check. The explanation's region is
  the smallest set of top cells holding `mass` (default 80 %) of the positive relevance.
  Keeping only it (the rest ROAD-filled) should keep the decision; removing it should change
  it. Both are compared with a random set of the same size, because filling alone moves the
  output a little. `size` is the region's share of the tile (Compactness).
- fidelity: Fidelity. Agreement between the model's output and the explanation's own
  prediction of it. LIME and KernelSHAP are linear models over superpixels: on random
  superpixel subsets (each kept with probability 1/2, hidden ones at the explainer's fill),
  the model's p(target) should correlate with the sum of the kept superpixels' values
  (Pearson; correlation does not need the surrogate's intercept, which Captum does not
  return). For RDE the obfuscated tile (kept coefficients + noise) is its own prediction:
  |p(tile) - p(masked + noise)|, stored by scripts/explain.py. Grad-CAM makes no prediction
  of the output, so it has no fidelity.
"""
import torch

from src.explainers import build_explainer

from .common import Batch, cell_mask, cell_scores, road_remove


def region(scores: torch.Tensor, mass: float) -> torch.Tensor:
    """Cell indices of the smallest top set holding `mass` of the positive relevance (empty without any)."""
    positive = scores.clamp(min=0)
    if positive.sum() == 0:
        return torch.zeros(0, dtype=torch.long)
    order = positive.argsort(descending=True)
    cumulative = positive[order].cumsum(0) / positive.sum()
    return order[:int((cumulative < mass).sum()) + 1]


def preservation_deletion(batch: Batch, cells: int = 16, mass: float = 0.8, seed: int = 0) -> dict:
    size, n = batch.x.shape[-2:], cells * cells
    scores = cell_scores(batch.heatmaps, cells)
    generator = torch.Generator().manual_seed(seed)
    chosen = [region(s, mass) for s in scores]
    random = [torch.randperm(n, generator=generator)[:len(c)] for c in chosen]
    p0, _ = batch.probabilities(batch.x)
    out = dict(size=torch.tensor([len(c) / n for c in chosen]))
    for name, sets in (("", chosen), ("random_", random)):
        inside = torch.stack([cell_mask(s, cells, size) for s in sets])
        p_kept, pred_kept = batch.probabilities(road_remove(batch.x, ~inside))
        p_removed, pred_removed = batch.probabilities(road_remove(batch.x, inside))
        empty = torch.tensor([len(s) == 0 for s in sets])
        target = batch.target.cpu()
        out[f"{name}preserved_p"] = torch.where(empty, torch.nan, p_kept)
        out[f"{name}preserved"] = torch.where(empty, torch.nan, (pred_kept == target).float())
        out[f"{name}deleted_p"] = torch.where(empty, torch.nan, p_removed)
        out[f"{name}changed"] = torch.where(empty, torch.nan, (pred_removed != target).float())
    out["p_tile"] = p0
    return out


def fidelity(batch: Batch, n_samples: int = 100, seed: int = 0) -> dict:
    if batch.p_obfuscated is not None:  # RDE
        p0, _ = batch.probabilities(batch.x)
        return dict(rde_difference=(p0 - batch.p_obfuscated.cpu()).abs())
    explainer = build_explainer(model=batch.model, **batch.explainer)
    if not hasattr(explainer, "segments"):
        raise ValueError(f"fidelity needs a surrogate (LIME, SHAP) or RDE, not {batch.explainer['name']}")
    generator = torch.Generator().manual_seed(seed)
    correlations = []
    for x, h, t in zip(batch.x, batch.heatmaps, batch.target):
        segments = explainer.segments(x)
        m = int(segments.max()) + 1
        weights = torch.zeros(m).index_add_(0, segments.flatten().cpu(), h.flatten()) / \
            torch.bincount(segments.flatten().cpu(), minlength=m).clamp(min=1)  # each superpixel's value
        keep = torch.rand(n_samples, m, generator=generator) < 0.5
        fill = explainer.baseline(x, segments)
        kept_pixels = keep[:, segments.cpu()].to(x.device)  # [n, H, W]
        images = torch.where(kept_pixels[:, None], x, fill)
        p, _ = batch.probabilities(images, t)
        predicted = (keep.float() * weights).sum(1)
        correlations.append(torch.corrcoef(torch.stack([p, predicted]))[0, 1].item())
    return dict(surrogate_pearson=torch.tensor(correlations))
