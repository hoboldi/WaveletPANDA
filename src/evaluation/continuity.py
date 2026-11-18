"""Continuity: similar inputs, similar explanations (Nauta et al., 2023, §6.4).

- stability: Stability for Slight Variations. Add Gaussian noise of std `sigma` (default 0.02
  on [0, 1] RGB, about 5 grey levels; our choice) `n_samples` times and explain again with
  the same seed as a fresh explanation of the clean tile, so the explainer's own sampling
  is the same on both. Noisy copies that change the prediction are left out (Nie et al.,
  2018). Reports the mean similarity and max-sensitivity, the largest relative change
  max ||e(x') - e(x)|| / ||e(x)|| (Yeh et al., 2019).
"""
import torch

from .common import Batch, similarity


def stability(batch: Batch, n_samples: int = 5, sigma: float = 0.02, cells: int = 16, seed: int = 0) -> dict:
    clean = batch.explain(seed=seed)
    generator = torch.Generator().manual_seed(seed)
    rows, sensitivity, kept = [], [], torch.zeros(len(clean))
    for _ in range(n_samples):
        x = (batch.x.cpu() + sigma * torch.randn(batch.x.shape, generator=generator)).to(batch.x.device)
        _, predicted = batch.probabilities(x)
        same = predicted == batch.target.cpu()
        noisy = batch.explain(x=x, seed=seed)
        s = similarity(clean, noisy, cells)
        rows.append({k: torch.where(same, v, torch.nan) for k, v in s.items()})
        change = (noisy - clean).flatten(1).norm(dim=1) / clean.flatten(1).norm(dim=1).clamp(min=1e-12)
        sensitivity.append(torch.where(same, change, torch.nan))
        kept += same.float()
    out = {k: torch.stack([r[k] for r in rows], 1).nanmean(1) for k in rows[0]}
    sensitivity = torch.stack(sensitivity, 1)
    out["max_sensitivity"] = torch.where(sensitivity.isnan().all(1), torch.nan,
                                         sensitivity.nan_to_num(-1.0).max(1).values)
    out["kept_samples"] = kept
    return out
