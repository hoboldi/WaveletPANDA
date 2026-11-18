"""Shared pieces of the evaluation metrics: the batch being scored, cells, the ROAD fill and map similarity.

Ranking and size metrics work on cells: each heatmap is averaged over a `cells` x `cells`
grid (default 16 x 16, so 8 / 16 / 32 px cells on the 128 / 256 / 512 px tiles), which
puts Grad-CAM (one value per 32 px or 16 px), LIME/SHAP (superpixels) and RDE (pixels)
on the same footing. Localisation works on pixels.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity
from torch import Tensor, nn

from src.explainers import build_explainer


@dataclass
class Batch:
    """The tiles of one explanation file and everything the metrics need.

    x [B, 3, H, W] on the model's device; target [B] (the explained class, the
    prediction); heatmaps [B, H, W] and masks [B, H, W] (0-5) on the CPU; explainer
    is the stored config; p_obfuscated [B] is RDE's masked-tile probability (else None).
    """
    model: nn.Module
    explainer: dict
    x: Tensor
    target: Tensor
    heatmaps: Tensor
    masks: Tensor
    p_obfuscated: Tensor | None = None

    def explain(self, x: Tensor | None = None, target: Tensor | None = None, model: nn.Module | None = None,
                seed: int = 0) -> Tensor:
        """Explain again with the stored explainer config (seeded), on the CPU [B, H, W]."""
        model = self.model if model is None else model
        explainer = build_explainer(model=model, **self.explainer)
        torch.manual_seed(seed)
        np.random.seed(seed)
        x = self.x if x is None else x
        target = self.target if target is None else target
        return explainer.explain(x, target.to(x.device)).detach().float().cpu()

    def probabilities(self, x: Tensor, target: Tensor | int | None = None, model: nn.Module | None = None,
                      chunk: int = 32) -> tuple[Tensor, Tensor]:
        """p(target) [N] and the predicted class [N] for images x [N, 3, H, W] (any device), in chunks."""
        model = self.model if model is None else model
        device = next(model.parameters()).device
        target = self.target if target is None else target
        target = torch.as_tensor(target).expand(len(x)) if torch.as_tensor(target).dim() == 0 else torch.as_tensor(target)
        probabilities = []
        with torch.no_grad():
            for i in range(0, len(x), chunk):
                probabilities.append(model(x[i:i + chunk].to(device)).softmax(1).cpu())
        probabilities = torch.cat(probabilities)
        return probabilities[torch.arange(len(x)), target.cpu()], probabilities.argmax(1)


def cell_scores(heatmaps: Tensor, cells: int) -> Tensor:
    """Mean of each heatmap [B, H, W] over a cells x cells grid -> [B, cells * cells]."""
    return F.adaptive_avg_pool2d(heatmaps[:, None].float(), cells).flatten(1)


def cell_mask(chosen: Tensor, cells: int, size) -> Tensor:
    """Cell indices [k] -> bool pixel map [H, W] that is True on those cells."""
    grid = torch.zeros(cells * cells, dtype=torch.bool)
    grid[chosen] = True
    return F.interpolate(grid.view(1, 1, cells, cells).float(), size=tuple(size), mode="nearest")[0, 0].bool()


# Neighbour weights of ROAD's noisy linear imputation (Rong et al., 2022).
NEIGHBOURS = [((-1, -1), 1 / 12), ((-1, 0), 1 / 6), ((-1, 1), 1 / 12), ((0, -1), 1 / 6),
              ((0, 1), 1 / 6), ((1, -1), 1 / 12), ((1, 0), 1 / 6), ((1, 1), 1 / 12)]


def road_fill(image: Tensor, removed: Tensor, noise: float = 0.01, seed: int = 0) -> Tensor:
    """ROAD's noisy linear imputation (Rong et al., 2022): removed pixels of image [3, H, W]
    (bool removed [H, W]) become the weighted mean of their 8 neighbours (1/6 direct, 1/12
    diagonal, renormalised at the border), solved jointly as one sparse linear system, plus
    Gaussian noise of std `noise`. Removing whole regions this way keeps their shape from
    leaking the class, as a constant fill would.
    """
    removed_np = removed.cpu().numpy()
    if not removed_np.any():
        return image.clone()
    h, w = removed_np.shape
    values = image.detach().cpu().numpy().reshape(3, -1).astype(np.float64)
    unknown = np.flatnonzero(removed_np)
    index = -np.ones(h * w, dtype=np.int64)
    index[unknown] = np.arange(len(unknown))
    rows_u, cols_u = np.divmod(unknown, w)
    diagonal = np.zeros(len(unknown))
    right = np.zeros((len(unknown), 3))
    ii, jj, vv = [], [], []
    for (dy, dx), weight in NEIGHBOURS:
        r, c = rows_u + dy, cols_u + dx
        inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        diagonal[inside] += weight
        neighbour = np.where(inside, r * w + c, 0)
        unknown_neighbour = inside & (index[neighbour] >= 0)
        known_neighbour = inside & ~unknown_neighbour
        ii.append(np.flatnonzero(unknown_neighbour))
        jj.append(index[neighbour[unknown_neighbour]])
        vv.append(np.full(unknown_neighbour.sum(), -weight))
        right[known_neighbour] += weight * values[:, neighbour[known_neighbour]].T
    n = len(unknown)
    # Row u: (sum of its in-image weights) x_u - sum over removed neighbours w x_n = sum over kept neighbours w x_n
    matrix = coo_matrix((np.concatenate([diagonal] + vv),
                         (np.concatenate([np.arange(n)] + ii), np.concatenate([np.arange(n)] + jj))), shape=(n, n))
    solution = spsolve(matrix.tocsc(), right).reshape(n, -1)
    rng = np.random.default_rng(seed)
    filled = values.copy()
    filled[:, unknown] = solution.T + noise * rng.standard_normal((3, n))
    return torch.from_numpy(filled.reshape(3, h, w)).float().to(image.device)


def road_remove(images: Tensor, removed: Tensor, noise: float = 0.01, seed: int = 0) -> Tensor:
    """road_fill for a stack: images [N, 3, H, W] with bool maps removed [N, H, W]."""
    return torch.stack([road_fill(x, r, noise, seed + i) for i, (x, r) in enumerate(zip(images, removed))])


def topk_jaccard(a: Tensor, b: Tensor, fraction: float = 0.1) -> float:
    """Jaccard index of the top `fraction` entries of two flat score vectors."""
    k = max(1, round(fraction * a.numel()))
    top_a, top_b = set(a.topk(k).indices.tolist()), set(b.topk(k).indices.tolist())
    return len(top_a & top_b) / len(top_a | top_b)


def ssim(a: Tensor, b: Tensor) -> float:
    """SSIM of two maps [H, W], each min-max scaled to [0, 1] first (as in Adebayo et al., 2018)."""
    def scale(t):
        t = t.double().numpy()
        return (t - t.min()) / max(t.max() - t.min(), 1e-12)
    return float(structural_similarity(scale(a), scale(b), data_range=1.0))


def spearman(a: Tensor, b: Tensor) -> float:
    """Spearman rank correlation of two flat vectors; nan if one of them is constant."""
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(spearmanr(a.numpy(), b.numpy()).statistic)


def similarity(a: Tensor, b: Tensor, cells: int = 16, fraction: float = 0.1) -> dict[str, Tensor]:
    """Per-tile similarity of two heatmap stacks [B, H, W]: Spearman over cells (signed and of |h|),
    SSIM over pixels and the Jaccard index of the top `fraction` cells -> each [B]."""
    ca, cb = cell_scores(a, cells), cell_scores(b, cells)
    rows = [dict(spearman=spearman(x, y), spearman_abs=spearman(x.abs(), y.abs()), ssim=ssim(p, q),
                 jaccard=topk_jaccard(x, y, fraction)) for x, y, p, q in zip(ca, cb, a, b)]
    return {k: torch.tensor([r[k] for r in rows]) for k in rows[0]}
