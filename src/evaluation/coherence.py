"""Coherence: does the explanation agree with what pathologists and other methods say? (Nauta et al., 2023, §6.11)

- localisation: Alignment with Domain Knowledge, against the Radboud Gleason masks.
  The region is `ground_truth(mask, target, lenient)` from src/data/tiles.py: strict = the
  explained class's own pattern (benign: benign epithelium), lenient = all cancer (benign:
  all non-cancer tissue). Following docs/preprocessing_plan.md §2.13, only pixels with a
  mask label count (mask 0 is neither hit nor miss), a border of 1/16 of the tile (16 px at
  256 px) is left out, and tiles where the region is < 5 % or > 95 % of the scored pixels
  get nan (`scored` says which tiles count). Per tile:
  - mass: share of the positive relevance inside the region (relevance mass accuracy,
    Arras et al., 2022);
  - rank: share of the top-|region| pixels inside the region (relevance rank accuracy,
    Arras et al., 2022);
  - pointing: 1 if the most relevant pixel is inside (pointing game, Zhang et al., 2018);
  - auroc: how well the relevance separates region from non-region pixels.
  Coherence is not correctness: a model can use other evidence than the annotation, and a
  faithful map then scores low here (Nauta et al., §6.11).
- agreement: XAI Methods Agreement, in scripts/evaluate.py, as it needs several explanation
  files: `methods_agreement` of two of them (Spearman over cells and top-10 % Jaccard).
"""
import torch
from sklearn.metrics import roc_auc_score

from src.data.tiles import ground_truth

from .common import Batch, similarity

MARGIN = 1 / 16       # border left out, as a share of the tile side
MEANINGFUL = (0.05, 0.95)  # region share of the scored pixels for a tile to count


def localisation_one(heatmap: torch.Tensor, mask: torch.Tensor, target: int, lenient: bool) -> dict[str, float]:
    nan = dict(mass=float("nan"), rank=float("nan"), pointing=float("nan"), auroc=float("nan"), scored=0.0)
    region, scored = ground_truth(mask, target, lenient)
    h, w = mask.shape
    margin = round(MARGIN * h), round(MARGIN * w)
    border = torch.ones_like(scored)
    border[margin[0]:h - margin[0], margin[1]:w - margin[1]] = False
    scored = scored & ~border
    share = (region & scored).sum() / scored.sum().clamp(min=1)
    if not (MEANINGFUL[0] <= share <= MEANINGFUL[1]):
        return nan
    values, inside = heatmap[scored].double(), region[scored]
    positive = values.clamp(min=0)
    k = int(inside.sum())
    return dict(mass=float(positive[inside].sum() / positive.sum()) if positive.sum() > 0 else float("nan"),
                rank=float(inside[values.topk(k).indices].float().mean()),
                pointing=float(inside[values.argmax()]),
                auroc=float(roc_auc_score(inside.numpy(), values.numpy())),
                scored=1.0)


def localisation(batch: Batch) -> dict:
    out = {}
    for lenient, name in ((False, "strict"), (True, "lenient")):
        rows = [localisation_one(h, m, int(t), lenient) for h, m, t in zip(batch.heatmaps, batch.masks, batch.target)]
        out.update({f"{name}_{k}": torch.tensor([r[k] for r in rows]) for k in rows[0]})
    return out


def methods_agreement(a: torch.Tensor, b: torch.Tensor, cells: int = 16) -> dict:
    """Spearman over cells and top-10 % Jaccard of two methods' maps of the same tiles [B, H, W]."""
    s = similarity(a, b, cells)
    return dict(spearman=s["spearman"], jaccard=s["jaccard"])
