"""Correctness: is the explanation faithful to the model? (Nauta et al., 2023, §6.1)

- single_deletion: Single Deletion. Remove one cell at a time (ROAD fill) and correlate the
  drop in p(target) with the cell's relevance (as the faithfulness estimate of
  Alvarez-Melis & Jaakkola, 2018, over cells).
- incremental_deletion: Incremental Deletion, also Output-completeness and Compactness
  (paper Fig. 7). Remove the most relevant cells first (MoRF), the least relevant first
  (LeRF) and in random order, in steps of 10 % with ROAD's noisy linear imputation (Rong et
  al., 2022), and follow p(target). A faithful map drops fast under MoRF, slowly under LeRF,
  and is better than random. `flip` is the fraction removed (MoRF) at which the decision first
  changes (1 if it never does): the smaller, the more compact the evidence.
- parameter_randomization: Model Parameter Randomization Check (Adebayo et al., 2018).
  Cascading randomisation from the head down in stages (head; the top 25 / 50 / 75 / 100 % of
  the blocks; the stem), re-explaining after each; the map should stop resembling the
  original. Read it against `consistency.determinism`, the similarity a stochastic
  explainer reaches with itself.
"""
import copy

import torch
from torch import nn

from .common import Batch, cell_mask, cell_scores, road_remove, similarity, spearman

FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # ROAD's steps; removing all of it is undefined


def single_deletion(batch: Batch, cells: int = 16) -> dict:
    size = batch.x.shape[-2:]
    scores = cell_scores(batch.heatmaps, cells)
    p0, _ = batch.probabilities(batch.x)
    pearson, rank = [], []
    for i in range(len(batch.x)):
        removed = torch.stack([cell_mask(torch.tensor([c]), cells, size) for c in range(cells * cells)])
        x = road_remove(batch.x[i].expand(len(removed), -1, -1, -1), removed)
        p, _ = batch.probabilities(x, batch.target[i])
        drop = p0[i] - p
        pearson.append(torch.corrcoef(torch.stack([scores[i], drop]))[0, 1].item())
        rank.append(spearman(scores[i], drop))
    return dict(pearson=torch.tensor(pearson), spearman=torch.tensor(rank))


def incremental_deletion(batch: Batch, cells: int = 16, seed: int = 0) -> dict:
    size, n = batch.x.shape[-2:], cells * cells
    scores = cell_scores(batch.heatmaps, cells)
    generator = torch.Generator().manual_seed(seed)
    orders = dict(morf=scores.argsort(1, descending=True), lerf=scores.argsort(1),
                  random=torch.stack([torch.randperm(n, generator=generator) for _ in scores]))
    p0, _ = batch.probabilities(batch.x)
    out = {}
    for name, order in orders.items():
        curve, flipped = [p0], torch.ones(len(scores))
        for f in FRACTIONS:
            k = round(f * n)
            removed = torch.stack([cell_mask(o[:k], cells, size) for o in order])
            p, predicted = batch.probabilities(road_remove(batch.x, removed))
            curve.append(p)
            if name == "morf":
                flipped = torch.where((predicted != batch.target.cpu()) & (flipped == 1), torch.tensor(f), flipped)
        curve = torch.stack(curve, 1)
        out[f"{name}_curve"] = curve
        out[f"{name}_auc"] = curve.mean(1)  # mean p over 0, 10, ..., 90 % removed
        if name == "morf":
            out["flip"] = flipped
    out["lerf_minus_morf"] = out["lerf_auc"] - out["morf_auc"]
    out["morf_minus_random"] = out["morf_auc"] - out["random_auc"]
    out["curve_x"] = [0.0] + FRACTIONS
    return out


def stages(model: nn.Module) -> list[tuple[str, list]]:
    """Cascading randomisation stages from the output down: (name, modules or parameters added at that stage).

    ResNet-50: head, layer4, layer3, layer2, layer1, stem (conv1, bn1). ViT: head (with the
    final norm), the 12 blocks by quarters, stem (patch embedding, class token, position embedding).
    """
    backbone = model.backbone
    head = [model.head]
    if hasattr(backbone, "layer4"):  # ResNet (timm uses torchvision's layer names)
        blocks = [backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4]
        stem = [backbone.conv1, backbone.bn1]
    elif hasattr(backbone, "blocks"):  # timm ViT
        head.append(backbone.norm)
        blocks = list(backbone.blocks)
        stem = [backbone.patch_embed, backbone.cls_token, backbone.pos_embed]
    else:
        raise ValueError(f"no randomisation stages for {type(backbone).__name__}")
    out, done = [("head", head)], len(blocks)
    for share in (0.25, 0.5, 0.75, 1.0):
        first = len(blocks) - max(1, round(share * len(blocks)))
        if first < done:
            out.append((f"blocks {int(share * 100)}%", blocks[first:done]))
            done = first
    return out + [("stem", stem)]


def randomize(item, generator: torch.Generator):
    """Re-initialise a module (reset_parameters() of every layer that has one, else N(0, 0.02)
    for its own parameters) or a single parameter (N(0, 0.02))."""
    with torch.no_grad():
        if isinstance(item, nn.Parameter):
            item.copy_(torch.randn(item.shape, generator=generator).to(item) * 0.02)
            return
        for m in item.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
            else:
                for p in m.parameters(recurse=False):
                    p.copy_(torch.randn(p.shape, generator=generator).to(p) * 0.02)


def parameter_randomization(batch: Batch, cells: int = 16, seed: int = 0) -> dict:
    model = copy.deepcopy(batch.model).eval()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    out, names = {}, []
    for name, modules in stages(model):
        for m in modules:
            randomize(m, generator)
        heatmaps = batch.explain(model=model, seed=seed)
        for k, v in similarity(batch.heatmaps, heatmaps, cells).items():
            out.setdefault(f"{k}_curve", []).append(v)
        names.append(name)
    out = {k: torch.stack(v, 1) for k, v in out.items()}
    out.update({f"{k.removesuffix('_curve')}_full": v[:, -1] for k, v in list(out.items())})  # fully randomised
    out["curve_x"] = names
    del model
    return out

