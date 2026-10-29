"""Explanation methods. Each one wraps a model and maps images [B, C, H, W] of any
size and target classes [B] to relevance maps [B, H, W] (see base.Explainer).

To add one: subclass Explainer in a new file here, add it to EXPLAINERS and pick
it in a config with `explainer: {name: <key>, ...}`.
"""
from torch import nn

from .base import Explainer
from .intrinsic import Intrinsic

EXPLAINERS = {
    "intrinsic": Intrinsic,  # ante-hoc: delegates to model.explain()
}


def build_explainer(name: str, model: nn.Module, **kwargs) -> Explainer:
    if name not in EXPLAINERS:
        raise ValueError(f"Unknown explainer {name!r}, choose from {list(EXPLAINERS)}")
    return EXPLAINERS[name](model, **kwargs)
